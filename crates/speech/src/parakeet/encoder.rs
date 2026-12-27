//! The FastConformer encoder, as transformers' `ParakeetEncoder` computes it
//! for one recording: `[frames, size]` throughout, and no mask, as there is no
//! padding.

use super::check;
use super::config::Config;
use crate::error::Result;
use crate::weights::Weights;
use candle_core::{DType, Device, Tensor};
use candle_nn::ops::{sigmoid, silu, softmax_last_dim};
use candle_nn::{LayerNorm, Linear, Module};

const LN_EPS: f64 = 1e-5;
const BN_EPS: f32 = 1e-5;

/// Where tensors come from: the files, or (to plan) only their headers.
pub(super) struct Source<'a> {
    pub weights: &'a Weights,
    pub device: &'a Device,
    /// The encoder's type.
    pub dtype: DType,
    pub plan: bool,
    /// Of the tensors the model holds.
    pub bytes: u64,
    #[cfg(test)]
    pub held: Vec<Tensor>,
}

impl<'a> Source<'a> {
    pub fn new(weights: &'a Weights, device: &'a Device, dtype: DType, plan: bool) -> Source<'a> {
        Source {
            weights,
            device,
            dtype,
            plan,
            bytes: 0,
            #[cfg(test)]
            held: Vec::new(),
        }
    }

    /// Counts a held tensor of `shape` and, unless planning, makes it.
    fn keep(
        &mut self,
        shape: &[usize],
        dtype: DType,
        make: impl FnOnce(&Weights) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let count: u64 = shape.iter().map(|&d| d as u64).product();
        let size = count.saturating_mul(dtype.size_in_bytes() as u64);
        self.bytes = self.bytes.saturating_add(size);
        if self.plan {
            return Ok(Tensor::zeros(1, DType::F32, &Device::Cpu)?);
        }
        let t = make(self.weights)?;
        let t = t.to_dtype(dtype)?.to_device(self.device)?;
        #[cfg(test)]
        self.held.push(t.clone());
        Ok(t)
    }

    pub fn load(&mut self, name: &str, shape: &[usize], dtype: DType) -> Result<Tensor> {
        self.weights.check(name, shape)?;
        self.keep(shape, dtype, |w| w.load(name, shape, dtype, &Device::Cpu))
    }

    /// A tensor computed from others, which `make` reads as F32 on the CPU.
    pub fn derive(
        &mut self,
        inputs: &[(&str, &[usize])],
        shape: &[usize],
        dtype: DType,
        make: impl FnOnce(&[Tensor]) -> Result<Tensor>,
    ) -> Result<Tensor> {
        for (name, shape) in inputs {
            self.weights.check(name, shape)?;
        }
        self.keep(shape, dtype, |w| {
            let read = inputs
                .iter()
                .map(|(name, shape)| w.load(name, shape, DType::F32, &Device::Cpu))
                .collect::<Result<Vec<_>>>()?;
            make(&read)
        })
    }

    pub fn linear(
        &mut self,
        name: &str,
        (inputs, outputs): (usize, usize),
        bias: bool,
        dtype: DType,
    ) -> Result<Linear> {
        let w = self.load(&format!("{name}.weight"), &[outputs, inputs], dtype)?;
        let b = bias
            .then(|| self.load(&format!("{name}.bias"), &[outputs], dtype))
            .transpose()?;
        Ok(Linear::new(w, b))
    }
}

/// A layer norm, computed in F32.
struct Norm(LayerNorm);

impl Norm {
    fn load(s: &mut Source, name: &str, d: usize) -> Result<Norm> {
        let w = s.load(&format!("{name}.weight"), &[d], DType::F32)?;
        let b = s.load(&format!("{name}.bias"), &[d], DType::F32)?;
        Ok(Norm(LayerNorm::new(w, b, LN_EPS)))
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dtype = x.dtype();
        Ok(self.0.forward(&x.to_dtype(DType::F32)?)?.to_dtype(dtype)?)
    }
}

struct FeedForward {
    norm: Norm,
    linear1: Linear,
    linear2: Linear,
}

impl FeedForward {
    fn load(s: &mut Source, layer: &str, which: &str, c: &Config) -> Result<FeedForward> {
        let name = format!("{layer}.{which}");
        Ok(FeedForward {
            norm: Norm::load(s, &format!("{layer}.norm_{which}"), c.hidden)?,
            linear1: s.linear(
                &format!("{name}.linear1"),
                (c.hidden, c.ffn),
                c.attention_bias,
                s.dtype,
            )?,
            linear2: s.linear(
                &format!("{name}.linear2"),
                (c.ffn, c.hidden),
                c.attention_bias,
                s.dtype,
            )?,
        })
    }

    /// Half the block's output, added.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = silu(&self.linear1.forward(&self.norm.forward(x)?)?)?;
        Ok((x + (self.linear2.forward(&h)? * 0.5)?)?)
    }
}

struct Attention {
    norm: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    relative: Linear,
    /// `[heads, 1, head_dim]`.
    bias_u: Tensor,
    bias_v: Tensor,
    heads: usize,
    head_dim: usize,
}

impl Attention {
    fn load(s: &mut Source, layer: &str, c: &Config) -> Result<Attention> {
        let name = format!("{layer}.self_attn");
        let inner = c.heads * c.head_dim;
        let projection = |s: &mut Source, p: &str, shape, bias| {
            s.linear(&format!("{name}.{p}"), shape, bias, s.dtype)
        };
        let bias = |s: &mut Source, p: &str| {
            let name = format!("{name}.{p}");
            s.derive(
                &[(&name, &[c.heads, c.head_dim])],
                &[c.heads, 1, c.head_dim],
                s.dtype,
                |t| Ok(t[0].unsqueeze(1)?),
            )
        };
        Ok(Attention {
            norm: Norm::load(s, &format!("{layer}.norm_self_att"), c.hidden)?,
            q: projection(s, "q_proj", (c.hidden, inner), c.attention_bias)?,
            k: projection(s, "k_proj", (c.hidden, inner), c.attention_bias)?,
            v: projection(s, "v_proj", (c.hidden, inner), c.attention_bias)?,
            out: projection(s, "o_proj", (inner, c.hidden), c.attention_bias)?,
            relative: projection(s, "relative_k_proj", (c.hidden, inner), false)?,
            bias_u: bias(s, "bias_u")?,
            bias_v: bias(s, "bias_v")?,
            heads: c.heads,
            head_dim: c.head_dim,
        })
    }

    /// `[t, heads * head_dim]` to `[heads, t, head_dim]`.
    fn split(&self, x: &Tensor) -> Result<Tensor> {
        let t = x.dim(0)?;
        Ok(x.reshape((t, self.heads, self.head_dim))?
            .transpose(0, 1)?
            .contiguous()?)
    }

    /// `x` added to its attention; `positions` is `[2t - 1, hidden]`.
    fn forward(&self, x: &Tensor, positions: &Tensor) -> Result<Tensor> {
        let t = x.dim(0)?;
        let h = self.norm.forward(x)?;
        // queries and keys are each scaled by the root of the usual factor,
        // which keeps their product small enough for F16
        let scale = (self.head_dim as f64).powf(-0.25);
        let q = self.split(&self.q.forward(&h)?)?;
        let k = (self.split(&self.k.forward(&h)?)? * scale)?;
        let r = (self.relative.forward(positions)? * scale)?;
        let r = r
            .reshape((2 * t - 1, self.heads, self.head_dim))?
            .permute((1, 2, 0))?
            .contiguous()?;
        let by_position = {
            let qv = (q.broadcast_add(&self.bias_v)? * scale)?;
            relative_shift(&qv.matmul(&r)?)?
        };
        let scores = {
            let qu = (q.broadcast_add(&self.bias_u)? * scale)?;
            let by_content = qu.matmul(&k.transpose(1, 2)?.contiguous()?)?;
            (by_content.to_dtype(DType::F32)? + by_position.to_dtype(DType::F32)?)?
        };
        drop(by_position);
        let weights = softmax_last_dim(&scores.contiguous()?)?.to_dtype(x.dtype())?;
        drop(scores);
        let v = self.split(&self.v.forward(&h)?)?;
        let out = weights
            .matmul(&v)?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((t, self.heads * self.head_dim))?;
        Ok((x + self.out.forward(&out)?)?)
    }
}

/// transformers' `_rel_shift` and the cut after it: of `[heads, t, 2t - 1]`,
/// row `i` keeps the `t` values from `t - 1 - i`. Those start `2t - 2` apart in
/// a head's flattened rows, so one copy does it.
fn relative_shift(scores: &Tensor) -> Result<Tensor> {
    let (heads, t, positions) = scores.dims3()?;
    if t == 1 {
        return Ok(scores.clone());
    }
    Ok(scores
        .reshape((heads, t * positions))?
        .narrow(1, t - 1, t * (2 * t - 2))?
        .contiguous()?
        .reshape((heads, t, 2 * t - 2))?
        .narrow(2, 0, t)?)
}

struct Convolution {
    norm: Norm,
    pointwise1: Linear,
    /// The depthwise kernel, `[1, hidden]` for each tap, with the batch norm
    /// after it folded in.
    taps: Vec<Tensor>,
    bias: Tensor,
    pointwise2: Linear,
}

impl Convolution {
    fn load(s: &mut Source, layer: &str, c: &Config) -> Result<Convolution> {
        let (d, kernel) = (c.hidden, c.conv_kernel);
        let name = format!("{layer}.conv");
        let pointwise = |s: &mut Source, p: &str, outputs: usize| -> Result<Linear> {
            let w = format!("{name}.{p}.weight");
            let weight = s.derive(&[(&w, &[outputs, d, 1])], &[outputs, d], s.dtype, |t| {
                Ok(t[0].squeeze(2)?)
            })?;
            let bias = c
                .convolution_bias
                .then(|| s.load(&format!("{name}.{p}.bias"), &[outputs], s.dtype))
                .transpose()?;
            Ok(Linear::new(weight, bias))
        };
        let depthwise = format!("{name}.depthwise_conv.weight");
        let depthwise_bias = format!("{name}.depthwise_conv.bias");
        let [gamma, beta, mean, variance] =
            ["weight", "bias", "running_mean", "running_var"].map(|p| format!("{name}.norm.{p}"));
        let shape = [d];
        // the batch norm as a factor and a shift
        let scale = |gamma: &Tensor, variance: &Tensor| -> Result<Tensor> {
            Ok(gamma.div(
                &variance
                    .broadcast_add(&Tensor::new(BN_EPS, &Device::Cpu)?)?
                    .sqrt()?,
            )?)
        };
        let mut taps = Vec::with_capacity(kernel);
        for k in 0..kernel {
            let inputs: [(&str, &[usize]); 3] = [
                (&depthwise, &[d, 1, kernel]),
                (&gamma, &shape),
                (&variance, &shape),
            ];
            taps.push(s.derive(&inputs, &[1, d], s.dtype, |t| {
                let tap = t[0].narrow(2, k, 1)?.flatten_all()?;
                Ok((tap * scale(&t[1], &t[2])?)?.unsqueeze(0)?)
            })?);
        }
        let mut inputs: Vec<(&str, &[usize])> = vec![
            (&gamma, &shape),
            (&beta, &shape),
            (&mean, &shape),
            (&variance, &shape),
        ];
        if c.convolution_bias {
            inputs.push((&depthwise_bias, &shape));
        }
        let bias = s.derive(&inputs, &[1, d], s.dtype, |t| {
            let conv = match t.get(4) {
                Some(b) => b.clone(),
                None => t[2].zeros_like()?,
            };
            let shift = (&t[1] + ((conv - &t[2])? * scale(&t[0], &t[3])?)?)?;
            Ok(shift.unsqueeze(0)?)
        })?;
        Ok(Convolution {
            norm: Norm::load(s, &format!("{layer}.norm_conv"), d)?,
            pointwise1: pointwise(s, "pointwise_conv1", 2 * d)?,
            taps,
            bias,
            pointwise2: pointwise(s, "pointwise_conv2", d)?,
        })
    }

    /// `x` added to its convolution module.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (t, d) = x.dims2()?;
        let h = self.pointwise1.forward(&self.norm.forward(x)?)?;
        let gate = sigmoid(&h.narrow(1, d, d)?.contiguous()?)?;
        let h = (h.narrow(1, 0, d)?.contiguous()? * gate)?;
        // the depthwise convolution as a sum over taps of shifted rows (a
        // grouped convolution is one kernel call for each channel in candle)
        let half = self.taps.len() / 2;
        let h = if half > 0 {
            let zeros = Tensor::zeros((half, d), h.dtype(), h.device())?;
            Tensor::cat(&[&zeros, &h, &zeros], 0)?
        } else {
            h
        };
        let mut sum: Option<Tensor> = None;
        for (k, tap) in self.taps.iter().enumerate() {
            let part = h.narrow(0, k, t)?.broadcast_mul(tap)?;
            sum = Some(match sum {
                Some(sum) => (sum + part)?,
                None => part,
            });
        }
        let h = sum.expect("a kernel has a tap").broadcast_add(&self.bias)?;
        let h = self.pointwise2.forward(&silu(&h)?)?;
        Ok((x + h)?)
    }
}

struct Layer {
    ff1: FeedForward,
    attention: Attention,
    convolution: Convolution,
    ff2: FeedForward,
    norm_out: Norm,
}

/// One stride-2 stage after the first: a depthwise 3x3 convolution and a
/// pointwise one.
struct Stage {
    /// `[channels, 1, 1]` for each of the nine taps, row by row.
    taps: Vec<Tensor>,
    bias: Tensor,
    pointwise: Linear,
}

impl Stage {
    /// `[channels, time, freq]` to `[channels, ceil(time / 2), freq / 2]`.
    fn depthwise(&self, x: &Tensor) -> Result<Tensor> {
        let (c, time, freq) = x.dims3()?;
        let (out_time, out_freq) = (time.div_ceil(2), freq.div_ceil(2));
        // padded to even sizes with room for the last tap, then split into the
        // four phases of the stride
        let x = x
            .pad_with_zeros(1, 1, 2 * out_time + 1 - time)?
            .pad_with_zeros(2, 1, 2 * out_freq + 1 - freq)?
            .contiguous()?
            .reshape((c, out_time + 1, 2, out_freq + 1, 2))?;
        let phases = x.permute((2, 4, 0, 1, 3))?.contiguous()?;
        drop(x);
        let phase = |a: usize, b: usize| -> Result<Tensor> {
            Ok(phases
                .narrow(0, a, 1)?
                .narrow(1, b, 1)?
                .reshape((c, out_time + 1, out_freq + 1))?)
        };
        let split = [[phase(0, 0)?, phase(0, 1)?], [phase(1, 0)?, phase(1, 1)?]];
        drop(phases);
        let mut sum: Option<Tensor> = None;
        for (i, tap) in self.taps.iter().enumerate() {
            let (a, b) = (i / 3, i % 3);
            let part = split[a % 2][b % 2]
                .narrow(1, a / 2, out_time)?
                .narrow(2, b / 2, out_freq)?
                .contiguous()?
                .broadcast_mul(tap)?;
            sum = Some(match sum {
                Some(sum) => (sum + part)?,
                None => part,
            });
        }
        Ok(sum.expect("nine taps").broadcast_add(&self.bias)?)
    }
}

struct Subsampling {
    /// The first convolution, `[channels, 1, 3, 3]`.
    first: Tensor,
    first_bias: Tensor,
    stages: Vec<Stage>,
    linear: Linear,
}

impl Subsampling {
    fn load(s: &mut Source, c: &Config) -> Result<Subsampling> {
        let n = c.channels;
        let name = "encoder.subsampling.layers";
        let first = s.load(&format!("{name}.0.weight"), &[n, 1, 3, 3], s.dtype)?;
        let bias = |s: &mut Source, at: usize| {
            let b = format!("{name}.{at}.bias");
            s.derive(&[(&b, &[n])], &[n, 1, 1], s.dtype, |t| {
                Ok(t[0].reshape((n, 1, 1))?)
            })
        };
        let first_bias = bias(s, 0)?;
        let mut stages = Vec::new();
        for i in 0..c.factor.trailing_zeros() as usize - 1 {
            let (depthwise, pointwise) = (2 + 3 * i, 3 + 3 * i);
            let w = format!("{name}.{depthwise}.weight");
            let mut taps = Vec::with_capacity(9);
            for k in 0..9 {
                taps.push(s.derive(&[(&w, &[n, 1, 3, 3])], &[n, 1, 1], s.dtype, |t| {
                    Ok(t[0]
                        .narrow(2, k / 3, 1)?
                        .narrow(3, k % 3, 1)?
                        .reshape((n, 1, 1))?)
                })?);
            }
            let depthwise_bias = bias(s, depthwise)?;
            let w = format!("{name}.{pointwise}.weight");
            let weight = s.derive(&[(&w, &[n, n, 1, 1])], &[n, n], s.dtype, |t| {
                Ok(t[0].reshape((n, n))?)
            })?;
            let b = s.load(&format!("{name}.{pointwise}.bias"), &[n], s.dtype)?;
            stages.push(Stage {
                taps,
                bias: depthwise_bias,
                // applied to `[time * freq, channels]`
                pointwise: Linear::new(weight, Some(b)),
            });
        }
        Ok(Subsampling {
            first,
            first_bias,
            stages,
            linear: s.linear(
                "encoder.subsampling.linear",
                (n * (c.mel_bins / c.factor), c.hidden),
                true,
                s.dtype,
            )?,
        })
    }

    /// `[frames, bins]` to `[ceil(frames / factor), hidden]`.
    fn forward(&self, mel: &Tensor) -> Result<Tensor> {
        let x = mel.unsqueeze(0)?.unsqueeze(0)?;
        let x = x.conv2d(&self.first, 1, 2, 1, 1)?.squeeze(0)?;
        let mut x = x.broadcast_add(&self.first_bias)?.relu()?;
        for stage in &self.stages {
            let h = stage.depthwise(&x)?;
            let (c, time, freq) = h.dims3()?;
            let flat = h.reshape((c, time * freq))?.t()?.contiguous()?;
            drop(h);
            x = stage
                .pointwise
                .forward(&flat)?
                .relu()?
                .t()?
                .contiguous()?
                .reshape((c, time, freq))?;
        }
        let (c, time, freq) = x.dims3()?;
        let x = x.transpose(0, 1)?.contiguous()?.reshape((time, c * freq))?;
        Ok(self.linear.forward(&x)?)
    }
}

pub(super) struct Encoder {
    subsampling: Subsampling,
    layers: Vec<Layer>,
    hidden: usize,
    factor: usize,
    input_scale: f64,
    dtype: DType,
    device: Device,
}

impl Encoder {
    pub fn load(s: &mut Source, c: &Config) -> Result<Encoder> {
        let subsampling = Subsampling::load(s, c)?;
        let mut layers = Vec::new();
        for i in 0..c.layers {
            let name = format!("encoder.layers.{i}");
            layers.push(Layer {
                ff1: FeedForward::load(s, &name, "feed_forward1", c)?,
                attention: Attention::load(s, &name, c)?,
                convolution: Convolution::load(s, &name, c)?,
                ff2: FeedForward::load(s, &name, "feed_forward2", c)?,
                norm_out: Norm::load(s, &format!("{name}.norm_out"), c.hidden)?,
            });
        }
        Ok(Encoder {
            subsampling,
            layers,
            hidden: c.hidden,
            factor: c.factor,
            input_scale: if c.scale_input {
                (c.hidden as f64).sqrt()
            } else {
                1.0
            },
            dtype: s.dtype,
            device: s.device.clone(),
        })
    }

    /// The subsampling of `mel` (`bins` values a frame), `slice` mel frames
    /// (a multiple of the factor) of output at a time. Each slice is run with
    /// one output frame more at each end, which is all that the kept frames
    /// see, so the numbers are those of one run over everything.
    pub fn subsample(
        &self,
        mel: &[f32],
        bins: usize,
        slice: usize,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Tensor> {
        let (frames, factor) = (mel.len() / bins, self.factor);
        let total = frames.div_ceil(factor);
        let step = (slice / factor).max(1);
        let mut parts = Vec::new();
        for from in (0..total).step_by(step) {
            check(cancelled)?;
            let to = (from + step).min(total);
            let first = factor * from.saturating_sub(1);
            let last = frames.min(factor * (to + 1));
            let x = Tensor::from_slice(
                &mel[first * bins..last * bins],
                (last - first, bins),
                &self.device,
            )?
            .to_dtype(self.dtype)?;
            let out = self.subsampling.forward(&x)?;
            parts.push(
                out.narrow(0, from - first / factor, to - from)?
                    .contiguous()?,
            );
        }
        Ok(Tensor::cat(&parts, 0)?)
    }

    /// The sines and cosines of the relative positions `t - 1` down to
    /// `1 - t`, `[2t - 1, hidden]`.
    fn positions(&self, t: usize) -> Result<Tensor> {
        let d = self.hidden;
        let frequencies: Vec<f32> = (0..d)
            .step_by(2)
            .map(|i| 1.0 / 10000f32.powf(i as f32 / d as f32))
            .collect();
        let mut out = Vec::with_capacity((2 * t - 1) * d);
        for p in 0..2 * t - 1 {
            let position = (t as f32 - 1.0) - p as f32;
            for f in &frequencies {
                let (sin, cos) = (position * f).sin_cos();
                out.extend([sin, cos]);
            }
        }
        Ok(Tensor::from_vec(out, (2 * t - 1, d), &self.device)?.to_dtype(self.dtype)?)
    }

    /// The layers over the subsampled frames; `tap` sees each one's output.
    pub fn layers(
        &self,
        x: Tensor,
        cancelled: &dyn Fn() -> bool,
        tap: &mut dyn FnMut(&Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        let positions = self.positions(x.dim(0)?)?;
        let mut x = if self.input_scale != 1.0 {
            (x * self.input_scale)?
        } else {
            x
        };
        for layer in &self.layers {
            check(cancelled)?;
            x = layer.ff1.forward(&x)?;
            x = layer.attention.forward(&x, &positions)?;
            x = layer.convolution.forward(&x)?;
            x = layer.ff2.forward(&x)?;
            x = layer.norm_out.forward(&x)?;
            // one layer's buffers at a time on a GPU
            self.device.synchronize()?;
            tap(&x)?;
        }
        Ok(x)
    }
}
