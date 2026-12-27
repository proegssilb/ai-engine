//! The decoding half of the Mimi codec, streaming: latent frames in, samples
//! out. Written here rather than taken from candle-transformers, whose Mimi
//! expects the transformers checkpoint layout (other tensor names, and rotary
//! positions over the halves of a head, not adjacent pairs) and keeps each
//! stream's state inside the model.

use super::config::Config;
use super::layers::{Cache, Linear, Source, Transformer, check};
use crate::error::Result;
use candle_core::{DType, Device, Tensor};

/// Latent frames per call at most.
pub(super) const MAX_FRAMES: usize = 8;

/// A causal convolution over `[steps, channels]`: one product for each tap
/// of the kernel, which reads the input where it is.
struct Conv {
    /// `[in, out]` for each tap.
    taps: Vec<Tensor>,
    bias: Option<Tensor>,
    dilation: usize,
    /// Input steps kept from the call before.
    past: usize,
    channels: usize,
}

/// A transposed convolution whose kernel is twice its stride, as every Mimi
/// upsampler's is.
struct ConvTr {
    /// `[in, kernel * out]`, or `[1, kernel, channels]` when depthwise.
    weight: Tensor,
    bias: Option<Tensor>,
    stride: usize,
    out: usize,
    depthwise: bool,
}

enum Stage {
    Conv(Conv),
    Up(ConvTr),
    /// ELU, a convolution, ELU, a convolution, added to the input.
    Res(Box<(Conv, Conv)>),
    Elu,
}

pub(super) struct Mimi {
    quantizer: Linear,
    upsample: ConvTr,
    transformer: Transformer,
    decoder: Vec<Stage>,
    context: usize,
    steps_per_frame: usize,
}

/// One stream's state: what each convolution carries over, and the
/// transformer's window.
pub(super) struct State {
    attention: Cache,
    upsample: Option<Tensor>,
    /// In the order the decoder's convolutions run.
    carried: Vec<Option<Tensor>>,
}

impl Conv {
    fn load(
        s: &mut Source,
        prefix: &str,
        (input, output, kernel): (usize, usize, usize),
        dilation: usize,
    ) -> Result<Conv> {
        let weight = s.load(&format!("{prefix}.weight"), &[output, input, kernel])?;
        let taps = if s.plan {
            vec![weight]
        } else {
            (0..kernel)
                .map(|k| weight.narrow(2, k, 1)?.squeeze(2)?.t()?.contiguous())
                .collect::<candle_core::Result<_>>()?
        };
        let name = format!("{prefix}.bias");
        let bias = if s.weights.contains(&name) {
            Some(s.load(&name, &[output])?)
        } else {
            None
        };
        Ok(Conv {
            taps,
            bias,
            dilation,
            past: (kernel - 1) * dilation,
            channels: input,
        })
    }

    fn forward(&self, x: &Tensor, carried: &mut Option<Tensor>) -> Result<Tensor> {
        let steps = x.dim(0)?;
        let x = if self.past > 0 {
            let before = match carried.take() {
                Some(t) => t,
                None => Tensor::zeros((self.past, self.channels), DType::F32, x.device())?,
            };
            let x = Tensor::cat(&[&before, x], 0)?;
            *carried = Some(x.narrow(0, steps, self.past)?.contiguous()?);
            x
        } else {
            x.clone()
        };
        let mut y: Option<Tensor> = None;
        for (k, tap) in self.taps.iter().enumerate() {
            let part = x.narrow(0, k * self.dilation, steps)?.matmul(tap)?;
            y = Some(match y {
                Some(sum) => (sum + part)?,
                None => part,
            });
        }
        let y = y.expect("a kernel has a tap");
        Ok(match &self.bias {
            Some(b) => y.broadcast_add(b)?,
            None => y,
        })
    }
}

impl ConvTr {
    fn load(
        s: &mut Source,
        prefix: &str,
        (input, output, stride): (usize, usize, usize),
    ) -> Result<ConvTr> {
        let weight = s.load(&format!("{prefix}.weight"), &[input, output, 2 * stride])?;
        let weight = if s.plan {
            weight
        } else {
            // [in, out, kernel] to [in, kernel * out]
            weight
                .transpose(1, 2)?
                .contiguous()?
                .reshape((input, 2 * stride * output))?
        };
        let name = format!("{prefix}.bias");
        let bias = if s.weights.contains(&name) {
            Some(s.load(&name, &[output])?)
        } else {
            None
        };
        Ok(ConvTr {
            weight,
            bias,
            stride,
            out: output,
            depthwise: false,
        })
    }

    /// The upsampler before the transformer: each channel on its own.
    fn depthwise(s: &mut Source, prefix: &str, channels: usize, stride: usize) -> Result<ConvTr> {
        let weight = s.load(&format!("{prefix}.weight"), &[channels, 1, 2 * stride])?;
        let weight = if s.plan {
            weight
        } else {
            weight
                .squeeze(1)?
                .t()?
                .contiguous()?
                .reshape((1, 2 * stride, channels))?
        };
        Ok(ConvTr {
            weight,
            bias: None,
            stride,
            out: channels,
            depthwise: true,
        })
    }

    /// Every kernel tap in one product, then the second half of each step
    /// added onto the first half of the next.
    fn forward(&self, x: &Tensor, carried: &mut Option<Tensor>) -> Result<Tensor> {
        let (steps, input) = x.dims2()?;
        let (stride, out) = (self.stride, self.out);
        let z = if self.depthwise {
            x.reshape((steps, 1, input))?.broadcast_mul(&self.weight)?
        } else {
            x.matmul(&self.weight)?.reshape((steps, 2 * stride, out))?
        };
        let head = z.narrow(1, 0, stride)?;
        let tail = z.narrow(1, stride, stride)?;
        let before = match carried.take() {
            Some(t) => t,
            None => Tensor::zeros((1, stride, out), DType::F32, x.device())?,
        };
        *carried = Some(tail.narrow(0, steps - 1, 1)?.contiguous()?);
        let shifted = if steps > 1 {
            Tensor::cat(&[&before, &tail.narrow(0, 0, steps - 1)?.contiguous()?], 0)?
        } else {
            before
        };
        let y = (head + shifted)?.reshape((steps * stride, out))?;
        Ok(match &self.bias {
            Some(b) => y.broadcast_add(b)?,
            None => y,
        })
    }
}

impl Mimi {
    pub fn load(s: &mut Source, cfg: &Config) -> Result<Mimi> {
        let m = &cfg.mimi;
        let quantizer = {
            let name = "mimi.quantizer.output_proj.weight";
            let w = s.load(name, &[m.dimension, m.quantizer_dimension, 1])?;
            let weight = if s.plan {
                w
            } else {
                w.squeeze(2)?.t()?.contiguous()?
            };
            Linear { weight, bias: None }
        };
        let upsample =
            ConvTr::depthwise(s, "mimi.upsample.convtr.convtr", m.dimension, m.upsample)?;
        let transformer = Transformer::load(
            s,
            "mimi.decoder_transformer.transformer",
            &m.transformer,
            Some(m.context),
        )?;

        // the layers of SEANetDecoder, numbered as it numbers them
        let mut width = m.n_filters << m.ratios.len();
        let mut at = 0;
        let mut next = || {
            at += 1;
            format!("mimi.decoder.model.{}", at - 1)
        };
        let mut decoder = vec![Stage::Conv(Conv::load(
            s,
            &format!("{}.conv", next()),
            (m.dimension, width, m.kernel_size),
            1,
        )?)];
        for &ratio in &m.ratios {
            next();
            decoder.push(Stage::Elu);
            decoder.push(Stage::Up(ConvTr::load(
                s,
                &format!("{}.convtr", next()),
                (width, width / 2, ratio),
            )?));
            width /= 2;
            let hidden = width / m.compress;
            let mut dilation = 1;
            for _ in 0..m.n_residual_layers {
                let p = next();
                decoder.push(Stage::Res(Box::new((
                    Conv::load(
                        s,
                        &format!("{p}.block.1.conv"),
                        (width, hidden, m.residual_kernel_size),
                        dilation,
                    )?,
                    Conv::load(s, &format!("{p}.block.3.conv"), (hidden, width, 1), 1)?,
                ))));
                dilation *= m.dilation_base;
            }
        }
        next();
        decoder.push(Stage::Elu);
        decoder.push(Stage::Conv(Conv::load(
            s,
            &format!("{}.conv", next()),
            (width, 1, m.last_kernel_size),
            1,
        )?));
        Ok(Mimi {
            quantizer,
            upsample,
            transformer,
            decoder,
            context: m.context,
            steps_per_frame: m.upsample,
        })
    }

    /// Transformer steps the window holds before it is moved back.
    pub fn capacity(context: usize, steps_per_frame: usize) -> usize {
        context + 4 * MAX_FRAMES * steps_per_frame
    }

    pub fn state(&self, device: &Device) -> Result<State> {
        let capacity = Mimi::capacity(self.context, self.steps_per_frame);
        let convolutions = self
            .decoder
            .iter()
            .map(|s| match s {
                Stage::Conv(_) | Stage::Up(_) => 1,
                Stage::Res(_) => 2,
                Stage::Elu => 0,
            })
            .sum();
        Ok(State {
            attention: self.transformer.cache(capacity, device)?,
            upsample: None,
            carried: vec![None; convolutions],
        })
    }

    /// Latents `[frames, latent]`, at most [`MAX_FRAMES`], to samples.
    pub fn decode(
        &self,
        latents: &Tensor,
        state: &mut State,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>> {
        let x = self.quantizer.forward(latents)?;
        let x = self.upsample.forward(&x, &mut state.upsample)?;
        let mut x = self
            .transformer
            .forward(&x, &mut state.attention, cancelled)?;
        let mut carried = state.carried.iter_mut();
        let mut next = || carried.next().expect("a state slot for every convolution");
        for stage in &self.decoder {
            check(cancelled)?;
            x = match stage {
                Stage::Conv(c) => c.forward(&x, next())?,
                Stage::Up(c) => c.forward(&x, next())?,
                Stage::Res(r) => {
                    let h = r.0.forward(&x.elu(1.0)?, next())?;
                    let h = r.1.forward(&h.elu(1.0)?, next())?;
                    (&x + h)?
                }
                Stage::Elu => x.elu(1.0)?,
            };
        }
        Ok(x.flatten_all()?.to_vec1::<f32>()?)
    }
}
