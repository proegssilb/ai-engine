//! The network, as openai-whisper's `model.py` computes it, on the Hugging
//! Face checkpoint's tensor names.

use super::config::Config;
use crate::error::{Error, Result, model_err};
use crate::weights::Weights;
use candle_core::{DType, Device, Tensor};
use candle_nn::ops::softmax_last_dim;
use candle_nn::{Conv1d, Conv1dConfig, LayerNorm, Linear, Module};
use rayon::prelude::*;

const LN_EPS: f64 = 1e-5;

#[cfg(test)]
thread_local! {
    /// Windows encoded on this thread.
    pub(crate) static ENCODES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Where a tensor comes from: the file, or (for planning) only its shape.
trait Source {
    /// A weight in the model's compute type.
    fn weight(&mut self, name: &str, shape: &[usize]) -> Result<Tensor> {
        self.tensor(name, shape, false)
    }
    /// A weight that stays F32 (layer norms compute in F32).
    fn wide(&mut self, name: &str, shape: &[usize]) -> Result<Tensor> {
        self.tensor(name, shape, true)
    }
    fn tensor(&mut self, name: &str, shape: &[usize], wide: bool) -> Result<Tensor>;
}

struct FromFile<'a> {
    weights: &'a Weights,
    dtype: DType,
    device: &'a Device,
}

impl Source for FromFile<'_> {
    fn tensor(&mut self, name: &str, shape: &[usize], wide: bool) -> Result<Tensor> {
        let dtype = if wide { DType::F32 } else { self.dtype };
        self.weights.load(name, shape, dtype, self.device)
    }
}

/// The names and shapes a model needs, checked against the headers.
struct Plan<'a> {
    weights: &'a Weights,
    dtype: DType,
    bytes: u64,
    dummy: Tensor,
}

impl Source for Plan<'_> {
    fn tensor(&mut self, name: &str, shape: &[usize], wide: bool) -> Result<Tensor> {
        self.weights.check(name, shape)?;
        let size = if wide { 4 } else { self.dtype.size_in_bytes() };
        let count: u64 = shape.iter().map(|&d| d as u64).product();
        self.bytes = self.bytes.saturating_add(count.saturating_mul(size as u64));
        Ok(self.dummy.clone())
    }
}

struct Norm(LayerNorm);

impl Norm {
    fn load(s: &mut dyn Source, name: &str, d: usize) -> Result<Norm> {
        let w = s.wide(&format!("{name}.weight"), &[d])?;
        let b = s.wide(&format!("{name}.bias"), &[d])?;
        Ok(Norm(LayerNorm::new(w, b, LN_EPS)))
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dtype = x.dtype();
        Ok(self.0.forward(&x.to_dtype(DType::F32)?)?.to_dtype(dtype)?)
    }
}

fn linear(
    s: &mut dyn Source,
    name: &str,
    inputs: usize,
    outputs: usize,
    bias: bool,
) -> Result<Linear> {
    let w = s.weight(&format!("{name}.weight"), &[outputs, inputs])?;
    let b = bias
        .then(|| s.weight(&format!("{name}.bias"), &[outputs]))
        .transpose()?;
    Ok(Linear::new(w, b))
}

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    heads: usize,
    /// openai-whisper scales both queries and keys by `head_dim^-1/4`.
    scale: f64,
}

/// Keys (already scaled, `[1, heads, head_dim, positions]`) and values
/// (`[1, heads, positions, head_dim]`).
#[derive(Clone)]
pub(crate) struct KeyValue {
    k: Tensor,
    v: Tensor,
}

impl Attention {
    fn load(s: &mut dyn Source, name: &str, d: usize, heads: usize) -> Result<Attention> {
        Ok(Attention {
            q: linear(s, &format!("{name}.q_proj"), d, d, true)?,
            k: linear(s, &format!("{name}.k_proj"), d, d, false)?,
            v: linear(s, &format!("{name}.v_proj"), d, d, true)?,
            out: linear(s, &format!("{name}.out_proj"), d, d, true)?,
            heads,
            scale: ((d / heads) as f64).powf(-0.25),
        })
    }

    /// `[1, t, d]` to `[1, heads, t, d / heads]`.
    fn split(&self, x: &Tensor) -> Result<Tensor> {
        let (b, t, d) = x.dims3()?;
        Ok(x.reshape((b, t, self.heads, d / self.heads))?
            .transpose(1, 2)?
            .contiguous()?)
    }

    fn key_value(&self, x: &Tensor) -> Result<KeyValue> {
        let k = (self.split(&self.k.forward(x)?)? * self.scale)?;
        Ok(KeyValue {
            k: k.transpose(2, 3)?.contiguous()?,
            v: self.split(&self.v.forward(x)?)?,
        })
    }

    /// Returns the output and, with `keep_scores`, the F32 scores before the
    /// softmax (`[1, heads, t, positions]`).
    fn forward(
        &self,
        x: &Tensor,
        kv: &KeyValue,
        mask: Option<&Tensor>,
        keep_scores: bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let q = (self.split(&self.q.forward(x)?)? * self.scale)?;
        let mut scores = q.matmul(&kv.k)?.to_dtype(DType::F32)?;
        if let Some(mask) = mask {
            scores = scores.broadcast_add(mask)?;
        }
        let weights = softmax_last_dim(&scores.contiguous()?)?.to_dtype(q.dtype())?;
        let out = weights.matmul(&kv.v)?.transpose(1, 2)?.flatten_from(2)?;
        Ok((self.out.forward(&out)?, keep_scores.then_some(scores)))
    }
}

struct Mlp {
    norm: Norm,
    fc1: Linear,
    fc2: Linear,
}

impl Mlp {
    fn load(s: &mut dyn Source, name: &str, d: usize, ffn: usize) -> Result<Mlp> {
        Ok(Mlp {
            norm: Norm::load(s, &format!("{name}.final_layer_norm"), d)?,
            fc1: linear(s, &format!("{name}.fc1"), d, ffn, true)?,
            fc2: linear(s, &format!("{name}.fc2"), ffn, d, true)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.fc1.forward(&self.norm.forward(x)?)?.gelu_erf()?;
        Ok((x + self.fc2.forward(&h)?)?)
    }
}

struct EncoderLayer {
    norm: Norm,
    attn: Attention,
    mlp: Mlp,
}

struct DecoderLayer {
    norm: Norm,
    attn: Attention,
    cross_norm: Norm,
    cross: Attention,
    mlp: Mlp,
}

/// The decoder's self-attention cache.
#[derive(Default)]
pub(crate) struct SelfCache {
    layers: Vec<KeyValue>,
    len: usize,
}

impl SelfCache {
    pub fn len(&self) -> usize {
        self.len
    }
}

pub(crate) struct Model {
    pub cfg: Config,
    pub dtype: DType,
    pub device: Device,
    conv1: Conv1d,
    conv2: Conv1d,
    encoder_positions: Tensor,
    encoder: Vec<EncoderLayer>,
    encoder_norm: Norm,
    embed: Tensor,
    positions: Tensor,
    decoder: Vec<DecoderLayer>,
    decoder_norm: Norm,
    /// The output projection; `None` when tied to the token embedding.
    proj_out: Option<Tensor>,
}

/// F32 on the CPU, F16 on a GPU.
pub(crate) fn compute_dtype(device: &Device) -> DType {
    if device.is_cpu() {
        DType::F32
    } else {
        DType::F16
    }
}

/// The names and shapes of every tensor, and the bytes they take as `dtype`.
pub(crate) fn weights_bytes(cfg: &Config, weights: &Weights, dtype: DType) -> Result<u64> {
    let mut plan = Plan {
        weights,
        dtype,
        bytes: 0,
        dummy: Tensor::zeros(1, DType::F32, &Device::Cpu)?,
    };
    Model::build(cfg.clone(), weights, &mut plan, dtype, Device::Cpu)?;
    Ok(plan.bytes)
}

impl Model {
    pub fn load(cfg: Config, weights: &Weights, device: &Device) -> Result<Model> {
        let dtype = compute_dtype(device);
        // fail on any missing or misshapen tensor before reading the first
        weights_bytes(&cfg, weights, dtype)?;
        let mut source = FromFile {
            weights,
            dtype,
            device,
        };
        Model::build(cfg, weights, &mut source, dtype, device.clone())
    }

    fn build(
        cfg: Config,
        weights: &Weights,
        s: &mut dyn Source,
        dtype: DType,
        device: Device,
    ) -> Result<Model> {
        let d = cfg.d_model;
        let conv = |s: &mut dyn Source, name: &str, inputs: usize, stride: usize| {
            let w = s.weight(&format!("{name}.weight"), &[d, inputs, 3])?;
            let b = s.weight(&format!("{name}.bias"), &[d])?;
            let config = Conv1dConfig {
                padding: 1,
                stride,
                ..Conv1dConfig::default()
            };
            Ok::<_, Error>(Conv1d::new(w, Some(b), config))
        };
        let conv1 = conv(s, "model.encoder.conv1", cfg.mel_bins, 1)?;
        let conv2 = conv(s, "model.encoder.conv2", d, 2)?;
        let encoder_positions =
            s.weight("model.encoder.embed_positions.weight", &[cfg.audio_ctx, d])?;
        let mut encoder = Vec::new();
        for i in 0..cfg.encoder_layers {
            let name = format!("model.encoder.layers.{i}");
            encoder.push(EncoderLayer {
                norm: Norm::load(s, &format!("{name}.self_attn_layer_norm"), d)?,
                attn: Attention::load(s, &format!("{name}.self_attn"), d, cfg.encoder_heads)?,
                mlp: Mlp::load(s, &name, d, cfg.encoder_ffn)?,
            });
        }
        let encoder_norm = Norm::load(s, "model.encoder.layer_norm", d)?;
        let embed = s.weight("model.decoder.embed_tokens.weight", &[cfg.vocab, d])?;
        let positions = s.weight("model.decoder.embed_positions.weight", &[cfg.text_ctx, d])?;
        let mut decoder = Vec::new();
        for i in 0..cfg.decoder_layers {
            let name = format!("model.decoder.layers.{i}");
            decoder.push(DecoderLayer {
                norm: Norm::load(s, &format!("{name}.self_attn_layer_norm"), d)?,
                attn: Attention::load(s, &format!("{name}.self_attn"), d, cfg.decoder_heads)?,
                cross_norm: Norm::load(s, &format!("{name}.encoder_attn_layer_norm"), d)?,
                cross: Attention::load(s, &format!("{name}.encoder_attn"), d, cfg.decoder_heads)?,
                mlp: Mlp::load(s, &name, d, cfg.decoder_ffn)?,
            });
        }
        let decoder_norm = Norm::load(s, "model.decoder.layer_norm", d)?;
        // A tied checkpoint leaves `proj_out` out; one that stores it may
        // still hold a copy of the embedding, or a head of its own.
        let proj_out = weights
            .contains("proj_out.weight")
            .then(|| s.weight("proj_out.weight", &[cfg.vocab, d]))
            .transpose()?;
        Ok(Model {
            cfg,
            dtype,
            device,
            conv1,
            conv2,
            encoder_positions,
            encoder,
            encoder_norm,
            embed,
            positions,
            decoder,
            decoder_norm,
            proj_out,
        })
    }

    /// `mel` is `mel_bins * (2 * audio_ctx)` values, bin by bin. Returns
    /// `[1, audio_ctx, d_model]`.
    pub fn encode(&self, mel: Vec<f32>, cancelled: &dyn Fn() -> bool) -> Result<Tensor> {
        check(cancelled)?;
        #[cfg(test)]
        ENCODES.with(|n| n.set(n.get() + 1));
        let frames = 2 * self.cfg.audio_ctx;
        let x = Tensor::from_vec(mel, (1, self.cfg.mel_bins, frames), &self.device)?
            .to_dtype(self.dtype)?;
        let x = self.conv1.forward(&x)?.gelu_erf()?;
        check(cancelled)?;
        let x = self.conv2.forward(&x)?.gelu_erf()?;
        let mut x = x
            .transpose(1, 2)?
            .contiguous()?
            .broadcast_add(&self.encoder_positions)?;
        for layer in &self.encoder {
            check(cancelled)?;
            let h = layer.norm.forward(&x)?;
            let kv = layer.attn.key_value(&h)?;
            let (h, _) = layer.attn.forward(&h, &kv, None, false)?;
            x = layer.mlp.forward(&(x + h)?)?;
        }
        self.encoder_norm.forward(&x)
    }

    /// The cross-attention keys and values of one window, computed once.
    pub fn cross(&self, audio: &Tensor) -> Result<Vec<KeyValue>> {
        self.decoder
            .iter()
            .map(|l| l.cross.key_value(audio))
            .collect()
    }

    /// Runs `tokens` after what `cache` holds and returns the normalised
    /// hidden states `[tokens, d_model]`. With `scores`, also collects each
    /// layer's cross-attention scores.
    pub fn decode(
        &self,
        tokens: &[u32],
        cache: &mut SelfCache,
        cross: &[KeyValue],
        mut scores: Option<&mut Vec<Tensor>>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Tensor> {
        let (n, past) = (tokens.len(), cache.len);
        if n == 0 || past + n > self.cfg.text_ctx {
            return model_err("decoder context overflow");
        }
        if tokens.iter().any(|&t| t as usize >= self.cfg.vocab) {
            return model_err("token id outside the vocabulary");
        }
        let ids = Tensor::from_slice(tokens, n, &self.device)?;
        let mut x = self
            .embed
            .index_select(&ids, 0)?
            .broadcast_add(&self.positions.narrow(0, past, n)?)?
            .unsqueeze(0)?;
        // position i may look at positions up to past + i
        let mask = if n > 1 {
            let total = past + n;
            let mask: Vec<f32> = (0..n)
                .flat_map(|i| {
                    (0..total).map(move |j| if j > past + i { f32::NEG_INFINITY } else { 0.0 })
                })
                .collect();
            Some(Tensor::from_vec(mask, (1, 1, n, total), &self.device)?)
        } else {
            None
        };
        for (i, (layer, cross)) in self.decoder.iter().zip(cross).enumerate() {
            check(cancelled)?;
            let h = layer.norm.forward(&x)?;
            let mut kv = layer.attn.key_value(&h)?;
            if past > 0 {
                let old = &cache.layers[i];
                kv = KeyValue {
                    k: Tensor::cat(&[&old.k, &kv.k], 3)?,
                    v: Tensor::cat(&[&old.v, &kv.v], 2)?,
                };
            }
            let (h, _) = layer.attn.forward(&h, &kv, mask.as_ref(), false)?;
            if past > 0 {
                cache.layers[i] = kv;
            } else {
                cache.layers.truncate(i);
                cache.layers.push(kv);
            }
            x = (x + h)?;
            let h = layer.cross_norm.forward(&x)?;
            let (h, s) = layer.cross.forward(&h, cross, None, scores.is_some())?;
            if let (Some(all), Some(s)) = (scores.as_deref_mut(), s) {
                all.push(s);
            }
            x = layer.mlp.forward(&(x + h)?)?;
        }
        cache.len += n;
        Ok(self.decoder_norm.forward(&x)?.squeeze(0)?)
    }

    /// F32 logits `[rows, vocab]` for `[rows, d_model]` hidden states.
    pub fn logits(&self, hidden: &Tensor) -> Result<Tensor> {
        let w = self.proj_out.as_ref().unwrap_or(&self.embed);
        // vocab x rows, so the large matrix is never copied to transpose it
        let h = hidden.t()?.contiguous()?;
        let threads = rayon::current_num_threads().min(self.cfg.vocab);
        // one row on the CPU is a matrix-vector product, which candle runs on
        // one thread: split the vocabulary over the pool
        let out = if self.device.is_cpu() && h.dim(1)? == 1 && threads > 1 {
            let chunk = self.cfg.vocab.div_ceil(threads);
            let parts = (0..self.cfg.vocab.div_ceil(chunk))
                .into_par_iter()
                .map(|i| {
                    let from = i * chunk;
                    w.narrow(0, from, chunk.min(self.cfg.vocab - from))?
                        .matmul(&h)
                })
                .collect::<candle_core::Result<Vec<_>>>()?;
            Tensor::cat(&parts, 0)?
        } else {
            w.matmul(&h)?
        };
        Ok(out.t()?.contiguous()?.to_dtype(DType::F32)?)
    }

    /// One row of [`Model::logits`] as a vector.
    pub fn logits_at(&self, hidden: &Tensor, row: usize) -> Result<Vec<f32>> {
        Ok(self
            .logits(&hidden.narrow(0, row, 1)?)?
            .flatten_all()?
            .to_vec1()?)
    }
}

pub(crate) fn check(cancelled: &dyn Fn() -> bool) -> Result<()> {
    if cancelled() {
        Err(Error::Cancelled)
    } else {
        Ok(())
    }
}
