//! The pieces both networks are made of: weights from the file, linear layers,
//! and the causal transformer with its key/value cache.

use super::config::{Gelu, Stack};
use crate::error::{Error, Result, model_err};
use crate::weights::Weights;
use candle_core::{DType, Device, Tensor};
use candle_nn::ops::softmax_last_dim;
use candle_nn::{LayerNorm, Module};

/// `cancelled` as a result.
pub(super) fn check(cancelled: &dyn Fn() -> bool) -> Result<()> {
    if cancelled() {
        Err(Error::Cancelled)
    } else {
        Ok(())
    }
}

/// Reads a model's tensors, or, to plan memory, only checks their shapes and
/// counts their bytes. Everything is F32.
pub(super) struct Source<'a> {
    pub weights: &'a Weights,
    pub device: &'a Device,
    /// Check shapes and count, without reading.
    pub plan: bool,
    pub bytes: u64,
}

impl Source<'_> {
    pub fn load(&mut self, name: &str, shape: &[usize]) -> Result<Tensor> {
        self.weights.check(name, shape)?;
        let count = shape.iter().fold(1u64, |n, &d| n.saturating_mul(d as u64));
        self.bytes = self.bytes.saturating_add(count.saturating_mul(4));
        if self.plan {
            return Ok(Tensor::zeros((), DType::F32, &Device::Cpu)?);
        }
        self.weights.load(name, shape, DType::F32, self.device)
    }

    /// `[rows, columns]`, transposed for [`Linear`].
    pub fn transposed(&mut self, name: &str, rows: usize, columns: usize) -> Result<Tensor> {
        let w = self.load(name, &[rows, columns])?;
        if self.plan {
            return Ok(w);
        }
        Ok(w.t()?.contiguous()?)
    }

    /// `prefix.weight` `[out, in]`, and `prefix.bias` if the file has one.
    pub fn linear(&mut self, prefix: &str, input: usize, output: usize) -> Result<Linear> {
        let weight = self.transposed(&format!("{prefix}.weight"), output, input)?;
        let name = format!("{prefix}.bias");
        let bias = if self.weights.contains(&name) {
            Some(self.load(&name, &[output])?)
        } else {
            None
        };
        Ok(Linear { weight, bias })
    }

    pub fn norm(&mut self, prefix: &str, width: usize, eps: f64) -> Result<LayerNorm> {
        let w = self.load(&format!("{prefix}.weight"), &[width])?;
        let b = self.load(&format!("{prefix}.bias"), &[width])?;
        Ok(LayerNorm::new(w, b, eps))
    }

    /// A tensor this code would have to apply, which it does not.
    pub fn absent(&self, name: &str) -> Result<()> {
        if self.weights.contains(name) {
            return model_err(format!("tensor {name} is not supported"));
        }
        Ok(())
    }
}

/// A linear layer over `[rows, in]`.
pub(super) struct Linear {
    /// `[in, out]`
    pub weight: Tensor,
    pub bias: Option<Tensor>,
}

impl Linear {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = x.matmul(&self.weight)?;
        Ok(match &self.bias {
            Some(b) => y.broadcast_add(b)?,
            None => y,
        })
    }
}

struct Layer {
    norm1: LayerNorm,
    in_proj: Linear,
    out_proj: Linear,
    norm2: LayerNorm,
    linear1: Linear,
    linear2: Linear,
    /// Mimi's layer scales.
    scales: Option<(Tensor, Tensor)>,
}

/// A pre-norm transformer with rotary positions (adjacent pairs).
pub(super) struct Transformer {
    layers: Vec<Layer>,
    heads: usize,
    head_dim: usize,
    max_period: f32,
    gelu: Gelu,
    /// How many steps a query sees, itself included; all of them if `None`.
    context: Option<usize>,
    /// `[1, 0, 3, 2, ..]`, for the rotation.
    swap: Tensor,
}

/// One request's keys and values, `[heads, head_dim, capacity]` and
/// `[heads, capacity, head_dim]` for each layer.
pub(super) struct Cache {
    layers: Vec<(Tensor, Tensor)>,
    /// Steps held.
    len: usize,
    /// Steps seen: the position of the next one.
    pos: usize,
    capacity: usize,
}

impl Cache {
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// The keys and values held, copied out.
    pub fn snapshot(&self) -> Result<Vec<(Tensor, Tensor)>> {
        self.layers
            .iter()
            .map(|(k, v)| {
                Ok((
                    k.narrow(2, 0, self.len)?.contiguous()?,
                    v.narrow(1, 0, self.len)?.contiguous()?,
                ))
            })
            .collect()
    }
}

impl Transformer {
    pub fn load(
        s: &mut Source,
        prefix: &str,
        cfg: &Stack,
        context: Option<usize>,
    ) -> Result<Transformer> {
        let d = cfg.d_model;
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let p = format!("{prefix}.layers.{i}");
            let scales = if context.is_some() {
                Some((
                    s.load(&format!("{p}.layer_scale_1.scale"), &[d])?,
                    s.load(&format!("{p}.layer_scale_2.scale"), &[d])?,
                ))
            } else {
                s.absent(&format!("{p}.layer_scale_1.scale"))?;
                None
            };
            layers.push(Layer {
                norm1: s.norm(&format!("{p}.norm1"), d, 1e-5)?,
                in_proj: s.linear(&format!("{p}.self_attn.in_proj"), d, 3 * d)?,
                out_proj: s.linear(&format!("{p}.self_attn.out_proj"), d, d)?,
                norm2: s.norm(&format!("{p}.norm2"), d, 1e-5)?,
                linear1: s.linear(&format!("{p}.linear1"), d, cfg.ffn)?,
                linear2: s.linear(&format!("{p}.linear2"), cfg.ffn, d)?,
                scales,
            });
        }
        let head_dim = d / cfg.heads;
        let swap: Vec<u32> = (0..head_dim as u32).map(|i| i ^ 1).collect();
        Ok(Transformer {
            layers,
            heads: cfg.heads,
            head_dim,
            max_period: cfg.max_period,
            gelu: cfg.gelu,
            context,
            swap: Tensor::from_vec(swap, head_dim, s.device)?,
        })
    }

    /// An empty cache for `capacity` steps. With a context, older steps are
    /// dropped as it fills; `capacity` must then be at least the context and
    /// the largest block.
    pub fn cache(&self, capacity: usize, device: &Device) -> Result<Cache> {
        let layers = (0..self.layers.len())
            .map(|_| {
                Ok((
                    Tensor::zeros((self.heads, self.head_dim, capacity), DType::F32, device)?,
                    Tensor::zeros((self.heads, capacity, self.head_dim), DType::F32, device)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Cache {
            layers,
            len: 0,
            pos: 0,
            capacity,
        })
    }

    /// A cache that starts with `held` (a [`Cache::snapshot`]).
    pub fn cache_from(
        &self,
        held: &[(Tensor, Tensor)],
        capacity: usize,
        device: &Device,
    ) -> Result<Cache> {
        let mut cache = self.cache(capacity, device)?;
        for ((k, v), (hk, hv)) in cache.layers.iter().zip(held) {
            k.slice_set(hk, 2, 0)?;
            v.slice_set(hv, 1, 0)?;
        }
        cache.len = held.first().map_or(Ok(0), |(k, _)| k.dim(2))?;
        cache.pos = cache.len;
        Ok(cache)
    }

    /// The bytes a cache of `capacity` steps takes.
    pub fn cache_bytes(cfg: &Stack, capacity: usize) -> u64 {
        2 * 4 * (cfg.layers * cfg.d_model) as u64 * capacity as u64
    }

    /// Cosines and signed sines `[steps, head_dim]` for the positions from
    /// `pos`.
    fn rotation(&self, pos: usize, steps: usize, device: &Device) -> Result<(Tensor, Tensor)> {
        let d = self.head_dim;
        let ln = self.max_period.ln();
        let freqs: Vec<f32> = (0..d / 2)
            .map(|i| (i as f32 * (-ln * 2.0 / d as f32)).exp())
            .collect();
        let mut cos = Vec::with_capacity(steps * d);
        let mut sin = Vec::with_capacity(steps * d);
        for t in pos..pos + steps {
            for f in &freqs {
                let (s, c) = (t as f32 * f).sin_cos();
                cos.extend([c, c]);
                sin.extend([-s, s]);
            }
        }
        Ok((
            Tensor::from_vec(cos, (steps, d), device)?,
            Tensor::from_vec(sin, (steps, d), device)?,
        ))
    }

    /// Runs `x` `[steps, d_model]`, which follows what `cache` holds.
    pub fn forward(
        &self,
        x: &Tensor,
        cache: &mut Cache,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Tensor> {
        let (steps, width) = x.dims2()?;
        let device = x.device().clone();
        let (heads, hd) = (self.heads, self.head_dim);
        if cache.len + steps > cache.capacity {
            let keep = self.context.map_or(cache.len, |c| (c - 1).min(cache.len));
            if keep + steps > cache.capacity {
                return model_err("the transformer's cache is too small");
            }
            let from = cache.len - keep;
            for (k, v) in &cache.layers {
                // copies: the ranges may overlap
                k.slice_set(&k.narrow(2, from, keep)?.contiguous()?.copy()?, 2, 0)?;
                v.slice_set(&v.narrow(1, from, keep)?.contiguous()?.copy()?, 1, 0)?;
            }
            cache.len = keep;
        }
        // the keys any of these queries sees
        let start = self.context.map_or(0, |c| cache.len.saturating_sub(c - 1));
        let keys = cache.len + steps - start;
        // query i sits at key `cache.len - start + i`
        let past = cache.len - start;
        let mask = if steps > 1 {
            let mut mask = Vec::with_capacity(steps * keys);
            for i in 0..steps {
                let at = past + i;
                mask.extend((0..keys).map(|j| {
                    let seen = j <= at && self.context.is_none_or(|c| at - j < c);
                    if seen { 0.0 } else { f32::NEG_INFINITY }
                }));
            }
            Some(Tensor::from_vec(mask, (steps, keys), &device)?)
        } else {
            None
        };
        let (cos, sin) = self.rotation(cache.pos, steps, &device)?;
        let rotate = |x: &Tensor| -> Result<Tensor> {
            let swapped = x.index_select(&self.swap, 2)?;
            Ok((x.broadcast_mul(&cos)? + swapped.broadcast_mul(&sin)?)?)
        };
        let scale = (hd as f64).sqrt().recip();

        let mut x = x.clone();
        for (layer, (k_cache, v_cache)) in self.layers.iter().zip(&cache.layers) {
            check(cancelled)?;
            let qkv = layer.in_proj.forward(&layer.norm1.forward(&x)?)?;
            let split = |i: usize| -> Result<Tensor> {
                Ok(qkv
                    .narrow(1, i * width, width)?
                    .reshape((steps, heads, hd))?
                    .transpose(0, 1)?
                    .contiguous()?)
            };
            let q = rotate(&split(0)?)?;
            let k = rotate(&split(1)?)?;
            k_cache.slice_set(&k.transpose(1, 2)?.contiguous()?, 2, cache.len)?;
            v_cache.slice_set(&split(2)?, 1, cache.len)?;
            let k = k_cache.narrow(2, start, keys)?.contiguous()?;
            let v = v_cache.narrow(1, start, keys)?.contiguous()?;
            let mut scores = (q.matmul(&k)? * scale)?;
            if let Some(mask) = &mask {
                scores = scores.broadcast_add(mask)?;
            }
            let a = softmax_last_dim(&scores)?
                .matmul(&v)?
                .transpose(0, 1)?
                .contiguous()?
                .reshape((steps, width))?;
            let mut update = layer.out_proj.forward(&a)?;
            if let Some((s, _)) = &layer.scales {
                update = update.broadcast_mul(s)?;
            }
            x = (x + update)?;
            let h = layer.linear1.forward(&layer.norm2.forward(&x)?)?;
            let h = match self.gelu {
                Gelu::Erf => h.gelu_erf()?,
                Gelu::Tanh => h.gelu()?,
            };
            let mut update = layer.linear2.forward(&h)?;
            if let Some((_, s)) = &layer.scales {
                update = update.broadcast_mul(s)?;
            }
            x = (x + update)?;
        }
        cache.len += steps;
        cache.pos += steps;
        Ok(x)
    }
}
