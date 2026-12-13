//! The model's weights and the forward pass.

use crate::MoeMode;
use crate::config::{Arch, Config};
use crate::kv::LayerCache;
use crate::moe::{Moe, split_experts};
use crate::ops;
use aie_gguf::Gguf;
use candle_core::quantized::{QMatMul, QTensor, ggml_file::qtensor_from_ggml, gguf_file};
use candle_core::{DType, Device, Error, Result, Tensor, bail};
use candle_nn::Module;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

/// Reads tensors from the file, by name.
struct Loader<'a> {
    file: File,
    content: gguf_file::Content,
    header: &'a Gguf,
    device: Device,
}

impl Loader<'_> {
    fn has(&self, name: &str) -> bool {
        self.header.tensor(name).is_some()
    }

    /// The tensor as stored (quantized or not).
    fn qtensor(&mut self, name: &str) -> Result<QTensor> {
        if !self.has(name) {
            bail!("the file has no tensor {name:?}");
        }
        self.content.tensor(&mut self.file, name, &self.device)
    }

    /// A weight matrix, checked to be `(rows, cols)` = (outputs, inputs).
    fn matmul(&mut self, name: &str, rows: usize, cols: usize) -> Result<QMatMul> {
        QMatMul::from_arc(Arc::new(self.checked(name, &[rows, cols])?))
    }

    /// A float tensor (norm weights, the router) as f32.
    fn f32(&mut self, name: &str, dims: &[usize]) -> Result<Tensor> {
        self.checked(name, dims)?
            .dequantize(&self.device)?
            .to_dtype(DType::F32)
    }

    fn checked(&mut self, name: &str, dims: &[usize]) -> Result<QTensor> {
        let t = self.qtensor(name)?;
        if t.shape().dims() != dims {
            bail!(
                "tensor {name:?} is {:?}, expected {dims:?}",
                t.shape().dims()
            );
        }
        Ok(t)
    }
}

/// Attention weights of one layer.
struct Attention {
    wq: QMatMul,
    wk: QMatMul,
    wv: QMatMul,
    wo: QMatMul,
    /// Per-head RMS norms of the queries and keys (Qwen 3, Gemma 3).
    q_norm: Option<Tensor>,
    k_norm: Option<Tensor>,
}

/// The feed-forward block of one layer.
enum Ffn {
    Dense {
        gate: QMatMul,
        up: QMatMul,
        down: QMatMul,
    },
    Moe(Moe),
}

struct Layer {
    attn_norm: Tensor,
    attn: Attention,
    /// Gemma 3 normalizes the attention output again before adding it back.
    attn_post_norm: Option<Tensor>,
    ffn_norm: Tensor,
    ffn: Ffn,
    /// And the feed-forward output.
    ffn_post_norm: Option<Tensor>,
}

/// A loaded model: the weights, read-only and shared by every session.
pub struct Weights {
    pub cfg: Config,
    device: Device,
    tok_embd: Arc<QTensor>,
    output_norm: Tensor,
    /// The output projection; the embedding matrix again when the file has
    /// no `output.weight` (tied embeddings).
    output: QMatMul,
    /// Llama 3's per-frequency divisors, if the file has them.
    rope_freqs: Option<Vec<f32>>,
    layers: Vec<Layer>,
}

impl Weights {
    pub fn load(
        path: &Path,
        header: &Gguf,
        cfg: Config,
        device: &Device,
        moe: MoeMode,
    ) -> Result<Weights> {
        // Things this engine would silently get wrong: refuse them.
        for t in &header.tensors {
            if t.name.starts_with("rope_factors_") {
                bail!("tensor {:?}: LongRoPE isn't supported", t.name);
            }
            if t.name.ends_with(".bias")
                || t.name.contains("attn_qkv")
                || t.name.contains("ffn_gate_up")
            {
                bail!(
                    "tensor {:?}: biases and fused weights aren't supported",
                    t.name
                );
            }
        }
        let mut file = File::open(path)?;
        let content = gguf_file::Content::read(&mut file)?;
        let mut l = Loader {
            file,
            content,
            header,
            device: device.clone(),
        };
        let c = &cfg;
        let q_dim = c.n_head * c.head_dim;
        let kv_dim = c.n_head_kv * c.head_dim;

        let tok_embd = Arc::new(l.qtensor("token_embd.weight")?);
        let (n_vocab, width) = tok_embd.shape().dims2()?;
        if width != c.n_embd {
            bail!("token_embd.weight is {width} wide, the model {}", c.n_embd);
        }
        let output_norm = l.f32("output_norm.weight", &[c.n_embd])?;
        let output = if l.has("output.weight") {
            l.matmul("output.weight", n_vocab, c.n_embd)?
        } else {
            QMatMul::from_arc(tok_embd.clone())?
        };
        let rope_freqs = if c.arch == Arch::Llama && l.has("rope_freqs.weight") {
            let t = l.f32("rope_freqs.weight", &[c.head_dim / 2])?;
            Some(t.to_vec1::<f32>()?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(c.n_layer);
        for il in 0..c.n_layer {
            let name = |s: &str| format!("blk.{il}.{s}");
            let gemma = c.arch == Arch::Gemma3;
            let qk_norms = matches!(c.arch, Arch::Qwen3 | Arch::Qwen3Moe | Arch::Gemma3);
            let attn = Attention {
                wq: l.matmul(&name("attn_q.weight"), q_dim, c.n_embd)?,
                wk: l.matmul(&name("attn_k.weight"), kv_dim, c.n_embd)?,
                wv: l.matmul(&name("attn_v.weight"), kv_dim, c.n_embd)?,
                wo: l.matmul(&name("attn_output.weight"), c.n_embd, q_dim)?,
                q_norm: if qk_norms {
                    Some(l.f32(&name("attn_q_norm.weight"), &[c.head_dim])?)
                } else {
                    None
                },
                k_norm: if qk_norms {
                    Some(l.f32(&name("attn_k_norm.weight"), &[c.head_dim])?)
                } else {
                    None
                },
            };
            let ffn = if c.arch == Arch::Qwen3Moe {
                let ff = c.n_ff_exp;
                let router = l.f32(&name("ffn_gate_inp.weight"), &[c.n_expert, c.n_embd])?;
                // The chunks hold their own copy of the weights (candle builds
                // typed blocks from raw bytes), so chunk each stacked tensor
                // straight away and drop it before reading the next one.
                // Holding a stack next to its chunks would double the memory
                // of the experts.
                let gate = split_experts(
                    l.checked(&name("ffn_gate_exps.weight"), &[c.n_expert, ff, c.n_embd])?,
                    moe,
                    device,
                )?;
                let up = split_experts(
                    l.checked(&name("ffn_up_exps.weight"), &[c.n_expert, ff, c.n_embd])?,
                    moe,
                    device,
                )?;
                let down = split_experts(
                    l.checked(&name("ffn_down_exps.weight"), &[c.n_expert, c.n_embd, ff])?,
                    moe,
                    device,
                )?;
                Ffn::Moe(Moe::new(router, gate, up, down, c.n_expert_used)?)
            } else {
                // the width is whatever the gate matrix says
                let gate_info = header.tensor(&name("ffn_gate.weight")).ok_or_else(|| {
                    Error::msg(format!("no tensor {:?}", name("ffn_gate.weight")))
                })?;
                let ff = *gate_info.dims.get(1).unwrap_or(&0) as usize;
                Ffn::Dense {
                    gate: l.matmul(&name("ffn_gate.weight"), ff, c.n_embd)?,
                    up: l.matmul(&name("ffn_up.weight"), ff, c.n_embd)?,
                    down: l.matmul(&name("ffn_down.weight"), c.n_embd, ff)?,
                }
            };
            layers.push(Layer {
                attn_norm: l.f32(&name("attn_norm.weight"), &[c.n_embd])?,
                attn,
                attn_post_norm: if gemma {
                    Some(l.f32(&name("post_attention_norm.weight"), &[c.n_embd])?)
                } else {
                    None
                },
                ffn_norm: l.f32(&name("ffn_norm.weight"), &[c.n_embd])?,
                ffn,
                ffn_post_norm: if gemma {
                    Some(l.f32(&name("post_ffw_norm.weight"), &[c.n_embd])?)
                } else {
                    None
                },
            });
        }
        Ok(Weights {
            cfg,
            device: device.clone(),
            tok_embd,
            output_norm,
            output,
            rope_freqs,
            layers,
        })
    }

    /// How many tokens the vocabulary of the weights has.
    pub fn n_vocab(&self) -> usize {
        self.tok_embd.shape().dims()[0]
    }

    /// An empty cache for each layer.
    pub fn new_caches(&self) -> Result<Vec<LayerCache>> {
        (0..self.cfg.n_layer)
            .map(|_| LayerCache::new(self.cfg.n_head_kv, self.cfg.head_dim, &self.device))
            .collect()
    }

    /// Embeddings of `tokens`, `(n, n_embd)` f32. Only the rows needed are
    /// decoded from the (possibly quantized) matrix.
    fn embed(&self, tokens: &[u32]) -> Result<Tensor> {
        let (n_vocab, n_embd) = self.tok_embd.shape().dims2()?;
        let dtype = self.tok_embd.dtype();
        let row_bytes = n_embd / dtype.block_size() * dtype.type_size();
        let data = self.tok_embd.data()?;
        let mut rows = Vec::with_capacity(tokens.len() * row_bytes);
        for &t in tokens {
            let t = t as usize;
            if t >= n_vocab {
                bail!("token {t} is outside the vocabulary of {n_vocab}");
            }
            rows.extend_from_slice(&data[t * row_bytes..(t + 1) * row_bytes]);
        }
        qtensor_from_ggml(dtype, &rows, vec![tokens.len(), n_embd], &self.device)?
            .dequantize(&self.device)?
            .to_dtype(DType::F32)
    }

    /// Run `tokens` through the model at the positions after what `caches`
    /// already holds, adding their keys and values to the caches. Returns the
    /// logits after the last token when `want_logits`.
    pub fn forward(
        &self,
        caches: &mut Vec<LayerCache>,
        tokens: &[u32],
        max_len: usize,
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let c = &self.cfg;
        let n = tokens.len();
        if caches.is_empty() {
            *caches = self.new_caches()?;
        }
        let start = caches[0].len();
        let mut h = self.embed(tokens)?;
        if let Some(s) = c.embed_scale {
            h = (h * f64::from(s))?;
        }

        // rotation tables and masks, shared by the layers that use them
        let freqs = self.rope_freqs.as_deref();
        let (cos, sin) = ops::rope_tables(
            start,
            n,
            c.head_dim,
            c.rope_base,
            c.rope_scale,
            freqs,
            &self.device,
        )?;
        let rope_full = (cos, sin);
        let rope_swa = if c.sliding_window.is_some() {
            Some(ops::rope_tables(
                start,
                n,
                c.head_dim,
                c.rope_base_swa,
                c.rope_scale_swa,
                freqs,
                &self.device,
            )?)
        } else {
            None
        };
        let mask_full = ops::mask(start, n, None, &self.device)?;
        let mask_swa = if c.sliding_window.is_some() {
            ops::mask(start, n, c.sliding_window, &self.device)?
        } else {
            None
        };

        for (il, layer) in self.layers.iter().enumerate() {
            let (rope_tabs, mask) = if c.is_sliding(il) {
                (rope_swa.as_ref().unwrap_or(&rope_full), mask_swa.as_ref())
            } else {
                (&rope_full, mask_full.as_ref())
            };
            let x = ops::rms_norm(&h, &layer.attn_norm, c.rms_eps)?;
            let mut a = self.attention(layer, &x, &mut caches[il], rope_tabs, mask, max_len)?;
            if let Some(w) = &layer.attn_post_norm {
                a = ops::rms_norm(&a, w, c.rms_eps)?;
            }
            h = (h + a)?;

            let x = ops::rms_norm(&h, &layer.ffn_norm, c.rms_eps)?;
            let mut f = match &layer.ffn {
                Ffn::Dense { gate, up, down } => {
                    let hidden = (ops::activate(&gate.forward(&x)?, c.act)? * up.forward(&x)?)?;
                    down.forward(&hidden)?
                }
                Ffn::Moe(m) => m.forward(&x, c.act)?,
            };
            if let Some(w) = &layer.ffn_post_norm {
                f = ops::rms_norm(&f, w, c.rms_eps)?;
            }
            h = (h + f)?;
        }

        if !want_logits {
            return Ok(None);
        }
        let last = h.narrow(0, n - 1, 1)?;
        let last = ops::rms_norm(&last, &self.output_norm, c.rms_eps)?;
        let mut logits = self.output.forward(&last)?.to_dtype(DType::F32)?;
        if let Some(cap) = c.logit_softcap {
            logits = ((logits / f64::from(cap))?.tanh()? * f64::from(cap))?;
        }
        Ok(Some(logits.flatten_all()?.to_vec1::<f32>()?))
    }

    /// Self-attention of one layer for the `n` new tokens in `x`, `(n, n_embd)`.
    fn attention(
        &self,
        layer: &Layer,
        x: &Tensor,
        cache: &mut LayerCache,
        (cos, sin): &(Tensor, Tensor),
        mask: Option<&Tensor>,
        max_len: usize,
    ) -> Result<Tensor> {
        let c = &self.cfg;
        let a = &layer.attn;
        let n = x.dim(0)?;
        let q = a.wq.forward(x)?.reshape((1, n, c.n_head, c.head_dim))?;
        let k = a.wk.forward(x)?.reshape((1, n, c.n_head_kv, c.head_dim))?;
        let v = a.wv.forward(x)?.reshape((1, n, c.n_head_kv, c.head_dim))?;
        // per-head norms act on the last axis, before the rotation
        let q = match &a.q_norm {
            Some(w) => ops::rms_norm(&q, w, c.rms_eps)?,
            None => q,
        };
        let k = match &a.k_norm {
            Some(w) => ops::rms_norm(&k, w, c.rms_eps)?,
            None => k,
        };
        // (1, n, heads, d) -> (1, heads, n, d)
        let q = q.transpose(1, 2)?.contiguous()?;
        let k = k.transpose(1, 2)?.contiguous()?;
        let v = v.transpose(1, 2)?.contiguous()?;
        let q = ops::rope(&q, cos, sin, c.rope_interleaved)?;
        let k = ops::rope(&k, cos, sin, c.rope_interleaved)?;
        // Gemma 3 scales the queries; the others scale the scores
        let (q, score_scale) = if c.arch == Arch::Gemma3 {
            ((q * f64::from(c.attn_scale))?, 1.0)
        } else {
            (q, f64::from(c.attn_scale))
        };
        // llama.cpp keeps its cache in f16, and its CPU attention kernel
        // (flash attention, on by default) rounds the queries to f16 too.
        // Round the same way, so that the two engines see the same numbers
        // and pick the same token when two are nearly tied.
        let round = |t: &Tensor| t.to_dtype(DType::F16)?.to_dtype(DType::F32);
        let (q, k, v) = (round(&q)?, round(&k)?, round(&v)?);
        let (k_all, v_all) = cache.append(&k, &v, max_len)?;
        let out = ops::attention(&q, &k_all, &v_all, mask, score_scale)?;
        a.wo.forward(&out)
    }
}
