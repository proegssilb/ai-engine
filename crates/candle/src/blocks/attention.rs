//! Self-attention: the block that reads and writes the KV cache.
//!
//! One block is one layer's attention, as the model's file describes it: the
//! sizes, whether the layer is a sliding-window one, which rope tables it
//! reads, and whether it has per-head norms on the queries and keys. The
//! loader sets all of that when it builds the block; `forward` branches on
//! the fields, never on the model's architecture.

use super::qsa::QSA_SCORE_BYTES;
use super::step::StepCx;
use super::{Block, StateNeed};
use crate::{ops, testhooks};
use candle_core::quantized::QMatMul;
use candle_core::{Result, Tensor, bail};
use std::any::Any;

/// The query, key and value projections: three matrices, or one with their
/// rows stacked (q, then k, then v) when they share a type and a place, which
/// is one quantize-and-multiply instead of three. Each output row is the
/// same product either way.
pub(crate) enum Qkv {
    Split {
        wq: QMatMul,
        /// `None`: queries only — the layer reads another layer's keys and
        /// values (Gemma 4 E-series' shared KV), so there is nothing to
        /// project but the queries.
        wk: Option<QMatMul>,
        /// `None`: the values are the key projection's output (Gemma 4's
        /// `attention_k_eq_v`).
        wv: Option<QMatMul>,
    },
    Fused {
        w: QMatMul,
        q_dim: usize,
        kv_dim: usize,
    },
}

impl Qkv {
    /// `(q, Some((k, v)))` for the rows `x`, each `(rows, dim)`; `(q, None)`
    /// for a [`Qkv::Split`] without a key projection.
    pub(crate) fn forward(
        &self,
        x: &Tensor,
        kernels: bool,
    ) -> Result<(Tensor, Option<(Tensor, Tensor)>)> {
        let mul = |w: &QMatMul| ops::matvec(w, x, kernels);
        match self {
            Qkv::Split { wq, wk, wv } => {
                let q = mul(wq)?;
                let kv = match wk {
                    Some(wk) => {
                        let k = mul(wk)?;
                        let v = match wv {
                            Some(wv) => mul(wv)?,
                            None => k.clone(),
                        };
                        Some((k, v))
                    }
                    None => None,
                };
                Ok((q, kv))
            }
            Qkv::Fused { w, q_dim, kv_dim } => {
                let y = mul(w)?;
                // one row is a contiguous run, so its slices are views
                Ok((
                    y.narrow(1, 0, *q_dim)?,
                    Some((
                        y.narrow(1, *q_dim, *kv_dim)?,
                        y.narrow(1, q_dim + kv_dim, *kv_dim)?,
                    )),
                ))
            }
        }
    }
}

/// Whether to stack q, k and v into one matrix (`AIE_CANDLE_FUSED_QKV=0`
/// turns it off, to compare).
pub(crate) fn fused_qkv_enabled() -> bool {
    std::env::var("AIE_CANDLE_FUSED_QKV").is_ok_and(|v| v != "0")
        || std::env::var_os("AIE_CANDLE_FUSED_QKV").is_none()
}
/// Attention of one layer: projections, the optional per-head norms, and
/// the settings that differ from layer to layer.
///
/// The fields are `pub(crate)` so that code that runs the layer another way
/// (the CUDA decode path) can downcast with [`Block::as_any`] and read them.
pub(crate) struct Attention {
    pub(crate) qkv: Qkv,
    pub(crate) wo: QMatMul,
    /// `sigmoid(gate @ x)` multiplies the attention output before `wo`, `x`
    /// the normalized block input (Muse-Glimmer).
    pub(crate) gate: Option<QMatMul>,
    /// Per-head RMS norms of the queries and keys (Qwen 3, Gemma 3).
    pub(crate) q_norm: Option<Tensor>,
    pub(crate) k_norm: Option<Tensor>,
    /// A per-head RMS norm without weights on the values (Gemma 4).
    pub(crate) value_norm: bool,
    pub(crate) n_head: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) rms_eps: f32,
    /// `Some(n)`: the layer attends only to the last `n` tokens and reads
    /// the local rope tables. `None`: full attention, the global tables.
    pub(crate) window: Option<usize>,
    /// Whether RoPE rotates this layer's queries and keys; Muse-Glimmer's
    /// full-attention layers do not (`rope_pattern`).
    pub(crate) rope: bool,
    /// Rope rotates adjacent pairs of values, not the two halves.
    pub(crate) interleaved: bool,
    /// Gemma 3 scales the queries by `attn_scale`; the others scale the
    /// scores.
    pub(crate) scale_queries: bool,
    pub(crate) attn_scale: f32,
    /// `(n_head,)` per-head sink logits (Flint): a zero-value pseudo-key on
    /// the softmax denominator. The attention kernels take none: with these,
    /// the candle ops run instead.
    pub(crate) sinks: Option<Tensor>,
    /// `Some(src)`: the layer keeps no cache of its own (Gemma 4 E-series'
    /// shared KV) — it computes queries only and reads the keys and values
    /// of layer `src`, which holds them under the same shape and window.
    pub(crate) kv_source: Option<usize>,
}

/// The fewest new tokens of one sequence for which prefill attention goes to
/// llama.cpp's flash-attention kernel (`aie_kernels::prefill_attention`)
/// instead of candle's matmul, mask and softmax. `AIE_CANDLE_PREFILL_ATTN=candle`
/// keeps candle's ops (read once).
pub(crate) const PREFILL_ATTN_MIN_TOKENS: usize = 32;

pub(crate) fn prefill_attn_kernel() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("AIE_CANDLE_PREFILL_ATTN").map_or(true, |v| v.trim() != "candle")
    })
}
/// Whether prefill attention of a layer of this shape goes to the kernel, for
/// pieces of at least [`PREFILL_ATTN_MIN_TOKENS`], on a GPU that takes it
/// ([`aie_kernels::flash_attention_device`]). The launch below and the scratch
/// estimate ([`crate::scratch_bytes`]) both ask this, so they cannot differ.
pub(crate) fn prefill_on_kernel(gpu: bool, n_head: usize, n_kv: usize, dim: usize) -> bool {
    gpu && prefill_attn_kernel() && aie_kernels::prefill_attention_shape(n_head, n_kv, dim)
}

impl Block for Attention {
    fn kind(&self) -> &'static str {
        "attention"
    }

    fn state(&self) -> StateNeed {
        match self.kv_source {
            // a layer that reads another's cache keeps nothing itself
            Some(_) => StateNeed::None,
            None => StateNeed::Kv {
                n_kv_head: self.n_kv_head,
                head_dim: self.head_dim,
                aux_width: 0,
            },
        }
    }

    /// Self-attention for the batch's rows `x`, `(rows, n_embd)`.
    /// Everything but the attention itself works on all rows at once; each
    /// sequence then stores its rows' keys and values in the pool and
    /// attends over its own cache. A layer with a [`kv_source`](Self::kv_source)
    /// stores nothing and attends over its source layer's cache instead.
    fn forward(&self, x: &Tensor, cx: &mut StepCx<'_, '_>) -> Result<Tensor> {
        let il = cx.il;
        let kernels = cx.kernels(x);
        let spans = cx.spans;
        let tables = cx.tables;
        let pool = &mut *cx.pool;
        let work = &mut *cx.work;
        let rows = x.dim(0)?;
        // a shared layer reads its source's cache, whatever it computes
        let src = self.kv_source.unwrap_or(il);
        let (q, kv) = self.qkv.forward(x, kernels)?;
        let q = q.reshape((1, rows, self.n_head, self.head_dim))?;
        // per-head norms act on the last axis, before the rotation
        let q = match &self.q_norm {
            Some(w) => ops::rms_norm(&q, w, self.rms_eps)?,
            None => q,
        };
        // (1, rows, heads, d) -> (1, heads, rows, d)
        let q = q.transpose(1, 2)?.contiguous()?;
        let sliding = self.window.is_some();
        let rope = |t: Tensor| -> Result<Tensor> {
            if !self.rope {
                return Ok(t);
            }
            let (cos, sin) = if sliding {
                tables.rope_swa.as_ref().unwrap_or(&tables.rope_full)
            } else {
                &tables.rope_full
            };
            ops::rope(&t, cos, sin, self.interleaved)
        };
        let q = rope(q)?;
        let (k, v) = match kv {
            Some((k, v)) => {
                let k = k.reshape((1, rows, self.n_kv_head, self.head_dim))?;
                let v = v.reshape((1, rows, self.n_kv_head, self.head_dim))?;
                let k = match &self.k_norm {
                    Some(w) => ops::rms_norm(&k, w, self.rms_eps)?,
                    None => k,
                };
                let v = if self.value_norm {
                    let ones = Tensor::ones(self.head_dim, v.dtype(), v.device())?;
                    ops::rms_norm(&v, &ones, self.rms_eps)?
                } else {
                    v
                };
                // (1, rows, heads, d) -> (1, heads, rows, d)
                let (k, v) = (
                    k.transpose(1, 2)?.contiguous()?,
                    v.transpose(1, 2)?.contiguous()?,
                );
                (Some(rope(k)?), Some(v))
            }
            // queries only: there is nothing to store or rotate
            None => (None, None),
        };
        // Gemma 3 scales the queries; the others scale the scores
        let (q, score_scale) = if self.scale_queries {
            ((q * f64::from(self.attn_scale))?, 1.0)
        } else {
            (q, f64::from(self.attn_scale))
        };
        // llama.cpp keeps its cache in f16 (and casts an f32 one for flash
        // attention). Round the same way, so that the two engines see the same
        // numbers and pick the same token when two are nearly tied. The
        // queries the vendored CPU code leaves in f32, unlike this
        // (`ggml::F32_QUERIES` does as it does).
        let round = |t: Tensor, unless| {
            if testhooks::ggml_rounding(unless) {
                Ok(t)
            } else {
                ops::round_f16(&t)
            }
        };
        let q = round(q, testhooks::ggml::F32_QUERIES)?;
        let (k, v) = match (k, v) {
            (Some(k), Some(v)) => (
                Some(round(k, testhooks::ggml::F32_CACHE)?),
                Some(round(v, testhooks::ggml::F32_CACHE)?),
            ),
            _ => (None, None),
        };

        let mut outs = Vec::with_capacity(spans.len());
        let batched = tables.decode.as_ref().map_or(&[][..], |d| &d.spans);
        for (i, ((span, w), st)) in spans
            .iter()
            .zip(work.iter_mut())
            .zip(&tables.seqs)
            .enumerate()
        {
            if batched.contains(&i) {
                continue;
            }
            // this sequence's rows, as (1, heads, n, d)
            let part = |t: &Tensor| t.narrow(2, span.row, span.n);
            let qs = part(&q)?;
            // a shared layer stores nothing: its source keeps these positions
            if let (Some(k), Some(v)) = (&k, &v) {
                pool.write(il, w.kv, span.start, &part(k)?, &part(v)?)?;
            }
            let index = if sliding { &st.blocks_swa } else { &st.blocks };
            let index = index.as_ref().expect("a sequence that is not batched");
            let (k_all, v_all) = pool.gather(src, index)?;
            if self.sinks.is_none()
                && span.n >= PREFILL_ATTN_MIN_TOKENS
                && prefill_on_kernel(
                    aie_kernels::flash_attention_device(qs.device()),
                    self.n_head,
                    self.n_kv_head,
                    self.head_dim,
                )
                && let Some(o) = aie_kernels::prefill_attention(
                    &qs,
                    &k_all,
                    &v_all,
                    score_scale as f32,
                    self.window,
                )?
            {
                outs.push(o);
                continue;
            }
            let mask = if sliding { &st.mask_swa } else { &st.mask_full };
            outs.push(ops::attention_in_pieces(
                &qs,
                &k_all,
                &v_all,
                mask.as_ref(),
                score_scale,
                QSA_SCORE_BYTES,
                self.sinks.as_ref(),
            )?);
        }
        for d in tables.decode.iter().flat_map(|t| &t.groups) {
            // the decoding rows: (1, heads, rows, d) -> (b, heads, 1, d) for
            // the queries, (b, heads, d) for the keys and values to store
            let n = d.spans.len();
            let pick = |t: &Tensor| match &d.rows {
                Some(r) => t.index_select(r, 2),
                None => Ok(t.clone()),
            };
            let qd = pick(&q)?.transpose(0, 2)?.contiguous()?;
            let store = |t: &Tensor| pick(t)?.squeeze(0)?.transpose(0, 1)?.contiguous();
            // a shared layer stores nothing and reads its source's rows
            if let (Some(k), Some(v)) = (&k, &v) {
                let shape = (self.n_kv_head, self.head_dim);
                let kind = (sliding, shape.0, shape.1);
                let Some((_, write)) = d.write.iter().find(|(s, _)| *s == kind) else {
                    bail!("layer {il}: no rows were planned for keys and values of {shape:?}");
                };
                pool.write_rows(il, write, &store(k)?, &store(v)?)?;
                for &i in &d.spans {
                    let end = spans[i].start + 1;
                    pool.mark_written(work[i].kv, end);
                }
            }
            // our kernel gathers from the pool itself; otherwise gather and
            // attend
            let (k_pool, v_pool) = pool.layer(src);
            let keys = match &d.swa {
                Some(swa) if sliding => swa,
                _ => &d.full,
            };
            if self.sinks.is_none()
                && let Some(o) = aie_kernels::decode_attention(
                    &qd.squeeze(2)?,
                    k_pool,
                    v_pool,
                    &keys.gather,
                    &keys.lens,
                    keys.max_len,
                    score_scale as f32,
                    self.window,
                )?
            {
                outs.push(o);
                continue;
            }
            let (k_all, v_all) = pool.gather_rows(src, &keys.gather, n)?;
            // (b, n_head * head_dim): one output row per sequence of the group
            outs.push(ops::attention(
                &qd,
                &k_all,
                &v_all,
                keys.mask.as_ref(),
                score_scale,
                self.sinks.as_ref(),
            )?);
        }
        let mut out = if outs.len() == 1 {
            outs.remove(0)
        } else {
            Tensor::cat(&outs, 0)?
        };
        if let Some(u) = tables.decode.as_ref().and_then(|d| d.unpermute.as_ref()) {
            out = out.index_select(u, 0)?;
        }
        // Muse-Glimmer: sigmoid(gate @ x) onto the attention output, before
        // o_proj (`x` is the block's normalized input)
        if let Some(gate) = &self.gate {
            let g = candle_nn::ops::sigmoid(&ops::matvec(gate, x, kernels)?)?;
            out = (out * g)?;
        }
        ops::matvec(&self.wo, &out, kernels)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use candle_core::quantized::{GgmlDType, QTensor, ggml_file::qtensor_from_ggml};

    #[test]
    fn stacked_qkv_gives_the_same_rows_as_three_matrices() {
        let dev = Device::Cpu;
        let (q_dim, kv_dim, n_embd) = (64, 32, 64);
        let noise = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 37 + seed * 11) % 101) as f32 - 50.0) / 25.0)
                .collect()
        };
        let mk = |rows: usize, seed: usize| {
            let t = Tensor::from_vec(noise(rows * n_embd, seed), (rows, n_embd), &dev).unwrap();
            QTensor::quantize(&t, GgmlDType::Q8_0).unwrap()
        };
        let (q, k, v) = (mk(q_dim, 1), mk(kv_dim, 2), mk(kv_dim, 3));
        let mut bytes = Vec::new();
        for t in [&q, &k, &v] {
            bytes.extend_from_slice(&t.data().unwrap());
        }
        let all = qtensor_from_ggml(
            GgmlDType::Q8_0,
            &bytes,
            vec![q_dim + 2 * kv_dim, n_embd],
            &dev,
        )
        .unwrap();
        let split = Qkv::Split {
            wq: QMatMul::from_qtensor(q).unwrap(),
            wk: Some(QMatMul::from_qtensor(k).unwrap()),
            wv: Some(QMatMul::from_qtensor(v).unwrap()),
        };
        let fused = Qkv::Fused {
            w: QMatMul::from_qtensor(all).unwrap(),
            q_dim,
            kv_dim,
        };
        for rows in [1, 5] {
            let x = Tensor::from_vec(noise(rows * n_embd, 9), (rows, n_embd), &dev).unwrap();
            let (q, kv) = split.forward(&x, false).unwrap();
            let (fq, fkv) = fused.forward(&x, false).unwrap();
            let flat = |t: Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            assert_eq!(flat(q), flat(fq));
            let (k, v) = kv.expect("the split has keys");
            let (fk, fv) = fkv.expect("the fused has keys");
            assert_eq!(flat(k), flat(fk));
            assert_eq!(flat(v), flat(fv));
        }
    }
}
