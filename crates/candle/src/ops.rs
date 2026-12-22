//! The small pieces of a transformer layer: normalization, rotary position
//! embeddings, attention, activations.

use crate::config::Activation;
use candle_core::{DType, Device, Result, Tensor};

/// RMS normalization over the last axis, times the weight `w`:
/// `x / sqrt(mean(x^2) + eps) * w`.
pub fn rms_norm(x: &Tensor, w: &Tensor, eps: f32) -> Result<Tensor> {
    // candle's fused kernel needs a contiguous input
    candle_nn::ops::rms_norm(&x.contiguous()?, w, eps)
}

/// The activation of the feed-forward gate.
pub fn activate(x: &Tensor, act: Activation) -> Result<Tensor> {
    match act {
        Activation::Silu => candle_nn::ops::silu(x),
        // candle's `gelu` is the tanh approximation (`gelu_erf` is the exact one)
        Activation::GeluTanh => x.gelu(),
    }
}

/// The cosines and sines of one position (`head_dim / 2` of each): one row
/// of [`rope_tables_at`], as host vectors.
pub fn rope_row(
    position: usize,
    head_dim: usize,
    base: f32,
    scale: f32,
    freq_factors: Option<&[f32]>,
) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let step = base.powf(-2.0 / head_dim as f32);
    let mut cos = Vec::with_capacity(half);
    let mut sin = Vec::with_capacity(half);
    let mut theta = position as f32;
    for i in 0..half {
        let factor = freq_factors.map_or(1.0, |f| f[i]);
        let angle = (theta / factor) * scale;
        cos.push(angle.cos());
        sin.push(angle.sin());
        theta *= step;
    }
    (cos, sin)
}

/// Cosines and sines for rotating the given `positions`, each of shape
/// `(positions.len(), head_dim / 2)`. The positions need not follow each
/// other: a batch of several sequences has a different position per row.
///
/// This follows ggml's RoPE (`ggml_rope_cache_init`) step for step: the
/// angle of pair `i` at position `p` is `p * scale * base^(-2i/head_dim)`,
/// found by multiplying a running value by `base^(-2/head_dim)` in f32, and
/// divided by the model's per-pair frequency factor when it has one
/// (Llama 3's `rope_freqs.weight`).
pub fn rope_tables_at(
    positions: &[usize],
    head_dim: usize,
    base: f32,
    scale: f32,
    freq_factors: Option<&[f32]>,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let n = positions.len();
    let half = head_dim / 2;
    let mut cos = Vec::with_capacity(n * half);
    let mut sin = Vec::with_capacity(n * half);
    for &p in positions {
        let (c, s) = rope_row(p, head_dim, base, scale, freq_factors);
        cos.extend(c);
        sin.extend(s);
    }
    Ok((
        Tensor::from_vec(cos, (n, half), device)?,
        Tensor::from_vec(sin, (n, half), device)?,
    ))
}

/// Rotate `x`, shaped `(1, heads, n, head_dim)` and contiguous, by the
/// tables of [`rope_tables_at`]. `interleaved` pairs neighbouring values
/// (`x[2i]`, `x[2i+1]`: Llama); otherwise the two halves of the head
/// (`x[i]`, `x[i + head_dim/2]`: Qwen, Gemma).
pub fn rope(x: &Tensor, cos: &Tensor, sin: &Tensor, interleaved: bool) -> Result<Tensor> {
    if interleaved {
        candle_nn::rotary_emb::rope_i(x, cos, sin)
    } else {
        candle_nn::rotary_emb::rope(x, cos, sin)
    }
}

/// The additive mask for `n_new` queries at positions `start..start + n_new`
/// against keys `0..start + n_new`, shape `(n_new, start + n_new)`: 0 where a
/// query may look, minus infinity where it may not. A query sees itself and
/// earlier positions, and with a sliding `window` only the last `window` of
/// them (itself included), as llama.cpp's standard sliding-window attention.
///
/// `None` when nothing would be masked (one query that sees every key).
pub fn mask(
    start: usize,
    n_new: usize,
    window: Option<usize>,
    device: &Device,
) -> Result<Option<Tensor>> {
    let total = start + n_new;
    if n_new == 1 && window.is_none_or(|w| total <= w) {
        return Ok(None);
    }
    let mut data = Vec::with_capacity(n_new * total);
    for i in 0..n_new {
        let q_pos = start + i;
        for k_pos in 0..total {
            let future = k_pos > q_pos;
            let too_old = window.is_some_and(|w| q_pos - k_pos.min(q_pos) >= w);
            data.push(if future || too_old {
                f32::NEG_INFINITY
            } else {
                0.0
            });
        }
    }
    Ok(Some(Tensor::from_vec(data, (n_new, total), device)?))
}

/// Scaled dot-product attention with grouped key/value heads.
///
/// `q` is `(b, n_head, n, head_dim)`; `k` and `v` are `(b, n_kv_head, total,
/// head_dim)` (`b` is 1 for one sequence, or the number of sequences of a
/// batch of decoding rows, all padded to `total`). `mask` is added to the
/// scores: `(n, total)`, or `(b, 1, 1, 1, total)` for a batch. `scale`
/// multiplies the scores (pass 1.0 when the queries were scaled already).
/// The result is `(b * n, n_head * head_dim)`.
///
/// The `n_head / n_kv_head` query heads that share a key/value head are
/// stacked into the rows of one matrix product, so the keys and values are
/// used as they are, without copies repeated per head.
pub fn attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    scale: f64,
) -> Result<Tensor> {
    let (b, n_head, n, head_dim) = q.dims4()?;
    let (_, n_kv_head, total, _) = k.dims4()?;
    let group = n_head / n_kv_head;
    // (1, n_head, n, d) -> (1, n_kv_head, group * n, d): the heads of a group
    // are neighbours, so this is a plain reshape
    let q = q.reshape((b, n_kv_head, group * n, head_dim))?;
    let mut scores = q.matmul(&k.transpose(2, 3)?)?; // (b, n_kv_head, group * n, total)
    if scale != 1.0 {
        scores = (scores * scale)?;
    }
    if let Some(m) = mask {
        scores = scores
            .reshape((b, n_kv_head, group, n, total))?
            .broadcast_add(m)?
            .reshape((b, n_kv_head, group * n, total))?;
    }
    let probs = candle_nn::ops::softmax_last_dim(&scores)?;
    let out = probs.matmul(v)?; // (1, n_kv_head, group * n, d)
    out.reshape((b, n_head, n, head_dim))?
        .transpose(1, 2)?
        .reshape((b * n, n_head * head_dim))
}

/// `t` (f32) rounded to f16 precision and back: the value llama.cpp reads
/// from its f16 cache, and what our GPU pool stores. The CPU pool keeps f32,
/// so a block that must see the same numbers rounds them itself.
pub(crate) fn round_f16(t: &Tensor) -> Result<Tensor> {
    t.to_dtype(DType::F16)?.to_dtype(DType::F32)
}

/// The additive masks for a batch of single decoding rows, `(seqs, 1, 1, 1,
/// max_len)` each, for [`attention`]: row `i` is at position `lens[i] - 1`
/// and sees the keys before it and itself, and with a sliding `window` only
/// the last `window` of them. Padding (keys at or past `lens[i]`) is masked.
///
/// `None` when nothing would be masked.
pub fn decode_mask(
    lens: &[usize],
    max_len: usize,
    window: Option<usize>,
    device: &Device,
) -> Result<Option<Tensor>> {
    let clipped = |len: usize| window.is_some_and(|w| len > w);
    if lens.iter().all(|&l| l == max_len && !clipped(l)) {
        return Ok(None);
    }
    let mut data = Vec::with_capacity(lens.len() * max_len);
    for &len in lens {
        let first = window.map_or(0, |w| len.saturating_sub(w));
        data.extend((0..max_len).map(|k| {
            if k < first || k >= len {
                f32::NEG_INFINITY
            } else {
                0.0
            }
        }));
    }
    Ok(Some(Tensor::from_vec(
        data,
        (lens.len(), 1, 1, 1, max_len),
        device,
    )?))
}
