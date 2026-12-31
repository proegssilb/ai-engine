//! The small pieces of a transformer layer: normalization, rotary position
//! embeddings, attention, activations.

use crate::config::Activation;
use crate::testhooks::{ggml, ggml_rounding};
use candle_core::Module;
use candle_core::quantized::QMatMul;
use candle_core::{DType, Device, Result, Tensor};
use half::f16;
use std::sync::atomic::{AtomicBool, Ordering};

/// RMS normalization over the last axis, times the weight `w`:
/// `x / sqrt(mean(x^2) + eps) * w`.
pub fn rms_norm(x: &Tensor, w: &Tensor, eps: f32) -> Result<Tensor> {
    // candle's fused kernel needs a contiguous input
    let x = x.contiguous()?;
    if ggml_rounding(ggml::RMS) {
        return ggml_rms_norm(&x, w, eps);
    }
    let out = aie_kernels::probe::run("rms_norm", &[&x, w, &eps], || {
        candle_nn::ops::rms_norm(&x, w, eps).map(Some)
    })?;
    out.ok_or_else(|| candle_core::Error::msg("rms_norm gave nothing"))
}

/// Set by [`set_decode_reference`].
static DECODE_REFERENCE: AtomicBool = AtomicBool::new(false);

/// Test hook: with `true`, candle's path runs its decode steps on the owned
/// decode path's kernels, which makes it that path's bit-exact reference
/// (same GPU, same build, same PTX). Off by default, and for the whole
/// process: production decode, of one sequence or a batch, runs candle's own
/// ops, which are faster.
#[doc(hidden)]
pub fn set_decode_reference(on: bool) {
    DECODE_REFERENCE.store(on, Ordering::Relaxed);
}

/// Whether a step's ops go to the owned decode path's kernels: only as the
/// tests' reference ([`set_decode_reference`]), for a decode step (every
/// sequence adds one token), on a GPU with the kernels on.
pub(crate) fn on_kernels(decode: bool, x: &Tensor) -> bool {
    decode
        && DECODE_REFERENCE.load(Ordering::Relaxed)
        && x.device().is_cuda()
        && aie_kernels::enabled()
}

/// `w * x[r]` for each row of `x`, `(rows, cols)`. With `kernels`, by the
/// owned path's launches (see `aie_kernels::qwen4::matvec`) instead of
/// candle's matmul or cuBLAS; candle's for the matrices they don't take.
/// Q8_0 on a CPU with AVX2 and no VNNI is ours ([`crate::q8`]).
pub(crate) fn matvec(w: &QMatMul, x: &Tensor, kernels: bool) -> Result<Tensor> {
    if kernels && let Some(y) = aie_kernels::qwen4::matvec(w, &x.contiguous()?)? {
        return Ok(y);
    }
    if let QMatMul::QTensor(t) = w
        && let Some(y) = crate::q8::matmul(t, x)?
    {
        return Ok(y);
    }
    w.forward(x)
}

/// `act(gate) * up`, the inner product of a gated feed-forward block; with
/// `kernels`, SiLU is the kernel's (one launch, as the owned path).
pub(crate) fn gated(gate: &Tensor, up: &Tensor, act: Activation, kernels: bool) -> Result<Tensor> {
    if kernels
        && matches!(act, Activation::Silu)
        && let Some(y) = aie_kernels::qwen4::elementwise(
            aie_kernels::qwen4::Op::SiluMul,
            &gate.contiguous()?,
            Some(&up.contiguous()?),
            None,
        )?
    {
        return Ok(y);
    }
    activate(gate, act)? * up
}

/// The activation of the feed-forward gate.
pub fn activate(x: &Tensor, act: Activation) -> Result<Tensor> {
    match act {
        Activation::Silu => candle_nn::ops::silu(x),
        // candle's `gelu` is the tanh approximation (`gelu_erf` is the exact one)
        Activation::GeluTanh if ggml_rounding(ggml::GELU) => ggml_gelu(x),
        Activation::GeluTanh => x.gelu(),
    }
}

/// ggml's `ggml_rms_norm` then `ggml_mul` by `w`, on the host
/// ([`ggml::RMS`]).
fn ggml_rms_norm(x: &Tensor, w: &Tensor, eps: f32) -> Result<Tensor> {
    let (shape, device) = (x.shape().clone(), x.device().clone());
    let dtype = x.dtype();
    let mut values = x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let w = w.to_dtype(DType::F32)?.to_vec1::<f32>()?;
    for row in values.chunks_mut(w.len()) {
        let sum: f64 = row.iter().map(|&v| f64::from(v * v)).sum();
        let mean = (sum / w.len() as f64) as f32;
        let scale = 1.0 / (mean + eps).sqrt();
        for (v, w) in row.iter_mut().zip(&w) {
            *v = *v * scale * w;
        }
    }
    Tensor::from_vec(values, shape, &device)?.to_dtype(dtype)
}

/// ggml's `ggml_vec_gelu_f32` with `GGML_GELU_FP16`, on the host
/// ([`ggml::GELU`]).
fn ggml_gelu(x: &Tensor) -> Result<Tensor> {
    let (shape, device) = (x.shape().clone(), x.device().clone());
    let dtype = x.dtype();
    let mut values = x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    for v in &mut values {
        *v = if *v <= -10.0 {
            0.0
        } else if *v >= 10.0 {
            *v
        } else {
            let x = f16::from_f32(*v).to_f32();
            let s = (2.0 / std::f32::consts::PI).sqrt();
            let y = 0.5 * x * (1.0 + (s * x * (1.0 + 0.044715 * x * x)).tanh());
            f16::from_f32(y).to_f32()
        };
    }
    Tensor::from_vec(values, shape, &device)?.to_dtype(dtype)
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
    angles(head_dim, base, scale, freq_factors, |_| position)
}

/// [`rope_row`] for M-RoPE: `position` is `[t, h, w]`, and each pair of values
/// turns by one of the three. They are interleaved, as transformers'
/// `recomposition_frequencies`: of the first `3 * sections[1]` pairs, pairs 1,
/// 4, 7, ... use `h`; of the first `3 * sections[2]`, pairs 2, 5, 8, ... use
/// `w`; all others use `t`. Where the three are equal (text) this is
/// [`rope_row`].
pub fn mrope_row(
    position: [usize; 3],
    head_dim: usize,
    base: f32,
    scale: f32,
    sections: [usize; 4],
) -> (Vec<f32>, Vec<f32>) {
    angles(head_dim, base, scale, None, |i| {
        let axis = i % 3;
        if i < 3 * sections[axis] {
            position[axis]
        } else {
            position[0]
        }
    })
}

/// The cosines and sines of each pair `i` turned as at `position(i)`.
fn angles(
    head_dim: usize,
    base: f32,
    scale: f32,
    freq_factors: Option<&[f32]>,
    position: impl Fn(usize) -> usize,
) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos = Vec::with_capacity(half);
    let mut sin = Vec::with_capacity(half);
    for i in 0..half {
        let freq = f64::from(base).powf(-2.0 * i as f64 / head_dim as f64);
        let factor = freq_factors.map_or(1.0, |f| f64::from(f[i]));
        let angle = position(i) as f64 * freq / factor * f64::from(scale);
        cos.push(angle.cos() as f32);
        sin.push(angle.sin() as f32);
    }
    (cos, sin)
}

/// Cosines and sines for rotating the given `positions`, each of shape
/// `(positions.len(), head_dim / 2)`. The positions need not follow each
/// other: a batch of several sequences has a different position per row.
///
/// The angle of pair `i` at position `p` is `p * scale * base^(-2i/head_dim)`,
/// divided by the model's per-pair frequency factor when it has one (Llama
/// 3's `rope_freqs.weight`). Computed in f64 (ggml multiplies a running f32,
/// which drifts with `i`), then rounded once. This is the only place the
/// angles are made: the candle path, the owned decode path and the rotation
/// kernels all read these numbers.
pub fn rope_tables_at(
    positions: &[usize],
    head_dim: usize,
    base: f32,
    scale: f32,
    freq_factors: Option<&[f32]>,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let rows = positions
        .iter()
        .map(|&p| rope_row(p, head_dim, base, scale, freq_factors));
    tables_of(rows, head_dim, device)
}

/// [`rope_tables_at`] for M-RoPE: a `[t, h, w]` per row, see [`mrope_row`].
pub fn mrope_tables_at(
    positions: &[[usize; 3]],
    head_dim: usize,
    base: f32,
    scale: f32,
    sections: [usize; 4],
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let rows = positions
        .iter()
        .map(|&p| mrope_row(p, head_dim, base, scale, sections));
    tables_of(rows, head_dim, device)
}

/// The rows of cosines and sines as two tensors.
fn tables_of(
    rows: impl ExactSizeIterator<Item = (Vec<f32>, Vec<f32>)>,
    head_dim: usize,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let n = rows.len();
    let half = head_dim / 2;
    let mut cos = Vec::with_capacity(n * half);
    let mut sin = Vec::with_capacity(n * half);
    for (c, s) in rows {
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
/// `sinks`, `(n_head,)`: a zero-value pseudo-key per head whose (unscaled)
/// logit joins the softmax denominator only (Flint), so the weights sum to
/// less than 1; `None` attends plainly. The result is
/// `(b * n, n_head * head_dim)`.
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
    sinks: Option<&Tensor>,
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
    // one sink logit per score row: head h feeds the rows of group `h %
    // group` of key/value head `h / group`, the same order as the queries
    let sink = sinks.map(|s| {
        s.reshape((n_kv_head, group))
            .unwrap()
            .unsqueeze(2)
            .unwrap()
            .expand((n_kv_head, group, n))
            .unwrap()
            .contiguous()
            .unwrap()
            .reshape((1, n_kv_head, group * n, 1))
            .unwrap()
    });
    let probs = match &sink {
        None => candle_nn::ops::softmax_last_dim(&scores)?,
        // llama.cpp's correction (ggml-cpu's `soft_max` with sinks): the
        // maximum and the denominator include the sink, the numerator does
        // not get one, so the masked rows stay finite and the weights sum
        // below 1
        Some(sink) => {
            let max = scores
                .max_keepdim(candle_core::D::Minus1)?
                .broadcast_maximum(sink)?;
            let e = scores.broadcast_sub(&max)?.exp()?;
            let e_sink = sink.broadcast_sub(&max)?.exp()?;
            let denom = e
                .sum_keepdim(candle_core::D::Minus1)?
                .broadcast_add(&e_sink)?;
            e.broadcast_div(&denom)?
        }
    };
    let out = probs.matmul(v)?; // (1, n_kv_head, group * n, d)
    out.reshape((b, n_head, n, head_dim))?
        .transpose(1, 2)?
        .reshape((b * n, n_head * head_dim))
}

/// The fewest query rows of a piece of [`attention_in_pieces`]: on the CPU a
/// product of fewer rounds differently.
pub(crate) const PIECE_ROWS: usize = 4;

/// [`attention`] of one sequence, the queries in row pieces whose score matrix
/// `(n_head, rows, total)` stays within `limit` bytes ([`PIECE_ROWS`] at
/// least), so that it does not grow with the context. `mask` is `(n, total)`.
pub(crate) fn attention_in_pieces(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    scale: f64,
    limit: usize,
    sinks: Option<&Tensor>,
) -> Result<Tensor> {
    let (_, n_head, n, head_dim) = q.dims4()?;
    let total = k.dim(2)?;
    let rows = (limit / (n_head * total * 4).max(1)).max(PIECE_ROWS);
    if rows >= n {
        return attention(q, k, v, mask, scale, sinks);
    }
    // one tensor for all of them: small results kept until a `cat` would
    // fragment the CUDA pool
    let out = Tensor::zeros((n, n_head * head_dim), v.dtype(), v.device())?;
    for from in (0..n).step_by(rows) {
        // a shorter last piece takes rows of the one before along again
        let from = from.min(n - PIECE_ROWS);
        let m = rows.min(n - from);
        let q = q.narrow(2, from, m)?.contiguous()?;
        let mask = mask.map(|t| t.narrow(0, from, m)).transpose()?;
        out.slice_set(&attention(&q, k, v, mask.as_ref(), scale, sinks)?, 0, from)?;
    }
    Ok(out)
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

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(row: (Vec<f32>, Vec<f32>)) -> Vec<u32> {
        row.0.iter().chain(&row.1).map(|x| x.to_bits()).collect()
    }

    #[test]
    fn attention_in_pieces_gives_each_row_the_same_bits() {
        let dev = Device::Cpu;
        let noise = |shape: [usize; 4], seed: usize| -> Tensor {
            let n = shape.iter().product::<usize>();
            let data: Vec<f32> = (0..n)
                .map(|i| (((i * 7919 + seed * 131) % 1009) as f32 - 504.0) / 733.0)
                .collect();
            Tensor::from_vec(data, &shape, &dev).unwrap()
        };
        // grouped and ungrouped heads, few and many keys
        for (heads, kv, d, total) in [(8, 2, 64, 300), (4, 4, 32, 70), (16, 1, 512, 2100)] {
            let n = 37;
            let q = noise([1, heads, n, d], 1);
            let k = noise([1, kv, total, d], 2);
            let v = noise([1, kv, total, d], 3);
            let mask = mask(total - n, n, Some(50), &dev).unwrap();
            let flat = |t: Result<Tensor>| -> Vec<u32> {
                let t = t.unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
                t.iter().map(|x| x.to_bits()).collect()
            };
            let whole = flat(attention(&q, &k, &v, mask.as_ref(), 0.5, None));
            for rows in [1, 2, 3, 4, 5, 6, 7, 9, 12, 16, 33, 36, 37] {
                let limit = rows * heads * total * 4;
                let pieces = attention_in_pieces(&q, &k, &v, mask.as_ref(), 0.5, limit, None);
                assert!(flat(pieces) == whole, "{heads} heads, {rows} rows");
            }
        }
    }

    /// A sink of logit 0 with the queries and keys the identity: every score
    /// row holds one `e` and `n - 1` ones, so the weights sum to
    /// `(e + n - 1) / (e + n)` — below 1, the sink in the denominator only.
    #[test]
    fn sinks_join_the_denominator_only() {
        let dev = Device::Cpu;
        let n = 4usize;
        let eye = Tensor::eye(n, candle_core::DType::F32, &dev).unwrap();
        let q = eye.reshape((1, 1, n, n)).unwrap();
        let k = eye.reshape((1, 1, n, n)).unwrap();
        let v = Tensor::ones((1, 1, n, n), candle_core::DType::F32, &dev).unwrap();
        let sinks = Tensor::zeros((1,), candle_core::DType::F32, &dev).unwrap();
        let e = std::f32::consts::E;
        let want = (e + n as f32 - 1.0) / (e + n as f32);
        let out = attention(&q, &k, &v, None, 1.0, Some(&sinks))
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        for g in &out {
            assert!((g - want).abs() < 1e-5, "{g} against {want}");
        }
        let plain = attention(&q, &k, &v, None, 1.0, None)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        for g in &plain {
            assert!((g - 1.0).abs() < 1e-5, "{g} against 1");
        }
    }

    #[test]
    fn mrope_of_a_text_position_is_the_plain_rotation_bit_for_bit() {
        for (dim, sections) in [(4, [2, 1, 1, 0]), (64, [11, 11, 10, 0]), (16, [0; 4])] {
            for p in [0, 1, 17, 4095, 262_143] {
                assert_eq!(
                    bits(mrope_row([p; 3], dim, 1e7, 1.0, sections)),
                    bits(rope_row(p, dim, 1e7, 1.0, None)),
                );
            }
        }
    }

    /// The production model's sizes against transformers' rotary embedding,
    /// for pictures' positions (the tiny model turns too few pairs to use
    /// the width).
    #[test]
    fn mrope_matches_transformers() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/goldens/tiny-qwen4-image.goldens.safetensors");
        let g = candle_core::safetensors::load(path, &Device::Cpu).unwrap();
        let positions = g["rope.positions"].to_vec2::<i64>().unwrap();
        let positions: Vec<[usize; 3]> = positions
            .iter()
            .map(|p| [p[0] as usize, p[1] as usize, p[2] as usize])
            .collect();
        let (cos, sin) =
            mrope_tables_at(&positions, 64, 1e7, 1.0, [11, 11, 10, 0], &Device::Cpu).unwrap();
        for (ours, name) in [(cos, "rope.cos"), (sin, "rope.sin")] {
            let diff = (ours - &g[name]).unwrap().abs().unwrap();
            let worst = diff
                .flatten_all()
                .unwrap()
                .max(0)
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            // transformers computes the angles in f32, we in f64
            eprintln!("{name}: largest abs diff {worst:.3e}");
            assert!(worst < 2e-4, "{name}: {worst}");
        }
    }

    #[test]
    fn mrope_takes_each_pair_from_its_axis() {
        let (dim, sections) = (64, [11, 11, 10, 0]);
        let got = mrope_row([100, 200, 300], dim, 1e7, 1.0, sections);
        let [t, h, w] = [100, 200, 300].map(|p| rope_row(p, dim, 1e7, 1.0, None));
        for i in 0..dim / 2 {
            let from = match i % 3 {
                1 => &h,
                2 if i < 30 => &w,
                _ => &t,
            };
            assert_eq!((got.0[i], got.1[i]), (from.0[i], from.1[i]), "pair {i}");
        }
    }
}
