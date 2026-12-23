//! The fused steps of `qwen4exp`: hyper-connection mixes, the gated delta
//! rule and its convolution, the partial rotation and the indexer cache of
//! QSA, and a few elementwise ops. All `F32` unless said otherwise, one
//! launch each on a CUDA device.
//!
//! Each function returns `Ok(None)` when it has not done the work (the
//! kernels are off, the crate was built without `cuda`, or the inputs are
//! outside the limits it lists): the caller then does it with candle ops, as
//! [`reference`] does. Nothing has been written in that case.
//!
//! Inputs must be contiguous and on one device. State tensors (the delta
//! rule's matrix, a convolution's history, the indexer caches) are **updated
//! in place**; they may be views into a larger buffer. The launches into
//! caller-owned buffers, for a recorded step, are in [`crate::owned`].

use candle_core::quantized::QMatMul;
use candle_core::{Result, Tensor};

/// The head sizes [`gdn`] has a kernel for.
pub const GDN_HEAD_DIMS: [usize; 4] = [16, 32, 64, 128];
/// The most value heads [`gdn`] takes.
pub const GDN_MAX_HEADS: usize = 1024;
/// The most taps and the largest dilation [`conv_step`] takes.
pub const CONV_MAX_KERNEL: usize = 16;
/// See [`CONV_MAX_KERNEL`].
pub const CONV_MAX_DILATION: usize = 16;
/// The most streams of [`hc_pre`] and [`hc_post`].
pub const HC_MAX_STREAMS: usize = 64;
/// The largest head of [`rope_partial`] and key of [`index_store`].
pub const ROPE_MAX_HEAD_DIM: usize = 1024;
/// The most tokens per pooled block of [`index_store`].
pub const INDEX_MAX_RATIO: usize = 256;

/// Whether [`gdn`] takes heads of these sizes.
pub fn gdn_supported(n_k_heads: usize, n_v_heads: usize, head_dim: usize) -> bool {
    GDN_HEAD_DIMS.contains(&head_dim)
        && n_k_heads > 0
        && (1..=GDN_MAX_HEADS).contains(&n_v_heads)
        && n_v_heads.is_multiple_of(n_k_heads)
}

/// Whether [`conv_step`] takes this convolution.
pub fn conv_step_supported(channels: usize, kernel: usize, dilation: usize) -> bool {
    channels > 0
        && channels <= 1 << 24
        && (2..=CONV_MAX_KERNEL).contains(&kernel)
        && (1..=CONV_MAX_DILATION).contains(&dilation)
}

/// Whether [`rope_partial`] takes these.
pub fn rope_partial_supported(head_dim: usize, rope_dim: usize) -> bool {
    head_dim.is_multiple_of(2)
        && rope_dim.is_multiple_of(2)
        && rope_dim >= 2
        && rope_dim <= head_dim
        && head_dim <= ROPE_MAX_HEAD_DIM
}

/// Whether [`index_store`] takes these.
pub fn index_store_supported(key_length: usize, ratio: usize, rope_dim: usize) -> bool {
    key_length <= ROPE_MAX_HEAD_DIM
        && rope_dim.is_multiple_of(2)
        && (2..=key_length).contains(&rope_dim)
        && (1..=INDEX_MAX_RATIO).contains(&ratio)
}

/// The most query heads of [`index_score`].
pub const INDEX_MAX_HEADS: usize = 64;

/// Whether [`index_score`] takes these.
pub fn index_score_supported(heads: usize, key_length: usize, ratio: usize) -> bool {
    (1..=INDEX_MAX_HEADS).contains(&heads)
        && (1..=ROPE_MAX_HEAD_DIM).contains(&key_length)
        && (1..=INDEX_MAX_RATIO).contains(&ratio)
}

/// Whether [`block_select`] takes these.
pub fn block_select_supported(ratio: usize, slots: usize) -> bool {
    (1..=INDEX_MAX_RATIO).contains(&ratio) && (1..=1 << 20).contains(&slots)
}

/// An elementwise step; see [`elementwise`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Op {
    /// `silu(a * s)`
    SiluScaled(f32),
    /// `sigmoid(a * s)`
    SigmoidScaled(f32),
    /// `silu(a) * b`
    SiluMul,
    /// `a * sigmoid(b)`
    MulSigmoid,
    /// `a + b * sigmoid(c)`, `c` one value
    AddMulSigmoid,
    /// `softplus(a + b) * c`
    SoftplusScale,
    /// `a * sigmoid(sign(z) * sqrt(max(|z|, 1e-6)))` with `z = c * s`, `c`
    /// one value and `sign(0) = 0`: PLE's gate from a stream's dot product
    MulSignedSqrtGate(f32),
}

impl Op {
    /// How many of `a`, `b`, `c` the op reads.
    pub fn inputs(self) -> usize {
        match self {
            Op::SiluScaled(_) | Op::SigmoidScaled(_) => 1,
            Op::SiluMul | Op::MulSigmoid => 2,
            Op::AddMulSigmoid | Op::SoftplusScale | Op::MulSignedSqrtGate(_) => 3,
        }
    }
}

/// What a fused step gives, or `None` when it was not run.
pub type Fused<T = Tensor> = Result<Option<T>>;

macro_rules! fused {
    ($(#[$doc:meta])* $name:ident ($($arg:ident: $ty:ty),*) -> $out:ty) => {
        $(#[$doc])*
        #[allow(clippy::too_many_arguments)]
        pub fn $name($($arg: $ty),*) -> Fused<$out> {
            #[cfg(feature = "cuda")]
            if crate::enabled() {
                return crate::probe::run(stringify!($name), &[$(&$arg),*], || {
                    crate::cuda::owned::tensor::$name($($arg),*)
                });
            }
            let _ = ($($arg),*);
            Ok(None)
        }
    };
}

fused! {
    /// The hyper-connection's mix before a sublayer:
    /// `out[t] = scale * sum_h xn[t, h] * sigmoid(gate[t, h])`.
    ///
    /// `xn` is the normed streams `(rows, streams, n_embd)`, `gate` the "up"
    /// projection `(rows, streams * n_embd)` before its sigmoid; `out`
    /// `(rows, n_embd)`. Up to [`HC_MAX_STREAMS`] streams.
    hc_pre(xn: &Tensor, gate: &Tensor, scale: f32) -> Tensor
}

fused! {
    /// The injection after a sublayer: `out[t, h] = residual[t, h] + y[t] *
    /// gate_out * sigmoid(gate_in * inject[t, h])`.
    ///
    /// `y` `(rows, n_embd)`, `residual` `(rows, streams * n_embd)`, `inject`
    /// `(rows, streams)`, raw: `qwen4exp` passes `gate_in = 1 / streams`,
    /// `gate_out = 2`. Up to [`HC_MAX_STREAMS`] streams.
    hc_post(y: &Tensor, residual: &Tensor, inject: &Tensor, gate_in: f32, gate_out: f32) -> Tensor
}

fused! {
    /// One token of the gated delta rule for one sequence; returns
    /// `(n_v_heads, d)`, the read `M q * scale`, and updates `state`.
    ///
    /// `q`, `k` `(n_k_heads, d)`, already of length 1 (`scale` is where the
    /// `1/sqrt(d)` goes); `v` `(n_v_heads, d)`; `g` `(n_v_heads)`, the log of
    /// the decay; `beta` `(n_v_heads)`, after its sigmoid. Value head `h`
    /// uses key head `h % n_k_heads`.
    ///
    /// **`state` is `(n_v_heads, d, d)` in ggml's order: value axis before
    /// key axis** (`M = S^T`), so `M[h][v][k]`. See [`gdn_supported`] for the
    /// limits.
    gdn(q: &Tensor, k: &Tensor, v: &Tensor, g: &Tensor, beta: &Tensor, state: &Tensor, scale: f32) -> Tensor
}

fused! {
    /// One token of a causal depthwise convolution: returns `(channels)`
    /// (through silu when `silu`) and shifts `history`.
    ///
    /// `x` `(channels)`, `weights` `(channels, kernel)`, the last tap being
    /// "now"; `history` `((kernel - 1) * dilation, channels)`, oldest row
    /// first. See [`conv_step_supported`].
    conv_step(x: &Tensor, weights: &Tensor, history: &Tensor, dilation: usize, silu: bool) -> Tensor
}

fused! {
    /// Rotate the first `rope_dim` values of each head of `x`, `(tokens,
    /// heads, head_dim)`, pairing `j` with `j + rope_dim / 2`, by the angle
    /// whose cosine and sine are `cos[t, j]` and `sin[t, j]` (`(tokens,
    /// rope_dim / 2)` F32) for token `t`; the rest is copied. The host makes
    /// the table (in f64), so both decode paths rotate alike. See
    /// [`rope_partial_supported`].
    rope_partial(x: &Tensor, cos: &Tensor, sin: &Tensor, rope_dim: usize) -> Tensor
}

fused! {
    /// The indexer's cache for one new token: its raw key `key`
    /// (`(key_length)`) goes, rounded to f16, to row `step[0]` of `aux`
    /// (`(rows, key_length)`, F16). When `step[1]` is a row of `pooled`
    /// (`(pooled_rows, key_length)`, F16), that row gets the pooled key of
    /// the block this token completes: the mean of the `aux` rows `step[2..2
    /// + ratio]` (the block's tokens, this one among them), RMS-normed times
    /// `norm`, rotated like [`rope_partial`] by `cos` and `sin` (`rope_dim /
    /// 2` values each, the rotation of the block's first position), rounded to
    /// f16. `step` is `U32` of `2 + ratio` values; a `step[1]` past the end
    /// (`u32::MAX`) means no block is complete. See
    /// [`index_store_supported`].
    index_store(key: &Tensor, step: &Tensor, norm: &Tensor, aux: &Tensor, pooled: &Tensor, ratio: usize, cos: &Tensor, sin: &Tensor, eps: f32) -> ()
}

fused! {
    /// `w * x[r]` for each row of `x`, `(rows, cols)` F32, `w` `(out, cols)`
    /// (quantized, or f32/f16/bf16 taken as f32): `(rows, out)`, with the
    /// kernels of the owned decode path (`quantize_q8_1` and
    /// `mul_mat_vec_*_q8_1`, or `aie_owned_matvec_f32`): all rows quantized
    /// in one launch, then up to four rows to a matvec launch (all of them for
    /// an f32 `w`). A row's result does not depend on the others, bit for bit.
    /// Candle's own quantized matmul is other code and cuBLAS sums in an
    /// order of its own, so a decode step that must give the owned path's
    /// bits uses this.
    matvec(w: &QMatMul, x: &Tensor) -> Tensor
}

fused! {
    /// The indexer's scores, `(n_blocks)`, of one query `q`
    /// (`(heads, key_length)`, normed and rotated): `sum_h max(q_h . k_b, 0)
    /// / sqrt(key_length)` for block `b` of a sequence whose position `p` is
    /// in pool row `rows[p]` (`U32`, at least `n_blocks * ratio` values) and
    /// whose length is `lens` (`U32`, one value). `k_b` is row
    /// `rows[(b + 1) * ratio - 1] / stride` of `pooled` (`(pooled_rows,
    /// key_length)`, F16). Blocks past `lens / ratio` score 0. See
    /// [`index_score_supported`].
    index_score(q: &Tensor, pooled: &Tensor, rows: &Tensor, lens: &Tensor, n_blocks: usize, ratio: usize, stride: usize) -> Tensor
}

fused! {
    /// The positions one query attends to, as pool rows: of the `lens /
    /// ratio` complete blocks of `scores` (`(n_blocks)`), the `slots` best,
    /// the lower block winning a tie, then the unfinished block, as QSA's
    /// candle `select` picks them. Returns `(rows, n)`: `rows[p]` for the
    /// kept positions `p` in ascending order, then zeros, `slots * ratio +
    /// ratio - 1` values, and their number (one value), both `U32`. See
    /// [`block_select_supported`].
    block_select(scores: &Tensor, rows: &Tensor, lens: &Tensor, ratio: usize, slots: usize) -> (Tensor, Tensor)
}

fused! {
    /// The elementwise [`Op`] on `n` values: `a`, and `b` and `c` as the op
    /// reads them (`None` for the ones it doesn't). The result has `a`'s
    /// shape.
    elementwise(op: Op, a: &Tensor, b: Option<&Tensor>, c: Option<&Tensor>) -> Tensor
}

/// The most columns of activations one `mul_mat_vec_*_q8_1_cuda<n>` launch
/// takes here. Up to 4 columns every entry point is the same arithmetic per
/// output as `cuda1`: 4 warps to a block, each thread summing the same blocks
/// of the row in the same order, then the warps' and the lanes' sums added in
/// the same order. From 5 columns candle's kernel uses 2 warps, which splits
/// the sum differently and gives other bits, so more columns go in chunks.
#[cfg(any(feature = "cuda", test))]
pub(crate) const MMVQ_MAX_COLS: usize = 4;

/// How `n` columns of activations are launched, as `(first, columns)` chunks.
/// A kernel of two or more columns takes two weight rows to a block without
/// looking at the end of the matrix, so an odd number of weight rows goes one
/// column at a time.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn mmvq_chunks(n: usize, weight_rows: usize) -> impl Iterator<Item = (usize, usize)> {
    let step = if weight_rows.is_multiple_of(2) {
        MMVQ_MAX_COLS
    } else {
        1
    };
    (0..n)
        .step_by(step)
        .map(move |first| (first, step.min(n - first)))
}

pub mod reference;

#[cfg(test)]
mod tests;
