//! The launches of [`crate::qwen4`]: one `unsafe impl` per kernel, the launch
//! into caller-owned buffers (no allocation, so a recorded step can use it),
//! and in [`tensor`] the same on tensors.

use super::{one_dim, ptx, require, to_i32, to_u32, with_f16, with_f32};
use crate::launch::{Arg, Kernel, Ty, block, grid, int, launch, multiprocessor_count, product};
use crate::qwen4::{
    self, HC_MAX_STREAMS, Op, block_select_supported, conv_step_supported, gdn_supported,
    index_score_supported, index_store_supported, rope_partial_supported,
};
use candle_core::cuda::CudaDevice;
use candle_core::cuda::cudarc::driver::{CudaView, CudaViewMut, LaunchConfig};
use candle_core::{DType, Result, Tensor, bail};

/// Block of the elementwise-like kernels here.
const BLOCK: usize = 256;
/// `CUDA_ROPE_BLOCK_SIZE` of llama.cpp.
const ROPE_BLOCK: usize = 256;

/// Error unless `cfg` is a 1-D grid of 1-D blocks with at least `n` threads,
/// few enough for 32-bit indices.
fn covers(cfg: &LaunchConfig, n: usize, what: &str) -> Result<()> {
    let [gx, gy, gz] = grid(cfg);
    let [bx, by, bz] = block(cfg);
    let threads = product(&[gx, bx])?;
    require(
        n > 0
            && (1..=1024).contains(&bx)
            && by == 1
            && bz == 1
            && gy == 1
            && gz == 1
            && threads >= n
            && threads <= i32::MAX as usize,
        what,
    )
}

// ---- hyper-connections -----------------------------------------------------

/// `aie_hc_pre_gated_f32(x, weights, dst, n_embd, hc, n_tokens, scale)`.
struct HcPre;

// SAFETY: `cuda/hyper.cu`, `aie_hc_pre_gated_f32`. Thread ir (1-D, 64-bit)
// below n_embd * n_tokens (the grid covers it, checked) reads x and weights at
// i0 + h * n_embd + it * hc * n_embd for h < hc, i0 < n_embd, it < n_tokens:
// all below n_tokens * hc * n_embd (the first two extents), and writes
// dst[ir]: every element of the n_tokens * n_embd output.
unsafe impl Kernel for HcPre {
    const MODULE: &'static str = "aie_hyper";
    const PTX: &'static str = ptx::HYPER;
    const PARAMS: &'static [Ty] = &[
        Ty::F32In,
        Ty::F32In,
        Ty::F32Out,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::F32,
    ];

    fn entry(&self) -> String {
        "aie_hc_pre_gated_f32".into()
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (n_embd, hc, n_tokens) = (int(args, 3)?, int(args, 4)?, int(args, 5)?);
        require(
            (1..=HC_MAX_STREAMS).contains(&hc),
            "hc_pre: streams out of range",
        )?;
        let out = product(&[n_tokens, n_embd])?;
        covers(cfg, out, "hc_pre: the grid does not cover the output")?;
        let all = product(&[out, hc])?;
        Ok(vec![all, all, out])
    }
}

/// `aie_hc_post_gated_f32(x, residual, post, dst, n_embd, hc, n_tokens, sp1,
/// gate_in, gate_out)`.
struct HcPost;

// SAFETY: `cuda/hyper.cu`, `aie_hc_post_gated_f32`. Thread ir below n_embd *
// hc * n_tokens (the grid covers it, checked) reads x[i0 + it * n_embd]
// (below n_tokens * n_embd), residual[ir] and post[idst + it * sp1], idst <
// hc, it < n_tokens (at most (n_tokens - 1) * sp1 + hc - 1, the third extent),
// and writes dst[ir]: every element of the output.
unsafe impl Kernel for HcPost {
    const MODULE: &'static str = "aie_hyper";
    const PTX: &'static str = ptx::HYPER;
    const PARAMS: &'static [Ty] = &[
        Ty::F32In,
        Ty::F32In,
        Ty::F32In,
        Ty::F32Out,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::F32,
        Ty::F32,
    ];

    fn entry(&self) -> String {
        "aie_hc_post_gated_f32".into()
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (n_embd, hc) = (int(args, 4)?, int(args, 5)?);
        let (n_tokens, sp1) = (int(args, 6)?, int(args, 7)?);
        require(
            (1..=HC_MAX_STREAMS).contains(&hc),
            "hc_post: streams out of range",
        )?;
        let y = product(&[n_tokens, n_embd])?;
        let all = product(&[y, hc])?;
        covers(cfg, all, "hc_post: the grid does not cover the output")?;
        let post = product(&[n_tokens - 1, sp1])?
            .checked_add(hc)
            .ok_or_else(|| candle_core::Error::msg("hc_post: size overflows"))?;
        Ok(vec![y, all, post, all])
    }
}

// ---- the delta rule ----------------------------------------------------------

/// `aie_gdn_<d>(q, k, v, g, beta, state, dst, n_v_heads, n_k_heads, scale)`.
struct Gdn {
    head_dim: usize,
}

// SAFETY: `cuda/gated_delta_net.cu`, `aie_gdn_<d>` for d = head_dim (checked
// to be one of the instantiated sizes). The grid is (n_v_heads, 1, ceil(d /
// (4 * block.y))) and the block (min(32, d), 1..=4) (checked), within the
// entry's launch bounds. Block x = h < n_v_heads; a lane's column is col =
// (z * block.y + y) * 4 + x / lanes, and threads with col >= d return (a whole
// segment of lanes at once, so the shuffles among the others are sound; they
// only ever exchange within a segment). It reads q and k of head h %
// n_k_heads (below n_k_heads * d), v of head h (below n_v_heads * d), g[h]
// and beta[h]; it reads and writes state[(h * d + col) * d + i], i < d, below
// n_v_heads * d * d, each element by one thread; and writes dst[h * d + col]
// for every h < n_v_heads and col < d, all of `dst`.
unsafe impl Kernel for Gdn {
    const MODULE: &'static str = "aie_gated_delta_net";
    const PTX: &'static str = ptx::GATED_DELTA_NET;
    const PARAMS: &'static [Ty] = &[
        Ty::F32In,
        Ty::F32In,
        Ty::F32In,
        Ty::F32In,
        Ty::F32In,
        Ty::F32InOut,
        Ty::F32Out,
        Ty::I32,
        Ty::I32,
        Ty::F32,
    ];

    fn entry(&self) -> String {
        format!("aie_gdn_{}", self.head_dim)
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (nv, nk) = (int(args, 7)?, int(args, 8)?);
        let d = self.head_dim;
        require(gdn_supported(nk, nv, d), "gdn: unsupported heads")?;
        let [bx, by, bz] = block(cfg);
        require(
            bx == d.min(32)
                && (1..=4).contains(&by)
                && bz == 1
                && d.is_multiple_of(4 * by)
                && grid(cfg) == [nv, 1, d / (4 * by)],
            "gdn: the grid or block is wrong",
        )?;
        let keys = product(&[nk, d])?;
        let values = product(&[nv, d])?;
        Ok(vec![
            keys,
            keys,
            values,
            nv,
            nv,
            product(&[values, d])?,
            values,
        ])
    }
}

// ---- the convolution -----------------------------------------------------------

/// `aie_conv_step_f32(x, w, hist, out, channels, K, dilation, apply_silu)`.
struct ConvStep;

// SAFETY: `cuda/conv_step.cu`, `aie_conv_step_f32`. Thread c < channels (1-D,
// the grid covers it, checked; K >= 2 and dilation >= 1, checked) reads x[c]
// and w[c * K + t], t < K; reads hist[t * dilation * channels + c], t < K - 1,
// and reads and writes hist[r * channels + c], r < (K - 1) * dilation: all in
// its own column, below (K - 1) * dilation * channels; and writes out[c].
unsafe impl Kernel for ConvStep {
    const MODULE: &'static str = "aie_conv_step";
    const PTX: &'static str = ptx::CONV_STEP;
    const PARAMS: &'static [Ty] = &[
        Ty::F32In,
        Ty::F32In,
        Ty::F32InOut,
        Ty::F32Out,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::I32,
    ];

    fn entry(&self) -> String {
        "aie_conv_step_f32".into()
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (channels, k, dilation) = (int(args, 4)?, int(args, 5)?, int(args, 6)?);
        require(
            conv_step_supported(channels, k, dilation),
            "conv_step: unsupported convolution",
        )?;
        covers(cfg, channels, "conv_step: the grid does not cover")?;
        Ok(vec![
            channels,
            product(&[channels, k])?,
            product(&[k - 1, dilation, channels])?,
            channels,
        ])
    }
}

// ---- partial rotation ------------------------------------------------------------

/// `aie_rope_partial_f32(x, dst, head_dim, heads, tokens, n_dims, cos, sin)`.
struct RopePartial;

// SAFETY: `cuda/rope_partial.cu`, `aie_rope_partial_f32`. Block (1, 256) and
// grid (heads * tokens, ceil(head_dim / 512)) (checked). Thread y of block
// (row, b) has i0 = 2 * (256 b + y) and returns at i0 >= head_dim. With
// idst = i0 / 2 + row * head_dim: for i0 >= n_dims it copies x to dst at
// idst + i0 / 2 = row * head_dim + i0 and the next one (head_dim is even, so
// below (row + 1) * head_dim); for i0 < n_dims it reads and writes idst and
// idst + n_dims / 2, both inside the row. Over all threads these are each
// value of each row once (n_dims even). It reads cos and sin at
// (row / heads) * n_dims / 2 + i0 / 2 (i0 < n_dims), with row / heads below
// tokens: below tokens * n_dims / 2.
unsafe impl Kernel for RopePartial {
    const MODULE: &'static str = "aie_rope_partial";
    const PTX: &'static str = ptx::ROPE_PARTIAL;
    const PARAMS: &'static [Ty] = &[
        Ty::F32In,
        Ty::F32Out,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::F32In,
        Ty::F32In,
    ];

    fn entry(&self) -> String {
        "aie_rope_partial_f32".into()
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (d, heads) = (int(args, 2)?, int(args, 3)?);
        let (tokens, n_dims) = (int(args, 4)?, int(args, 5)?);
        require(
            rope_partial_supported(d, n_dims),
            "rope_partial: unsupported sizes",
        )?;
        let rows = product(&[heads, tokens])?;
        require(
            rows > 0
                && rows <= i32::MAX as usize
                && block(cfg) == [1, ROPE_BLOCK, 1]
                && grid(cfg) == [rows, d.div_ceil(2 * ROPE_BLOCK), 1],
            "rope_partial: the grid or block is wrong",
        )?;
        let n = product(&[rows, d])?;
        let table = product(&[tokens, n_dims / 2])?;
        Ok(vec![n, n, table, table])
    }
}

// ---- the indexer cache ---------------------------------------------------------------

/// `aie_index_store(k, step, w, aux, pooled, d, ratio, n_dims, aux_rows,
/// pooled_rows, eps, cos, sin)`.
struct IndexStore;

// SAFETY: `cuda/index_store.cu`, `aie_index_store`. One block of d rounded up
// to 32 threads, at most 1024 (checked; d <= 1024, the size of its static
// shared array). Thread j < d reads k[j], w[i] for i < d, step[0..2 +
// ratio] and, for j < n_dims, cos and sin below n_dims / 2; writes aux[slot * d + j] only for slot < aux_rows, reads aux[at * d
// + j] only for at < aux_rows, and writes pooled[row * d + j] only for row <
// pooled_rows, whatever `step` holds. Every thread of the block reads the
// same step[1] before the first barrier, so all or none reach the barriers.
// Both caches are written in places only.
unsafe impl Kernel for IndexStore {
    const MODULE: &'static str = "aie_index_store";
    const PTX: &'static str = ptx::INDEX_STORE;
    const PARAMS: &'static [Ty] = &[
        Ty::F32In,
        Ty::U32In,
        Ty::F32In,
        Ty::F16InOut,
        Ty::F16InOut,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::U32,
        Ty::U32,
        Ty::F32,
        Ty::F32In,
        Ty::F32In,
    ];

    fn entry(&self) -> String {
        "aie_index_store".into()
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (d, ratio, n_dims) = (int(args, 5)?, int(args, 6)?, int(args, 7)?);
        let (aux_rows, pooled_rows) = (int(args, 8)?, int(args, 9)?);
        require(
            index_store_supported(d, ratio, n_dims),
            "index_store: unsupported sizes",
        )?;
        require(
            grid(cfg) == [1, 1, 1] && block(cfg) == [d.next_multiple_of(32), 1, 1],
            "index_store: needs one block covering the key",
        )?;
        Ok(vec![
            d,
            2 + ratio,
            d,
            product(&[aux_rows, d])?,
            product(&[pooled_rows, d])?,
            n_dims / 2,
            n_dims / 2,
        ])
    }
}

// ---- the indexer's choice ----------------------------------------------------------

/// `aie_index_score(q, pooled, rows, lens, score, heads, d, n_blocks, ratio,
/// stride, pooled_rows, scale)`.
struct IndexScore;

// SAFETY: `cuda/index_score.cu`, `aie_index_score`. Block (32, 4) and grid
// ceil(n_blocks / 4) (checked). Warp y of block x takes b = 4 x + y and
// returns whole if b >= n_blocks, so the shuffles see all 32 lanes. It reads
// lens[0]; for b < lens[0] / ratio also rows[(b + 1) * ratio - 1], below
// n_blocks * ratio, and, only when the pooled row r it names is below
// pooled_rows, pooled[r * d + i] and q[h * d + i] for i < d, h < heads. Lane 0
// writes score[b]: every b < n_blocks, so every element. stride > 0 (checked).
unsafe impl Kernel for IndexScore {
    const MODULE: &'static str = "aie_index_score";
    const PTX: &'static str = ptx::INDEX_SCORE;
    const PARAMS: &'static [Ty] = &[
        Ty::F32In,
        Ty::F16In,
        Ty::U32In,
        Ty::U32In,
        Ty::F32Out,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::U32,
        Ty::U32,
        Ty::F32,
    ];

    fn entry(&self) -> String {
        "aie_index_score".into()
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (heads, d, n_blocks) = (int(args, 5)?, int(args, 6)?, int(args, 7)?);
        let (ratio, stride, pooled_rows) = (int(args, 8)?, int(args, 9)?, int(args, 10)?);
        require(
            index_score_supported(heads, d, ratio) && stride > 0 && n_blocks > 0,
            "index_score: unsupported sizes",
        )?;
        require(
            block(cfg) == [32, 4, 1] && grid(cfg) == [n_blocks.div_ceil(4), 1, 1],
            "index_score: needs (32, 4) blocks and ceil(n_blocks / 4) of them",
        )?;
        let positions = product(&[n_blocks, ratio])?;
        require(
            positions <= i32::MAX as usize,
            "index_score: too many positions",
        )?;
        Ok(vec![
            product(&[heads, d])?,
            product(&[pooled_rows, d])?,
            positions,
            1,
            n_blocks,
        ])
    }
}

/// Threads of [`BlockSelect`]'s one block (`AIE_SELECT_THREADS`).
const SELECT_THREADS: usize = 1024;

/// `aie_block_select(score, rows, lens, out_rows, out_len, n_blocks, ratio,
/// slots, max_len, cap)`.
struct BlockSelect;

// SAFETY: `cuda/block_select.cu`, `aie_block_select`. One block of 1024
// threads (checked), which is the size of its shared arrays. It reads
// lens[0], clamped to max_len as len; score[b] only for b < complete =
// min(len / ratio, n_blocks); rows[p] only for p < len <= max_len (the kept
// blocks' and the unfinished block's positions). It writes out_rows only
// below cap: the kept blocks' places (below head = kept * ratio, each
// written once, `kept` being exactly the number of blocks kept), then every
// element from head to cap, as cap >= slots * ratio + ratio - 1 >= head
// (checked). So all of out_rows, and out_len[0], are written.
unsafe impl Kernel for BlockSelect {
    const MODULE: &'static str = "aie_block_select";
    const PTX: &'static str = ptx::BLOCK_SELECT;
    const PARAMS: &'static [Ty] = &[
        Ty::F32In,
        Ty::U32In,
        Ty::U32In,
        Ty::U32Out,
        Ty::U32Out,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::I32,
    ];

    fn entry(&self) -> String {
        "aie_block_select".into()
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (n_blocks, ratio, slots) = (int(args, 5)?, int(args, 6)?, int(args, 7)?);
        let (max_len, cap) = (int(args, 8)?, int(args, 9)?);
        require(
            block_select_supported(ratio, slots) && n_blocks > 0 && max_len > 0,
            "block_select: unsupported sizes",
        )?;
        let need = product(&[slots, ratio])?
            .checked_add(ratio - 1)
            .ok_or_else(|| candle_core::Error::msg("block_select: size overflows"))?;
        require(
            cap >= need && cap <= i32::MAX as usize,
            "block_select: the output is shorter than the largest choice",
        )?;
        require(
            block(cfg) == [SELECT_THREADS, 1, 1] && grid(cfg) == [1, 1, 1],
            "block_select: needs one block of 1024 threads",
        )?;
        Ok(vec![n_blocks, max_len, 1, cap, 1])
    }
}

// ---- elementwise -----------------------------------------------------------------------

/// `aie_elementwise_f32(a, b, c, out, n, op, s)`.
struct Elementwise;

fn op_code(op: Op) -> (i32, f32) {
    match op {
        Op::SiluScaled(s) => (0, s),
        Op::SigmoidScaled(s) => (1, s),
        Op::SiluMul => (2, 0.0),
        Op::MulSigmoid => (3, 0.0),
        Op::AddMulSigmoid => (4, 0.0),
        Op::SoftplusScale => (5, 0.0),
        Op::MulSignedSqrtGate(s) => (6, s),
    }
}

// SAFETY: `cuda/elementwise.cu`, `aie_elementwise_f32`. Thread i < n (1-D, the
// grid covers n, checked) reads a[i]; b[i] only for ops 2 to 5; c[0] for ops 4
// and 6 and c[i] for op 5; and writes out[i] (0 for an op code it doesn't know,
// which is refused here anyway): the extents below, all of `out`.
unsafe impl Kernel for Elementwise {
    const MODULE: &'static str = "aie_elementwise";
    const PTX: &'static str = ptx::ELEMENTWISE;
    const PARAMS: &'static [Ty] = &[
        Ty::F32In,
        Ty::F32In,
        Ty::F32In,
        Ty::F32Out,
        Ty::I32,
        Ty::I32,
        Ty::F32,
    ];

    fn entry(&self) -> String {
        "aie_elementwise_f32".into()
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (n, op) = (int(args, 4)?, int(args, 5)?);
        covers(cfg, n, "elementwise: the grid does not cover n")?;
        let (b, c) = match op {
            0 | 1 => (0, 0),
            2 | 3 => (n, 0),
            4 => (n, 1),
            5 => (n, n),
            6 => (0, 1),
            _ => bail!("kernel launch: elementwise: unknown op {op}"),
        };
        Ok(vec![n, b, c, n])
    }
}

// ---- one launch each, into the caller's buffers ----------------------------------------------

/// [`crate::qwen4::hc_pre`] into `out` (`rows * n_embd`); `x` and `gate` are
/// `rows * streams * n_embd` values.
#[allow(clippy::too_many_arguments)]
pub fn hc_pre(
    dev: &CudaDevice,
    x: CudaView<f32>,
    gate: CudaView<f32>,
    out: CudaViewMut<f32>,
    rows: usize,
    streams: usize,
    n_embd: usize,
    scale: f32,
) -> Result<()> {
    let cfg = one_dim(product(&[rows, n_embd])?, BLOCK)?;
    launch(
        dev,
        &HcPre,
        &mut [
            Arg::InF32(x),
            Arg::InF32(gate),
            Arg::IntoF32(out),
            Arg::I32(to_i32(n_embd, "width")?),
            Arg::I32(to_i32(streams, "streams")?),
            Arg::I32(to_i32(rows, "rows")?),
            Arg::F32(scale),
        ],
        cfg,
    )?;
    Ok(())
}

/// [`crate::qwen4::hc_post`] into `out`; row `t` of `inject` starts at `t *
/// inject_stride`.
#[allow(clippy::too_many_arguments)]
pub fn hc_post(
    dev: &CudaDevice,
    y: CudaView<f32>,
    residual: CudaView<f32>,
    inject: CudaView<f32>,
    inject_stride: usize,
    out: CudaViewMut<f32>,
    rows: usize,
    streams: usize,
    n_embd: usize,
    gate_in: f32,
    gate_out: f32,
) -> Result<()> {
    if rows == 0 {
        bail!("hc_post: no rows");
    }
    let cfg = one_dim(product(&[rows, streams, n_embd])?, BLOCK)?;
    launch(
        dev,
        &HcPost,
        &mut [
            Arg::InF32(y),
            Arg::InF32(residual),
            Arg::InF32(inject),
            Arg::IntoF32(out),
            Arg::I32(to_i32(n_embd, "width")?),
            Arg::I32(to_i32(streams, "streams")?),
            Arg::I32(to_i32(rows, "rows")?),
            Arg::I32(to_i32(inject_stride, "stride")?),
            Arg::F32(gate_in),
            Arg::F32(gate_out),
        ],
        cfg,
    )?;
    Ok(())
}

/// [`crate::qwen4::gdn`] into `out` (`n_v_heads * d`), `state` updated in
/// place. Asks the driver for the multiprocessor count (no stream work).
#[allow(clippy::too_many_arguments)]
pub fn gdn(
    dev: &CudaDevice,
    q: CudaView<f32>,
    k: CudaView<f32>,
    v: CudaView<f32>,
    g: CudaView<f32>,
    beta: CudaView<f32>,
    state: &Tensor,
    out: CudaViewMut<f32>,
    n_k_heads: usize,
    n_v_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<()> {
    if !gdn_supported(n_k_heads, n_v_heads, head_dim) {
        bail!("gdn: unsupported heads");
    }
    // llama.cpp's choice: up to 4 warps a block, fewer when that would leave
    // multiprocessors without a block
    let sms = multiprocessor_count(dev)?;
    let mut warps = 4;
    while warps > 1 && n_v_heads * (head_dim / (4 * warps)) < sms {
        warps /= 2;
    }
    let cfg = LaunchConfig {
        grid_dim: (
            to_u32(n_v_heads, "heads")?,
            1,
            to_u32(head_dim / (4 * warps), "head_dim")?,
        ),
        block_dim: (head_dim.min(32) as u32, warps as u32, 1),
        shared_mem_bytes: 0,
    };
    with_f32(state, |state| {
        launch(
            dev,
            &Gdn { head_dim },
            &mut [
                Arg::InF32(q),
                Arg::InF32(k),
                Arg::InF32(v),
                Arg::InF32(g),
                Arg::InF32(beta),
                Arg::InOutF32(state),
                Arg::IntoF32(out),
                Arg::I32(to_i32(n_v_heads, "heads")?),
                Arg::I32(to_i32(n_k_heads, "heads")?),
                Arg::F32(scale),
            ],
            cfg,
        )?;
        Ok(())
    })
}

/// [`crate::qwen4::conv_step`] into `out` (`channels`), `history` updated in
/// place.
#[allow(clippy::too_many_arguments)]
pub fn conv_step(
    dev: &CudaDevice,
    x: CudaView<f32>,
    weights: CudaView<f32>,
    history: &Tensor,
    out: CudaViewMut<f32>,
    kernel: usize,
    dilation: usize,
    silu: bool,
) -> Result<()> {
    let channels = out.len();
    let cfg = one_dim(channels, BLOCK)?;
    with_f32(history, |history| {
        launch(
            dev,
            &ConvStep,
            &mut [
                Arg::InF32(x),
                Arg::InF32(weights),
                Arg::InOutF32(history),
                Arg::IntoF32(out),
                Arg::I32(to_i32(channels, "channels")?),
                Arg::I32(to_i32(kernel, "kernel")?),
                Arg::I32(to_i32(dilation, "dilation")?),
                Arg::I32(i32::from(silu)),
            ],
            cfg,
        )?;
        Ok(())
    })
}

/// [`crate::qwen4::rope_partial`] into `out`; `cos` and `sin` have `rope_dim
/// / 2` values per token.
#[allow(clippy::too_many_arguments)]
pub fn rope_partial(
    dev: &CudaDevice,
    x: CudaView<f32>,
    cos: CudaView<f32>,
    sin: CudaView<f32>,
    out: CudaViewMut<f32>,
    tokens: usize,
    heads: usize,
    head_dim: usize,
    rope_dim: usize,
) -> Result<()> {
    if !rope_partial_supported(head_dim, rope_dim) {
        bail!("rope_partial: unsupported sizes");
    }
    let cfg = LaunchConfig {
        grid_dim: (
            to_u32(product(&[tokens, heads])?, "rows")?,
            to_u32(head_dim.div_ceil(2 * ROPE_BLOCK), "head_dim")?,
            1,
        ),
        block_dim: (1, ROPE_BLOCK as u32, 1),
        shared_mem_bytes: 0,
    };
    launch(
        dev,
        &RopePartial,
        &mut [
            Arg::InF32(x),
            Arg::IntoF32(out),
            Arg::I32(to_i32(head_dim, "head_dim")?),
            Arg::I32(to_i32(heads, "heads")?),
            Arg::I32(to_i32(tokens, "tokens")?),
            Arg::I32(to_i32(rope_dim, "rope_dim")?),
            Arg::InF32(cos),
            Arg::InF32(sin),
        ],
        cfg,
    )?;
    Ok(())
}

/// [`crate::qwen4::index_store`]: `aux` and `pooled` are written in place.
#[allow(clippy::too_many_arguments)]
pub fn index_store(
    dev: &CudaDevice,
    key: CudaView<f32>,
    step: CudaView<u32>,
    norm: CudaView<f32>,
    aux: &Tensor,
    pooled: &Tensor,
    ratio: usize,
    cos: CudaView<f32>,
    sin: CudaView<f32>,
    eps: f32,
) -> Result<()> {
    let rope_dim = 2 * cos.len();
    if sin.len() != cos.len() {
        bail!("index_store: cos and sin differ in length");
    }
    let (aux_rows, d) = aux.dims2()?;
    let (pooled_rows, d2) = pooled.dims2()?;
    if d2 != d || !index_store_supported(d, ratio, rope_dim) {
        bail!("index_store: unsupported sizes");
    }
    let cfg = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (to_u32(d.next_multiple_of(32), "key")?, 1, 1),
        shared_mem_bytes: 0,
    };
    with_f16(aux, |aux| {
        with_f16(pooled, |pooled| {
            launch(
                dev,
                &IndexStore,
                &mut [
                    Arg::InF32(key),
                    Arg::InU32(step),
                    Arg::InF32(norm),
                    Arg::InOutF16(aux),
                    Arg::InOutF16(pooled),
                    Arg::I32(to_i32(d, "key")?),
                    Arg::I32(to_i32(ratio, "ratio")?),
                    Arg::I32(to_i32(rope_dim, "rope_dim")?),
                    Arg::U32(to_u32(aux_rows, "pool")?),
                    Arg::U32(to_u32(pooled_rows, "pool")?),
                    Arg::F32(eps),
                    Arg::InF32(cos),
                    Arg::InF32(sin),
                ],
                cfg,
            )?;
            Ok(())
        })
    })
}

/// [`crate::qwen4::index_score`] into `out` (`n_blocks` values).
#[allow(clippy::too_many_arguments)]
pub fn index_score(
    dev: &CudaDevice,
    q: CudaView<f32>,
    pooled: &Tensor,
    rows: CudaView<u32>,
    lens: CudaView<u32>,
    out: CudaViewMut<f32>,
    heads: usize,
    ratio: usize,
    stride: usize,
) -> Result<()> {
    let (pooled_rows, d) = pooled.dims2()?;
    let n_blocks = out.len();
    let cfg = LaunchConfig {
        grid_dim: (to_u32(n_blocks.div_ceil(4), "blocks")?, 1, 1),
        block_dim: (32, 4, 1),
        shared_mem_bytes: 0,
    };
    with_f16(pooled, |pooled| {
        launch(
            dev,
            &IndexScore,
            &mut [
                Arg::InF32(q),
                Arg::InF16(pooled),
                Arg::InU32(rows),
                Arg::InU32(lens),
                Arg::IntoF32(out),
                Arg::I32(to_i32(heads, "heads")?),
                Arg::I32(to_i32(d, "key")?),
                Arg::I32(to_i32(n_blocks, "blocks")?),
                Arg::I32(to_i32(ratio, "ratio")?),
                Arg::U32(to_u32(stride, "stride")?),
                Arg::U32(to_u32(pooled_rows, "pool")?),
                Arg::F32((1.0 / (d as f64).sqrt()) as f32),
            ],
            cfg,
        )?;
        Ok(())
    })
}

/// [`crate::qwen4::block_select`] into `out_rows` (at least `slots * ratio +
/// ratio - 1` values) and `out_len` (one); all of `rows` is the `max_len` of
/// the kernel.
#[allow(clippy::too_many_arguments)]
pub fn block_select(
    dev: &CudaDevice,
    scores: CudaView<f32>,
    rows: CudaView<u32>,
    lens: CudaView<u32>,
    out_rows: CudaViewMut<u32>,
    out_len: CudaViewMut<u32>,
    ratio: usize,
    slots: usize,
) -> Result<()> {
    let (n_blocks, max_len, cap) = (scores.len(), rows.len(), out_rows.len());
    let cfg = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (SELECT_THREADS as u32, 1, 1),
        shared_mem_bytes: 0,
    };
    launch(
        dev,
        &BlockSelect,
        &mut [
            Arg::InF32(scores),
            Arg::InU32(rows),
            Arg::InU32(lens),
            Arg::IntoU32(out_rows),
            Arg::IntoU32(out_len),
            Arg::I32(to_i32(n_blocks, "blocks")?),
            Arg::I32(to_i32(ratio, "ratio")?),
            Arg::I32(to_i32(slots, "slots")?),
            Arg::I32(to_i32(max_len, "length")?),
            Arg::I32(to_i32(cap, "output")?),
        ],
        cfg,
    )?;
    Ok(())
}

/// Load the modules of [`index_score`] and [`block_select`] on `dev`. A step
/// that first launches them while its graph is being captured would load a
/// module during capture; call this before.
pub fn load_select_kernels(dev: &CudaDevice) -> Result<()> {
    dev.get_or_load_custom_func(&IndexScore.entry(), IndexScore::MODULE, IndexScore.ptx())?;
    dev.get_or_load_custom_func(&BlockSelect.entry(), BlockSelect::MODULE, BlockSelect.ptx())?;
    Ok(())
}

/// [`crate::qwen4::elementwise`] into `out`; `b` and `c` may be any view when
/// the op doesn't read them.
pub fn elementwise(
    dev: &CudaDevice,
    op: Op,
    a: CudaView<f32>,
    b: CudaView<f32>,
    c: CudaView<f32>,
    out: CudaViewMut<f32>,
) -> Result<()> {
    let n = out.len();
    let cfg = one_dim(n, BLOCK)?;
    let (code, s) = op_code(op);
    launch(
        dev,
        &Elementwise,
        &mut [
            Arg::InF32(a),
            Arg::InF32(b),
            Arg::InF32(c),
            Arg::IntoF32(out),
            Arg::I32(to_i32(n, "length")?),
            Arg::I32(code),
            Arg::F32(s),
        ],
        cfg,
    )?;
    Ok(())
}

/// [`crate::qwen4`]'s functions on tensors: check, allocate, launch.
pub(crate) mod tensor {
    use super::*;
    use candle_core::cuda::cudarc::driver::CudaSlice;
    use candle_core::op::BackpropOp;
    use candle_core::quantized::{QMatMul, QTensor};
    use candle_core::{CudaStorage, Shape, Storage};
    use qwen4::Fused;

    /// The device of `inputs` when all are contiguous tensors of `dtype` on
    /// one CUDA device.
    fn device(inputs: &[&Tensor], dtype: DType) -> Option<CudaDevice> {
        let (first, rest) = inputs.split_first()?;
        let candle_core::Device::Cuda(dev) = first.device() else {
            return None;
        };
        let ok = inputs
            .iter()
            .all(|t| t.dtype() == dtype && t.is_contiguous())
            && rest.iter().all(|t| t.device().same_device(first.device()));
        ok.then(|| dev.clone())
    }

    /// A new buffer of `n` values, and after `f` filled it, as a tensor.
    fn output(
        dev: &CudaDevice,
        shape: impl Into<Shape>,
        f: impl FnOnce(CudaViewMut<f32>) -> Result<()>,
    ) -> Result<Tensor> {
        let shape = shape.into();
        let mut out: CudaSlice<f32> = dev.alloc_zeros(shape.elem_count())?;
        f(out.slice_mut(..))?;
        Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
            shape,
            BackpropOp::none(),
            false,
        )
        .contiguous()
    }

    pub(crate) fn hc_pre(xn: &Tensor, gate: &Tensor, scale: f32) -> Fused {
        let (Some(dev), Ok((rows, streams, n))) = (device(&[xn, gate], DType::F32), xn.dims3())
        else {
            return Ok(None);
        };
        if xn.elem_count() == 0
            || streams > HC_MAX_STREAMS
            || gate.elem_count() != xn.elem_count()
            || gate.dim(0)? != rows
        {
            return Ok(None);
        }
        let out = output(&dev, (rows, n), |out| {
            with_f32(xn, |x| {
                with_f32(gate, |g| {
                    super::hc_pre(&dev, x, g, out, rows, streams, n, scale)
                })
            })
        })?;
        Ok(Some(out))
    }

    pub(crate) fn hc_post(
        y: &Tensor,
        residual: &Tensor,
        inject: &Tensor,
        gate_in: f32,
        gate_out: f32,
    ) -> Fused {
        let (Some(dev), Ok((rows, n)), Ok((r2, streams))) = (
            device(&[y, residual, inject], DType::F32),
            y.dims2(),
            inject.dims2(),
        ) else {
            return Ok(None);
        };
        if y.elem_count() == 0
            || r2 != rows
            || streams == 0
            || streams > HC_MAX_STREAMS
            || residual.dims() != [rows, streams * n]
        {
            return Ok(None);
        }
        let out = output(&dev, (rows, streams * n), |out| {
            with_f32(y, |y| {
                with_f32(residual, |r| {
                    with_f32(inject, |i| {
                        super::hc_post(
                            &dev, y, r, i, streams, out, rows, streams, n, gate_in, gate_out,
                        )
                    })
                })
            })
        })?;
        Ok(Some(out))
    }

    pub(crate) fn gdn(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        g: &Tensor,
        beta: &Tensor,
        state: &Tensor,
        scale: f32,
    ) -> Fused {
        let (Some(dev), Ok((nk, d)), Ok((nv, dv))) = (
            device(&[q, k, v, g, beta, state], DType::F32),
            k.dims2(),
            v.dims2(),
        ) else {
            return Ok(None);
        };
        if !gdn_supported(nk, nv, d)
            || dv != d
            || q.dims() != [nk, d]
            || g.elem_count() != nv
            || beta.elem_count() != nv
            || state.elem_count() != nv * d * d
        {
            return Ok(None);
        }
        let out = output(&dev, (nv, d), |out| {
            with_f32(q, |q| {
                with_f32(k, |k| {
                    with_f32(v, |v| {
                        with_f32(g, |g| {
                            with_f32(beta, |b| {
                                super::gdn(&dev, q, k, v, g, b, state, out, nk, nv, d, scale)
                            })
                        })
                    })
                })
            })
        })?;
        Ok(Some(out))
    }

    pub(crate) fn conv_step(
        x: &Tensor,
        weights: &Tensor,
        history: &Tensor,
        dilation: usize,
        silu: bool,
    ) -> Fused {
        let (Some(dev), Ok((channels, kernel))) =
            (device(&[x, weights, history], DType::F32), weights.dims2())
        else {
            return Ok(None);
        };
        if !conv_step_supported(channels, kernel, dilation)
            || x.elem_count() != channels
            || history.elem_count() != (kernel - 1) * dilation * channels
        {
            return Ok(None);
        }
        let out = output(&dev, channels, |out| {
            with_f32(x, |x| {
                with_f32(weights, |w| {
                    super::conv_step(&dev, x, w, history, out, kernel, dilation, silu)
                })
            })
        })?;
        Ok(Some(out))
    }

    pub(crate) fn rope_partial(x: &Tensor, cos: &Tensor, sin: &Tensor, rope_dim: usize) -> Fused {
        let (Some(dev), Ok((tokens, heads, d))) = (device(&[x, cos, sin], DType::F32), x.dims3())
        else {
            return Ok(None);
        };
        let table = tokens * (rope_dim / 2);
        if x.elem_count() == 0
            || !rope_partial_supported(d, rope_dim)
            || cos.elem_count() != table
            || sin.elem_count() != table
        {
            return Ok(None);
        }
        let out = output(&dev, (tokens, heads, d), |out| {
            with_f32(x, |x| {
                with_f32(cos, |cos| {
                    with_f32(sin, |sin| {
                        super::rope_partial(&dev, x, cos, sin, out, tokens, heads, d, rope_dim)
                    })
                })
            })
        })?;
        Ok(Some(out))
    }

    /// `out[r] = w * x[r]` for each of the rows of `x`, one launch (two for a
    /// quantized `w`: the row's q8_1 form first) per row: the launches of the
    /// owned path, so the same bits.
    pub(crate) fn matvec(w: &QMatMul, x: &Tensor) -> Fused {
        let (Some(dev), Ok((rows, cols))) = (device(&[x], DType::F32), x.dims2()) else {
            return Ok(None);
        };
        enum Weights<'a> {
            Quantized(&'a QTensor),
            F32(Tensor),
        }
        let (weights, n) = match w {
            QMatMul::QTensor(q) => {
                let Ok((n, c)) = q.shape().dims2() else {
                    return Ok(None);
                };
                if c != cols
                    || !super::super::matvec_supported(q.dtype())
                    || !cols.is_multiple_of(q.dtype().block_size())
                    || !q.device().same_device(x.device())
                {
                    return Ok(None);
                }
                (Weights::Quantized(q), n)
            }
            QMatMul::Tensor(t) | QMatMul::TensorF16(t) => {
                let Ok((n, c)) = t.dims2() else {
                    return Ok(None);
                };
                if c != cols || !t.device().same_device(x.device()) {
                    return Ok(None);
                }
                (Weights::F32(t.to_dtype(DType::F32)?.contiguous()?), n)
            }
        };
        if rows == 0 || n == 0 || cols == 0 {
            return Ok(None);
        }
        let mut xq: CudaSlice<u8> = dev.alloc_zeros(super::super::q8_1_bytes(cols))?;
        let out = output(&dev, (rows, n), |mut out| {
            with_f32(x, |x| {
                for r in 0..rows {
                    let row = x.slice(r * cols..(r + 1) * cols);
                    let to = out.slice_mut(r * n..(r + 1) * n);
                    match &weights {
                        Weights::Quantized(q) => {
                            super::super::quantize_q8_1(&dev, row, xq.slice_mut(..), cols)?;
                            super::super::matvec_q8_1(&dev, q, xq.as_view(), to, n, cols)?;
                        }
                        Weights::F32(w) => {
                            super::super::matvec_f32(&dev, w, row, to, n, cols)?;
                        }
                    }
                }
                Ok(())
            })
        })?;
        Ok(Some(out))
    }

    /// The elements of a contiguous `u32` tensor of `n` values on the GPU
    /// of `like`, given to `f`; `None` when it is not one.
    fn with_u32<R>(
        t: &Tensor,
        like: &Tensor,
        f: impl FnOnce(CudaView<u32>) -> Result<R>,
    ) -> Result<Option<R>> {
        if t.dtype() != DType::U32 || !t.is_contiguous() || !t.device().same_device(like.device()) {
            return Ok(None);
        }
        let (storage, layout) = t.storage_and_layout();
        let Storage::Cuda(c) = &*storage else {
            return Ok(None);
        };
        let start = layout.start_offset();
        f(c.as_cuda_slice::<u32>()?
            .slice(start..start + t.elem_count()))
        .map(Some)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn index_score(
        q: &Tensor,
        pooled: &Tensor,
        rows: &Tensor,
        lens: &Tensor,
        n_blocks: usize,
        ratio: usize,
        stride: usize,
    ) -> Fused {
        let (Some(dev), Ok((heads, d)), Ok((_, d2))) =
            (device(&[q], DType::F32), q.dims2(), pooled.dims2())
        else {
            return Ok(None);
        };
        if d2 != d
            || pooled.dtype() != DType::F16
            || n_blocks == 0
            || stride == 0
            || !index_score_supported(heads, d, ratio)
            || rows.elem_count() < n_blocks.saturating_mul(ratio)
            || lens.elem_count() != 1
        {
            return Ok(None);
        }
        let mut out: CudaSlice<f32> = dev.alloc_zeros(n_blocks)?;
        let ran = with_f32(q, |q_view| {
            with_u32(rows, q, |rows| {
                with_u32(lens, q, |lens| {
                    super::index_score(
                        &dev,
                        q_view,
                        pooled,
                        rows.slice(0..n_blocks * ratio),
                        lens,
                        out.slice_mut(..),
                        heads,
                        ratio,
                        stride,
                    )
                })
            })
        })?;
        if ran.flatten().is_none() {
            return Ok(None);
        }
        Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
            n_blocks,
            BackpropOp::none(),
            false,
        )
        .contiguous()
        .map(Some)
    }

    pub(crate) fn block_select(
        scores: &Tensor,
        rows: &Tensor,
        lens: &Tensor,
        ratio: usize,
        slots: usize,
    ) -> Fused<(Tensor, Tensor)> {
        let Some(dev) = device(&[scores], DType::F32) else {
            return Ok(None);
        };
        if scores.elem_count() == 0
            || rows.elem_count() == 0
            || lens.elem_count() != 1
            || !block_select_supported(ratio, slots)
        {
            return Ok(None);
        }
        let cap = slots * ratio + ratio - 1;
        let mut out: CudaSlice<u32> = dev.alloc_zeros(cap)?;
        let mut n: CudaSlice<u32> = dev.alloc_zeros(1)?;
        let ran = with_f32(scores, |s| {
            with_u32(rows, scores, |rows| {
                with_u32(lens, scores, |lens| {
                    super::block_select(
                        &dev,
                        s,
                        rows,
                        lens,
                        out.slice_mut(..),
                        n.slice_mut(..),
                        ratio,
                        slots,
                    )
                })
            })
        })?;
        if ran.flatten().is_none() {
            return Ok(None);
        }
        let wrap = |s: CudaSlice<u32>, len: usize| {
            Tensor::from_storage(
                Storage::Cuda(CudaStorage::wrap_cuda_slice(s, dev.clone())),
                len,
                BackpropOp::none(),
                false,
            )
            .contiguous()
        };
        Ok(Some((wrap(out, cap)?, wrap(n, 1)?)))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn index_store(
        key: &Tensor,
        step: &Tensor,
        norm: &Tensor,
        aux: &Tensor,
        pooled: &Tensor,
        ratio: usize,
        cos: &Tensor,
        sin: &Tensor,
        eps: f32,
    ) -> Fused<()> {
        let (Some(dev), Some(_), Ok((_, d)), Ok((_, d2))) = (
            device(&[key, norm, cos, sin], DType::F32),
            device(&[aux, pooled], DType::F16),
            aux.dims2(),
            pooled.dims2(),
        ) else {
            return Ok(None);
        };
        let rope_dim = 2 * cos.elem_count();
        if d2 != d
            || sin.elem_count() != cos.elem_count()
            || !index_store_supported(d, ratio, rope_dim)
            || key.elem_count() != d
            || norm.elem_count() != d
            || step.dtype() != DType::U32
            || !step.is_contiguous()
            || step.elem_count() != 2 + ratio
            || !step.device().same_device(key.device())
            || !aux.device().same_device(key.device())
        {
            return Ok(None);
        }
        let (storage, layout) = step.storage_and_layout();
        let Storage::Cuda(c) = &*storage else {
            return Ok(None);
        };
        let start = layout.start_offset();
        let step = c.as_cuda_slice::<u32>()?.slice(start..start + 2 + ratio);
        with_f32(key, |key| {
            with_f32(norm, |norm| {
                with_f32(cos, |cos| {
                    with_f32(sin, |sin| {
                        super::index_store(&dev, key, step, norm, aux, pooled, ratio, cos, sin, eps)
                    })
                })
            })
        })?;
        Ok(Some(()))
    }

    pub(crate) fn elementwise(op: Op, a: &Tensor, b: Option<&Tensor>, c: Option<&Tensor>) -> Fused {
        let reads_b = op.inputs() >= 2 && !matches!(op, Op::MulSignedSqrtGate(_));
        let b = if reads_b { b } else { Some(a) };
        let c = if op.inputs() >= 3 { c } else { Some(a) };
        let (Some(b), Some(c)) = (b, c) else {
            return Ok(None);
        };
        let Some(dev) = device(&[a, b, c], DType::F32) else {
            return Ok(None);
        };
        let n = a.elem_count();
        let sizes_ok = (!reads_b || b.elem_count() == n)
            && match op {
                Op::AddMulSigmoid | Op::MulSignedSqrtGate(_) => c.elem_count() == 1,
                Op::SoftplusScale => c.elem_count() == n,
                _ => true,
            };
        if n == 0 || n > i32::MAX as usize / 2 || !sizes_ok {
            return Ok(None);
        }
        let out = output(&dev, a.shape(), |out| {
            with_f32(a, |a| {
                with_f32(b, |b| {
                    with_f32(c, |c| super::elementwise(&dev, op, a, b, c, out))
                })
            })
        })?;
        Ok(Some(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::launch::tests::assert_signature as check;

    /// Every kernel of this module agrees with its PTX. Needs no GPU.
    #[test]
    fn params_match_the_ptx_signatures() {
        check(&HcPre);
        check(&HcPost);
        for head_dim in qwen4::GDN_HEAD_DIMS {
            check(&Gdn { head_dim });
        }
        check(&ConvStep);
        check(&RopePartial);
        check(&IndexStore);
        check(&IndexScore);
        check(&BlockSelect);
        check(&Elementwise);
    }
}
