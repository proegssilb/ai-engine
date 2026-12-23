//! The pieces of the owned decode path: one launch each, into buffers the
//! caller owns, so a whole decoding step is a fixed list of launches that a
//! CUDA graph can record and replay (see `crates/candle/src/owned.rs`).
//!
//! Nothing here allocates, copies to or from the host, or synchronizes, so
//! a function of this module may be called while the stream is being
//! captured. The one exception is [`AttnScratch::plan`], which asks the
//! driver a question about occupancy and must be called before capturing.
//!
//! Where the kernels come from:
//!
//! - candle's own PTX (`candle_kernels`): `rmsnorm_f32`, `rope_f32`,
//!   `quantize_q8_1` and `mul_mat_vec_*_q8_1_cuda1` to `cuda4`. Reused, not copied: only
//!   their parameter lists and bounds are described here.
//! - this crate's other kernels, reused as they are: the MoE router's
//!   top-k softmax, the q8_1 quantizer and the gate/up and down kernels of
//!   `moe_ffn`, and the four kernels of the decode attention (gather, kv_max,
//!   llama.cpp's `flash_attn_tile`, and its combine).
//! - new, in `cuda/owned_decode.cu`: a residual add, the router's f32
//!   matrix-vector product, and the f16 rounding of the queries together with
//!   the append of the new key and value to the KV pool.

mod qwen4;
pub use qwen4::*;

use super::{
    DecodeCombine, DecodeGather, DecodeKvMax, DecodeTile, Down, FATTN_KV_PAD, GateUp, MoeQuant,
    Q8_1_BLOCK, Q8_1_BLOCK_BYTES, Quantize, TopkSoftmax, attn_f16, decode_config,
    decode_fattn_supported, decode_parallel_blocks, decode_tile_scalars, fattn_device_ok,
    moe_quant, ptx, require,
};
use crate::launch::{Arg, Kernel, Ty, block, grid, int, launch, product};
use crate::qwen4::{MMVQ_MAX_COLS, mmvq_chunks};
use candle_core::cuda::CudaDevice;
use candle_core::cuda::WrapErr;
use candle_core::cuda::cudarc::driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};
use candle_core::cuda::cudarc::driver::{
    CudaGraph, CudaSlice, CudaView, CudaViewMut, LaunchConfig,
};
use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{DType, Device, Result, Storage, Tensor, bail};

/// The pad of candle's q8_1 buffers (`MATRIX_ROW_PADDING`): the number of
/// columns a row of activations is padded to.
const ROW_PADDING: usize = 512;

fn pad(n: usize) -> usize {
    n.div_ceil(ROW_PADDING) * ROW_PADDING
}

/// Bytes of the q8_1 form of one row of `cols` activations, padded as
/// [`quantize_q8_1`] writes it.
pub fn q8_1_bytes(cols: usize) -> usize {
    pad(cols) / Q8_1_BLOCK * Q8_1_BLOCK_BYTES
}

// ---- the kernels -------------------------------------------------------------

/// `aie_owned_add(a, b, out, n)`.
struct Add;

// SAFETY: `cuda/owned_decode.cu`, `aie_owned_add`. Thread i = blockIdx.x *
// blockDim.x + threadIdx.x (a 1-D grid and block, checked, with i fitting a
// 32-bit int, checked) reads a[i] and b[i] and writes out[i] only for i < n,
// and the grid has at least n threads (checked): every element of `out`.
unsafe impl Kernel for Add {
    const MODULE: &'static str = "aie_owned_decode";
    const PTX: &'static str = ptx::OWNED_DECODE;
    const PARAMS: &'static [Ty] = &[Ty::F32In, Ty::F32In, Ty::F32Out, Ty::I32];

    fn entry(&self) -> String {
        "aie_owned_add".into()
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let n = int(args, 3)?;
        let [gx, gy, gz] = grid(cfg);
        let [bx, by, bz] = block(cfg);
        require(
            n > 0 && bx > 0 && by == 1 && bz == 1 && gy == 1 && gz == 1,
            "owned add: needs a 1-D grid of 1-D blocks",
        )?;
        let threads = product(&[gx, bx])?;
        require(
            threads >= n && threads <= i32::MAX as usize,
            "owned add: the grid must cover n and fit 32 bits",
        )?;
        Ok(vec![n, n, n])
    }
}

/// `aie_owned_matvec_f32(w, x, out, rows, cols)`, one layer of the grid per
/// column of `x`.
struct MatvecF32;

// SAFETY: `cuda/owned_decode.cu`, `aie_owned_matvec_f32`. Block (32, 4)
// (checked): the warp (threadIdx.y) of block (x, y) takes row blockIdx.x * 4
// + threadIdx.y of column blockIdx.y of the activations and returns whole if
// row >= rows (so the shuffles see all 32 lanes), else reads w[row * cols +
// c] and x[blockIdx.y * cols + c] (64-bit indices) for c < cols, and lane 0
// writes out[blockIdx.y * rows + row]. The grid is (ceil(rows / 4), n)
// (checked), and the extents of x and out are n * cols and n * rows: every
// element of `out`.
unsafe impl Kernel for MatvecF32 {
    const MODULE: &'static str = "aie_owned_decode";
    const PTX: &'static str = ptx::OWNED_DECODE;
    const PARAMS: &'static [Ty] = &[Ty::F32In, Ty::F32In, Ty::F32Out, Ty::I32, Ty::I32];

    fn entry(&self) -> String {
        "aie_owned_matvec_f32".into()
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (rows, cols) = (int(args, 3)?, int(args, 4)?);
        let [gx, n, gz] = grid(cfg);
        require(
            rows > 0
                && cols > 0
                && block(cfg) == [32, 4, 1]
                && n > 0
                && gz == 1
                && gx == rows.div_ceil(4),
            "owned matvec: needs (32, 4) blocks and ceil(rows / 4) of them",
        )?;
        require(
            product(&[gx, 4])? <= i32::MAX as usize,
            "owned matvec: the grid is too wide",
        )?;
        Ok(vec![
            product(&[rows, cols])?,
            product(&[n, cols])?,
            product(&[n, rows])?,
        ])
    }
}

/// `aie_owned_qkv_store(q, k, v, slot, kpool, vpool, q_out, nq, nkvd, slots)`.
struct QkvStore;

// SAFETY: `cuda/owned_decode.cu`, `aie_owned_qkv_store`. Thread i (1-D grid
// and block, checked, i fitting a 32-bit int, checked) with i < nq reads q[i]
// and writes q_out[i]; the grid has at least nq + 2 * nkvd threads
// (checked), so every element of `q_out` is written. A thread with nq <= i <
// nq + nkvd reads the slot (element 0 of a one-element buffer) and k[j], j <
// nkvd, and, only when slot < slots, writes kpool[slot * nkvd + j], which is
// below slots * nkvd (the extent of the pool); the next nkvd threads do the
// same with v and vpool. The pools are written in places only.
unsafe impl Kernel for QkvStore {
    const MODULE: &'static str = "aie_owned_decode";
    const PTX: &'static str = ptx::OWNED_DECODE;
    const PARAMS: &'static [Ty] = &[
        Ty::F32In,
        Ty::F32In,
        Ty::F32In,
        Ty::U32In,
        Ty::F16InOut,
        Ty::F16InOut,
        Ty::F32Out,
        Ty::I32,
        Ty::I32,
        Ty::U32,
    ];

    fn entry(&self) -> String {
        "aie_owned_qkv_store".into()
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (nq, nkvd, slots) = (int(args, 7)?, int(args, 8)?, int(args, 9)?);
        let [gx, gy, gz] = grid(cfg);
        let [bx, by, bz] = block(cfg);
        require(
            nq > 0 && nkvd > 0 && bx > 0 && by == 1 && bz == 1 && gy == 1 && gz == 1,
            "owned qkv store: needs a 1-D grid of 1-D blocks",
        )?;
        let need = nq
            .checked_add(product(&[2, nkvd])?)
            .ok_or_else(|| candle_core::Error::msg("owned qkv store: size overflows"))?;
        let threads = product(&[gx, bx])?;
        require(
            threads >= need && threads <= i32::MAX as usize,
            "owned qkv store: the grid must cover q, k and v and fit 32 bits",
        )?;
        let pool = product(&[slots, nkvd])?;
        Ok(vec![nq, nkvd, nkvd, 1, pool, pool, nq])
    }
}

/// candle's `rmsnorm_f32(src, dst, alpha, n_cols, block_size, eps)`.
struct RmsNorm;

// SAFETY: `candle-kernels/src/reduce.cu`, `rmsnorm<float>`. The grid is (rows,
// 1, 1) of (block_size, 1, 1) blocks (checked), block_size 32 or 1024 (so the
// `s_sum[32]` it reduces through is written for every warp it reads). Block
// x takes row = blockIdx.x * blockDim.y + threadIdx.y = blockIdx.x < rows;
// its threads read src[row * n_cols + col] and alpha[col] and write
// dst[row * n_cols + col] for col = tid, tid + block_size, ... < n_cols:
// together every column of the row, so every element of `dst`. Row * n_cols
// is an `int` in the kernel: checked to fit.
unsafe impl Kernel for RmsNorm {
    const MODULE: &'static str = "candle_reduce";
    const PTX: &'static str = "";
    const PARAMS: &'static [Ty] = &[Ty::F32In, Ty::F32Out, Ty::F32In, Ty::I32, Ty::I32, Ty::F32];

    fn ptx(&self) -> &'static str {
        candle_kernels::REDUCE.ptx()
    }

    fn entry(&self) -> String {
        "rmsnorm_f32".into()
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (n_cols, block_size) = (int(args, 3)?, int(args, 4)?);
        let [rows, gy, gz] = grid(cfg);
        require(
            n_cols > 0
                && rows > 0
                && matches!(block_size, 32 | 1024)
                && block(cfg) == [block_size, 1, 1]
                && gy == 1
                && gz == 1,
            "owned rms_norm: needs (rows, 1, 1) blocks of 32 or 1024 threads",
        )?;
        let n = product(&[rows, n_cols])?;
        require(n <= i32::MAX as usize, "owned rms_norm: too large")?;
        Ok(vec![n, n, n_cols])
    }
}

/// candle's `rope_f32(src, cos, sin, dst, bh, td, d, stride_b)`.
struct Rope;

// SAFETY: `candle-kernels/src/reduce.cu`, `rope<float>`. With stride_b = 0
// (checked), d even and td a multiple of d (checked), thread idx (1-D grid
// and block, checked) returns unless 2 * idx < bh * td, and else reads
// src[i1] and src[i2 = i1 + d / 2] and writes dst at both, where i1 =
// i_bh * td + i_t * d + i_d with i_bh = idx / (td / 2) < bh, i_t < td / d and
// i_d < d / 2, so both are below bh * td; and it reads cos and sin at i_cs =
// i_t * (d / 2) + i_d < td / 2. The pairs (i1, i2) over idx < bh * td / 2 are
// all the elements of `dst`, each once, and the grid has at least bh * td / 2
// threads (checked). The products fit 32 bits (checked).
unsafe impl Kernel for Rope {
    const MODULE: &'static str = "candle_reduce";
    const PTX: &'static str = "";
    const PARAMS: &'static [Ty] = &[
        Ty::F32In,
        Ty::F32In,
        Ty::F32In,
        Ty::F32Out,
        Ty::U32,
        Ty::U32,
        Ty::U32,
        Ty::U32,
    ];

    fn ptx(&self) -> &'static str {
        candle_kernels::REDUCE.ptx()
    }

    fn entry(&self) -> String {
        "rope_f32".into()
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (bh, td, d, stride_b) = (int(args, 4)?, int(args, 5)?, int(args, 6)?, int(args, 7)?);
        let [gx, gy, gz] = grid(cfg);
        let [bx, by, bz] = block(cfg);
        require(
            stride_b == 0 && d > 0 && d % 2 == 0 && td > 0 && td % d == 0 && bh > 0,
            "owned rope: needs one shared table row, an even d and td a multiple of d",
        )?;
        require(
            bx > 0 && by == 1 && bz == 1 && gy == 1 && gz == 1,
            "owned rope: needs a 1-D grid of 1-D blocks",
        )?;
        let n = product(&[bh, td])?;
        let threads = product(&[gx, bx])?;
        require(
            n <= (i32::MAX / 2) as usize && threads >= n / 2 && threads <= (i32::MAX / 2) as usize,
            "owned rope: the grid must cover bh * td / 2 and fit 32 bits",
        )?;
        Ok(vec![n, td / 2, td / 2, n])
    }
}

/// candle's `quantize_q8_1(x, vy, kx, kx_padded)`.
struct QuantizeQ81;

// SAFETY: `candle-kernels/src/quantized.cu`, `quantize_q8_1`. The grid is
// (ceil(kx_padded / 256), rows, 1) of (256, 1, 1) blocks (checked), kx_padded a
// multiple of 32 and at least kx (checked). Thread ix = blockIdx.x * 256 +
// threadIdx.x >= kx_padded returns (whole warps, as kx_padded is a multiple
// of 32, so the warp reductions are sound); otherwise with iy = blockIdx.y
// (< rows) it reads x[iy * kx + ix] only for ix < kx (below rows * kx) and
// writes q8_1 block (iy * kx_padded + ix) / 32 (a quant byte from each thread,
// the scale and sum from thread ix % 32 == 0): every block of rows *
// kx_padded / 32 of 36 bytes, which is all of `vy`.
unsafe impl Kernel for QuantizeQ81 {
    const MODULE: &'static str = "candle_quantized";
    const PTX: &'static str = "";
    const PARAMS: &'static [Ty] = &[Ty::F32In, Ty::BytesOut, Ty::I32, Ty::I32];

    fn ptx(&self) -> &'static str {
        candle_kernels::QUANTIZED.ptx()
    }

    fn entry(&self) -> String {
        "quantize_q8_1".into()
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (kx, kx_padded) = (int(args, 2)?, int(args, 3)?);
        let [gx, rows, gz] = grid(cfg);
        require(
            kx > 0
                && kx_padded >= kx
                && kx_padded % Q8_1_BLOCK == 0
                && rows > 0
                && gz == 1
                && block(cfg) == [256, 1, 1]
                && gx == kx_padded.div_ceil(256),
            "owned quantize: needs 256-thread blocks and a grid of ceil(kx_padded / 256) by rows",
        )?;
        let total = product(&[rows, kx_padded])?;
        require(
            total <= i32::MAX as usize,
            "owned quantize: too large for the kernel's 32-bit indices",
        )?;
        Ok(vec![
            product(&[rows, kx])?,
            total / Q8_1_BLOCK * Q8_1_BLOCK_BYTES,
        ])
    }
}

/// A weight type of candle's `mul_mat_vec_*_q8_1_cuda<n>`.
#[derive(Clone, Copy)]
struct Mmvq {
    name: &'static str,
    /// Elements and bytes per block (candle's tensors have these).
    block: usize,
    bytes: usize,
}

fn mmvq(dtype: GgmlDType) -> Option<Mmvq> {
    let (name, block, bytes) = match dtype {
        GgmlDType::Q8_0 => ("q8_0", 32, 34),
        GgmlDType::Q4K => ("q4_K", 256, 144),
        GgmlDType::Q5K => ("q5_K", 256, 176),
        GgmlDType::Q6K => ("q6_K", 256, 210),
        _ => return None,
    };
    (dtype.block_size() == block && dtype.type_size() == bytes).then_some(Mmvq {
        name,
        block,
        bytes,
    })
}

/// candle's `mul_mat_vec_<type>_q8_1_cuda<n>(vx, vy, dst, ncols_x, nrows_x,
/// nrows_y, nrows_dst)`, `n` columns of activations.
struct MatvecQ {
    ty: Mmvq,
    n: usize,
}

// SAFETY: `candle-kernels/src/quantized.cu`, `mul_mat_vec_q<n, ...>` for
// n <= 4 columns of activations (4 warps of 32 threads, `per` output rows to a
// block, 1 for one column and 2 for more: checked, grid (nrows_x / per, 1,
// 1), nrows_x a multiple of per). With ncols_x a multiple of the block size
// (checked), block x reads the blocks_per_row = ncols_x / block blocks of the
// weight rows per * blockIdx.x + i, i < per, all below nrows_x (inside nrows_x
// * blocks_per_row blocks of the type's size: the first extent), and the
// matching ncols_x / 32 q8_1 blocks of activation column j < n, which starts
// at block j * nrows_y / 32, nrows_y >= ncols_x (checked; the second extent is
// n columns). Threads below `per` of warp 0 write dst[j * nrows_dst + row]
// (nrows_dst == nrows_x, checked), for every column and row: all n * nrows_x
// elements of `dst`.
unsafe impl Kernel for MatvecQ {
    const MODULE: &'static str = "candle_quantized";
    const PTX: &'static str = "";
    const PARAMS: &'static [Ty] = &[
        Ty::BytesIn,
        Ty::BytesIn,
        Ty::F32Out,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::I32,
    ];

    fn ptx(&self) -> &'static str {
        candle_kernels::QUANTIZED.ptx()
    }

    fn entry(&self) -> String {
        format!("mul_mat_vec_{}_q8_1_cuda{}", self.ty.name, self.n)
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (ncols, nrows, nrows_y, nrows_dst) =
            (int(args, 3)?, int(args, 4)?, int(args, 5)?, int(args, 6)?);
        let [gx, gy, gz] = grid(cfg);
        let per = if self.n == 1 { 1 } else { 2 };
        require(
            (1..=MMVQ_MAX_COLS).contains(&self.n)
                && ncols > 0
                && ncols % self.ty.block == 0
                && nrows > 0
                && nrows % per == 0
                && nrows_y >= ncols
                && nrows_y % Q8_1_BLOCK == 0
                && nrows_dst == nrows
                && gx == nrows / per
                && gy == 1
                && gz == 1
                && block(cfg) == [32, 4, 1],
            "owned matvec: needs one 4-warp block per row, or per two rows for several columns",
        )?;
        let blocks = product(&[nrows, ncols / self.ty.block])?;
        require(
            product(&[blocks, self.ty.block])? <= i32::MAX as usize
                && product(&[self.n, nrows])? <= i32::MAX as usize,
            "owned matvec: too large for the kernel's 32-bit indices",
        )?;
        Ok(vec![
            product(&[blocks, self.ty.bytes])?,
            product(&[self.n, nrows_y / Q8_1_BLOCK, Q8_1_BLOCK_BYTES])?,
            product(&[self.n, nrows])?,
        ])
    }
}

// ---- safe views of tensors ------------------------------------------------------

/// Run `f` with a view of the elements of the contiguous `t` on the GPU.
pub fn with_f32<R>(t: &Tensor, f: impl FnOnce(CudaView<'_, f32>) -> Result<R>) -> Result<R> {
    if t.dtype() != DType::F32 || !t.is_contiguous() {
        bail!("owned decode: expected a contiguous f32 tensor");
    }
    let (storage, layout) = t.storage_and_layout();
    let Storage::Cuda(c) = &*storage else {
        bail!("owned decode: the tensor is not on a CUDA device");
    };
    let s = c.as_cuda_slice::<f32>()?;
    let start = layout.start_offset();
    f(s.slice(start..start + t.elem_count()))
}

fn with_f16<R>(t: &Tensor, f: impl FnOnce(CudaView<'_, half::f16>) -> Result<R>) -> Result<R> {
    if t.dtype() != DType::F16 || !t.is_contiguous() {
        bail!("owned decode: expected a contiguous f16 tensor");
    }
    let (storage, layout) = t.storage_and_layout();
    let Storage::Cuda(c) = &*storage else {
        bail!("owned decode: the tensor is not on a CUDA device");
    };
    let s = c.as_cuda_slice::<half::f16>()?;
    let start = layout.start_offset();
    f(s.slice(start..start + t.elem_count()))
}

fn one_dim(n: usize, per_block: usize) -> Result<LaunchConfig> {
    let blocks = u32::try_from(n.div_ceil(per_block))
        .map_err(|_| candle_core::Error::msg("owned decode: too many blocks"))?;
    Ok(LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (per_block as u32, 1, 1),
        shared_mem_bytes: 0,
    })
}

fn to_i32(n: usize, what: &str) -> Result<i32> {
    i32::try_from(n).map_err(|_| candle_core::Error::msg(format!("owned decode: {what} too large")))
}

fn to_u32(n: usize, what: &str) -> Result<u32> {
    u32::try_from(n).map_err(|_| candle_core::Error::msg(format!("owned decode: {what} too large")))
}

// ---- one launch each ---------------------------------------------------------------

/// `out = a + b` (all the same length).
pub fn add(
    dev: &CudaDevice,
    a: CudaView<f32>,
    b: CudaView<f32>,
    out: CudaViewMut<f32>,
) -> Result<()> {
    let n = out.len();
    let cfg = one_dim(n, 256)?;
    launch(
        dev,
        &Add,
        &mut [
            Arg::InF32(a),
            Arg::InF32(b),
            Arg::IntoF32(out),
            Arg::I32(to_i32(n, "length")?),
        ],
        cfg,
    )?;
    Ok(())
}

/// RMS norm of `rows` rows of `cols` values, times the f32 weight `w`
/// (`cols` values): candle's `rmsnorm_f32`.
pub fn rms_norm(
    dev: &CudaDevice,
    x: CudaView<f32>,
    w: &Tensor,
    out: CudaViewMut<f32>,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<()> {
    // candle's choice (candle-nn `RmsNorm::cuda_fwd`)
    let block_size: usize = if cols < 1024 { 32 } else { 1024 };
    let cfg = LaunchConfig {
        grid_dim: (to_u32(rows, "rows")?, 1, 1),
        block_dim: (block_size as u32, 1, 1),
        shared_mem_bytes: 0,
    };
    with_f32(w, |w| {
        launch(
            dev,
            &RmsNorm,
            &mut [
                Arg::InF32(x),
                Arg::IntoF32(out),
                Arg::InF32(w),
                Arg::I32(to_i32(cols, "cols")?),
                Arg::I32(block_size as i32),
                Arg::F32(eps),
            ],
            cfg,
        )?;
        Ok(())
    })
}

/// Rotate `heads` heads of `head_dim` values (halves paired) by the one
/// table row `cos`, `sin` (`head_dim / 2` values each): candle's `rope_f32`.
pub fn rope(
    dev: &CudaDevice,
    x: CudaView<f32>,
    cos: CudaView<f32>,
    sin: CudaView<f32>,
    out: CudaViewMut<f32>,
    heads: usize,
    head_dim: usize,
) -> Result<()> {
    let cfg = one_dim((heads * head_dim).div_ceil(2), 1024)?;
    launch(
        dev,
        &Rope,
        &mut [
            Arg::InF32(x),
            Arg::InF32(cos),
            Arg::InF32(sin),
            Arg::IntoF32(out),
            Arg::U32(to_u32(heads, "heads")?),
            Arg::U32(to_u32(head_dim, "head_dim")?),
            Arg::U32(to_u32(head_dim, "head_dim")?),
            Arg::U32(0),
        ],
        cfg,
    )?;
    Ok(())
}

/// The q8_1 form of the f32 row `x` (`cols` values), into `out` of
/// [`q8_1_bytes`]`(cols)` bytes.
pub fn quantize_q8_1(
    dev: &CudaDevice,
    x: CudaView<f32>,
    out: CudaViewMut<u8>,
    cols: usize,
) -> Result<()> {
    quantize_q8_1_rows(dev, x, out, 1, cols)
}

/// [`quantize_q8_1`] for `rows` rows of `cols` values, one after the other,
/// in one launch: `out` is `rows` times [`q8_1_bytes`]`(cols)` bytes. Each
/// row is quantized on its own, to the bytes it gets alone.
pub fn quantize_q8_1_rows(
    dev: &CudaDevice,
    x: CudaView<f32>,
    out: CudaViewMut<u8>,
    rows: usize,
    cols: usize,
) -> Result<()> {
    let padded = pad(cols);
    let cfg = LaunchConfig {
        grid_dim: (
            to_u32(padded.div_ceil(256), "cols")?,
            to_u32(rows, "rows")?,
            1,
        ),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    launch(
        dev,
        &QuantizeQ81,
        &mut [
            Arg::InF32(x),
            Arg::IntoBytes(out),
            Arg::I32(to_i32(cols, "cols")?),
            Arg::I32(to_i32(padded, "cols")?),
        ],
        cfg,
    )?;
    Ok(())
}

/// `out = w * x` for the f32 matrix `w` (`rows` by `cols`) and the f32 row
/// `x`: our own `aie_owned_matvec_f32`.
pub fn matvec_f32(
    dev: &CudaDevice,
    w: &Tensor,
    x: CudaView<f32>,
    out: CudaViewMut<f32>,
    rows: usize,
    cols: usize,
) -> Result<()> {
    matvec_f32_batch(dev, w, x, out, 1, rows, cols)
}

/// [`matvec_f32`] for `n` rows of activations (`x` `n * cols`, `out` `n *
/// rows`, row after row), in one launch: the same kernel code for each, so
/// the same bits as one at a time.
pub fn matvec_f32_batch(
    dev: &CudaDevice,
    w: &Tensor,
    x: CudaView<f32>,
    out: CudaViewMut<f32>,
    n: usize,
    rows: usize,
    cols: usize,
) -> Result<()> {
    if w.elem_count() != product(&[rows, cols])? {
        bail!(
            "owned matvec: the matrix is {:?}, expected [{rows}, {cols}]",
            w.shape()
        );
    }
    let cfg = LaunchConfig {
        grid_dim: (to_u32(rows.div_ceil(4), "rows")?, to_u32(n, "batch")?, 1),
        block_dim: (32, 4, 1),
        shared_mem_bytes: 0,
    };
    with_f32(w, |w| {
        launch(
            dev,
            &MatvecF32,
            &mut [
                Arg::InF32(w),
                Arg::InF32(x),
                Arg::IntoF32(out),
                Arg::I32(to_i32(rows, "rows")?),
                Arg::I32(to_i32(cols, "cols")?),
            ],
            cfg,
        )?;
        Ok(())
    })
}

/// `out = w . x` for two f32 rows of `cols` values (one output).
pub fn dot_f32(
    dev: &CudaDevice,
    w: CudaView<f32>,
    x: CudaView<f32>,
    out: CudaViewMut<f32>,
) -> Result<()> {
    let cols = out.len();
    let n = w.len();
    if cols != 1 {
        bail!("owned dot: one output, not {cols}");
    }
    let cfg = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (32, 4, 1),
        shared_mem_bytes: 0,
    };
    launch(
        dev,
        &MatvecF32,
        &mut [
            Arg::InF32(w),
            Arg::InF32(x),
            Arg::IntoF32(out),
            Arg::I32(1),
            Arg::I32(to_i32(n, "cols")?),
        ],
        cfg,
    )?;
    Ok(())
}

/// Whether [`matvec_q8_1`] takes a weight matrix of this type.
pub fn matvec_supported(dtype: GgmlDType) -> bool {
    mmvq(dtype).is_some()
}

/// `out = w * x` for the quantized matrix `w` (`rows` by `cols`) and the
/// activations `xq` made by [`quantize_q8_1`]: candle's
/// `mul_mat_vec_*_q8_1_cuda1` (what its quantized matmul runs for one row).
pub fn matvec_q8_1(
    dev: &CudaDevice,
    w: &QTensor,
    xq: CudaView<u8>,
    out: CudaViewMut<f32>,
    rows: usize,
    cols: usize,
) -> Result<()> {
    matvec_q8_1_batch(dev, w, xq, out, 1, rows, cols)
}

/// [`matvec_q8_1`] for `n` rows of activations made by
/// [`quantize_q8_1_rows`] (`out` `n * rows`, row after row), up to four to a
/// launch: the same bits as one at a time (see `MMVQ_MAX_COLS`).
pub fn matvec_q8_1_batch(
    dev: &CudaDevice,
    w: &QTensor,
    xq: CudaView<u8>,
    mut out: CudaViewMut<f32>,
    n: usize,
    rows: usize,
    cols: usize,
) -> Result<()> {
    let Some(ty) = mmvq(w.dtype()) else {
        bail!("owned matvec: {:?} is not a type of the kernels", w.dtype());
    };
    if w.shape().dims() != [rows, cols] {
        bail!(
            "owned matvec: the matrix is {:?}, expected [{rows}, {cols}]",
            w.shape().dims()
        );
    }
    let stride = q8_1_bytes(cols);
    if xq.len() < product(&[n, stride])? || out.len() < product(&[n, rows])? {
        bail!("owned matvec: {n} rows do not fit the buffers");
    }
    for (first, k) in mmvq_chunks(n, rows) {
        let per = if k == 1 { 1 } else { 2 };
        let cfg = LaunchConfig {
            grid_dim: (to_u32(rows / per, "rows")?, 1, 1),
            block_dim: (32, 4, 1),
            shared_mem_bytes: 0,
        };
        launch(
            dev,
            &MatvecQ { ty, n: k },
            &mut [
                Arg::InWeights(w),
                Arg::InBytes(xq.slice(first * stride..(first + k) * stride)),
                Arg::IntoF32(out.slice_mut(first * rows..(first + k) * rows)),
                Arg::I32(to_i32(cols, "cols")?),
                Arg::I32(to_i32(rows, "rows")?),
                Arg::I32(to_i32(pad(cols), "cols")?),
                Arg::I32(to_i32(rows, "rows")?),
            ],
            cfg,
        )?;
    }
    Ok(())
}

/// The step between rotation and attention for one token: `q_out` is `q`
/// rounded to f16 (and back), and the f16 form of `k` and `v` is written to
/// the pool rows (`slots`, `n_kv`, `head_dim` f16 each) of the token's slot,
/// which is read from the device (`slot`, one element), so the launch is the
/// same for every token. A slot outside the pool writes nothing.
#[allow(clippy::too_many_arguments)]
pub fn qkv_store(
    dev: &CudaDevice,
    q: CudaView<f32>,
    k: CudaView<f32>,
    v: CudaView<f32>,
    slot: CudaView<u32>,
    k_pool: &Tensor,
    v_pool: &Tensor,
    q_out: CudaViewMut<f32>,
) -> Result<()> {
    let (nq, nkvd) = (q.len(), k.len());
    let (slots, kv_heads, dim) = k_pool.dims3()?;
    if v_pool.dims3()? != (slots, kv_heads, dim) || nkvd != kv_heads * dim || v.len() != nkvd {
        bail!("owned qkv store: the pool and the key do not agree");
    }
    let cfg = one_dim(nq + 2 * nkvd, 256)?;
    let slots_u = to_u32(slots, "pool")?;
    let (nq_i, nkvd_i) = (to_i32(nq, "q")?, to_i32(nkvd, "kv")?);
    with_f16(k_pool, |kp| {
        with_f16(v_pool, |vp| {
            launch(
                dev,
                &QkvStore,
                &mut [
                    Arg::InF32(q),
                    Arg::InF32(k),
                    Arg::InF32(v),
                    Arg::InU32(slot),
                    Arg::InOutF16(kp),
                    Arg::InOutF16(vp),
                    Arg::IntoF32(q_out),
                    Arg::I32(nq_i),
                    Arg::I32(nkvd_i),
                    Arg::U32(slots_u),
                ],
                cfg,
            )?;
            Ok(())
        })
    })
}

// ---- attention ----------------------------------------------------------------------------

/// The buffers the decode attention of one sequence works in, sized once for
/// the longest context (a "bucket" of up to `max_pad` keys), and the launch
/// plan of each bucket.
///
/// The attention kernels' grid depends on the padded context length
/// (`total_pad`, a multiple of 256: the bucket), so a captured graph belongs
/// to one bucket. Inside a bucket every argument of every launch is the
/// same from token to token: the number of keys the sequence really has
/// (`lens`) and which pool row each key is in (`rows`) are read from device
/// buffers, and the kernels' scalars (`max_len`, `total_pad`, `ne11`, the
/// strides, `parallel_blocks`) are the bucket's.
pub struct AttnScratch {
    n_head: usize,
    n_kv: usize,
    dim: usize,
    max_pad: usize,
    /// Which build of the tile kernel: [`attn_f16`], as of `new`.
    f16: bool,
    k16: CudaSlice<u8>,
    v16: CudaSlice<u8>,
    mask: CudaSlice<u8>,
    kv_max: CudaSlice<u32>,
    parts: CudaSlice<f32>,
    meta: CudaSlice<f32>,
}

/// The launch plan of one bucket: see [`AttnScratch::plan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttnPlan {
    /// The padded number of keys (a multiple of 256).
    pub total_pad: usize,
    parallel_blocks: usize,
}

impl AttnScratch {
    /// Whether the attention kernels take a model of this shape on this
    /// device: [`crate::decode_attention_supported`].
    pub fn supported(device: &Device, n_head: usize, n_kv: usize, dim: usize) -> bool {
        fattn_device_ok(device) && decode_fattn_supported(n_head, n_kv, dim)
    }

    /// Allocate the buffers for contexts of up to `max_ctx` keys (rounded up
    /// to a multiple of 256).
    pub fn new(
        dev: &CudaDevice,
        n_head: usize,
        n_kv: usize,
        dim: usize,
        max_ctx: usize,
    ) -> Result<Self> {
        let f16 = attn_f16();
        let Some((_, nbatch)) = decode_config(dim, f16) else {
            bail!("owned attention: unsupported head size {dim}");
        };
        if !decode_fattn_supported(n_head, n_kv, dim) || max_ctx == 0 {
            bail!("owned attention: unsupported shape");
        }
        let max_pad = max_ctx.next_multiple_of(FATTN_KV_PAD);
        let kv_bytes = product(&[n_kv, max_pad, dim, 2])?;
        // parallel_blocks never exceeds the number of key tiles
        let max_parallel = (max_pad / nbatch).max(2);
        Ok(AttnScratch {
            n_head,
            n_kv,
            dim,
            max_pad,
            f16,
            k16: dev.alloc_zeros::<u8>(kv_bytes)?,
            v16: dev.alloc_zeros::<u8>(kv_bytes)?,
            mask: dev.alloc_zeros::<u8>(max_pad * 2)?,
            kv_max: dev.alloc_zeros::<u32>(1)?,
            parts: dev.alloc_zeros::<f32>(product(&[n_head, max_parallel, dim])?)?,
            meta: dev.alloc_zeros::<f32>(product(&[n_head, max_parallel, 2])?)?,
        })
    }

    /// The most keys one launch plan can have.
    pub fn max_pad(&self) -> usize {
        self.max_pad
    }

    /// The plan of the bucket of `keys` keys (its `total_pad` is `keys`
    /// rounded up to a multiple of 256).
    pub fn plan(&self, keys: usize) -> Result<AttnPlan> {
        let total_pad = keys.max(1).next_multiple_of(FATTN_KV_PAD);
        if total_pad > self.max_pad {
            bail!("owned attention: {keys} keys is more than the buffers hold");
        }
        let (_, nbatch) = decode_config(self.dim, self.f16).expect("checked in new");
        Ok(AttnPlan {
            total_pad,
            parallel_blocks: decode_parallel_blocks(total_pad / nbatch),
        })
    }

    /// Attention of the one query `q` (`n_head * dim` f32, rotated and
    /// rounded to f16) over the sequence's keys in the pool rows `rows`
    /// (`plan.total_pad` entries: the pool row of each position, the first
    /// `lens[0]` of which count) into `out` (`n_head * dim`), the four
    /// launches of [`crate::decode_attention`] with the bucket's constants.
    /// `lens` is one element: the number of keys, the new one included, at
    /// most `plan.total_pad`.
    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        &mut self,
        dev: &CudaDevice,
        plan: &AttnPlan,
        q: CudaView<f32>,
        k_pool: &Tensor,
        v_pool: &Tensor,
        rows: CudaView<u32>,
        lens: CudaView<u32>,
        scale: f32,
        out: CudaViewMut<f32>,
    ) -> Result<()> {
        let (n_head, n_kv, dim) = (self.n_head, self.n_kv, self.dim);
        let AttnPlan {
            total_pad,
            parallel_blocks,
        } = *plan;
        if total_pad > self.max_pad
            || total_pad % FATTN_KV_PAD != 0
            || rows.len() < total_pad
            || lens.len() != 1
            || q.len() != n_head * dim
            || out.len() != n_head * dim
        {
            bail!("owned attention: the buffers do not fit the plan");
        }
        let (slots, pool_heads, pool_dim) = k_pool.dims3()?;
        if v_pool.dims3()? != (slots, n_kv, dim) || pool_heads != n_kv || pool_dim != dim {
            bail!("owned attention: the pool is not (slots, {n_kv}, {dim})");
        }
        let kv_bytes = product(&[n_kv, total_pad, dim, 2])?;
        let slots_u = to_u32(slots, "pool")?;
        let seqs_u = 1u32;

        // 1: the rows of the pool into padded K, V and the mask
        with_f16(k_pool, |kp| {
            with_f16(v_pool, |vp| {
                launch(
                    dev,
                    &DecodeGather,
                    &mut [
                        Arg::InF16(kp),
                        Arg::InF16(vp),
                        Arg::InU32(rows.slice(0..total_pad)),
                        Arg::InU32(lens.slice(0..1)),
                        Arg::IntoBytes(self.k16.slice_mut(0..kv_bytes)),
                        Arg::IntoBytes(self.v16.slice_mut(0..kv_bytes)),
                        Arg::IntoBytes(self.mask.slice_mut(0..total_pad * 2)),
                        Arg::I32(to_i32(n_kv, "n_kv")?),
                        Arg::I32(to_i32(dim, "dim")?),
                        // `max_len` is the bucket's, not the sequence's: the
                        // kernel clamps to lens[0] itself, and rows is padded
                        Arg::I32(to_i32(total_pad, "max_len")?),
                        Arg::I32(to_i32(total_pad, "max_len")?),
                        Arg::U32(slots_u),
                        Arg::I32(0),
                    ],
                    LaunchConfig {
                        grid_dim: (to_u32(total_pad, "max_len")?, seqs_u, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    },
                )?;
                Ok(())
            })
        })?;

        // 2: how far each sequence's keys reach
        launch(
            dev,
            &DecodeKvMax,
            &mut [
                Arg::InBytes(self.mask.slice(0..total_pad * 2)),
                Arg::IntoU32(self.kv_max.slice_mut(0..1)),
                Arg::I32(to_i32(total_pad / FATTN_KV_PAD, "max_len")?),
                Arg::I64(i64::try_from(total_pad / 2).map_err(|_| too_large())?),
                Arg::I64(i64::try_from(total_pad / 2).map_err(|_| too_large())?),
            ],
            LaunchConfig {
                grid_dim: (1, seqs_u, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            },
        )?;

        // 3: llama.cpp's tile kernel over the key tiles
        let tiles_z = to_u32(n_head / super::FATTN_COLS2, "n_head")?;
        let mut args = vec![
            Arg::InF32(q),
            Arg::InBytes(self.k16.slice(0..kv_bytes)),
            Arg::InBytes(self.v16.slice(0..kv_bytes)),
            Arg::InBytes(self.mask.slice(0..total_pad * 2)),
            Arg::Null,
            Arg::InU32(self.kv_max.slice(0..1)),
            Arg::Null,
            Arg::IntoF32(
                self.parts
                    .slice_mut(0..product(&[n_head, parallel_blocks, dim])?),
            ),
            Arg::IntoF32(
                self.meta
                    .slice_mut(0..product(&[n_head, parallel_blocks, 2])?),
            ),
        ];
        let (warps, _) = decode_config(dim, self.f16).expect("checked in new");
        args.extend(decode_tile_scalars(scale, dim, n_head, n_kv, 1, total_pad)?);
        launch(
            dev,
            &DecodeTile { dim, f16: self.f16 },
            &mut args,
            LaunchConfig {
                grid_dim: (1, to_u32(parallel_blocks, "max_len")?, tiles_z),
                block_dim: (32, warps as u32, 1),
                shared_mem_bytes: 0,
            },
        )?;
        drop(args);

        // 4: combine the parts of each head
        launch(
            dev,
            &DecodeCombine { dim },
            &mut [
                Arg::InF32(
                    self.parts
                        .slice(0..product(&[n_head, parallel_blocks, dim])?),
                ),
                Arg::InF32(self.meta.slice(0..product(&[n_head, parallel_blocks, 2])?)),
                Arg::IntoF32(out),
                Arg::I32(to_i32(parallel_blocks, "max_len")?),
            ],
            LaunchConfig {
                grid_dim: (1, to_u32(n_head, "n_head")?, seqs_u),
                block_dim: (dim as u32, 1, 1),
                shared_mem_bytes: to_u32(parallel_blocks * 8, "max_len")?,
            },
        )?;
        Ok(())
    }
}

fn too_large() -> candle_core::Error {
    candle_core::Error::msg("owned attention: the context is too large")
}

// ---- the experts -----------------------------------------------------------------------------

/// What one token's mixture of experts works in.
pub struct MoeScratch {
    width: usize,
    ff: usize,
    n_exp: usize,
    k: usize,
    logits: CudaSlice<f32>,
    ids: CudaSlice<u32>,
    weights: CudaSlice<f32>,
    xq: CudaSlice<u8>,
    act: CudaSlice<f32>,
    actq: CudaSlice<u8>,
}

impl MoeScratch {
    pub fn new(
        dev: &CudaDevice,
        width: usize,
        ff: usize,
        n_exp: usize,
        k: usize,
    ) -> Result<MoeScratch> {
        Ok(MoeScratch {
            width,
            ff,
            n_exp,
            k,
            logits: dev.alloc_zeros(n_exp)?,
            ids: dev.alloc_zeros(k)?,
            weights: dev.alloc_zeros(k)?,
            xq: dev.alloc_zeros(width / Q8_1_BLOCK * Q8_1_BLOCK_BYTES)?,
            act: dev.alloc_zeros(k * ff)?,
            actq: dev.alloc_zeros(k * ff / Q8_1_BLOCK * Q8_1_BLOCK_BYTES)?,
        })
    }

    /// Whether the kernels take these experts for this layer.
    #[allow(clippy::too_many_arguments)]
    pub fn supported(
        width: usize,
        ff: usize,
        n_exp: usize,
        k: usize,
        router: &Tensor,
        gate: &QTensor,
        up: &QTensor,
        down: &QTensor,
    ) -> bool {
        let (Some(g), Some(d)) = (moe_quant(gate.dtype()), moe_quant(down.dtype())) else {
            return false;
        };
        router.dtype() == DType::F32
            && router.is_contiguous()
            && router.dims() == [n_exp, width]
            && gate.dtype() == up.dtype()
            && gate.shape().dims() == [n_exp, ff, width]
            && up.shape().dims() == [n_exp, ff, width]
            && down.shape().dims() == [n_exp, width, ff]
            && width.is_multiple_of(g.block)
            && ff.is_multiple_of(d.block)
            && width.is_multiple_of(Q8_1_BLOCK)
            && ff.is_multiple_of(Q8_1_BLOCK)
            && (1..=super::ROUTING_MAX_K.min(n_exp)).contains(&k)
            && n_exp <= super::ROUTING_MAX_EXPERTS
    }

    /// `out` = the routed mixture of experts for the one row `x`: the
    /// router's matrix-vector product, the top-k softmax, and the four
    /// launches of [`crate::moe_ffn`], written into the scratch and `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        dev: &CudaDevice,
        x: CudaView<f32>,
        router: &Tensor,
        gate: &QTensor,
        up: &QTensor,
        down: &QTensor,
        out: CudaViewMut<f32>,
    ) -> Result<()> {
        let (width, ff, n_exp, k) = (self.width, self.ff, self.n_exp, self.k);
        if !Self::supported(width, ff, n_exp, k, router, gate, up, down)
            || x.len() != width
            || out.len() != width
        {
            bail!("owned moe: unsupported shapes");
        }
        let (gq, dq): (MoeQuant, MoeQuant) = (
            moe_quant(gate.dtype()).expect("checked"),
            moe_quant(down.dtype()).expect("checked"),
        );
        let (k_i, n_exp_i, ff_i, width_i) = (
            to_i32(k, "k")?,
            to_i32(n_exp, "experts")?,
            to_i32(ff, "ff")?,
            to_i32(width, "width")?,
        );
        let quant_cfg = |cols: usize| -> Result<LaunchConfig> {
            Ok(LaunchConfig {
                grid_dim: (to_u32(cols.div_ceil(256), "cols")?, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        };
        let warp_rows = |rows: usize, y: u32| -> Result<LaunchConfig> {
            Ok(LaunchConfig {
                grid_dim: (to_u32(rows.div_ceil(4), "rows")?, y, 1),
                block_dim: (32, 4, 1),
                shared_mem_bytes: 0,
            })
        };

        // the router: logits, then the picks and their weights
        with_f32(router, |w| {
            launch(
                dev,
                &MatvecF32,
                &mut [
                    Arg::InF32(w),
                    Arg::InF32(x.slice(0..width)),
                    Arg::IntoF32(self.logits.slice_mut(0..n_exp)),
                    Arg::I32(n_exp_i),
                    Arg::I32(width_i),
                ],
                LaunchConfig {
                    grid_dim: (to_u32(n_exp.div_ceil(4), "experts")?, 1, 1),
                    block_dim: (32, 4, 1),
                    shared_mem_bytes: 0,
                },
            )?;
            Ok(())
        })?;
        launch(
            dev,
            &TopkSoftmax,
            &mut [
                Arg::InF32(self.logits.slice(0..n_exp)),
                Arg::IntoU32(self.ids.slice_mut(0..k)),
                Arg::IntoF32(self.weights.slice_mut(0..k)),
                Arg::I32(1),
                Arg::I32(n_exp_i),
                Arg::I32(k_i),
                Arg::I32(1),
            ],
            LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            },
        )?;
        // the experts
        launch(
            dev,
            &Quantize,
            &mut [
                Arg::InF32(x),
                Arg::IntoBytes(self.xq.slice_mut(..)),
                Arg::I32(width_i),
            ],
            quant_cfg(width)?,
        )?;
        launch(
            dev,
            &GateUp(gq),
            &mut [
                Arg::InWeights(gate),
                Arg::InWeights(up),
                Arg::InBytes(self.xq.slice(..)),
                Arg::InU32(self.ids.slice(..)),
                Arg::IntoF32(self.act.slice_mut(..)),
                Arg::I32(k_i),
                Arg::I32(n_exp_i),
                Arg::I32(ff_i),
                Arg::I32(width_i),
            ],
            warp_rows(ff, to_u32(k, "k")?)?,
        )?;
        launch(
            dev,
            &Quantize,
            &mut [
                Arg::InF32(self.act.slice(..)),
                Arg::IntoBytes(self.actq.slice_mut(..)),
                Arg::I32(ff_i),
            ],
            LaunchConfig {
                grid_dim: (to_u32(ff.div_ceil(256), "ff")?, to_u32(k, "k")?, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            },
        )?;
        launch(
            dev,
            &Down(dq),
            &mut [
                Arg::InWeights(down),
                Arg::InBytes(self.actq.slice(..)),
                Arg::InU32(self.ids.slice(..)),
                Arg::InF32(self.weights.slice(..)),
                Arg::IntoF32(out),
                Arg::I32(k_i),
                Arg::I32(n_exp_i),
                Arg::I32(width_i),
                Arg::I32(ff_i),
            ],
            warp_rows(width, 1)?,
        )?;
        Ok(())
    }
}

// ---- graphs -------------------------------------------------------------------------------------

/// A recorded sequence of launches that replays with one call.
pub struct Graph(CudaGraph);

// SAFETY: a CUDA graph has no thread affinity; what the driver forbids is
// using one graph object from two threads at the same time. `Graph` is a
// `CudaGraph`, which holds `Arc`s to its stream and context (they outlive
// it, and are themselves `Send + Sync`), and has no interior mutability.
// The executor keeps every graph behind its state `Mutex` (and the model's
// device gate, held exclusive), so one is used by one thread at a time and
// never shared: it is `Send`, and deliberately not `Sync`. `launch` binds
// the context to the calling thread first (cudarc does that in each call).
// cudarc's `Drop` does not bind a context: it calls `cuGraphExecDestroy`
// and `cuGraphDestroy`, which take no context, from whichever thread drops.
unsafe impl Send for Graph {}

/// Ends a stream capture that is still open when dropped (a panic in the
/// closure being recorded), discarding what was recorded: a stream left in
/// capture mode rejects every other call on it.
struct EndCapture<'a> {
    stream: &'a std::sync::Arc<candle_core::cuda::cudarc::driver::CudaStream>,
    armed: bool,
}

impl Drop for EndCapture<'_> {
    fn drop(&mut self) {
        if self.armed {
            drop(self.stream.end_capture(CUgraphInstantiate_flags(0)));
        }
    }
}

/// Record what `f` launches on `dev`'s stream into a graph. The launches
/// are not run. `f` must only queue work on the stream (kernel launches of
/// this module); no allocation, no copy to or from pageable host memory, no
/// synchronization. On an error, or a panic, the capture is ended and
/// nothing is kept.
///
/// Capture is thread-local, but it records everything that is queued on the
/// stream, from any thread, while it is open: the caller must keep every
/// other user of the stream out for the duration.
pub fn capture(dev: &CudaDevice, f: impl FnOnce() -> Result<()>) -> Result<Graph> {
    let stream = dev.cuda_stream();
    stream
        .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        .w()?;
    let mut guard = EndCapture {
        stream: &stream,
        armed: true,
    };
    let ran = f();
    // always end it, or the stream stays in capture mode
    guard.armed = false;
    let graph = stream.end_capture(CUgraphInstantiate_flags(0)).w();
    ran?;
    match graph? {
        Some(g) => Ok(Graph(g)),
        None => bail!("capturing a graph: nothing was recorded"),
    }
}

impl Graph {
    /// Queue the recorded launches on the stream they were recorded on.
    pub fn launch(&self) -> Result<()> {
        self.0.launch().w()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::launch::tests::assert_signature as check;

    /// Every kernel of this module agrees with its PTX. Needs no GPU.
    #[test]
    fn params_match_the_ptx_signatures() {
        check(&Add);
        check(&MatvecF32);
        check(&QkvStore);
        check(&RmsNorm);
        check(&Rope);
        check(&QuantizeQ81);
        for dt in [
            GgmlDType::Q8_0,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
        ] {
            for n in 1..=MMVQ_MAX_COLS {
                check(&MatvecQ {
                    ty: mmvq(dt).unwrap(),
                    n,
                });
            }
        }
    }

    #[test]
    fn q8_1_buffers_are_padded_like_candles() {
        // 2048 columns: already a multiple of 512
        assert_eq!(q8_1_bytes(2048), 2048 / 32 * 36);
        // 768 columns pad to 1024
        assert_eq!(q8_1_bytes(768), 1024 / 32 * 36);
    }

    /// Several rows of activations in one call give, bit for bit, what each
    /// gives alone: every weight type, 1 to 9 rows, an even and an odd number
    /// of weight rows, and widths with and without q8_1 padding.
    #[test]
    fn a_batched_matvec_gives_the_bits_of_one_row_at_a_time() {
        use candle_core::quantized::QMatMul;
        let _gpu = crate::gpu_test_lock();
        let Some(dev) = gpu() else { return };
        let device = Device::Cuda(dev.clone());
        // other magnitudes in every row, so each has its own q8_1 scale
        let values = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    let v = ((i * 7919 + seed * 104_729) % 100_003) as f32 / 50_001.0 - 1.0;
                    v * (1 + (i / 97 + seed) % 13) as f32
                })
                .collect()
        };
        let bits = |t: Tensor| -> Vec<u32> {
            let v = t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            v.into_iter().map(f32::to_bits).collect()
        };
        let types = [
            Some(GgmlDType::Q8_0),
            Some(GgmlDType::Q4K),
            Some(GgmlDType::Q5K),
            Some(GgmlDType::Q6K),
            None, // f32
        ];
        for dtype in types {
            for (rows, cols) in [(64usize, 256usize), (63, 768), (2050, 2048)] {
                let m = Tensor::from_vec(values(rows * cols, 1), (rows, cols), &device).unwrap();
                let w = match dtype {
                    Some(t) => QMatMul::from_qtensor(QTensor::quantize(&m, t).unwrap()).unwrap(),
                    None => QMatMul::Tensor(m),
                };
                for n in 1..=9usize {
                    let x = Tensor::from_vec(values(n * cols, 2), (n, cols), &device).unwrap();
                    let run = |x: &Tensor| {
                        let y = crate::qwen4::matvec(&w, x).unwrap();
                        bits(y.expect("the kernels take it"))
                    };
                    let together = run(&x);
                    for r in 0..n {
                        let alone = run(&x.narrow(0, r, 1).unwrap().contiguous().unwrap());
                        assert_eq!(
                            together[r * rows..(r + 1) * rows],
                            alone[..],
                            "{dtype:?} {rows}x{cols}: row {r} of {n}"
                        );
                    }
                }
            }
        }
    }

    fn gpu() -> Option<CudaDevice> {
        match Device::new_cuda(0) {
            Ok(Device::Cuda(d)) => Some(d),
            _ => {
                eprintln!("no CUDA device: skipped");
                None
            }
        }
    }

    fn noise(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 37 + seed * 11) % 101) as f32 - 50.0) / 25.0)
            .collect()
    }

    /// A graph of two launches replays with whatever its input buffers hold
    /// at the time: capture once, change the input, launch again.
    #[test]
    fn a_captured_graph_replays_with_new_inputs() {
        let _gpu = crate::gpu_test_lock();
        let Some(dev) = gpu() else { return };
        let n = 1000;
        let mut a = dev.alloc_zeros::<f32>(n).unwrap();
        let mut b = dev.alloc_zeros::<f32>(n).unwrap();
        let mut mid = dev.alloc_zeros::<f32>(n).unwrap();
        let mut out = dev.alloc_zeros::<f32>(n).unwrap();
        // eager first, as the executor does (loads the module)
        let mut step = || -> Result<()> {
            add(&dev, a.as_view(), b.as_view(), mid.as_view_mut())?;
            add(&dev, mid.as_view(), a.as_view(), out.as_view_mut())
        };
        step().unwrap();
        let graph = capture(&dev, &mut step).unwrap();
        for round in 0..3usize {
            let (x, y) = (noise(n, round), noise(n, round + 7));
            dev.memcpy_htod(&x, &mut a).unwrap();
            dev.memcpy_htod(&y, &mut b).unwrap();
            graph.launch().unwrap();
            let got = dev.clone_dtoh(&out).unwrap();
            for i in 0..n {
                assert_eq!(got[i], (x[i] + y[i]) + x[i], "round {round}, element {i}");
            }
        }
    }

    /// The norm, rotation, quantize and matvec launches give what candle's
    /// ops give for the same row.
    #[test]
    fn the_launches_agree_with_candle_ops() {
        use candle_core::Module;
        use candle_core::quantized::QMatMul;
        let _gpu = crate::gpu_test_lock();
        let Some(dev) = gpu() else { return };
        let device = Device::Cuda(dev.clone());
        let (rows, cols) = (64usize, 512usize);
        let x = Tensor::from_vec(noise(cols, 1), (1, cols), &device).unwrap();
        let w = Tensor::from_vec(noise(cols, 2), cols, &device).unwrap();

        // rms norm
        let mut out = dev.alloc_zeros::<f32>(cols).unwrap();
        with_f32(&x, |xv| {
            rms_norm(&dev, xv, &w, out.as_view_mut(), 1, cols, 1e-6)
        })
        .unwrap();
        let (xs, ws) = (noise(cols, 1), noise(cols, 2));
        let mean = xs.iter().map(|v| v * v).sum::<f32>() / cols as f32;
        let scale = 1.0 / (mean + 1e-6).sqrt();
        let got = dev.clone_dtoh(&out).unwrap();
        for i in 0..cols {
            let want = xs[i] * scale * ws[i];
            assert!(
                (got[i] - want).abs() <= 1e-5 * (1.0 + want.abs()),
                "norm {i}"
            );
        }

        // rope on 4 heads of 128 (halves paired)
        let (heads, d) = (4usize, 128usize);
        let vs = noise(heads * d, 3);
        let v = Tensor::from_vec(vs.clone(), (1, heads, 1, d), &device).unwrap();
        let (cs, sn) = (noise(d / 2, 4), noise(d / 2, 5));
        let cos = Tensor::from_vec(cs.clone(), (1, d / 2), &device).unwrap();
        let sin = Tensor::from_vec(sn.clone(), (1, d / 2), &device).unwrap();
        let mut out = dev.alloc_zeros::<f32>(heads * d).unwrap();
        with_f32(&v, |vv| {
            with_f32(&cos, |c| {
                with_f32(&sin, |s| rope(&dev, vv, c, s, out.as_view_mut(), heads, d))
            })
        })
        .unwrap();
        let got = dev.clone_dtoh(&out).unwrap();
        for h in 0..heads {
            for i in 0..d / 2 {
                let (a, b) = (vs[h * d + i], vs[h * d + i + d / 2]);
                // The GPU may fuse the multiply-add (FMA), so allow a few ulps
                // against the host's separate multiply and add.
                let close = |got: f32, want: f32| (got - want).abs() <= 1e-6 * (1.0 + want.abs());
                let (lo, hi) = (got[h * d + i], got[h * d + i + d / 2]);
                assert!(close(lo, a * cs[i] - b * sn[i]), "rope {h} {i}: {lo}");
                assert!(close(hi, a * sn[i] + b * cs[i]), "rope {h} {i}: {hi}");
            }
        }

        // quantized matvec (the activations are rounded to q8_1 either way)
        for dtype in [GgmlDType::Q8_0, GgmlDType::Q4K, GgmlDType::Q6K] {
            let m = Tensor::from_vec(noise(rows * cols, 6), (rows, cols), &device).unwrap();
            let q = QTensor::quantize(&m, dtype).unwrap();
            let mut xq = dev.alloc_zeros::<u8>(q8_1_bytes(cols)).unwrap();
            let mut got = dev.alloc_zeros::<f32>(rows).unwrap();
            with_f32(&x, |xv| quantize_q8_1(&dev, xv, xq.as_view_mut(), cols)).unwrap();
            matvec_q8_1(&dev, &q, xq.as_view(), got.as_view_mut(), rows, cols).unwrap();
            let want = QMatMul::from_qtensor(q)
                .unwrap()
                .forward(&x)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let got = dev.clone_dtoh(&got).unwrap();
            for (g, w) in got.iter().zip(&want) {
                assert!(
                    (g - w).abs() <= 1e-2 * (1.0 + w.abs()),
                    "{dtype:?}: {g} vs {w}"
                );
            }
        }
    }
}
