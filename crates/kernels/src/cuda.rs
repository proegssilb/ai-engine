//! Launching the kernels in `cuda/`. The launching itself is in
//! [`crate::launch`]; what is here is each kernel's description (an
//! `unsafe impl` of [`Kernel`], the only `unsafe` in this file) and the safe
//! functions that check shapes, collect buffers and call [`launch`].

#![allow(unsafe_code)]

use crate::launch::{
    Arg, Kernel, Ty, block, divisor, grid, int, launch, max_blocks_per_sm, multiprocessor_count,
    product, take,
};
use candle_core::backend::BackendStorage;
use candle_core::cuda::CudaDevice;
use candle_core::cuda::cudarc::driver::LaunchConfig;
use candle_core::op::BackpropOp;
use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{CudaStorage, DType, Device, Result, Storage, Tensor, bail};

mod ptx {
    include!(concat!(env!("OUT_DIR"), "/ptx.rs"));
}

pub mod owned;

/// Error unless `ok`; the message names the kernel and what was wrong.
fn require(ok: bool, what: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        bail!("kernel launch: {what}")
    }
}

// ---- routing -------------------------------------------------------------

/// `cuda/routing.cu` keeps up to 8 experts per lane of a 32-lane warp.
pub(crate) const ROUTING_MAX_EXPERTS: usize = 256;
/// ... and lane j keeps the j-th pick.
pub(crate) const ROUTING_MAX_K: usize = 32;

/// `topk_softmax_f32(logits, ids, weights, n_tok, n_exp, k, normalize)`.
struct TopkSoftmax;

// SAFETY: `cuda/routing.cu`, `topk_softmax_f32`. One warp per token (warp =
// global thread index / 32, taken from `threadIdx.x` and `blockIdx.x`
// only, hence the 1-D grid and block below) and warps >= n_tok return
// before touching anything, so it reads row `warp` of `logits` only for
// warp < n_tok and e < n_exp (n_tok * n_exp elements), and lane j < k
// writes element warp * k + j of `ids` and `weights` (n_tok * k elements).
// The per-lane arrays hold 8 experts per lane, which is why n_exp <= 256
// and k <= 32 are checked; with a grid of at least n_tok warps, every
// warp < n_tok writes all of its k elements, i.e. every element of the
// outputs. Whole warps take part in the shuffles because the block size is
// a multiple of 32.
unsafe impl Kernel for TopkSoftmax {
    const MODULE: &'static str = "aie_routing";
    const PTX: &'static str = ptx::ROUTING;
    const PARAMS: &'static [Ty] = &[
        Ty::F32In,
        Ty::U32Out,
        Ty::F32Out,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::I32,
    ];

    fn entry(&self) -> String {
        "topk_softmax_f32".into()
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (n_tok, n_exp, k) = (int(args, 3)?, int(args, 4)?, int(args, 5)?);
        let [gx, gy, gz] = grid(cfg);
        let [bx, by, bz] = block(cfg);
        require(
            (1..=ROUTING_MAX_EXPERTS).contains(&n_exp)
                && (1..=ROUTING_MAX_K.min(n_exp)).contains(&k),
            "topk_softmax: n_exp or k out of range",
        )?;
        require(
            bx % 32 == 0 && bx > 0 && by == 1 && bz == 1 && gy == 1 && gz == 1,
            "topk_softmax: needs a 1-D grid of 1-D blocks of whole warps",
        )?;
        require(
            product(&[gx, bx])? / 32 >= n_tok,
            "topk_softmax: grid has fewer warps than tokens",
        )?;
        let out = product(&[n_tok, k])?;
        Ok(vec![product(&[n_tok, n_exp])?, out, out])
    }
}

/// `topk_softmax_f32`: see `cuda/routing.cu`. The caller has checked the
/// dtype, the device and the limits above; they are checked again by
/// `TopkSoftmax::extents`.
pub(crate) fn topk_softmax(logits: &Tensor, k: usize, normalize: bool) -> Result<(Tensor, Tensor)> {
    let (n_tok, n_exp) = logits.dims2()?;
    if logits.dtype() != DType::F32
        || n_exp == 0
        || n_exp > ROUTING_MAX_EXPERTS
        || k == 0
        || k > ROUTING_MAX_K
        || k > n_exp
    {
        bail!(
            "topk_softmax kernel: unsupported {:?} [{n_tok}, {n_exp}], k = {k}",
            logits.dtype()
        );
    }
    let out_len = n_tok
        .checked_mul(k)
        .ok_or_else(|| candle_core::Error::msg("topk_softmax: output size overflows"))?;
    // whole warps per token, 4 warps per block
    let blocks = n_tok.div_ceil(4);
    let (Ok(n_tok_i), Ok(blocks)) = (i32::try_from(n_tok), u32::try_from(blocks)) else {
        bail!("topk_softmax kernel: {n_tok} tokens is too many");
    };
    if n_tok == 0 {
        let dev = logits.device();
        return Ok((
            Tensor::zeros((0, k), DType::U32, dev)?,
            Tensor::zeros((0, k), DType::F32, dev)?,
        ));
    }

    // row-major [n_tok, n_exp] from the start of a buffer we can point at
    let logits = logits.contiguous()?;
    let (storage, layout) = logits.storage_and_layout();
    let Storage::Cuda(cuda) = &*storage else {
        bail!("topk_softmax kernel: the logits are not on a CUDA device");
    };
    let dev: CudaDevice = cuda.device().clone();
    let src = cuda.as_cuda_slice::<f32>()?;
    let src = src.slice(layout.start_offset()..layout.start_offset() + n_tok * n_exp);

    let cfg = LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut args = [
        Arg::InF32(src),
        Arg::OutU32(out_len),
        Arg::OutF32(out_len),
        Arg::I32(n_tok_i),
        Arg::I32(n_exp as i32),
        Arg::I32(k as i32),
        Arg::I32(i32::from(normalize)),
    ];
    let [ids, weights] = take(launch(&dev, &TopkSoftmax, &mut args, cfg)?)?;
    drop(storage);

    let wrap = |s: CudaStorage| {
        Tensor::from_storage(Storage::Cuda(s), (n_tok, k), BackpropOp::none(), false)
    };
    Ok((
        wrap(CudaStorage::wrap_cuda_slice(ids.into_u32()?, dev.clone())),
        wrap(CudaStorage::wrap_cuda_slice(weights.into_f32()?, dev)),
    ))
}

// ---- moe_ffn -------------------------------------------------------------

/// Bytes of one q8_1 block (`half2` scale and sum, 32 `int8`; `gguf.cuh`
/// asserts the size).
const Q8_1_BLOCK_BYTES: usize = 36;
/// Elements per q8_1 block.
const Q8_1_BLOCK: usize = 32;

/// A weight type `cuda/moe_ffn.cu` has kernels for.
#[derive(Clone, Copy)]
struct MoeQuant {
    /// The suffix of the kernels' names.
    suffix: &'static str,
    /// Elements per block.
    block: usize,
    /// Bytes per block (`gguf.cuh` asserts the sizes of its structs).
    bytes: usize,
}

fn moe_quant(dtype: GgmlDType) -> Option<MoeQuant> {
    let (suffix, block, bytes) = match dtype {
        GgmlDType::Q8_0 => ("q8_0", 32, 34),
        GgmlDType::Q4K => ("q4k", 256, 144),
        GgmlDType::Q5K => ("q5k", 256, 176),
        GgmlDType::Q6K => ("q6k", 256, 210),
        _ => return None,
    };
    // the layout candle's tensors are in must be the one the kernels read
    (dtype.block_size() == block && dtype.type_size() == bytes).then_some(MoeQuant {
        suffix,
        block,
        bytes,
    })
}

/// `aie_quantize_q8_1(x, y, cols)`: rows of f32 to rows of q8_1 blocks.
struct Quantize;

// SAFETY: `cuda/moe_ffn.cu`, `aie_quantize_q8_1`. The grid is
// (ceil(cols / 256), rows) of 256-thread blocks (1-D, checked below).
// Thread ix < cols of row `blockIdx.y` reads x[row * cols + ix], inside
// rows * cols floats (threads past cols return). It writes q8_1 block
// row * (cols / 32) + ix / 32, inside rows * (cols / 32) blocks of 36
// bytes, and cols is a multiple of 32 (checked), so whole warps return
// together and the warp reductions are sound. The grid covers every ix <
// cols (checked), so every block is written: all 32 `qs` bytes by its 32
// threads and the scale and sum by thread ix % 32 == 0.
unsafe impl Kernel for Quantize {
    const MODULE: &'static str = "aie_moe_ffn";
    const PTX: &'static str = ptx::MOE_FFN;
    const PARAMS: &'static [Ty] = &[Ty::F32In, Ty::BytesOut, Ty::I32];

    fn entry(&self) -> String {
        "aie_quantize_q8_1".into()
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let cols = int(args, 2)?;
        let [gx, rows, gz] = grid(cfg);
        require(
            block(cfg) == [256, 1, 1] && gz == 1,
            "quantize: needs 256-thread blocks",
        )?;
        require(
            cols % Q8_1_BLOCK == 0 && gx == cols.div_ceil(256),
            "quantize: cols must be a multiple of 32 and the grid exactly ceil(cols / 256) wide",
        )?;
        // the kernel computes blockIdx.x * blockDim.x in 32-bit int
        require(
            product(&[gx, 256])? <= i32::MAX as usize,
            "quantize: the grid is too wide",
        )?;
        Ok(vec![
            product(&[rows, cols])?,
            product(&[rows, cols / Q8_1_BLOCK, Q8_1_BLOCK_BYTES])?,
        ])
    }
}

/// `aie_moe_gate_up_*(gate, up, xq, ids, act, k, n_exp, ff, width)`.
struct GateUp(MoeQuant);

// SAFETY: `cuda/moe_ffn.cu`, `gate_up` (`aie_moe_gate_up_*`). The grid is
// (ceil(ff / 4), pairs) of (32, 4) blocks (checked): block y is the pair p,
// and warp (threadIdx.y) of block x takes output row blockIdx.x * 4 +
// threadIdx.y, returning if row >= ff (a whole warp at once). Reads: ids[p],
// p < pairs; for an id e < n_exp (the kernel skips others and writes 0) the
// row's width / block blocks of expert e of gate and up, inside the
// n_exp * ff * (width / block) blocks of the weight type's size (the first
// two extents, as the CUDA structs have the sizes given in `moe_quant`);
// and the q8_1 row of token p / k, token <= (pairs - 1) / k, inside the
// third extent (width % block == 0 and block is a multiple of 32, so
// width / 32 whole q8_1 blocks). It writes act[p * ff + row] for every row
// < ff (every row exists since the grid covers ff; the skipped-expert path
// writes 0), for every p < pairs: all of `act`.
unsafe impl Kernel for GateUp {
    const MODULE: &'static str = "aie_moe_ffn";
    const PTX: &'static str = ptx::MOE_FFN;
    const PARAMS: &'static [Ty] = &[
        Ty::BytesIn,
        Ty::BytesIn,
        Ty::BytesIn,
        Ty::U32In,
        Ty::F32Out,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::I32,
    ];

    fn entry(&self) -> String {
        format!("aie_moe_gate_up_{}", self.0.suffix)
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (k, n_exp, ff, width) = (int(args, 5)?, int(args, 6)?, int(args, 7)?, int(args, 8)?);
        let [gx, pairs, gz] = grid(cfg);
        require(
            block(cfg) == [32, 4, 1] && gz == 1,
            "gate_up: needs (32, 4) blocks",
        )?;
        require(
            k > 0 && width % self.0.block == 0 && gx == ff.div_ceil(4),
            "gate_up: k, width or the grid is wrong",
        )?;
        // the kernel computes blockIdx.x * blockDim.y in 32-bit int
        require(
            product(&[gx, 4])? <= i32::MAX as usize,
            "gate_up: the grid is too wide",
        )?;
        let weights = product(&[n_exp, ff, width / self.0.block, self.0.bytes])?;
        let tokens = if pairs == 0 { 0 } else { (pairs - 1) / k + 1 };
        Ok(vec![
            weights,
            weights,
            product(&[tokens, width / Q8_1_BLOCK, Q8_1_BLOCK_BYTES])?,
            pairs,
            product(&[pairs, ff])?,
        ])
    }
}

/// `aie_moe_down_*(down, actq, ids, weights, out, k, n_exp, width, ff)`.
struct Down(MoeQuant);

// SAFETY: `cuda/moe_ffn.cu`, `down_sum` (`aie_moe_down_*`). The grid is
// (ceil(width / 4), tokens) of (32, 4) blocks (checked): block y is the
// token t, and each warp takes output row blockIdx.x * 4 + threadIdx.y,
// returning if row >= width (a whole warp at once). With pairs = tokens * k
// it reads ids[p] and weights[p] for p = t * k + j < pairs; actq row p, the
// ff / 32 q8_1 blocks inside the second extent; and for an id e < n_exp
// (others are skipped) the row's ff / block blocks of expert e of `down`,
// inside the first extent. It writes out[t * width + row] for every t <
// tokens and row < width (the grid covers width, checked): all of `out`.
unsafe impl Kernel for Down {
    const MODULE: &'static str = "aie_moe_ffn";
    const PTX: &'static str = ptx::MOE_FFN;
    const PARAMS: &'static [Ty] = &[
        Ty::BytesIn,
        Ty::BytesIn,
        Ty::U32In,
        Ty::F32In,
        Ty::F32Out,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::I32,
    ];

    fn entry(&self) -> String {
        format!("aie_moe_down_{}", self.0.suffix)
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (k, n_exp, width, ff) = (int(args, 5)?, int(args, 6)?, int(args, 7)?, int(args, 8)?);
        let [gx, tokens, gz] = grid(cfg);
        require(
            block(cfg) == [32, 4, 1] && gz == 1,
            "down: needs (32, 4) blocks",
        )?;
        require(
            ff % self.0.block == 0 && gx == width.div_ceil(4),
            "down: ff or the grid is wrong",
        )?;
        // the kernel computes blockIdx.x * blockDim.y in 32-bit int
        require(
            product(&[gx, 4])? <= i32::MAX as usize,
            "down: the grid is too wide",
        )?;
        let pairs = product(&[tokens, k])?;
        Ok(vec![
            product(&[n_exp, width, ff / self.0.block, self.0.bytes])?,
            product(&[pairs, ff / Q8_1_BLOCK, Q8_1_BLOCK_BYTES])?,
            pairs,
            pairs,
            product(&[tokens, width])?,
        ])
    }
}

/// Whether `cuda/moe_ffn.cu` takes these shapes and types, whatever the
/// number of tokens; `None` when it doesn't.
fn moe_shapes_supported(
    xs: &Tensor,
    ids: &Tensor,
    gate: &QTensor,
    up: &QTensor,
    down: &QTensor,
) -> Option<()> {
    let (_, width) = xs.dims2().ok()?;
    let (n_exp, ff, w1) = gate.shape().dims3().ok()?;
    let ok = xs.device().is_cuda()
        && xs.dtype() == DType::F32
        && ids.dtype() == DType::U32
        && ids.device().same_device(xs.device())
        && gate.dtype() == up.dtype()
        && gate.shape() == up.shape()
        && down.shape().dims3().ok()? == (n_exp, width, ff)
        && w1 == width
        && [gate.device(), up.device(), down.device()]
            .iter()
            .all(|d| d.same_device(xs.device()));
    let (tokens, k) = ids.dims2().ok()?;
    let x_tokens = xs.dims2().ok()?.0;
    let gq = moe_quant(gate.dtype())?.block;
    let dq = moe_quant(down.dtype())?.block;
    (ok && k > 0
        && tokens == x_tokens
        && n_exp > 0
        && width > 0
        && ff > 0
        && width % gq == 0
        && ff % dq == 0)
        .then_some(())
}

/// Whether `moe_ffn` takes these (see [`crate::moe_ffn`]); `None` when it
/// doesn't.
pub(crate) fn moe_ffn_supported(
    xs: &Tensor,
    ids: &Tensor,
    gate: &QTensor,
    up: &QTensor,
    down: &QTensor,
) -> Option<()> {
    moe_shapes_supported(xs, ids, gate, up, down)?;
    // one launch's grid takes at most 65535 (token, expert) pairs
    let (tokens, k) = ids.dims2().ok()?;
    tokens
        .checked_mul(k)
        .is_some_and(|p| p <= 65_535)
        .then_some(())
}

fn int32(n: usize, what: &str) -> Result<i32> {
    i32::try_from(n)
        .map_err(|_| candle_core::Error::msg(format!("moe_ffn: {what} = {n} is too large")))
}

/// `cuda/moe_ffn.cu`, steps 1 to 4. `moe_ffn_supported` has said yes.
pub(crate) fn moe_ffn(
    xs: &Tensor,
    ids: &Tensor,
    weights: &Tensor,
    gate: &QTensor,
    up: &QTensor,
    down: &QTensor,
) -> Result<Tensor> {
    if moe_ffn_supported(xs, ids, gate, up, down).is_none() {
        bail!("moe_ffn kernel: unsupported inputs");
    }
    let (tokens, width) = xs.dims2()?;
    let (n_exp, ff, _) = gate.shape().dims3()?;
    let (t2, k) = ids.dims2()?;
    if t2 != tokens
        || weights.dims2()? != (tokens, k)
        || weights.dtype() != DType::F32
        || !weights.device().same_device(xs.device())
        || k == 0
    {
        bail!("moe_ffn kernel: ids/weights must be [{tokens}, k] u32/f32 on the same device");
    }
    if tokens == 0 {
        return Tensor::zeros((0, width), DType::F32, xs.device());
    }
    let gate_q = moe_quant(gate.dtype()).expect("checked above");
    let down_q = moe_quant(down.dtype()).expect("checked above");
    let pairs = tokens
        .checked_mul(k)
        .ok_or_else(|| candle_core::Error::msg("moe_ffn: pairs overflow"))?;
    let (k_i, n_exp_i, ff_i, width_i) = (
        int32(k, "k")?,
        int32(n_exp, "experts")?,
        int32(ff, "ff")?,
        int32(width, "width")?,
    );
    let (tokens_u, pairs_u) = (
        u32::try_from(tokens).map_err(|_| candle_core::Error::msg("moe_ffn: too many tokens"))?,
        u32::try_from(pairs).map_err(|_| candle_core::Error::msg("moe_ffn: too many pairs"))?,
    );
    // grid y is limited to 65535
    if pairs_u > 65_535 {
        bail!("moe_ffn kernel: {pairs} (token, expert) pairs is more than one launch takes");
    }
    let sizes = |rows: usize, cols: usize| {
        rows.checked_mul(cols)
            .map(|n| (n, n / Q8_1_BLOCK * Q8_1_BLOCK_BYTES))
            .ok_or_else(|| candle_core::Error::msg("moe_ffn: buffer size overflows"))
    };
    let (x_elems, xq_bytes) = sizes(tokens, width)?;
    let (act_elems, actq_bytes) = sizes(pairs, ff)?;

    let xs = xs.contiguous()?;
    let ids = ids.contiguous()?;
    let weights = weights.contiguous()?;
    let (xs_s, xs_l) = xs.storage_and_layout();
    let (ids_s, ids_l) = ids.storage_and_layout();
    let (w_s, w_l) = weights.storage_and_layout();
    let (Storage::Cuda(xs_c), Storage::Cuda(ids_c), Storage::Cuda(w_c)) = (&*xs_s, &*ids_s, &*w_s)
    else {
        bail!("moe_ffn kernel: inputs are not on a CUDA device");
    };
    let dev: CudaDevice = xs_c.device().clone();
    let x = xs_c.as_cuda_slice::<f32>()?;
    let x = x.slice(xs_l.start_offset()..xs_l.start_offset() + x_elems);
    let id_buf = ids_c.as_cuda_slice::<u32>()?;
    let id = || id_buf.slice(ids_l.start_offset()..ids_l.start_offset() + pairs);
    let wt = w_c.as_cuda_slice::<f32>()?;
    let wt = wt.slice(w_l.start_offset()..w_l.start_offset() + pairs);

    let rows4 = |rows: usize| {
        u32::try_from(rows.div_ceil(4))
            .map_err(|_| candle_core::Error::msg("moe_ffn: too many rows"))
    };
    let quant_cfg = |rows: u32, cols: usize| -> Result<LaunchConfig> {
        Ok(LaunchConfig {
            grid_dim: (
                u32::try_from(cols.div_ceil(256))
                    .map_err(|_| candle_core::Error::msg("moe_ffn: too wide"))?,
                rows,
                1,
            ),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        })
    };
    let warp_rows = |rows: usize, y: u32| -> Result<LaunchConfig> {
        Ok(LaunchConfig {
            grid_dim: (rows4(rows)?, y, 1),
            block_dim: (32, 4, 1),
            shared_mem_bytes: 0,
        })
    };

    // 1: x -> xq
    let [xq] = take(launch(
        &dev,
        &Quantize,
        &mut [Arg::InF32(x), Arg::OutBytes(xq_bytes), Arg::I32(width_i)],
        quant_cfg(tokens_u, width)?,
    )?)?;
    // 2: gate, up -> act
    let [act] = take(launch(
        &dev,
        &GateUp(gate_q),
        &mut [
            Arg::InWeights(gate),
            Arg::InWeights(up),
            xq.as_arg(),
            Arg::InU32(id()),
            Arg::OutF32(act_elems),
            Arg::I32(k_i),
            Arg::I32(n_exp_i),
            Arg::I32(ff_i),
            Arg::I32(width_i),
        ],
        warp_rows(ff, pairs_u)?,
    )?)?;
    // 3: act -> actq
    let [actq] = take(launch(
        &dev,
        &Quantize,
        &mut [act.as_arg(), Arg::OutBytes(actq_bytes), Arg::I32(ff_i)],
        quant_cfg(pairs_u, ff)?,
    )?)?;
    // 4: down, weighted sum -> out
    let [out] = take(launch(
        &dev,
        &Down(down_q),
        &mut [
            Arg::InWeights(down),
            actq.as_arg(),
            Arg::InU32(id()),
            Arg::InF32(wt),
            Arg::OutF32(x_elems),
            Arg::I32(k_i),
            Arg::I32(n_exp_i),
            Arg::I32(width_i),
            Arg::I32(ff_i),
        ],
        warp_rows(width, tokens_u)?,
    )?)?;

    drop((xs_s, ids_s, w_s));
    Ok(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out.into_f32()?, dev)),
        (tokens, width),
        BackpropOp::none(),
        false,
    ))
}

// ---- prefill: tiles of pairs on one expert ---------------------------------

/// Slots per tile (`TILE` in `cuda/moe_ffn.cu`).
const TILE: usize = 8;
/// A slot no pair is in (anything >= pairs is empty to the kernels).
const EMPTY_SLOT: u32 = u32::MAX;
/// The most slots one set of launches takes (the quantize launch has one
/// grid row per slot).
const MAX_SLOTS: usize = 65_535;

/// `aie_moe_gate_up_tiled_*(gate, up, xq, tile_exp, slots, act, k, pairs,
/// n_exp, ff, width)`.
struct GateUpTiled(MoeQuant);

// SAFETY: `cuda/moe_ffn.cu`, `gate_up_tiled` (`aie_moe_gate_up_tiled_*`). The
// grid is (ceil(ff / 4), tiles) of (32, 4) blocks (checked): block y is the
// tile t and warp threadIdx.y of block x takes row blockIdx.x * 4 +
// threadIdx.y, returning if row >= ff (a whole warp at once). It reads
// tile_exp[t], t < tiles (the 4th extent), and slots[t * 8 + i], i < 8, inside
// the 5th (tiles * 8). A pair p read from a slot is used only if p < pairs
// and the tile's expert e < n_exp (otherwise the slot is empty and gets 0),
// whatever those buffers contain. Then it reads the q8_1 row of token p / k,
// <= (pairs - 1) / k, inside the third extent (width % block == 0, and block
// is a multiple of 32), and the row's width / block blocks of expert e of
// gate and up, inside n_exp * ff * (width / block) blocks of the weight
// type's size (the first two extents, as the CUDA structs have the sizes
// given in `moe_quant`). It writes act[(t * 8 + i) * ff + row] for every
// i < 8 and row < ff (the grid covers ff, checked), in every case: all of
// `act`, whatever the table holds.
unsafe impl Kernel for GateUpTiled {
    const MODULE: &'static str = "aie_moe_ffn";
    const PTX: &'static str = ptx::MOE_FFN;
    const PARAMS: &'static [Ty] = &[
        Ty::BytesIn,
        Ty::BytesIn,
        Ty::BytesIn,
        Ty::U32In,
        Ty::U32In,
        Ty::F32Out,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::I32,
    ];

    fn entry(&self) -> String {
        format!("aie_moe_gate_up_tiled_{}", self.0.suffix)
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (k, pairs, n_exp) = (int(args, 6)?, int(args, 7)?, int(args, 8)?);
        let (ff, width) = (int(args, 9)?, int(args, 10)?);
        let [gx, tiles, gz] = grid(cfg);
        require(
            block(cfg) == [32, 4, 1] && gz == 1,
            "gate_up_tiled: needs (32, 4) blocks",
        )?;
        require(
            k > 0 && width % self.0.block == 0 && gx == ff.div_ceil(4),
            "gate_up_tiled: k, width or the grid is wrong",
        )?;
        require(
            tiles <= MAX_SLOTS / TILE,
            "gate_up_tiled: too many tiles for one launch",
        )?;
        // the kernel computes blockIdx.x * blockDim.y in 32-bit int
        require(
            product(&[gx, 4])? <= i32::MAX as usize,
            "gate_up_tiled: the grid is too wide",
        )?;
        let weights = product(&[n_exp, ff, width / self.0.block, self.0.bytes])?;
        let tokens = pairs.div_ceil(k);
        let slots = product(&[tiles, TILE])?;
        Ok(vec![
            weights,
            weights,
            product(&[tokens, width / Q8_1_BLOCK, Q8_1_BLOCK_BYTES])?,
            tiles,
            slots,
            product(&[slots, ff])?,
        ])
    }
}

/// `aie_moe_down_tiled_*(down, actq, tile_exp, slots, weights, out, pairs,
/// n_exp, width, ff)`.
struct DownTiled(MoeQuant);

// SAFETY: `cuda/moe_ffn.cu`, `down_tiled` (`aie_moe_down_tiled_*`). The grid
// is (ceil(width / 4), tiles) of (32, 4) blocks (checked): block y is the
// tile t and each warp takes row blockIdx.x * 4 + threadIdx.y, returning if
// row >= width (a whole warp at once). It reads tile_exp[t] and slots[t * 8 +
// i], i < 8, inside the 3rd and 4th extents. A pair p from a slot is used
// only if p < pairs and the tile's expert e < n_exp (otherwise the slot is
// empty and gets 0), whatever those buffers contain; then it reads weights[p]
// (the 5th extent, pairs), the q8_1 rows (t * 8 + i) of actq, each ff / 32
// blocks, inside the 2nd extent (tiles * 8 rows), and the row's ff / block
// blocks of expert e of `down`, inside the first extent. It writes
// out[(t * 8 + i) * width + row] for every i < 8 and row < width (the grid
// covers width, checked), in every case: all of `out`.
unsafe impl Kernel for DownTiled {
    const MODULE: &'static str = "aie_moe_ffn";
    const PTX: &'static str = ptx::MOE_FFN;
    const PARAMS: &'static [Ty] = &[
        Ty::BytesIn,
        Ty::BytesIn,
        Ty::U32In,
        Ty::U32In,
        Ty::F32In,
        Ty::F32Out,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::I32,
    ];

    fn entry(&self) -> String {
        format!("aie_moe_down_tiled_{}", self.0.suffix)
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (pairs, n_exp, width, ff) =
            (int(args, 6)?, int(args, 7)?, int(args, 8)?, int(args, 9)?);
        let [gx, tiles, gz] = grid(cfg);
        require(
            block(cfg) == [32, 4, 1] && gz == 1,
            "down_tiled: needs (32, 4) blocks",
        )?;
        require(
            ff % self.0.block == 0 && gx == width.div_ceil(4),
            "down_tiled: ff or the grid is wrong",
        )?;
        require(
            tiles <= MAX_SLOTS / TILE,
            "down_tiled: too many tiles for one launch",
        )?;
        // the kernel computes blockIdx.x * blockDim.y in 32-bit int
        require(
            product(&[gx, 4])? <= i32::MAX as usize,
            "down_tiled: the grid is too wide",
        )?;
        let slots = product(&[tiles, TILE])?;
        Ok(vec![
            product(&[n_exp, width, ff / self.0.block, self.0.bytes])?,
            product(&[slots, ff / Q8_1_BLOCK, Q8_1_BLOCK_BYTES])?,
            tiles,
            slots,
            pairs,
            product(&[slots, width])?,
        ])
    }
}

/// `aie_moe_sum_pairs(rows, pair_slot, out, k, n_slots, width)`.
struct SumPairs;

// SAFETY: `cuda/moe_ffn.cu`, `aie_moe_sum_pairs`. The grid is (ceil(width /
// 256), tokens) of (256, 1) blocks (checked): block y is the token t, thread
// ix = blockIdx.x * 256 + threadIdx.x returns if ix >= width. Otherwise it
// reads pair_slot[t * k + j], j < k (the 2nd extent, tokens * k), and, only
// for a value s < n_slots, rows[s * width + ix], inside n_slots * width (the
// first extent), whatever pair_slot holds. It writes out[t * width + ix] for
// every t < tokens and ix < width (the grid covers width, checked): all of
// `out`.
unsafe impl Kernel for SumPairs {
    const MODULE: &'static str = "aie_moe_ffn";
    const PTX: &'static str = ptx::MOE_FFN;
    const PARAMS: &'static [Ty] = &[Ty::F32In, Ty::U32In, Ty::F32Out, Ty::I32, Ty::I32, Ty::I32];

    fn entry(&self) -> String {
        "aie_moe_sum_pairs".into()
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (k, n_slots, width) = (int(args, 3)?, int(args, 4)?, int(args, 5)?);
        let [gx, tokens, gz] = grid(cfg);
        require(
            block(cfg) == [256, 1, 1] && gz == 1,
            "sum_pairs: needs 256-thread blocks",
        )?;
        require(
            gx == width.div_ceil(256) && product(&[gx, 256])? <= i32::MAX as usize,
            "sum_pairs: the grid is wrong",
        )?;
        Ok(vec![
            product(&[n_slots, width])?,
            product(&[tokens, k])?,
            product(&[tokens, width])?,
        ])
    }
}

/// Whether [`moe_prefill`] takes these; `None` when it doesn't. Any number of
/// tokens (they are done in chunks).
pub(crate) fn moe_prefill_supported(
    xs: &Tensor,
    ids: &Tensor,
    gate: &QTensor,
    up: &QTensor,
    down: &QTensor,
) -> Option<()> {
    moe_shapes_supported(xs, ids, gate, up, down)?;
    let (_, k) = ids.dims2().ok()?;
    let (n_exp, _, _) = gate.shape().dims3().ok()?;
    // a chunk of at least one token must fit: its pairs plus the padding
    // of up to TILE - 1 slots per expert
    (k.checked_add(n_exp.checked_mul(TILE - 1)?)? <= MAX_SLOTS).then_some(())
}

/// The prefill MoE layer: see [`crate::moe_prefill`]. `moe_prefill_supported`
/// has said yes. Tokens are done in chunks that fit one set of launches.
pub(crate) fn moe_prefill(
    xs: &Tensor,
    ids: &Tensor,
    weights: &Tensor,
    gate: &QTensor,
    up: &QTensor,
    down: &QTensor,
) -> Result<Tensor> {
    if moe_prefill_supported(xs, ids, gate, up, down).is_none() {
        bail!("moe_prefill kernel: unsupported inputs");
    }
    let (tokens, width) = xs.dims2()?;
    let (n_exp, _, _) = gate.shape().dims3()?;
    let (_, k) = ids.dims2()?;
    if weights.dims2()? != (tokens, k)
        || weights.dtype() != DType::F32
        || !weights.device().same_device(xs.device())
    {
        bail!("moe_prefill kernel: ids/weights must be [{tokens}, k] u32/f32 on the same device");
    }
    if tokens == 0 {
        return Tensor::zeros((0, width), DType::F32, xs.device());
    }
    // pairs + padding <= MAX_SLOTS; the support check made this >= 1
    let chunk = ((MAX_SLOTS - n_exp * (TILE - 1)) / k).max(1);
    let mut parts = Vec::new();
    let mut start = 0;
    while start < tokens {
        let n = chunk.min(tokens - start);
        parts.push(moe_prefill_chunk(
            &xs.narrow(0, start, n)?,
            &ids.narrow(0, start, n)?,
            &weights.narrow(0, start, n)?,
            gate,
            up,
            down,
        )?);
        start += n;
    }
    if parts.len() == 1 {
        Ok(parts.remove(0))
    } else {
        Tensor::cat(&parts, 0)
    }
}

/// A tensor's CUDA buffer: its device, the buffer and where the tensor
/// starts in it. `$guard` keeps the storage borrowed.
macro_rules! cuda_buf {
    ($t:expr, $ty:ty, $guard:ident) => {{
        let (s, l) = $t.storage_and_layout();
        $guard = s;
        let Storage::Cuda(c) = &*$guard else {
            bail!("moe_prefill kernel: an input is not on a CUDA device");
        };
        (
            c.device().clone(),
            c.as_cuda_slice::<$ty>()?,
            l.start_offset(),
        )
    }};
}

/// One chunk of [`moe_prefill`], with at most `MAX_SLOTS` slots.
fn moe_prefill_chunk(
    xs: &Tensor,
    ids: &Tensor,
    weights: &Tensor,
    gate: &QTensor,
    up: &QTensor,
    down: &QTensor,
) -> Result<Tensor> {
    let (tokens, width) = xs.dims2()?;
    let (n_exp, ff, _) = gate.shape().dims3()?;
    let (_, k) = ids.dims2()?;
    let pairs = product(&[tokens, k])?;
    let gate_q = moe_quant(gate.dtype()).expect("checked above");
    let down_q = moe_quant(down.dtype()).expect("checked above");

    // Host side: pairs sorted by expert (then by pair), cut into tiles of
    // up to TILE pairs of one expert. Tile t owns slots t * TILE ..
    // t * TILE + TILE, padded with EMPTY_SLOT.
    let id_host: Vec<u32> = ids.flatten_all()?.to_vec1()?;
    let mut order: Vec<u32> = (0..pairs as u32).collect();
    order.sort_by_key(|&p| (id_host[p as usize], p));
    let mut tile_exp: Vec<u32> = Vec::new();
    let mut slots: Vec<u32> = Vec::new();
    let mut pair_slot = vec![EMPTY_SLOT; pairs];
    let mut in_tile = TILE;
    for &p in &order {
        let e = id_host[p as usize];
        if in_tile == TILE || tile_exp.last() != Some(&e) {
            slots.resize(slots.len().div_ceil(TILE) * TILE, EMPTY_SLOT);
            tile_exp.push(e);
            in_tile = 0;
        }
        pair_slot[p as usize] = slots.len() as u32;
        slots.push(p);
        in_tile += 1;
    }
    slots.resize(tile_exp.len() * TILE, EMPTY_SLOT);
    let (tiles, n_slots) = (tile_exp.len(), slots.len());
    if n_slots > MAX_SLOTS {
        bail!("moe_prefill kernel: {n_slots} slots is more than one launch takes");
    }

    let device = xs.device();
    let tile_exp_t = Tensor::from_vec(tile_exp, tiles, device)?;
    let slots_t = Tensor::from_vec(slots, n_slots, device)?;
    let pair_slot_t = Tensor::from_vec(pair_slot, pairs, device)?;

    let int32 = |n: usize, what: &str| -> Result<i32> {
        i32::try_from(n)
            .map_err(|_| candle_core::Error::msg(format!("moe_prefill: {what} = {n} is too large")))
    };
    let (k_i, pairs_i, n_exp_i, ff_i, width_i, slots_i) = (
        int32(k, "k")?,
        int32(pairs, "pairs")?,
        int32(n_exp, "experts")?,
        int32(ff, "ff")?,
        int32(width, "width")?,
        int32(n_slots, "slots")?,
    );
    let tiles_u =
        u32::try_from(tiles).map_err(|_| candle_core::Error::msg("moe_prefill: too many tiles"))?;
    let slots_u = u32::try_from(n_slots)
        .map_err(|_| candle_core::Error::msg("moe_prefill: too many slots"))?;
    let tokens_u = u32::try_from(tokens)
        .map_err(|_| candle_core::Error::msg("moe_prefill: too many tokens"))?;
    let rows4 = |rows: usize| {
        u32::try_from(rows.div_ceil(4))
            .map_err(|_| candle_core::Error::msg("moe_prefill: too many rows"))
    };
    let wide = |cols: usize, y: u32, block: u32| -> Result<LaunchConfig> {
        Ok(LaunchConfig {
            grid_dim: (
                u32::try_from(cols.div_ceil(block as usize))
                    .map_err(|_| candle_core::Error::msg("moe_prefill: too wide"))?,
                y,
                1,
            ),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        })
    };
    let warp_rows = |rows: usize, y: u32| -> Result<LaunchConfig> {
        Ok(LaunchConfig {
            grid_dim: (rows4(rows)?, y, 1),
            block_dim: (32, 4, 1),
            shared_mem_bytes: 0,
        })
    };

    let xs = xs.contiguous()?;
    let weights = weights.contiguous()?;
    let (xs_g, ts_g, sl_g, ps_g, w_g);
    let (dev, x, x_at) = cuda_buf!(xs, f32, xs_g);
    let (_, tile_exp_b, _) = cuda_buf!(tile_exp_t, u32, ts_g);
    let (_, slots_b, _) = cuda_buf!(slots_t, u32, sl_g);
    let (_, pair_slot_b, _) = cuda_buf!(pair_slot_t, u32, ps_g);
    let (_, wt, wt_at) = cuda_buf!(weights, f32, w_g);
    let dev: CudaDevice = dev;

    // 1: x -> xq
    let [xq] = take(launch(
        &dev,
        &Quantize,
        &mut [
            Arg::InF32(x.slice(x_at..x_at + tokens * width)),
            Arg::OutBytes(product(&[tokens, width / Q8_1_BLOCK, Q8_1_BLOCK_BYTES])?),
            Arg::I32(width_i),
        ],
        wide(width, tokens_u, 256)?,
    )?)?;
    // 2: gate, up -> act (per slot)
    let [act] = take(launch(
        &dev,
        &GateUpTiled(gate_q),
        &mut [
            Arg::InWeights(gate),
            Arg::InWeights(up),
            xq.as_arg(),
            Arg::InU32(tile_exp_b.as_view()),
            Arg::InU32(slots_b.as_view()),
            Arg::OutF32(product(&[n_slots, ff])?),
            Arg::I32(k_i),
            Arg::I32(pairs_i),
            Arg::I32(n_exp_i),
            Arg::I32(ff_i),
            Arg::I32(width_i),
        ],
        warp_rows(ff, tiles_u)?,
    )?)?;
    // 3: act -> actq
    let [actq] = take(launch(
        &dev,
        &Quantize,
        &mut [
            act.as_arg(),
            Arg::OutBytes(product(&[n_slots, ff / Q8_1_BLOCK, Q8_1_BLOCK_BYTES])?),
            Arg::I32(ff_i),
        ],
        wide(ff, slots_u, 256)?,
    )?)?;
    // 4: down, scaled by the routing weights -> one row per slot
    let [rows] = take(launch(
        &dev,
        &DownTiled(down_q),
        &mut [
            Arg::InWeights(down),
            actq.as_arg(),
            Arg::InU32(tile_exp_b.as_view()),
            Arg::InU32(slots_b.as_view()),
            Arg::InF32(wt.slice(wt_at..wt_at + pairs)),
            Arg::OutF32(product(&[n_slots, width])?),
            Arg::I32(pairs_i),
            Arg::I32(n_exp_i),
            Arg::I32(width_i),
            Arg::I32(ff_i),
        ],
        warp_rows(width, tiles_u)?,
    )?)?;
    // 5: add each token's k rows
    let [out] = take(launch(
        &dev,
        &SumPairs,
        &mut [
            rows.as_arg(),
            Arg::InU32(pair_slot_b.as_view()),
            Arg::OutF32(product(&[tokens, width])?),
            Arg::I32(k_i),
            Arg::I32(slots_i),
            Arg::I32(width_i),
        ],
        wide(width, tokens_u, 256)?,
    )?)?;

    drop((xs_g, ts_g, sl_g, ps_g, w_g));
    Ok(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out.into_f32()?, dev)),
        (tokens, width),
        BackpropOp::none(),
        false,
    ))
}

// ---- prefill on llama.cpp's MMQ tiles ---------------------------------------

/// Rows of the weights one tile covers (`get_mmq_y_device()` on Volta).
const MMQ_Y: usize = 128;
/// Bytes of one `block_q8_1_mmq` (128 quantized values and their scales;
/// `static_assert`ed in the vendored header).
const MMQ_BLOCK_BYTES: usize = 144;
/// Values of one row in one `block_q8_1_mmq`.
const MMQ_COLS: usize = 128;
/// Rows of padding after the last row of every column block of a quantized
/// activation matrix: a tile reads up to `mmq_x` rows from its first row on,
/// and `mmq_x` is at most this.
const MMQ_PAD_ROWS: usize = 128;
/// The tile widths with entry points.
const MMQ_XS: [usize; 2] = [64, 128];
/// Tokens per set of launches.
const MMQ_CHUNK_TOKENS: usize = 2048;
/// Threads of a tile kernel's block: 32 lanes by 8 warps.
const MMQ_BLOCK: [usize; 3] = [32, 8, 1];

/// How `quantize_mmq_q8_1` lays out the scales for a weight type
/// (`mmq_get_q8_1_ds_layout`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum MmqLayout {
    /// scale and sum, half precision (Q4_K, Q5_K)
    Ds4,
    /// scale only (Q6_K, Q8_0)
    D4,
}

/// A weight type `cuda/moe_mmq.cu` has tile kernels for.
#[derive(Clone, Copy)]
struct MmqType {
    quant: MoeQuant,
    layout: MmqLayout,
    /// `mmq_get_dp4a_tile_x_sizes(type, 128)`: ints of quants, half2s of
    /// scales and ints of sub-scales in the shared tile of weights.
    tile: (usize, usize, usize),
}

fn mmq_type(dtype: GgmlDType) -> Option<MmqType> {
    let (layout, tile) = match dtype {
        GgmlDType::Q4K => (MmqLayout::Ds4, (4224, 128, 528)),
        GgmlDType::Q5K => (MmqLayout::Ds4, (8320, 132, 528)),
        GgmlDType::Q6K => (MmqLayout::D4, (8320, 132, 528)),
        GgmlDType::Q8_0 => (MmqLayout::D4, (8320, 1056, 0)),
        _ => return None,
    };
    Some(MmqType {
        quant: moe_quant(dtype)?,
        layout,
        tile,
    })
}

/// The dynamic shared memory of a tile kernel, as `mmq_get_nbytes_shared`
/// computes it for the dp4a layout (ids, weights tile, activations tile
/// rounded up to 256 threads' worth of ints).
fn mmq_shared_bytes(t: &MmqType, mmq_x: usize) -> usize {
    let (qs, dm, sc) = t.tile;
    4 * mmq_x + 4 * qs + 4 * dm + 4 * sc + (MMQ_BLOCK_BYTES * mmq_x).next_multiple_of(1024)
}

fn layout_suffix(l: MmqLayout) -> &'static str {
    match l {
        MmqLayout::Ds4 => "ds4",
        MmqLayout::D4 => "d4",
    }
}

/// The bytes of a quantized activation matrix of `cols` columns and `rows`
/// rows (`rows` includes the padding).
fn mmq_y_bytes(cols: usize, rows: usize) -> Result<usize> {
    product(&[cols / MMQ_COLS, rows, MMQ_BLOCK_BYTES])
}

/// `aie_mmq_quantize_x_*(x, rows_src, y, ne0, k, n_tokens, n_rows)`.
struct MmqQuantizeX(MmqLayout);

// SAFETY: `cuda/moe_mmq.cu`, `aie_mmq_quantize_x_*`. The grid is (ne1,
// ceil(ne0 / 512)) of 128-thread blocks (checked), ne0 a multiple of 128
// (checked): thread tx of block (r, by) works on columns i0 .. i0 + 3, i0 =
// (128 by + tx) * 4, and returns if i0 >= ne0, whole warps at once (32
// threads cover 128 columns), so the warp shuffles are sound. It reads
// rows_src[r] only for r < n_rows (2nd extent) and, only if t = rows_src[r]
// / k < n_tokens (k > 0 checked), x[t * ne0 + i0 .. + 3], inside n_tokens *
// ne0 floats (1st extent; i0 + 3 < ne0). It writes block (i0 / 128) * ne1 + r
// of `y`, inside ne0 / 128 * ne1 blocks of 144 bytes (3rd extent): its four
// `qs` bytes at i0 % 128, and, for i0 % 32 == 0, scale (and sum) number
// i0 % 128 / 32. Over the grid that is every byte of every block: each
// block's 128 `qs` bytes by its 32 threads, each of its four scales by one.
unsafe impl Kernel for MmqQuantizeX {
    const MODULE: &'static str = "aie_moe_mmq";
    const PTX: &'static str = ptx::MOE_MMQ;
    const PARAMS: &'static [Ty] = &[
        Ty::F32In,
        Ty::U32In,
        Ty::BytesOut,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::I32,
    ];

    fn entry(&self) -> String {
        format!("aie_mmq_quantize_x_{}", layout_suffix(self.0))
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (ne0, k, n_tokens, n_rows) =
            (int(args, 3)?, int(args, 4)?, int(args, 5)?, int(args, 6)?);
        let [ne1, gy, gz] = grid(cfg);
        require(
            block(cfg) == [128, 1, 1] && gz == 1 && cfg.shared_mem_bytes == 0,
            "mmq quantize: needs 128-thread blocks",
        )?;
        require(
            ne0 > 0 && ne0 % MMQ_COLS == 0 && k > 0 && gy == ne0.div_ceil(512) && n_rows <= ne1,
            "mmq quantize: ne0, k or the grid is wrong",
        )?;
        Ok(vec![
            product(&[n_tokens, ne0])?,
            n_rows,
            mmq_y_bytes(ne0, ne1)?,
        ])
    }
}

/// `aie_mmq_row_scale(gate, up, scale, ne0, n_pairs)`.
struct MmqRowScale;

// SAFETY: `cuda/moe_mmq.cu`, `aie_mmq_row_scale`. The grid is (n_pairs) of
// 256-thread blocks (checked): block p reads gate and up at p * ne0 + i for
// i < ne0 (1st and 2nd extents, n_pairs * ne0 floats), and its thread 0
// writes scale[p] (3rd extent, n_pairs floats): over the grid every element
// of `scale`. All 256 threads reach both the shuffles and the barrier.
unsafe impl Kernel for MmqRowScale {
    const MODULE: &'static str = "aie_moe_mmq";
    const PTX: &'static str = ptx::MOE_MMQ;
    const PARAMS: &'static [Ty] = &[Ty::F32In, Ty::F32In, Ty::F32Out, Ty::I32, Ty::I32];

    fn entry(&self) -> String {
        "aie_mmq_row_scale".into()
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (ne0, n_pairs) = (int(args, 3)?, int(args, 4)?);
        let [gx, gy, gz] = grid(cfg);
        require(
            block(cfg) == [256, 1, 1] && cfg.shared_mem_bytes == 0 && gy == 1 && gz == 1,
            "mmq row scale: needs 256-thread blocks",
        )?;
        require(
            ne0 > 0 && gx == n_pairs && product(&[n_pairs, ne0])? <= i32::MAX as usize,
            "mmq row scale: ne0 or the grid is wrong",
        )?;
        let acts = product(&[n_pairs, ne0])?;
        Ok(vec![acts, acts, n_pairs])
    }
}

/// `aie_mmq_silu_quantize_*(gate, up, scale, rows_src, y, ne0, n_pairs,
/// n_rows)`.
struct MmqSiluQuantize(MmqLayout);

// SAFETY: `cuda/moe_mmq.cu`, `aie_mmq_silu_quantize_*`: the same grid, the
// same checks and the same writes to `y` as `MmqQuantizeX` (see there; the
// 5th extent is `y`). It reads rows_src[r] for r < n_rows (4th extent) and,
// only if p = rows_src[r] < n_pairs, gate and up at p * ne0 + i0 .. + 3,
// inside n_pairs * ne0 floats (1st and 2nd extents; i0 + 3 < ne0), and
// scale[p] (3rd extent, n_pairs floats).
unsafe impl Kernel for MmqSiluQuantize {
    const MODULE: &'static str = "aie_moe_mmq";
    const PTX: &'static str = ptx::MOE_MMQ;
    const PARAMS: &'static [Ty] = &[
        Ty::F32In,
        Ty::F32In,
        Ty::F32In,
        Ty::U32In,
        Ty::BytesOut,
        Ty::I32,
        Ty::I32,
        Ty::I32,
    ];

    fn entry(&self) -> String {
        format!("aie_mmq_silu_quantize_{}", layout_suffix(self.0))
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (ne0, n_pairs, n_rows) = (int(args, 5)?, int(args, 6)?, int(args, 7)?);
        let [ne1, gy, gz] = grid(cfg);
        require(
            block(cfg) == [128, 1, 1] && gz == 1 && cfg.shared_mem_bytes == 0,
            "mmq silu quantize: needs 128-thread blocks",
        )?;
        require(
            ne0 > 0 && ne0 % MMQ_COLS == 0 && gy == ne0.div_ceil(512) && n_rows <= ne1,
            "mmq silu quantize: ne0 or the grid is wrong",
        )?;
        let acts = product(&[n_pairs, ne0])?;
        Ok(vec![acts, acts, n_pairs, n_rows, mmq_y_bytes(ne0, ne1)?])
    }
}

/// `aie_moe_mmq_<type>_<mmq_x>(x, y, ids_dst, expert_bounds, dst, ncols_x,
/// nrows_x, ncols_y, n_pairs, n_exp)`.
struct MmqTile {
    ty: MmqType,
    mmq_x: usize,
}

// SAFETY: `cuda/moe_mmq.cu`, `aie_moe_mmq_*`, on sm_70/sm_72 (on any other
// architecture the entry points are empty). The grid is (nty, ntx, n_exp)
// with nty = ceil(nrows_x / 128), the block (32, 8) and the dynamic shared
// memory exactly `mmq_shared_bytes` (all checked); a block is tile (it, jt) of
// expert zt. It reads expert_bounds[zt], [zt + 1] (4th extent, n_exp + 1),
// clamps them into [0, n_pairs] and returns if jt * mmq_x is not below
// their difference, before any barrier and for the whole block. Otherwise
// it reads ids_dst[low + c] for c < min(mmq_x, difference - jt * mmq_x), so
// below high <= n_pairs (3rd extent), and replaces a value >= n_pairs by
// 0, whatever the arrays hold. The tile's weights: rows it * 128 + i with i
// clamped to nrows_x - it * 128 - 1 (`need_check`, so below nrows_x; it <
// nty), blocks 0 .. ncols_x / qk of expert zt < n_exp: inside n_exp *
// nrows_x * (ncols_x / qk) blocks (1st extent; ncols_x is a multiple of 256,
// so of qk, checked, and the loads of Q8_0 take 8 blocks at a time). The
// tile's activations: block columns c < ncols_x / 128, rows low + jt *
// mmq_x + j for j < mmq_x, a row < n_pairs + mmq_x - 1 <= ncols_y (checked)
// as low + jt * mmq_x < high <= n_pairs: inside ncols_x / 128 * ncols_y
// blocks of 144 bytes (2nd extent). It writes dst[r * nrows_x + it * 128 +
// i] for r one of the clamped ids (< n_pairs) and it * 128 + i < nrows_x
// (`need_check`): inside n_pairs * nrows_x (5th extent). It may write any
// subset of dst (so `dst` is zero-filled by `launch`, and the result is
// well defined for any contents of the id arrays). All the 32-bit index
// products the kernel forms are bounded by the checked 32-bit limits below.
unsafe impl Kernel for MmqTile {
    const MODULE: &'static str = "aie_moe_mmq";
    const PTX: &'static str = ptx::MOE_MMQ;
    const PARAMS: &'static [Ty] = &[
        Ty::BytesIn,
        Ty::BytesIn,
        Ty::U32In,
        Ty::U32In,
        Ty::F32OutZeroed,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::I32,
    ];

    fn entry(&self) -> String {
        format!("aie_moe_mmq_{}_{}", self.ty.quant.suffix, self.mmq_x)
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (ncols_x, nrows_x, ncols_y) = (int(args, 5)?, int(args, 6)?, int(args, 7)?);
        let (n_pairs, n_exp) = (int(args, 8)?, int(args, 9)?);
        let [nty, ntx, gz] = grid(cfg);
        require(
            MMQ_XS.contains(&self.mmq_x)
                && block(cfg) == MMQ_BLOCK
                && cfg.shared_mem_bytes as usize == mmq_shared_bytes(&self.ty, self.mmq_x),
            "mmq tile: needs 32 x 8 threads and its shared memory",
        )?;
        require(
            ncols_x > 0
                && ncols_x % 256 == 0
                && nrows_x > 0
                && n_exp > 0
                && nty == nrows_x.div_ceil(MMQ_Y)
                && (1..=65_535).contains(&ntx)
                && gz == n_exp
                && n_exp <= 65_535
                && ncols_y >= n_pairs + self.mmq_x,
            "mmq tile: sizes or the grid are wrong",
        )?;
        let w_blocks = product(&[n_exp, nrows_x, ncols_x / self.ty.quant.block])?;
        let y_blocks = product(&[ncols_x / MMQ_COLS, ncols_y])?;
        let dst = product(&[n_pairs, nrows_x])?;
        // the kernel indexes weight blocks, activation ints and rows of dst
        // in 32-bit int
        let limit = i32::MAX as usize;
        require(
            w_blocks <= limit
                && product(&[y_blocks, MMQ_BLOCK_BYTES / 4])? <= limit
                && dst <= limit,
            "mmq tile: the matrices are too large for 32-bit indices",
        )?;
        Ok(vec![
            product(&[w_blocks, self.ty.quant.bytes])?,
            product(&[y_blocks, MMQ_BLOCK_BYTES])?,
            n_pairs,
            n_exp + 1,
            dst,
        ])
    }
}

/// `aie_moe_mmq_sum(rows, wt, scale, out, k, width)`.
struct MmqSum;

// SAFETY: `cuda/moe_mmq.cu`, `aie_moe_mmq_sum`. The grid is (ceil(width /
// 256), tokens) of 256-thread blocks (checked): thread ix = blockIdx.x * 256
// + threadIdx.x (32-bit, checked not to overflow) of row t = blockIdx.y
// returns if ix >= width, else reads wt[t * k + j], scale[t * k + j] and
// rows[(t * k + j) * width + ix] for j < k, inside tokens * k and tokens * k
// * width (extents 1, 3 and 2), and writes out[t * width + ix]: over the grid
// every element of `out`.
unsafe impl Kernel for MmqSum {
    const MODULE: &'static str = "aie_moe_mmq";
    const PTX: &'static str = ptx::MOE_MMQ;
    const PARAMS: &'static [Ty] = &[
        Ty::F32In,
        Ty::F32In,
        Ty::F32In,
        Ty::F32Out,
        Ty::I32,
        Ty::I32,
    ];

    fn entry(&self) -> String {
        "aie_moe_mmq_sum".into()
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (k, width) = (int(args, 4)?, int(args, 5)?);
        let [gx, tokens, gz] = grid(cfg);
        require(
            block(cfg) == [256, 1, 1] && gz == 1 && cfg.shared_mem_bytes == 0,
            "mmq sum: needs 256-thread blocks",
        )?;
        require(
            gx == width.div_ceil(256)
                && product(&[gx, 256])? <= i32::MAX as usize
                && tokens <= 65_535,
            "mmq sum: the grid is wrong",
        )?;
        let rows = product(&[tokens, k])?;
        Ok(vec![
            product(&[rows, width])?,
            rows,
            rows,
            product(&[tokens, width])?,
        ])
    }
}

/// Whether [`moe_prefill_mmq`] takes these; `None` when it doesn't. Any
/// number of tokens (they are done in chunks).
pub(crate) fn moe_prefill_mmq_supported(
    xs: &Tensor,
    ids: &Tensor,
    gate: &QTensor,
    up: &QTensor,
    down: &QTensor,
) -> Option<()> {
    moe_shapes_supported(xs, ids, gate, up, down)?;
    let (tokens, k) = ids.dims2().ok()?;
    let (n_exp, ff, width) = gate.shape().dims3().ok()?;
    let (g, d) = (mmq_type(gate.dtype())?, mmq_type(down.dtype())?);
    // the tile kernels are for Volta's dp4a layout
    let Device::Cuda(dev) = xs.device() else {
        return None;
    };
    let cc = dev.cuda_stream().context().compute_capability().ok()?;
    if cc.0 != 7 || cc.1 >= 5 {
        return None;
    }
    // the limits `MmqTile::extents` checks, for a full chunk
    let pairs = MMQ_CHUNK_TOKENS.min(tokens).checked_mul(k)?;
    let ne1 = pairs.checked_add(MMQ_PAD_ROWS)?;
    let limit = i32::MAX as usize;
    let fits = |rows: usize, cols: usize, t: &MmqType| -> Option<bool> {
        Some(
            n_exp.checked_mul(rows)?.checked_mul(cols / t.quant.block)? <= limit
                && (cols / MMQ_COLS).checked_mul(ne1)?.checked_mul(36)? <= limit
                && pairs.checked_mul(rows)? <= limit,
        )
    };
    (width % 256 == 0
        && ff % 256 == 0
        && n_exp <= 65_535
        && fits(ff, width, &g)?
        && fits(width, ff, &d)?)
    .then_some(())
}

/// The tile width for experts with these row counts: the one that minimises
/// the rows computed, counting a fixed cost per tile (loading its weights)
/// of `TILE_COST` rows. Not tuned.
fn mmq_pick_x(counts: &[usize]) -> usize {
    const TILE_COST: usize = 48;
    *MMQ_XS
        .iter()
        .min_by_key(|&&x| {
            counts
                .iter()
                .filter(|&&c| c > 0)
                .map(|&c| c.div_ceil(x) * (x + TILE_COST))
                .sum::<usize>()
        })
        .expect("MMQ_XS is not empty")
}

/// The prefill MoE layer on MMQ tiles: see [`crate::moe_prefill_mmq`].
/// `moe_prefill_mmq_supported` has said yes. `mmq_x` forces a tile width
/// (tests); `None` picks one per chunk.
pub(crate) fn moe_prefill_mmq(
    xs: &Tensor,
    ids: &Tensor,
    weights: &Tensor,
    gate: &QTensor,
    up: &QTensor,
    down: &QTensor,
    mmq_x: Option<usize>,
) -> Result<Tensor> {
    if moe_prefill_mmq_supported(xs, ids, gate, up, down).is_none() {
        bail!("moe_prefill_mmq kernel: unsupported inputs");
    }
    if mmq_x.is_some_and(|x| !MMQ_XS.contains(&x)) {
        bail!("moe_prefill_mmq kernel: no tile kernel of that width");
    }
    let (tokens, width) = xs.dims2()?;
    let (_, k) = ids.dims2()?;
    if weights.dims2()? != (tokens, k)
        || weights.dtype() != DType::F32
        || !weights.device().same_device(xs.device())
    {
        bail!(
            "moe_prefill_mmq kernel: ids/weights must be [{tokens}, k] u32/f32 on the same device"
        );
    }
    if tokens == 0 {
        return Tensor::zeros((0, width), DType::F32, xs.device());
    }
    let mut parts = Vec::new();
    let mut start = 0;
    while start < tokens {
        let n = MMQ_CHUNK_TOKENS.min(tokens - start);
        parts.push(moe_prefill_mmq_chunk(
            &xs.narrow(0, start, n)?,
            &ids.narrow(0, start, n)?,
            &weights.narrow(0, start, n)?,
            gate,
            up,
            down,
            mmq_x,
        )?);
        start += n;
    }
    if parts.len() == 1 {
        Ok(parts.remove(0))
    } else {
        Tensor::cat(&parts, 0)
    }
}

/// One chunk of [`moe_prefill_mmq`].
fn moe_prefill_mmq_chunk(
    xs: &Tensor,
    ids: &Tensor,
    weights: &Tensor,
    gate: &QTensor,
    up: &QTensor,
    down: &QTensor,
    mmq_x: Option<usize>,
) -> Result<Tensor> {
    let (tokens, width) = xs.dims2()?;
    let (n_exp, ff, _) = gate.shape().dims3()?;
    let (_, k) = ids.dims2()?;
    let pairs = product(&[tokens, k])?;
    let gate_t = mmq_type(gate.dtype()).expect("checked above");
    let down_t = mmq_type(down.dtype()).expect("checked above");

    // Host side: the pairs sorted by expert (then by pair), the offsets of
    // each expert's rows. The kernels' only trust in these is bounded (they
    // clamp them), but they are right by construction: a permutation of
    // 0..pairs and a partition of 0..pairs.
    let id_host: Vec<u32> = ids.flatten_all()?.to_vec1()?;
    let mut counts = vec![0usize; n_exp];
    for &e in &id_host {
        match counts.get_mut(e as usize) {
            Some(c) => *c += 1,
            None => bail!("moe_prefill_mmq: expert {e} is not below {n_exp}"),
        }
    }
    let mut bounds: Vec<u32> = Vec::with_capacity(n_exp + 1);
    let mut next: Vec<usize> = Vec::with_capacity(n_exp);
    let mut total = 0usize;
    for &c in &counts {
        bounds.push(total as u32);
        next.push(total);
        total += c;
    }
    bounds.push(total as u32);
    let mut sorted_pair = vec![0u32; pairs];
    for (p, &e) in id_host.iter().enumerate() {
        let at = &mut next[e as usize];
        sorted_pair[*at] = p as u32;
        *at += 1;
    }
    let mmq_x = mmq_x.unwrap_or_else(|| mmq_pick_x(&counts));
    let max_rows = counts.iter().copied().max().unwrap_or(0);
    let ntx = max_rows.div_ceil(mmq_x).max(1);

    let device = xs.device();
    let sorted_t = Tensor::from_vec(sorted_pair, pairs, device)?;
    let bounds_t = Tensor::from_vec(bounds, n_exp + 1, device)?;

    let int32 = |n: usize, what: &str| -> Result<i32> {
        i32::try_from(n).map_err(|_| {
            candle_core::Error::msg(format!("moe_prefill_mmq: {what} = {n} is too large"))
        })
    };
    let ne1 = pairs + MMQ_PAD_ROWS;
    let (k_i, pairs_i, n_exp_i, ff_i, width_i, ne1_i, tokens_i) = (
        int32(k, "k")?,
        int32(pairs, "pairs")?,
        int32(n_exp, "experts")?,
        int32(ff, "ff")?,
        int32(width, "width")?,
        int32(ne1, "rows")?,
        int32(tokens, "tokens")?,
    );
    let dim = |n: usize| -> Result<u32> {
        u32::try_from(n).map_err(|_| candle_core::Error::msg("moe_prefill_mmq: grid too large"))
    };
    let quantize_cfg = |cols: usize| -> Result<LaunchConfig> {
        Ok(LaunchConfig {
            grid_dim: (dim(ne1)?, dim(cols.div_ceil(512))?, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        })
    };
    let tile_cfg = |t: &MmqType, rows: usize| -> Result<LaunchConfig> {
        Ok(LaunchConfig {
            grid_dim: (dim(rows.div_ceil(MMQ_Y))?, dim(ntx)?, dim(n_exp)?),
            block_dim: (32, 8, 1),
            shared_mem_bytes: dim(mmq_shared_bytes(t, mmq_x))?,
        })
    };

    let xs = xs.contiguous()?;
    let weights = weights.contiguous()?;
    let (xs_g, so_g, bo_g, w_g);
    let (dev, x, x_at) = cuda_buf!(xs, f32, xs_g);
    let (_, sorted_b, _) = cuda_buf!(sorted_t, u32, so_g);
    let (_, bounds_b, _) = cuda_buf!(bounds_t, u32, bo_g);
    let (_, wt, wt_at) = cuda_buf!(weights, f32, w_g);
    let dev: CudaDevice = dev;

    // 1: x, rows gathered in expert order -> q8_1 tiles
    let [xq] = take(launch(
        &dev,
        &MmqQuantizeX(gate_t.layout),
        &mut [
            Arg::InF32(x.slice(x_at..x_at + tokens * width)),
            Arg::InU32(sorted_b.as_view()),
            Arg::OutBytes(mmq_y_bytes(width, ne1)?),
            Arg::I32(width_i),
            Arg::I32(k_i),
            Arg::I32(tokens_i),
            Arg::I32(pairs_i),
        ],
        quantize_cfg(width)?,
    )?)?;
    // 2: gate and up, one row per pair
    let mut gu = Vec::with_capacity(2);
    for w in [gate, up] {
        let [o] = take(launch(
            &dev,
            &MmqTile { ty: gate_t, mmq_x },
            &mut [
                Arg::InWeights(w),
                xq.as_arg(),
                Arg::InU32(sorted_b.as_view()),
                Arg::InU32(bounds_b.as_view()),
                Arg::OutF32Zeroed(product(&[pairs, ff])?),
                Arg::I32(width_i),
                Arg::I32(ff_i),
                Arg::I32(ne1_i),
                Arg::I32(pairs_i),
                Arg::I32(n_exp_i),
            ],
            tile_cfg(&gate_t, ff)?,
        )?)?;
        gu.push(o);
    }
    // 3: silu(gate) * up, in expert order, -> q8_1 tiles; each pair's row
    // scaled down first if its sums would overflow the half of the DS4 layout
    let [row_scale] = take(launch(
        &dev,
        &MmqRowScale,
        &mut [
            gu[0].as_arg(),
            gu[1].as_arg(),
            Arg::OutF32(pairs),
            Arg::I32(ff_i),
            Arg::I32(pairs_i),
        ],
        LaunchConfig {
            grid_dim: (dim(pairs)?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        },
    )?)?;
    let [actq] = take(launch(
        &dev,
        &MmqSiluQuantize(down_t.layout),
        &mut [
            gu[0].as_arg(),
            gu[1].as_arg(),
            row_scale.as_arg(),
            Arg::InU32(sorted_b.as_view()),
            Arg::OutBytes(mmq_y_bytes(ff, ne1)?),
            Arg::I32(ff_i),
            Arg::I32(pairs_i),
            Arg::I32(pairs_i),
        ],
        quantize_cfg(ff)?,
    )?)?;
    // 4: down, one row per pair
    let [rows] = take(launch(
        &dev,
        &MmqTile { ty: down_t, mmq_x },
        &mut [
            Arg::InWeights(down),
            actq.as_arg(),
            Arg::InU32(sorted_b.as_view()),
            Arg::InU32(bounds_b.as_view()),
            Arg::OutF32Zeroed(product(&[pairs, width])?),
            Arg::I32(ff_i),
            Arg::I32(width_i),
            Arg::I32(ne1_i),
            Arg::I32(pairs_i),
            Arg::I32(n_exp_i),
        ],
        tile_cfg(&down_t, width)?,
    )?)?;
    // 5: each token's k rows, scaled by the routing weights and added
    let [out] = take(launch(
        &dev,
        &MmqSum,
        &mut [
            rows.as_arg(),
            Arg::InF32(wt.slice(wt_at..wt_at + pairs)),
            row_scale.as_arg(),
            Arg::OutF32(product(&[tokens, width])?),
            Arg::I32(k_i),
            Arg::I32(width_i),
        ],
        LaunchConfig {
            grid_dim: (dim(width.div_ceil(256))?, dim(tokens)?, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        },
    )?)?;

    drop((xs_g, so_g, bo_g, w_g));
    Ok(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out.into_f32()?, dev)),
        (tokens, width),
        BackpropOp::none(),
        false,
    ))
}

// ---- decode attention (llama.cpp's flash attention) -------------------------

/// Whether decode attention runs llama.cpp's fp16 tile kernel
/// (`AIE_ATTN_F16=1`, read once; for benchmarks) rather than the f32 one,
/// which is the default because it agrees with candle's f32 attention.
pub(crate) fn attn_f16() -> bool {
    static F16: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F16.get_or_init(|| std::env::var("AIE_ATTN_F16").is_ok_and(|v| v.trim() == "1"))
}

/// `(warps of a block, nbatch_fa)` of llama.cpp's `flash_attn_tile` for 8
/// columns, `nbatch_fa` being the keys per tile iteration: the fp16
/// configuration (`decode_attention.cu` static_asserts it) or the fp32 one
/// (`decode_attention_f32.cu`). Head size 256 (QSA) is only launched by the
/// owned path and the tests.
fn decode_config(dim: usize, f16: bool) -> Option<(usize, usize)> {
    match (dim, f16) {
        (64, true) => Some((8, 128)),
        (128 | 256, true) => Some((8, 64)),
        (64, false) => Some((4, 32)),
        (128, false) => Some((4, 64)),
        (256, false) => Some((8, 32)),
        _ => None,
    }
}

/// Whether the decode attention kernels themselves take this shape. Wider
/// than [`fattn_supported`], which is also about the prefill kernels: they
/// have no head size 256, so candle's path (`decode_attention_supported`)
/// does not use it either.
pub(crate) fn decode_fattn_supported(n_head: usize, n_kv: usize, dim: usize) -> bool {
    n_kv > 0 && n_head.is_multiple_of(FATTN_COLS2 * n_kv) && decode_config(dim, true).is_some()
}

/// `aie_fattn_gather_f16(k, v, rows, lens, k_out, v_out, mask, n_kv, d,
/// max_len, total_pad, slots, window)`.
struct DecodeGather;

// SAFETY: `cuda/decode_attention.cu`, `aie_fattn_gather_f16`. The grid is
// (total_pad, seqs, 1) (checked, `seqs` being its y) and the block 1-D
// (checked). Block (p, b) reads lens[b], b < seqs, and, when p < min(lens[b],
// max_len), rows[b * max_len + p] (below seqs * max_len); with row < slots
// (checked in the kernel, else the position is dropped as masked) it reads
// k and v (half) at (row * n_kv + g) * d + e for g < n_kv, e < d, below slots
// * n_kv * d. It writes mask[b * total_pad + p] and, for every g < n_kv and e < d,
// k_out and v_out at ((b * n_kv + g) * total_pad + p) * d + e: over the grid
// that is every element of the three outputs and none past them. All index
// arithmetic is 64-bit apart from n_kv * d and total_pad, which are checked
// to fit an int.
unsafe impl Kernel for DecodeGather {
    const MODULE: &'static str = "aie_decode_attention";
    const PTX: &'static str = ptx::DECODE_ATTENTION;
    const PARAMS: &'static [Ty] = &[
        Ty::F16In,
        Ty::F16In,
        Ty::U32In,
        Ty::U32In,
        Ty::BytesOut,
        Ty::BytesOut,
        Ty::BytesOut,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::U32,
        Ty::I32,
    ];

    fn entry(&self) -> String {
        "aie_fattn_gather_f16".into()
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (n_kv, d, max_len, total_pad, slots) = (
            int(args, 7)?,
            int(args, 8)?,
            int(args, 9)?,
            int(args, 10)?,
            int(args, 11)?,
        );
        let [gx, seqs, gz] = grid(cfg);
        let [bx, by, bz] = block(cfg);
        require(
            gx == total_pad && seqs > 0 && gz == 1 && bx > 0 && by == 1 && bz == 1,
            "decode gather: the grid must be (total_pad, seqs, 1) of 1-D blocks",
        )?;
        require(
            n_kv > 0 && d > 0 && max_len > 0,
            "decode gather: counts out of range",
        )?;
        require(
            product(&[n_kv, d])? <= i32::MAX as usize && max_len <= i32::MAX as usize,
            "decode gather: n_kv * d overflows 32 bits",
        )?;
        let kv_out = product(&[seqs, n_kv, total_pad, d, 2])?;
        let pool = product(&[slots, n_kv, d])?;
        Ok(vec![
            pool,
            pool,
            product(&[seqs, max_len])?,
            seqs,
            kv_out,
            kv_out,
            product(&[seqs, total_pad, 2])?,
        ])
    }
}

/// llama.cpp's `flash_attn_mask_to_KV_max<1>(mask, kv_max, ne30, s31, s33)`.
struct DecodeKvMax;

// SAFETY: `cuda/fattn/fattn-common.cuh`, `flash_attn_mask_to_KV_max<1>`,
// launched with grid (1, seqs, 1) and block (128, 1, 1) (both checked; the
// kernel's `jt` is blockIdx.x = 0 and its `sequence` is blockIdx.y). It
// reads half2 mask[b * s33 + kv0 / 2 + tid] for tid < 128 and kv0 = 256 * m,
// m < ne30, so below (seqs - 1) * s33 + 128 * ne30 half2, which the extent
// below covers because s31 >= 128 * ne30 (checked). It writes kv_max[b] from
// thread 0 of each block: every one of the `seqs` elements, and nothing
// else. The values are multiples of 256 up to 256 * ne30.
unsafe impl Kernel for DecodeKvMax {
    const MODULE: &'static str = "aie_decode_attention";
    const PTX: &'static str = ptx::DECODE_ATTENTION;
    const PARAMS: &'static [Ty] = &[Ty::BytesIn, Ty::U32Out, Ty::I32, Ty::I64, Ty::I64];

    fn entry(&self) -> String {
        ptx_entry(Self::PTX, "flash_attn_mask_to_KV_maxILi1E")
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (ne30, s31, s33) = (int(args, 2)?, int(args, 3)?, int(args, 4)?);
        let [gx, seqs, gz] = grid(cfg);
        require(
            block(cfg) == [128, 1, 1] && gx == 1 && gz == 1 && seqs > 0,
            "decode kv_max: needs grid (1, seqs, 1) and 128-thread blocks",
        )?;
        require(
            ne30 > 0 && s31 >= product(&[ne30, 128])?,
            "decode kv_max: a mask row is shorter than the columns scanned",
        )?;
        // half2 units to bytes
        let half2s = product(&[seqs - 1, s33])?
            .checked_add(s31)
            .ok_or_else(|| candle_core::Error::msg("decode kv_max: mask extent overflows"))?;
        Ok(vec![product(&[half2s, 4])?, seqs])
    }
}

/// llama.cpp's `flash_attn_tile<dim, dim, 1, 8, false, false, F16, F16, false>`.
struct DecodeTile {
    dim: usize,
    /// llama.cpp's fp16 build of it, else the fp32 one.
    f16: bool,
}

// SAFETY: `cuda/fattn/fattn-tile.cuh`, `flash_attn_tile` for head size D =
// `dim` (64, 128 or 256), in either of its two builds (decode_attention.cu:
// fp16; decode_attention_f32.cu: fp32, which reads and writes the same
// buffers, differing only in shared memory types, block and tile sizes), 1
// query x 8 heads per tile, `seqs` sequences, no sinks, no KV rows, no bias, no soft cap, not sparse. Parameter names are
// llama.cpp's. `extents` checks: ne00 = ne10 = D; ne01 = 1 (the `Fastdiv`
// divisor, so the query column is always 0); ne02 = n_head heads, ne12 = n_kv
// kv heads with n_head a multiple of 8 * n_kv; ne03 = ne13 = ne33 = seqs;
// Q f32 `(seqs, n_head, D)` contiguous (s02 = D / 2, s03 = n_head * D / 2
// float2, s01 = s03 and unused as the column is 0); ne11 = total_pad a
// multiple of 256 (so of the kernel's 32, 64 or 128 keys per iteration); K
// and V
// `(seqs, n_kv, total_pad, D)` halves (s11 = s21 = D / 2, s12 = s22 =
// total_pad * D / 2, s13 = s23 = n_kv * s12 half2); mask `(seqs, total_pad)`
// halves (ne31 = ne32 = 1, s31 = s33 = total_pad, s32 = 0); grid (1,
// parallel_blocks >= 2, (n_head / 8) * seqs), block (32, warps, 1) with the
// warps of `decode_config` for that build and no dynamic shared memory (the
// kernel's is static, below 48 KiB); every product below fits the
// kernel's 32-bit ints. Then, in the kernel: block z is (sequence = z /
// (n_head / 8), head0 = 8 * (z % (n_head / 8))), the 8 heads head0 .. head0
// + 8 sharing kv head head0 / (n_head / n_kv). It reads Q float2 at
// sequence * s03 + (head0 + c) * s02 + k, c < 8, k < D / 2: below seqs *
// n_head * D / 2 (the Q extent, in floats twice that). K and V half2 at
// sequence * s13 + (head0 / gqa) * s12 + r * s11 + k, r < k_VKQ_max rounded
// up to a whole iteration, k < D / 2, where k_VKQ_max = KV_max[sequence]
// (sequence < seqs, the extent of that input) is a multiple of 256 up to
// total_pad because that buffer is written by `flash_attn_mask_to_KV_max`
// for ne30 = total_pad / 256 (the caller passes no other), so r < total_pad:
// below seqs * n_kv * total_pad * D halves. The mask at sequence * s33 + k,
// k < the same bound: below seqs * total_pad halves. It writes dst at
// (((sequence * n_head) + head0 + c) * parallel_blocks + blockIdx.y) * D + e,
// c < 8, e < D, and dst_meta (a float2) at the same index / D, from every
// block, parallel_blocks being >= 2: every element of both outputs and
// nothing else.
unsafe impl Kernel for DecodeTile {
    const MODULE: &'static str = "aie_decode_attention";
    const PTX: &'static str = ptx::DECODE_ATTENTION;
    const PARAMS: &'static [Ty] = &[
        Ty::F32In2,   // 0 Q
        Ty::BytesIn,  // 1 K
        Ty::BytesIn,  // 2 V
        Ty::BytesIn,  // 3 mask
        Ty::Null,     // 4 sinks
        Ty::U32In,    // 5 KV_max
        Ty::Null,     // 6 KV rows
        Ty::F32Out,   // 7 dst (the parts)
        Ty::F32Out,   // 8 dst_meta (float2)
        Ty::F32,      // 9 scale
        Ty::F32,      // 10 max_bias
        Ty::F32,      // 11 m0
        Ty::F32,      // 12 m1
        Ty::U32,      // 13 n_head_log2
        Ty::F32,      // 14 logit_softcap
        Ty::I32,      // 15 ne00
        Ty::Fastdiv,  // 16 ne01
        Ty::I32,      // 17 ne02
        Ty::I32,      // 18 ne03
        Ty::I32,      // 19 s01
        Ty::I32,      // 20 s02
        Ty::I32,      // 21 s03
        Ty::I32,      // 22 ne10
        Ty::I32,      // 23 ne11
        Ty::I32,      // 24 ne12
        Ty::I32,      // 25 ne13
        Ty::I32,      // 26 s11
        Ty::I32,      // 27 s12
        Ty::I64,      // 28 s13
        Ty::I32,      // 29 s21
        Ty::I32,      // 30 s22
        Ty::I64,      // 31 s23
        Ty::I32,      // 32 ne31
        Ty::I32,      // 33 ne32
        Ty::I32,      // 34 ne33
        Ty::I32,      // 35 s31
        Ty::I64,      // 36 s32
        Ty::I64,      // 37 s33
        Ty::NullBias, // 38 bias
    ];

    fn ptx(&self) -> &'static str {
        if self.f16 {
            Self::PTX
        } else {
            ptx::DECODE_ATTENTION_F32
        }
    }

    fn module(&self) -> &'static str {
        if self.f16 {
            Self::MODULE
        } else {
            "aie_decode_attention_f32"
        }
    }

    fn entry(&self) -> String {
        ptx_entry(
            self.ptx(),
            &format!("flash_attn_tileILi{0}ELi{0}ELi1ELi8ELb0ELb0E", self.dim),
        )
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let d = self.dim;
        let Some((warps, _)) = decode_config(d, self.f16) else {
            bail!("decode tile: unsupported head size");
        };
        let half_d = d / 2;
        let (ne00, ne01, n_head, seqs) = (
            int(args, 15)?,
            divisor(args, 16)?,
            int(args, 17)?,
            int(args, 18)?,
        );
        let (s01, s02, s03) = (int(args, 19)?, int(args, 20)?, int(args, 21)?);
        let (ne10, total_pad, n_kv, ne13) = (
            int(args, 22)?,
            int(args, 23)?,
            int(args, 24)?,
            int(args, 25)?,
        );
        let (s11, s12, s13) = (int(args, 26)?, int(args, 27)?, int(args, 28)?);
        let (s21, s22, s23) = (int(args, 29)?, int(args, 30)?, int(args, 31)?);
        let (ne31, ne32, ne33) = (int(args, 32)?, int(args, 33)?, int(args, 34)?);
        let (s31, s32, s33) = (int(args, 35)?, int(args, 36)?, int(args, 37)?);
        require(
            ne00 == d && ne10 == d && ne01 == 1 && ne13 == seqs && ne33 == seqs,
            "decode tile: head size or batch counts are not the kernel's",
        )?;
        require(
            seqs > 0
                && n_kv > 0
                && n_head % (FATTN_COLS2 * n_kv) == 0
                && total_pad > 0
                && total_pad % FATTN_KV_PAD == 0
                && ne31 == 1
                && ne32 == 1,
            "decode tile: heads or lengths out of range",
        )?;
        let kv_head = product(&[total_pad, half_d])?;
        require(
            s02 == half_d
                && s03 == product(&[n_head, half_d])?
                && s01 == s03
                && s11 == half_d
                && s21 == half_d
                && s12 == kv_head
                && s22 == kv_head
                && s13 == product(&[n_kv, kv_head])?
                && s23 == s13
                && s31 == total_pad
                && s32 == 0
                && s33 == total_pad,
            "decode tile: Q, K, V or mask strides are not the kernel's",
        )?;
        let [gx, parallel_blocks, gz] = grid(cfg);
        require(
            gx == 1
                && parallel_blocks >= 2
                && gz == product(&[n_head / FATTN_COLS2, seqs])?
                && block(cfg) == [32, warps, 1]
                && cfg.shared_mem_bytes == 0,
            "decode tile: the grid must be (1, parallel_blocks >= 2, (n_head / 8) * seqs)",
        )?;
        let parts = product(&[seqs, n_head, parallel_blocks, d])?;
        // the kernel's index arithmetic is 32-bit
        require(
            [
                parts,
                product(&[n_kv, total_pad, d])?,
                product(&[seqs, total_pad])?,
            ]
            .iter()
            .all(|x| *x < i32::MAX as usize / 2),
            "decode tile: sizes overflow the kernel's 32-bit indices",
        )?;
        let kv_halves = product(&[seqs, n_kv, total_pad, d])?;
        Ok(vec![
            product(&[seqs, n_head, d])?,
            product(&[kv_halves, 2])?,
            product(&[kv_halves, 2])?,
            product(&[seqs, total_pad, 2])?,
            seqs,
            parts,
            product(&[seqs, n_head, parallel_blocks, 2])?,
        ])
    }
}

/// llama.cpp's `flash_attn_combine_results<dim>(parts, meta, dst,
/// parallel_blocks)`.
struct DecodeCombine {
    dim: usize,
}

// SAFETY: `cuda/fattn/fattn-common.cuh`, `flash_attn_combine_results<D>`
// for D = `dim`, launched with grid (1, n_head, seqs), block (D, 1, 1) and
// `parallel_blocks * 8` bytes of dynamic shared memory (all checked). Block
// (0, h, b) has j = b * n_head + h < seqs * n_head and reads parts[(j *
// parallel_blocks + l) * D + tid] and meta (a float2) at j * parallel_blocks
// + l for l < parallel_blocks, tid < D, and writes dst[j * D + tid]: over the
// grid every element of the three buffers (of the extents below), and
// nothing past them. The shared array `meta` holds parallel_blocks float2.
unsafe impl Kernel for DecodeCombine {
    const MODULE: &'static str = "aie_decode_attention";
    const PTX: &'static str = ptx::DECODE_ATTENTION;
    const PARAMS: &'static [Ty] = &[Ty::F32In, Ty::F32In2, Ty::F32Out, Ty::I32];

    fn entry(&self) -> String {
        ptx_entry(
            Self::PTX,
            &format!("flash_attn_combine_resultsILi{}E", self.dim),
        )
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let d = self.dim;
        let parallel_blocks = int(args, 3)?;
        let [gx, n_head, seqs] = grid(cfg);
        require(
            decode_config(d, true).is_some()
                && parallel_blocks > 0
                && gx == 1
                && n_head > 0
                && seqs > 0
                && block(cfg) == [d, 1, 1]
                && cfg.shared_mem_bytes as usize >= product(&[parallel_blocks, 8])?,
            "decode combine: needs grid (1, n_head, seqs), block (D, 1, 1) and parallel_blocks * 8 bytes of shared memory",
        )?;
        let parts = product(&[seqs, n_head, parallel_blocks, d])?;
        require(
            parts <= i32::MAX as usize,
            "decode combine: sizes overflow the kernel's 32-bit indices",
        )?;
        Ok(vec![
            parts,
            product(&[seqs, n_head, parallel_blocks, 2])?,
            product(&[seqs, n_head, d])?,
        ])
    }
}

/// llama.cpp's choice of how many blocks share one output tile's keys (`launch_fattn`,
/// without stream-k): the occupancy limit, capped by the number of key
/// tiles, then raised while that fills the waves of blocks better. At least
/// 2, because the combine step is always run.
fn decode_parallel_blocks(
    max_blocks_per_sm: usize,
    n_sm: usize,
    n_tiles: usize,
    key_tiles: usize,
) -> usize {
    let per_wave = n_sm * max_blocks_per_sm;
    let first = max_blocks_per_sm.min(key_tiles);
    let (mut best, mut waves_best, mut efficiency_best) = (first, 0, 0);
    for test in first..=key_tiles {
        let total = n_tiles * test;
        let waves = total.div_ceil(per_wave);
        let efficiency = 100 * total / (waves * per_wave);
        if efficiency_best >= 95 && waves > waves_best {
            break;
        }
        if efficiency > efficiency_best {
            (waves_best, efficiency_best, best) = (waves, efficiency, test);
        }
    }
    best.clamp(2, key_tiles.max(2))
}

/// The arguments of [`DecodeTile`] after its pointers (index 9 on), for
/// `seqs` sequences padded to `total_pad` keys.
pub(crate) fn decode_tile_scalars(
    scale: f32,
    dim: usize,
    n_head: usize,
    n_kv: usize,
    seqs: usize,
    total_pad: usize,
) -> Result<Vec<Arg<'static>>> {
    let msg = |w: &str| candle_core::Error::msg(format!("decode_attention: {w} too large"));
    let to_i32 = |x: usize, w: &str| i32::try_from(x).map_err(|_| msg(w));
    let half_d = to_i32(dim / 2, "dim")?;
    let kv_head = to_i32(total_pad * (dim / 2), "max_len")?;
    let kv_seq = i64::try_from(n_kv * total_pad * (dim / 2)).map_err(|_| msg("context"))?;
    let q_row = to_i32(n_head * (dim / 2), "q")?;
    let total_i = to_i32(total_pad, "max_len")?;
    let seqs_i = to_i32(seqs, "seqs")?;
    Ok(vec![
        Arg::F32(scale),
        Arg::F32(0.0),
        Arg::F32(0.0),
        Arg::F32(0.0),
        Arg::U32(0),
        Arg::F32(0.0),
        Arg::I32(to_i32(dim, "dim")?),
        Arg::Fastdiv(1),
        Arg::I32(to_i32(n_head, "n_head")?),
        Arg::I32(seqs_i),
        Arg::I32(q_row),
        Arg::I32(half_d),
        Arg::I32(q_row),
        Arg::I32(to_i32(dim, "dim")?),
        Arg::I32(total_i),
        Arg::I32(to_i32(n_kv, "n_kv")?),
        Arg::I32(seqs_i),
        Arg::I32(half_d),
        Arg::I32(kv_head),
        Arg::I64(kv_seq),
        Arg::I32(half_d),
        Arg::I32(kv_head),
        Arg::I64(kv_seq),
        Arg::I32(1),
        Arg::I32(1),
        Arg::I32(seqs_i),
        Arg::I32(total_i),
        Arg::I64(0),
        Arg::I64(i64::from(total_i)),
        Arg::NullBias,
    ])
}

/// `cuda/decode_attention.cu`. The caller ([`crate::decode_attention`]) has
/// checked shapes and types; the limits the kernels rely on are checked
/// again here.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    rows: &Tensor,
    lens: &Tensor,
    max_len: usize,
    scale: f32,
    window: Option<usize>,
    f16: bool,
) -> Result<Tensor> {
    let (seqs, n_head, dim) = q.dims3()?;
    let (slots, n_kv, dim_k) = k.dims3()?;
    if dim_k != dim
        || v.dims3()? != (slots, n_kv, dim)
        || !decode_fattn_supported(n_head, n_kv, dim)
        || !fattn_device_ok(q.device())
        || max_len == 0
        || rows.dims1()? != seqs * max_len
        || lens.dims1()? != seqs
        || q.dtype() != DType::F32
        || [k, v].iter().any(|t| t.dtype() != DType::F16)
        || [rows, lens].iter().any(|t| t.dtype() != DType::U32)
        || !k.is_contiguous()
        || !v.is_contiguous()
    {
        bail!("decode_attention kernel: unsupported inputs");
    }
    if seqs == 0 {
        return Tensor::zeros((0, n_head * dim), DType::F32, q.device());
    }
    let msg = |w: &str| candle_core::Error::msg(format!("decode_attention: {w} too large"));
    let to_i32 = |x: usize, w: &str| i32::try_from(x).map_err(|_| msg(w));
    let total_pad = max_len.next_multiple_of(FATTN_KV_PAD);
    let slots_u = u32::try_from(slots).map_err(|_| msg("pool"))?;
    let window_i = match window {
        Some(w) => to_i32(w.max(1), "window").unwrap_or(i32::MAX),
        None => 0,
    };
    let (warps, nbatch_fa) = decode_config(dim, f16).ok_or_else(|| msg("head size"))?;
    let kv_out = seqs
        .checked_mul(n_kv)
        .and_then(|n| n.checked_mul(total_pad))
        .and_then(|n| n.checked_mul(dim))
        .ok_or_else(|| msg("context"))?;
    let out_len = seqs * n_head * dim;

    let q = q.contiguous()?;
    let rows = rows.contiguous()?;
    let lens = lens.contiguous()?;
    let (q_s, q_l) = q.storage_and_layout();
    let (k_s, k_l) = k.storage_and_layout();
    let (v_s, v_l) = v.storage_and_layout();
    let (r_s, r_l) = rows.storage_and_layout();
    let (n_s, n_l) = lens.storage_and_layout();
    let (
        Storage::Cuda(qc),
        Storage::Cuda(kc),
        Storage::Cuda(vc),
        Storage::Cuda(rc),
        Storage::Cuda(nc),
    ) = (&*q_s, &*k_s, &*v_s, &*r_s, &*n_s)
    else {
        bail!("decode_attention kernel: inputs are not on a CUDA device");
    };
    let dev: CudaDevice = qc.device().clone();
    let span = |l: &candle_core::Layout, n: usize| l.start_offset()..l.start_offset() + n;
    let qv = qc.as_cuda_slice::<f32>()?.slice(span(q_l, out_len));
    let kv = kc
        .as_cuda_slice::<half::f16>()?
        .slice(span(k_l, slots * n_kv * dim));
    let vv = vc
        .as_cuda_slice::<half::f16>()?
        .slice(span(v_l, slots * n_kv * dim));
    let rv = rc.as_cuda_slice::<u32>()?.slice(span(r_l, seqs * max_len));
    let nv = nc.as_cuda_slice::<u32>()?.slice(span(n_l, seqs));

    let seqs_u = u32::try_from(seqs).map_err(|_| msg("seqs"))?;
    let [k16, v16, mask] = take(launch(
        &dev,
        &DecodeGather,
        &mut [
            Arg::InF16(kv),
            Arg::InF16(vv),
            Arg::InU32(rv),
            Arg::InU32(nv),
            Arg::OutBytes(kv_out * 2),
            Arg::OutBytes(kv_out * 2),
            Arg::OutBytes(seqs * total_pad * 2),
            Arg::I32(to_i32(n_kv, "n_kv")?),
            Arg::I32(to_i32(dim, "dim")?),
            Arg::I32(to_i32(max_len, "max_len")?),
            Arg::I32(to_i32(total_pad, "max_len")?),
            Arg::U32(slots_u),
            Arg::I32(window_i),
        ],
        LaunchConfig {
            grid_dim: (
                u32::try_from(total_pad).map_err(|_| msg("max_len"))?,
                seqs_u,
                1,
            ),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        },
    )?)?;

    let [kv_max] = take(launch(
        &dev,
        &DecodeKvMax,
        &mut [
            mask.as_arg(),
            Arg::OutU32(seqs),
            Arg::I32(to_i32(total_pad / FATTN_KV_PAD, "max_len")?),
            Arg::I64(i64::try_from(total_pad / 2).map_err(|_| msg("max_len"))?),
            Arg::I64(i64::try_from(total_pad / 2).map_err(|_| msg("max_len"))?),
        ],
        LaunchConfig {
            grid_dim: (1, seqs_u, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        },
    )?)?;

    // llama.cpp's launch_fattn: how many blocks share the keys of a tile
    let tile = DecodeTile { dim, f16 };
    let threads = 32 * warps;
    let max_blocks = max_blocks_per_sm(&dev, &tile, threads)?;
    let n_sm = multiprocessor_count(&dev)?;
    let tiles_z = (n_head / FATTN_COLS2) * seqs;
    let parallel_blocks = decode_parallel_blocks(
        max_blocks.max(1),
        n_sm.max(1),
        tiles_z,
        total_pad / nbatch_fa,
    );
    let parallel_u = u32::try_from(parallel_blocks)
        .ok()
        .filter(|p| *p <= 65_535)
        .ok_or_else(|| msg("max_len"))?;
    let tiles_z_u = u32::try_from(tiles_z)
        .ok()
        .filter(|z| *z <= 65_535)
        .ok_or_else(|| msg("seqs"))?;

    let scalars = decode_tile_scalars(scale, dim, n_head, n_kv, seqs, total_pad)?;
    let mut tile_args = vec![
        Arg::InF32(qv),
        k16.as_arg(),
        v16.as_arg(),
        mask.as_arg(),
        Arg::Null,
        kv_max.as_arg(),
        Arg::Null,
        Arg::OutF32(seqs * n_head * parallel_blocks * dim),
        Arg::OutF32(seqs * n_head * parallel_blocks * 2),
    ];
    tile_args.extend(scalars);
    let [parts, meta] = take(launch(
        &dev,
        &tile,
        &mut tile_args,
        LaunchConfig {
            grid_dim: (1, parallel_u, tiles_z_u),
            block_dim: (32, warps as u32, 1),
            shared_mem_bytes: 0,
        },
    )?)?;

    let [out] = take(launch(
        &dev,
        &DecodeCombine { dim },
        &mut [
            parts.as_arg(),
            meta.as_arg(),
            Arg::OutF32(out_len),
            Arg::I32(to_i32(parallel_blocks, "max_len")?),
        ],
        LaunchConfig {
            grid_dim: (1, u32::try_from(n_head).map_err(|_| msg("n_head"))?, seqs_u),
            block_dim: (dim as u32, 1, 1),
            shared_mem_bytes: u32::try_from(parallel_blocks * 8).map_err(|_| msg("max_len"))?,
        },
    )?)?;

    drop((q_s, k_s, v_s, r_s, n_s));
    Ok(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out.into_f32()?, dev)),
        (seqs, n_head * dim),
        BackpropOp::none(),
        false,
    ))
}

// ---- prefill attention (llama.cpp's flash attention) -----------------------

/// Keys per tile of llama.cpp's kernel; the key rows are zero-padded to a
/// multiple of this, as llama.cpp pads its cache.
const FATTN_KV_PAD: usize = 256;
/// Queries per tile (`ncols1`), and query heads per tile (`ncols2`).
const FATTN_COLS1: usize = 8;
pub(crate) const FATTN_COLS2: usize = 8;
/// Threads per block: 4 warps (checked against `ggml_cuda_fattn_mma_get_config_volta`
/// by a `static_assert` in `cuda/prefill_attention.cu`).
const FATTN_WARPS: usize = 4;

/// `nbytes_shared_total` of llama.cpp's `ggml_cuda_flash_attn_ext_mma_f16_case`
/// for head size `dim`, 64 columns (8 x 8) on Volta (no cp.async: one stage
/// of K/V tiles, no swizzling, Q kept in registers). The configuration
/// numbers `(nbatch_fa, nbatch_K2, nbatch_combine)` are those that
/// `prefill_attention.cu` static_asserts.
fn fattn_shared_bytes(dim: usize) -> Option<usize> {
    let (nbatch_fa, nbatch_k2, nbatch_combine) = match dim {
        64 => (64, 32, 32),
        128 => (64, 64, 64),
        _ => return None,
    };
    let ncols = FATTN_COLS1 * FATTN_COLS2;
    let half2 = 4;
    let stride_kv = nbatch_k2 + 4; // K and V tiles share nbatch_K2 == nbatch_V2
    let kv = nbatch_fa * stride_kv * half2;
    let q = ncols * (dim / 2 + 4) * half2;
    let mask = FATTN_COLS1 * (nbatch_fa / 2 + 4) * half2;
    let combine = FATTN_WARPS * 32.min(ncols) * (nbatch_combine + 4) * half2;
    Some(combine.max(q.max(kv + mask)))
}

/// The PTX entry whose (mangled) name contains `marker`: llama.cpp's
/// kernels are `static` templates, so their entry names are the compiler's.
fn ptx_entry(ptx: &'static str, marker: &str) -> String {
    // The PTX is megabytes long, so scanning it on every launch costs
    // ~160 us of CPU per launch; remember each (PTX, marker) answer.
    type Key = (usize, String);
    static FOUND: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<Key, String>>> =
        std::sync::OnceLock::new();
    let key = (ptx.as_ptr() as usize, marker.to_string());
    let mut found = FOUND
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    found
        .entry(key)
        .or_insert_with(|| {
            ptx.lines()
                .filter_map(|l| {
                    l.trim_start()
                        .strip_prefix(".visible .entry ")
                        .or_else(|| l.trim_start().strip_prefix(".entry "))
                })
                .map(|rest| rest.trim_end_matches('(').trim())
                .find(|name| name.contains(marker))
                .unwrap_or("missing_entry")
                .to_string()
        })
        .clone()
}

/// `aie_fattn_to_f16_padded(in, out, heads, rows_in, rows_out, d)`.
struct FattnToF16;

// SAFETY: `cuda/prefill_attention.cu`, `aie_fattn_to_f16_padded`. A
// grid-stride loop over i < n = heads * rows_out * d (64-bit arithmetic),
// any 1-D grid and block. It reads in[(h * rows_in + r) * d + e] only when
// r < rows_in, with h < heads and e < d, so below heads * rows_in * d, and
// writes out[i] for every i < n, i.e. every half of the `heads * rows_out
// * d * 2` bytes of the output.
unsafe impl Kernel for FattnToF16 {
    const MODULE: &'static str = "aie_prefill_attention";
    const PTX: &'static str = ptx::PREFILL_ATTENTION;
    const PARAMS: &'static [Ty] = &[Ty::F32In, Ty::BytesOut, Ty::I32, Ty::I32, Ty::I32, Ty::I32];

    fn entry(&self) -> String {
        "aie_fattn_to_f16_padded".into()
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (heads, rows_in, rows_out, d) =
            (int(args, 2)?, int(args, 3)?, int(args, 4)?, int(args, 5)?);
        let [bx, by, bz] = block(cfg);
        let [gx, gy, gz] = grid(cfg);
        require(
            heads > 0 && rows_in <= rows_out && rows_out > 0 && d > 0,
            "to_f16: counts out of range",
        )?;
        require(
            bx > 0 && by == 1 && bz == 1 && gx > 0 && gy == 1 && gz == 1,
            "to_f16: needs a 1-D grid and block",
        )?;
        Ok(vec![
            product(&[heads, rows_in, d])?,
            product(&[heads, rows_out, d, 2])?,
        ])
    }
}

/// `aie_fattn_mask(mask, n, n_pad, total, total_pad, start, window)`.
struct FattnMask;

// SAFETY: `cuda/prefill_attention.cu`, `aie_fattn_mask`. A grid-stride loop
// over x < n_pad * total_pad (64-bit), any 1-D grid and block; it writes
// mask[x] for every such x, which is every half of the `n_pad * total_pad *
// 2` bytes of the output, and reads nothing.
unsafe impl Kernel for FattnMask {
    const MODULE: &'static str = "aie_prefill_attention";
    const PTX: &'static str = ptx::PREFILL_ATTENTION;
    const PARAMS: &'static [Ty] = &[
        Ty::BytesOut,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::I32,
    ];

    fn entry(&self) -> String {
        "aie_fattn_mask".into()
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (n_pad, total_pad) = (int(args, 2)?, int(args, 4)?);
        let [bx, by, bz] = block(cfg);
        let [gx, gy, gz] = grid(cfg);
        require(
            bx > 0 && by == 1 && bz == 1 && gx > 0 && gy == 1 && gz == 1,
            "mask: needs a 1-D grid and block",
        )?;
        Ok(vec![product(&[n_pad, total_pad, 2])?])
    }
}

/// llama.cpp's `flash_attn_mask_to_KV_max<8>(mask, kv_max, ne30, s31, s33)`.
struct FattnKvMax;

// SAFETY: `cuda/fattn/fattn-common.cuh`, `flash_attn_mask_to_KV_max<8>`,
// launched with grid (tiles, 1, 1) and block (128, 1, 1) (both checked; the
// kernel's `sequence` is blockIdx.y = 0 and its `jt` is blockIdx.x < tiles).
// It reads half2 mask[(jt * 8 + j) * s31 + kv0 / 2 + tid] for j < 8, tid <
// 128 and kv0 = 256 * m, m < ne30, so below tiles * 8 * s31 half2 provided
// s31 >= 128 * ne30 (checked); that is the mask extent, in bytes. It writes
// kv_max[jt] from thread 0 of each block: every one of the `tiles` elements
// of the output, and nothing else.
unsafe impl Kernel for FattnKvMax {
    const MODULE: &'static str = "aie_prefill_attention";
    const PTX: &'static str = ptx::PREFILL_ATTENTION;
    const PARAMS: &'static [Ty] = &[Ty::BytesIn, Ty::U32Out, Ty::I32, Ty::I64, Ty::I64];

    fn entry(&self) -> String {
        ptx_entry(Self::PTX, "flash_attn_mask_to_KV_maxILi8E")
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (ne30, s31) = (int(args, 2)?, int(args, 3)?);
        let [tiles, gy, gz] = grid(cfg);
        require(
            block(cfg) == [128, 1, 1] && gy == 1 && gz == 1 && tiles > 0,
            "kv_max: needs grid (tiles, 1, 1) and 128-thread blocks",
        )?;
        require(
            ne30 > 0 && s31 >= product(&[ne30, 128])?,
            "kv_max: a mask row is shorter than the columns scanned",
        )?;
        Ok(vec![product(&[tiles, FATTN_COLS1, s31, 4])?, tiles])
    }
}

/// llama.cpp's `flash_attn_ext_f16<dim, dim, 8, 8, false, false, false, F16, F16>`.
struct FattnMma {
    dim: usize,
}

// SAFETY: `cuda/fattn/fattn-mma-f16.cuh`, `flash_attn_ext_f16` for head size
// D = `dim` (64 or 128), 8 queries x 8 heads per tile, one sequence, no
// sinks, no KV rows, no bias, no soft cap. Parameter names are llama.cpp's.
// `extents` checks: ne00 = ne10 = D; n = ne01 queries (the `Fastdiv`
// divisor), n_kv = ne12 kv heads, ne02 = n_head heads with n_head / n_kv a
// multiple of 8, ne03 = ne13 = 1, ne11 = total_pad a multiple of 256, the K
// and V rows `D / 2` half2 apart (s11 = s21) and heads `total_pad * D / 2`
// apart (s12 = s22), s13 = s23 = 0; mask rows ne31 >= n of s31 = total_pad
// halves, ne32 = ne33 = 1, s32 = s33 = 0; grid (tiles, 1, 1) with tiles =
// ceil(n / 8) * (n_head / 8), block (32, 4, 1), and shared memory at least
// `fattn_shared_bytes`; every product below fits the kernel's 32-bit ints.
// Then, in the kernel: with gridDim.x equal to the number of output tiles
// (iter_j * iter_z_gqa * ne12 * ne03), block b's range of the stream-k
// space is exactly the iter_k work items of tile b, so each block runs
// `process_tile` once over a whole tile, with `is_fixup` and `needs_fixup`
// false, and the metadata pointer (null here) is used only on the fixup
// paths, as are the null sinks and KV-rows pointers (null checks / unused
// flags). Tile (jt, zt_gqa, z_KV) reads Q float2 at (z_KV * group + zt_gqa
// * 8 + c) * s02 + (jt * 8 + j) * s01 + k, c < 8, j < 8 with
// jt * 8 + j < n (rows past ne01 are replaced by zeros, not read), k < D /
// 2: below (n_head - 1) * s02 + (n - 1) * s01 + D / 2, the Q extent (in
// floats, twice that). K and V half2 at z_KV * s12 + r * s11 + k, r < ne11
// rounded up to its tile of 64 (ne11 is a multiple of 256 so none is
// partial), k < D / 2: below n_kv * total_pad * D halves. The mask at row
// fastmodulo(jt * 8 + j, n) < n, column < ne11: below n * s31 <= ne31 *
// s31 halves. KV_max[jt] for jt < ceil(n / 8) (the extent of that input).
// It writes dst float2 at ((zt_Q) * (D / 2)) + j * n_head * D / 2 + c * D /
// 2 + k for the same j < n - jt * 8, c, k, which over all tiles is every
// element of the n * n_head * D floats (group % 8 == 0 so every head is
// in a tile) and nothing else.
unsafe impl Kernel for FattnMma {
    const MODULE: &'static str = "aie_prefill_attention";
    const PTX: &'static str = ptx::PREFILL_ATTENTION;
    const PARAMS: &'static [Ty] = &[
        Ty::F32In2,   // 0 Q
        Ty::BytesIn,  // 1 K
        Ty::BytesIn,  // 2 V
        Ty::BytesIn,  // 3 mask
        Ty::Null,     // 4 sinks
        Ty::U32In,    // 5 KV_max
        Ty::Null,     // 6 KV rows
        Ty::F32Out,   // 7 dst
        Ty::Null,     // 8 dst_meta
        Ty::F32,      // 9 scale
        Ty::F32,      // 10 max_bias
        Ty::F32,      // 11 m0
        Ty::F32,      // 12 m1
        Ty::U32,      // 13 n_head_log2
        Ty::F32,      // 14 logit_softcap
        Ty::I32,      // 15 ne00
        Ty::Fastdiv,  // 16 ne01
        Ty::I32,      // 17 ne02
        Ty::I32,      // 18 ne03
        Ty::I32,      // 19 s01
        Ty::I32,      // 20 s02
        Ty::I32,      // 21 s03
        Ty::I32,      // 22 ne10
        Ty::I32,      // 23 ne11
        Ty::I32,      // 24 ne12
        Ty::I32,      // 25 ne13
        Ty::I32,      // 26 s11
        Ty::I32,      // 27 s12
        Ty::I64,      // 28 s13
        Ty::I32,      // 29 s21
        Ty::I32,      // 30 s22
        Ty::I64,      // 31 s23
        Ty::I32,      // 32 ne31
        Ty::I32,      // 33 ne32
        Ty::I32,      // 34 ne33
        Ty::I32,      // 35 s31
        Ty::I64,      // 36 s32
        Ty::I64,      // 37 s33
        Ty::NullBias, // 38 bias
    ];

    fn entry(&self) -> String {
        ptx_entry(
            Self::PTX,
            &format!(
                "flash_attn_ext_f16ILi{0}ELi{0}ELi8ELi8ELb0ELb0ELb0E",
                self.dim
            ),
        )
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let d = self.dim;
        let shared = fattn_shared_bytes(d)
            .ok_or_else(|| candle_core::Error::msg("fattn: unsupported head size"))?;
        let (ne00, n, ne02, ne03) = (
            int(args, 15)?,
            divisor(args, 16)?,
            int(args, 17)?,
            int(args, 18)?,
        );
        let (s01, s02) = (int(args, 19)?, int(args, 20)?);
        let (ne10, total_pad, n_kv, ne13) = (
            int(args, 22)?,
            int(args, 23)?,
            int(args, 24)?,
            int(args, 25)?,
        );
        let (s11, s12, s13) = (int(args, 26)?, int(args, 27)?, int(args, 28)?);
        let (s21, s22, s23) = (int(args, 29)?, int(args, 30)?, int(args, 31)?);
        let (ne31, ne32, ne33) = (int(args, 32)?, int(args, 33)?, int(args, 34)?);
        let (s31, s32, s33) = (int(args, 35)?, int(args, 36)?, int(args, 37)?);
        let half_d = d / 2;
        require(
            ne00 == d && ne10 == d && ne03 == 1 && ne13 == 1 && ne32 == 1 && ne33 == 1,
            "fattn: head size or batch counts are not the kernel's",
        )?;
        require(
            n > 0
                && n_kv > 0
                && ne02 % (FATTN_COLS2 * n_kv) == 0
                && total_pad > 0
                && total_pad % FATTN_KV_PAD == 0,
            "fattn: heads or lengths out of range",
        )?;
        require(
            s11 == half_d
                && s21 == half_d
                && s12 == product(&[total_pad, half_d])?
                && s22 == s12
                && s13 == 0
                && s23 == 0
                && s31 == total_pad
                && s32 == 0
                && s33 == 0
                && ne31 >= n,
            "fattn: K, V or mask strides are not the kernel's",
        )?;
        let tiles_x = n.div_ceil(FATTN_COLS1);
        let tiles = product(&[tiles_x, ne02 / FATTN_COLS2])?;
        let [gx, gy, gz] = grid(cfg);
        require(
            gx == tiles && gy == 1 && gz == 1 && block(cfg) == [32, FATTN_WARPS, 1],
            "fattn: the grid must be one block per output tile",
        )?;
        require(
            cfg.shared_mem_bytes as usize >= shared,
            "fattn: not enough shared memory",
        )?;
        // the kernel's index arithmetic is 32-bit
        let q_f2 = product(&[ne02 - 1, s02])?
            .checked_add(product(&[n - 1, s01])?)
            .and_then(|x| x.checked_add(half_d))
            .ok_or_else(|| candle_core::Error::msg("fattn: Q extent overflows"))?;
        let kv_half = product(&[n_kv, total_pad, d])?;
        let mask_half = product(&[ne31, s31])?;
        let out = product(&[n, ne02, d])?;
        require(
            [q_f2, kv_half / 2, mask_half / 2, out / 2, s01, s02]
                .iter()
                .all(|x| *x < i32::MAX as usize / 2),
            "fattn: sizes overflow the kernel's 32-bit indices",
        )?;
        Ok(vec![
            product(&[q_f2, 2])?,
            product(&[kv_half, 2])?,
            product(&[kv_half, 2])?,
            product(&[mask_half, 2])?,
            tiles_x,
            out,
        ])
    }
}

/// Whether the kernels' tile code can run on this device: llama.cpp's
/// Volta (`m8n8k4`) tensor-core path, which is what sm_70 and sm_72 take
/// (the PTX is built for sm_70).
pub(crate) fn fattn_device_ok(device: &Device) -> bool {
    let Device::Cuda(dev) = device else {
        return false;
    };
    dev.cuda_stream()
        .context()
        .compute_capability()
        .is_ok_and(|cc| cc.0 == 7 && cc.1 < 5)
}

/// Query head groups the kernel takes (`n_head / n_kv` a multiple of this)
/// and head sizes.
pub(crate) fn fattn_supported(n_head: usize, n_kv: usize, dim: usize) -> bool {
    n_kv > 0 && n_head.is_multiple_of(FATTN_COLS2 * n_kv) && fattn_shared_bytes(dim).is_some()
}

/// `cuda/prefill_attention.cu`. The caller ([`crate::prefill_attention`])
/// has checked shapes and types.
///
/// `q`: `(1, n_head, n, dim)`, `k` and `v`: `(1, n_kv, total, dim)`, all
/// F32, `k` and `v` contiguous, `total >= n`; the `n` queries sit at
/// positions `total - n ..`.
pub(crate) fn prefill_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    window: Option<usize>,
) -> Result<Tensor> {
    let (b, n_head, n, dim) = q.dims4()?;
    let (b_k, n_kv, total, dim_k) = k.dims4()?;
    if b != 1
        || b_k != 1
        || dim_k != dim
        || v.dims4()? != (1, n_kv, total, dim)
        || total < n
        || n == 0
        || !fattn_supported(n_head, n_kv, dim)
        || [q, k, v].iter().any(|t| t.dtype() != DType::F32)
        || !k.is_contiguous()
        || !v.is_contiguous()
        || q.stride()[3] != 1
    {
        bail!("prefill_attention kernel: unsupported inputs");
    }
    let msg = |w: &str| candle_core::Error::msg(format!("prefill_attention: {w} too large"));
    let total_pad = total.next_multiple_of(FATTN_KV_PAD);
    let n_pad = n.next_multiple_of(FATTN_COLS1);
    let to_i32 = |x: usize, w: &str| i32::try_from(x).map_err(|_| msg(w));
    let [_, s_head, s_tok, _] = *q.stride() else {
        bail!("prefill_attention kernel: q is not 4-D");
    };
    if !s_head.is_multiple_of(2) || !s_tok.is_multiple_of(2) {
        bail!("prefill_attention kernel: q strides are odd");
    }
    let start = total - n;
    let window_i = match window {
        Some(w) => to_i32(w.max(1), "window").unwrap_or(i32::MAX),
        None => 0,
    };

    let (q_s, q_l) = q.storage_and_layout();
    let (k_s, k_l) = k.storage_and_layout();
    let (v_s, v_l) = v.storage_and_layout();
    let (Storage::Cuda(qc), Storage::Cuda(kc), Storage::Cuda(vc)) = (&*q_s, &*k_s, &*v_s) else {
        bail!("prefill_attention kernel: inputs are not on a CUDA device");
    };
    let dev: CudaDevice = qc.device().clone();
    let q_slice = qc.as_cuda_slice::<f32>()?;
    let q_view = q_slice.slice(q_l.start_offset()..q_slice.len());
    let kv_len = n_kv * total * dim;
    let span = |l: &candle_core::Layout| l.start_offset()..l.start_offset() + kv_len;
    let k_view = kc.as_cuda_slice::<f32>()?.slice(span(k_l));
    let v_view = vc.as_cuda_slice::<f32>()?.slice(span(v_l));

    let pad_out = n_kv * total_pad * dim;
    let elems = u32::try_from(pad_out.div_ceil(256).min(4096)).map_err(|_| msg("kv"))?;
    let to_f16 = LaunchConfig {
        grid_dim: (elems, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let f16_of = |view| -> Result<_> {
        let [out] = take(launch(
            &dev,
            &FattnToF16,
            &mut [
                Arg::InF32(view),
                Arg::OutBytes(pad_out * 2),
                Arg::I32(to_i32(n_kv, "n_kv")?),
                Arg::I32(to_i32(total, "total")?),
                Arg::I32(to_i32(total_pad, "total")?),
                Arg::I32(to_i32(dim, "dim")?),
            ],
            to_f16,
        )?)?;
        Ok(out)
    };
    let k16 = f16_of(k_view)?;
    let v16 = f16_of(v_view)?;

    let mask_elems = n_pad * total_pad;
    let [mask] = take(launch(
        &dev,
        &FattnMask,
        &mut [
            Arg::OutBytes(mask_elems * 2),
            Arg::I32(to_i32(n, "n")?),
            Arg::I32(to_i32(n_pad, "n")?),
            Arg::I32(to_i32(total, "total")?),
            Arg::I32(to_i32(total_pad, "total")?),
            Arg::I32(to_i32(start, "start")?),
            Arg::I32(window_i),
        ],
        LaunchConfig {
            grid_dim: (
                u32::try_from(mask_elems.div_ceil(256).min(4096)).map_err(|_| msg("mask"))?,
                1,
                1,
            ),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        },
    )?)?;

    let tiles_x = n.div_ceil(FATTN_COLS1);
    let [kv_max] = take(launch(
        &dev,
        &FattnKvMax,
        &mut [
            mask.as_arg(),
            Arg::OutU32(tiles_x),
            Arg::I32(to_i32(total_pad / FATTN_KV_PAD, "total")?),
            Arg::I64(i64::try_from(total_pad / 2).map_err(|_| msg("total"))?),
            Arg::I64(0),
        ],
        LaunchConfig {
            grid_dim: (u32::try_from(tiles_x).map_err(|_| msg("n"))?, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        },
    )?)?;

    let tiles = tiles_x * (n_head / FATTN_COLS2);
    let half_d = to_i32(dim / 2, "dim")?;
    let kv_head = to_i32(total_pad * (dim / 2), "total")?;
    let out_len = n * n_head * dim;
    let [out] = take(launch(
        &dev,
        &FattnMma { dim },
        &mut [
            Arg::InF32(q_view),
            k16.as_arg(),
            v16.as_arg(),
            mask.as_arg(),
            Arg::Null,
            kv_max.as_arg(),
            Arg::Null,
            Arg::OutF32(out_len),
            Arg::Null,
            Arg::F32(scale),
            Arg::F32(0.0),
            Arg::F32(0.0),
            Arg::F32(0.0),
            Arg::U32(0),
            Arg::F32(0.0),
            Arg::I32(to_i32(dim, "dim")?),
            Arg::Fastdiv(u32::try_from(n).map_err(|_| msg("n"))?),
            Arg::I32(to_i32(n_head, "n_head")?),
            Arg::I32(1),
            Arg::I32(to_i32(s_tok / 2, "q")?),
            Arg::I32(to_i32(s_head / 2, "q")?),
            Arg::I32(0),
            Arg::I32(to_i32(dim, "dim")?),
            Arg::I32(to_i32(total_pad, "total")?),
            Arg::I32(to_i32(n_kv, "n_kv")?),
            Arg::I32(1),
            Arg::I32(half_d),
            Arg::I32(kv_head),
            Arg::I64(0),
            Arg::I32(half_d),
            Arg::I32(kv_head),
            Arg::I64(0),
            Arg::I32(to_i32(n_pad, "n")?),
            Arg::I32(1),
            Arg::I32(1),
            Arg::I32(to_i32(total_pad, "total")?),
            Arg::I64(0),
            Arg::I64(0),
            Arg::NullBias,
        ],
        LaunchConfig {
            grid_dim: (u32::try_from(tiles).map_err(|_| msg("tiles"))?, 1, 1),
            block_dim: (32, FATTN_WARPS as u32, 1),
            shared_mem_bytes: fattn_shared_bytes(dim)
                .and_then(|s| u32::try_from(s).ok())
                .ok_or_else(|| msg("shared memory"))?,
        },
    )?)?;

    drop((q_s, k_s, v_s));
    Ok(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out.into_f32()?, dev)),
        (n, n_head * dim),
        BackpropOp::none(),
        false,
    ))
}

/// `launch` must refuse, without launching, arguments the kernel's extents
/// do not accept (skipped without a GPU).
#[cfg(test)]
mod tests {
    use super::*;

    /// The shared memory sizes of `mmq_get_nbytes_shared` (dp4a layout,
    /// mmq_y 128), worked out from the vendored header's tile sizes, which
    /// `nvcc` static_asserted when they were copied into `mmq_type`.
    #[test]
    fn mmq_shared_memory_sizes() {
        let q4k = mmq_type(GgmlDType::Q4K).unwrap();
        assert_eq!(mmq_shared_bytes(&q4k, 64), 28_992);
        assert_eq!(mmq_shared_bytes(&q4k, 128), 38_464);
        // every type fits sm_70's 96 KiB, and the larger ones need the
        // raised limit (above 48 KiB)
        for t in [GgmlDType::Q5K, GgmlDType::Q6K, GgmlDType::Q8_0] {
            let t = mmq_type(t).unwrap();
            assert!(mmq_shared_bytes(&t, 128) <= 96 * 1024);
        }
        let q8 = mmq_type(GgmlDType::Q8_0).unwrap();
        assert!(mmq_shared_bytes(&q8, 128) > 48 * 1024);
    }
    use candle_core::Device;

    /// Every kernel's `PARAMS` agrees with the `.param` list of its entry in
    /// the compiled PTX (count, sizes and kinds). Needs no GPU.
    #[test]
    fn params_match_the_ptx_signatures() {
        use crate::launch::tests::assert_signature as check;
        check(&TopkSoftmax);
        check(&SumPairs);
        check(&MmqRowScale);
        check(&MmqSum);
        check(&DecodeGather);
        check(&DecodeKvMax);
        check(&FattnToF16);
        check(&FattnMask);
        check(&FattnKvMax);
        check(&Quantize);
        for dt in [
            GgmlDType::Q8_0,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
        ] {
            let q = moe_quant(dt).unwrap();
            check(&GateUp(q));
            check(&Down(q));
            check(&GateUpTiled(q));
            check(&DownTiled(q));
            let ty = mmq_type(dt).unwrap();
            for mmq_x in [64, 128] {
                check(&MmqTile { ty, mmq_x });
            }
        }
        for l in [MmqLayout::Ds4, MmqLayout::D4] {
            check(&MmqQuantizeX(l));
            check(&MmqSiluQuantize(l));
        }
        for dim in [64, 128] {
            check(&FattnMma { dim });
            check(&DecodeTile { dim, f16: true });
            check(&DecodeTile { dim, f16: false });
            check(&DecodeCombine { dim });
        }
        check(&DecodeTile {
            dim: 256,
            f16: true,
        });
        check(&DecodeTile {
            dim: 256,
            f16: false,
        });
        check(&DecodeCombine { dim: 256 });
    }

    /// `nbytes_shared_total` of llama.cpp's `ggml_cuda_flash_attn_ext_mma_f16_case`
    /// for 8 x 8 columns on Volta, worked out from the vendored header's
    /// configuration (which `prefill_attention.cu` static_asserts).
    #[test]
    fn fattn_shared_memory_sizes() {
        assert_eq!(fattn_shared_bytes(128), Some(34_816));
        assert_eq!(fattn_shared_bytes(64), Some(18_432));
        assert_eq!(fattn_shared_bytes(96), None);
    }

    /// The block counts of llama.cpp's `launch_fattn` for the shapes of one
    /// decoding sequence (Qwen3-30B-A3B: 32 heads, 4 kv heads) on 80 SMs.
    #[test]
    fn parallel_blocks_follow_llama_cpp() {
        // 4 tiles, 2 blocks per SM: 160 blocks per wave. 4 * 40 fills it
        // exactly, but only 65 key tiles exist
        assert_eq!(decode_parallel_blocks(2, 80, 4, 65), 40);
        assert_eq!(decode_parallel_blocks(2, 80, 4, 4), 4);
        // never fewer than two (the combine step always runs)
        assert_eq!(decode_parallel_blocks(1, 80, 4, 2), 2);
        // many tiles already fill the waves: no more blocks than the occupancy
        assert_eq!(decode_parallel_blocks(2, 80, 4096, 4), 2);
    }

    #[test]
    fn ptx_entries_are_found_by_template_arguments() {
        let ptx = ".visible .entry plain(\n.entry _Z18flash_attn_ext_f16ILi128ELi128EEv(\n.entry _Z18flash_attn_ext_f16ILi64ELi64EEv(\n";
        assert_eq!(
            ptx_entry(ptx, "flash_attn_ext_f16ILi64E"),
            "_Z18flash_attn_ext_f16ILi64ELi64EEv"
        );
        assert_eq!(ptx_entry(ptx, "plain"), "plain");
        assert_eq!(ptx_entry(ptx, "nope"), "missing_entry");
    }

    fn cfg(grid: (u32, u32, u32)) -> LaunchConfig {
        LaunchConfig {
            grid_dim: grid,
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    #[test]
    fn launch_refuses_bad_sizes_and_grids() {
        let Ok(Device::Cuda(dev)) = Device::new_cuda(0) else {
            eprintln!("no CUDA device: skipped");
            return;
        };
        let (rows, cols) = (2usize, 64usize);
        let x = dev.alloc_zeros::<f32>(rows * cols).unwrap();
        let short = dev.alloc_zeros::<f32>(rows * cols - 1).unwrap();
        let bytes = rows * cols / Q8_1_BLOCK * Q8_1_BLOCK_BYTES;
        let good_grid = (1, rows as u32, 1);
        let run = |x: &candle_core::cuda::cudarc::driver::CudaSlice<f32>,
                   out: usize,
                   grid: (u32, u32, u32)| {
            launch(
                &dev,
                &Quantize,
                &mut [
                    Arg::InF32(x.as_view()),
                    Arg::OutBytes(out),
                    Arg::I32(cols as i32),
                ],
                cfg(grid),
            )
        };
        // the control: a right launch goes through
        assert_eq!(run(&x, bytes, good_grid).unwrap().len(), 1);
        // wrong-size output (the kernel writes every byte, so exact)
        assert!(run(&x, bytes - 1, good_grid).is_err());
        assert!(run(&x, bytes + 1, good_grid).is_err());
        // too-short input
        assert!(run(&short, bytes, good_grid).is_err());
        // wrong grid: too wide, too narrow
        assert!(run(&x, bytes, (2, rows as u32, 1)).is_err());
        assert!(run(&x, bytes, (0, rows as u32, 1)).is_err());
    }

    #[test]
    fn launch_refuses_misaligned_byte_inputs() {
        let Ok(Device::Cuda(dev)) = Device::new_cuda(0) else {
            eprintln!("no CUDA device: skipped");
            return;
        };
        // Down takes byte inputs: down, actq (shapes are irrelevant, the
        // alignment is refused before any launch)
        let big = dev.alloc_zeros::<u8>(4096).unwrap();
        let ids = dev.alloc_zeros::<u32>(1).unwrap();
        let w = dev.alloc_zeros::<f32>(1).unwrap();
        let quant = moe_quant(GgmlDType::Q8_0).unwrap();
        let try_with = |off: usize| {
            launch(
                &dev,
                &Down(quant),
                &mut [
                    Arg::InBytes(big.slice(off..off + 2048)),
                    Arg::InBytes(big.slice(2048..4096)),
                    Arg::InU32(ids.as_view()),
                    Arg::InF32(w.as_view()),
                    Arg::OutF32(32),
                    Arg::I32(1),
                    Arg::I32(1),
                    Arg::I32(32),
                    Arg::I32(32),
                ],
                LaunchConfig {
                    grid_dim: (8, 1, 1),
                    block_dim: (32, 4, 1),
                    shared_mem_bytes: 0,
                },
            )
        };
        let err = try_with(1).err().expect("a misaligned input is refused");
        assert!(err.to_string().contains("aligned"), "{err}");
    }
}
