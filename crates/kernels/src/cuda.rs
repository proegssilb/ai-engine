//! Launching the kernels in `cuda/`. The launching itself is in
//! [`crate::launch`]; what is here is each kernel's description (an
//! `unsafe impl` of [`Kernel`], the only `unsafe` in this file) and the safe
//! functions that check shapes, collect buffers and call [`launch`].

#![allow(unsafe_code)]

use crate::launch::{Arg, Kernel, Ty, block, grid, int, launch, product, take};
use candle_core::backend::BackendStorage;
use candle_core::cuda::CudaDevice;
use candle_core::cuda::cudarc::driver::LaunchConfig;
use candle_core::op::BackpropOp;
use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{CudaStorage, DType, Result, Storage, Tensor, bail};

mod ptx {
    include!(concat!(env!("OUT_DIR"), "/ptx.rs"));
}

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
    let args = [
        Arg::InF32(src),
        Arg::OutU32(out_len),
        Arg::OutF32(out_len),
        Arg::I32(n_tok_i),
        Arg::I32(n_exp as i32),
        Arg::I32(k as i32),
        Arg::I32(i32::from(normalize)),
    ];
    let [ids, weights] = take(launch(&dev, &TopkSoftmax, &args, cfg)?)?;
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
        &[Arg::InF32(x), Arg::OutBytes(xq_bytes), Arg::I32(width_i)],
        quant_cfg(tokens_u, width)?,
    )?)?;
    // 2: gate, up -> act
    let [act] = take(launch(
        &dev,
        &GateUp(gate_q),
        &[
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
        &[act.as_arg(), Arg::OutBytes(actq_bytes), Arg::I32(ff_i)],
        quant_cfg(pairs_u, ff)?,
    )?)?;
    // 4: down, weighted sum -> out
    let [out] = take(launch(
        &dev,
        &Down(down_q),
        &[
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
        &[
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
        &[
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
        &[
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
        &[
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
        &[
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

// ---- decode attention ------------------------------------------------------

/// Positions per split of `cuda/decode_attention.cu`.
const ATTN_CHUNK: usize = 64;
/// Its limits: query heads per kv head, and head size.
pub(crate) const ATTN_MAX_GROUP: usize = 16;
pub(crate) const ATTN_MAX_DIM: usize = 256;

/// `aie_decode_attn_split(q, k, v, rows, lens, acc, ml, n_kv, group, dim,
/// max_len, splits, slots, scale, window)`.
struct DecodeSplit;

// SAFETY: `cuda/decode_attention.cu`, `aie_decode_attn_split`. The grid is
// (seqs * n_kv, splits) of 256-thread blocks with `splits` the argument
// (all checked): block x is (seq b = x / n_kv, kv head g = x % n_kv), block y
// is the split s < splits. With n_head = n_kv * group it reads
// q[(b * n_head + g * group + j) * dim + e], inside seqs * n_head * dim;
// lens[b], b < seqs; rows[b * max_len + p] only for p < len <= max_len (the
// kernel clamps len to max_len and ignores a negative one), inside
// seqs * max_len; and k and v at (row * n_kv + g) * dim + e only for
// row < slots (the kernel drops other rows as masked), inside slots * n_kv *
// dim. Its shared arrays hold 16 queries of up to 256 elements and 16 * 64
// scores, which is why group <= 16 and dim <= 256 are checked, and dim % 32
// == 0 gives the at most 8 elements per lane it assumes. It writes
// acc[(part + j) * dim + e] and ml[(part + j) * 2 + {0, 1}] with part =
// ((b * n_kv + g) * splits + s) * group, j < group, e < dim, so inside the
// extents below, and since every block of the grid does so for all j and e,
// every element of both is written.
unsafe impl Kernel for DecodeSplit {
    const MODULE: &'static str = "aie_decode_attention";
    const PTX: &'static str = ptx::DECODE_ATTENTION;
    const PARAMS: &'static [Ty] = &[
        Ty::F32In,
        Ty::F32In,
        Ty::F32In,
        Ty::U32In,
        Ty::U32In,
        Ty::F32Out,
        Ty::F32Out,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::U32,
        Ty::F32,
        Ty::I32,
    ];

    fn entry(&self) -> String {
        "aie_decode_attn_split".into()
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (n_kv, group, dim) = (int(args, 7)?, int(args, 8)?, int(args, 9)?);
        let (max_len, splits, slots) = (int(args, 10)?, int(args, 11)?, int(args, 12)?);
        let [gx, gy, gz] = grid(cfg);
        require(
            block(cfg) == [256, 1, 1] && gz == 1,
            "attn split: needs 256-thread blocks",
        )?;
        require(
            (1..=ATTN_MAX_GROUP).contains(&group)
                && (1..=ATTN_MAX_DIM).contains(&dim)
                && dim % 32 == 0
                && n_kv > 0
                && splits > 0
                && splits == gy
                && gx % n_kv == 0,
            "attn split: group, dim, n_kv or the grid is out of range",
        )?;
        // 32-bit int in the kernel: n_head = n_kv * group, first = s * CHUNK
        require(
            product(&[n_kv, group])? <= i32::MAX as usize
                && product(&[splits, ATTN_CHUNK])? <= i32::MAX as usize,
            "attn split: n_head or the chunk range overflows 32 bits",
        )?;
        let seqs = gx / n_kv;
        let n_head = product(&[n_kv, group])?;
        let part_rows = product(&[seqs, n_head, splits])?;
        let kv = product(&[slots, n_kv, dim])?;
        Ok(vec![
            product(&[seqs, n_head, dim])?,
            kv,
            kv,
            product(&[seqs, max_len])?,
            seqs,
            product(&[part_rows, dim])?,
            product(&[part_rows, 2])?,
        ])
    }
}

/// `aie_decode_attn_combine(acc, ml, out, n_kv, group, dim, splits)`.
struct DecodeCombine;

// SAFETY: `cuda/decode_attention.cu`, `aie_decode_attn_combine`. The grid is
// (seqs * n_head) blocks of at least `dim` threads (checked), block x being
// (seq b = x / n_head, query head h = x % n_head); thread e >= dim returns.
// It reads, for s < splits, ml[at * 2 + {0, 1}] and acc[at * dim + e] with
// at = ((b * n_kv + g) * splits + s) * group + j, g = h / group, j = h %
// group: inside seqs * n_kv * splits * group (times 2, times dim) = the
// extents below. It writes out[(b * n_head + h) * dim + e], e < dim, for
// every block and every such e, which is every element of `out`.
unsafe impl Kernel for DecodeCombine {
    const MODULE: &'static str = "aie_decode_attention";
    const PTX: &'static str = ptx::DECODE_ATTENTION;
    const PARAMS: &'static [Ty] = &[
        Ty::F32In,
        Ty::F32In,
        Ty::F32Out,
        Ty::I32,
        Ty::I32,
        Ty::I32,
        Ty::I32,
    ];

    fn entry(&self) -> String {
        "aie_decode_attn_combine".into()
    }

    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>> {
        let (n_kv, group, dim, splits) =
            (int(args, 3)?, int(args, 4)?, int(args, 5)?, int(args, 6)?);
        let [gx, gy, gz] = grid(cfg);
        let [bx, by, bz] = block(cfg);
        let n_head = product(&[n_kv, group])?;
        // `int n_head = n_kv * group` in the kernel
        require(
            n_head <= i32::MAX as usize,
            "attn combine: n_head overflows 32 bits",
        )?;
        require(
            n_head > 0 && dim > 0 && gx % n_head == 0 && gy == 1 && gz == 1,
            "attn combine: n_kv, group, dim or the grid is out of range",
        )?;
        require(
            bx >= dim && by == 1 && bz == 1,
            "attn combine: needs a block of at least dim threads",
        )?;
        let seqs = gx / n_head;
        let parts = product(&[seqs, n_head, splits])?;
        Ok(vec![
            product(&[parts, dim])?,
            product(&[parts, 2])?,
            product(&[seqs, n_head, dim])?,
        ])
    }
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
) -> Result<Tensor> {
    let (seqs, n_head, dim) = q.dims3()?;
    let (slots, n_kv, dim_k) = k.dims3()?;
    let group = n_head.checked_div(n_kv).unwrap_or(0);
    if dim_k != dim
        || v.dims3()? != (slots, n_kv, dim)
        || group == 0
        || group * n_kv != n_head
        || group > ATTN_MAX_GROUP
        || dim == 0
        || dim % 32 != 0
        || dim > ATTN_MAX_DIM
        || max_len == 0
        || rows.dims1()? != seqs * max_len
        || lens.dims1()? != seqs
        || [q, k, v].iter().any(|t| t.dtype() != DType::F32)
        || [rows, lens].iter().any(|t| t.dtype() != DType::U32)
        || !k.is_contiguous()
        || !v.is_contiguous()
    {
        bail!("decode_attention kernel: unsupported inputs");
    }
    if seqs == 0 {
        return Tensor::zeros((0, n_head * dim), DType::F32, q.device());
    }
    let splits = max_len.div_ceil(ATTN_CHUNK);
    let msg = |w: &str| candle_core::Error::msg(format!("decode_attention: {w} too large"));
    let n_kv_i = i32::try_from(n_kv).map_err(|_| msg("n_kv"))?;
    let (group_i, dim_i) = (group as i32, dim as i32); // group <= 16, dim <= 256
    let max_len_i = i32::try_from(max_len).map_err(|_| msg("max_len"))?;
    let splits_i = i32::try_from(splits).map_err(|_| msg("splits"))?;
    let slots_u = u32::try_from(slots).map_err(|_| msg("pool"))?;
    let window_i = match window {
        Some(w) => i32::try_from(w).unwrap_or(i32::MAX).max(1),
        None => 0,
    };
    let split_blocks = u32::try_from(seqs * n_kv).map_err(|_| msg("seqs"))?;
    let combine_blocks = u32::try_from(seqs * n_head).map_err(|_| msg("seqs"))?;
    let splits_u = u32::try_from(splits)
        .ok()
        .filter(|s| *s <= 65_535)
        .ok_or_else(|| msg("max_len"))?;
    let part_rows = seqs
        .checked_mul(n_head)
        .and_then(|n| n.checked_mul(splits))
        .ok_or_else(|| msg("scratch"))?;
    let acc_len = part_rows.checked_mul(dim).ok_or_else(|| msg("scratch"))?;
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
        .as_cuda_slice::<f32>()?
        .slice(span(k_l, slots * n_kv * dim));
    let vv = vc
        .as_cuda_slice::<f32>()?
        .slice(span(v_l, slots * n_kv * dim));
    let rv = rc.as_cuda_slice::<u32>()?.slice(span(r_l, seqs * max_len));
    let nv = nc.as_cuda_slice::<u32>()?.slice(span(n_l, seqs));

    let split_cfg = LaunchConfig {
        grid_dim: (split_blocks, splits_u, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let [acc, ml] = take(launch(
        &dev,
        &DecodeSplit,
        &[
            Arg::InF32(qv),
            Arg::InF32(kv),
            Arg::InF32(vv),
            Arg::InU32(rv),
            Arg::InU32(nv),
            Arg::OutF32(acc_len),
            Arg::OutF32(part_rows * 2),
            Arg::I32(n_kv_i),
            Arg::I32(group_i),
            Arg::I32(dim_i),
            Arg::I32(max_len_i),
            Arg::I32(splits_i),
            Arg::U32(slots_u),
            Arg::F32(scale),
            Arg::I32(window_i),
        ],
        split_cfg,
    )?)?;
    let combine_cfg = LaunchConfig {
        grid_dim: (combine_blocks, 1, 1),
        block_dim: (dim as u32, 1, 1),
        shared_mem_bytes: 0,
    };
    let [out] = take(launch(
        &dev,
        &DecodeCombine,
        &[
            acc.as_arg(),
            ml.as_arg(),
            Arg::OutF32(out_len),
            Arg::I32(n_kv_i),
            Arg::I32(group_i),
            Arg::I32(dim_i),
            Arg::I32(splits_i),
        ],
        combine_cfg,
    )?)?;

    drop((q_s, k_s, v_s, r_s, n_s));
    Ok(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out.into_f32()?, dev)),
        (seqs, n_head * dim),
        BackpropOp::none(),
        false,
    ))
}

/// `launch` must refuse, without launching, arguments the kernel's extents
/// do not accept (skipped without a GPU).
#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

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
                &[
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
                &[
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
