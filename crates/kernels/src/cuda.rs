//! Launching the kernels in `cuda/`. All of this crate's `unsafe` is here.

#![allow(unsafe_code)]

use candle_core::backend::BackendStorage;
use candle_core::cuda::cudarc::driver::{CudaStream, LaunchConfig, PushKernelArg};
use candle_core::cuda::{CudaDevice, WrapErr};
use candle_core::op::BackpropOp;
use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{CudaStorage, DType, Result, Storage, Tensor, bail};

mod ptx {
    include!(concat!(env!("OUT_DIR"), "/ptx.rs"));
}

/// `cuda/routing.cu` keeps up to 8 experts per lane of a 32-lane warp.
pub(crate) const ROUTING_MAX_EXPERTS: usize = 256;
/// ... and lane j keeps the j-th pick.
pub(crate) const ROUTING_MAX_K: usize = 32;

/// `topk_softmax_f32`: see `cuda/routing.cu`. The caller has checked the
/// dtype, the device and the limits above; they are checked again here
/// because the launch's soundness rests on them.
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
    let func = dev.get_or_load_custom_func("topk_softmax_f32", "aie_routing", ptx::ROUTING)?;

    // SAFETY: allocation only; the memory is uninitialised until the launch
    // below, which writes every one of the n_tok * k elements of both (lane
    // j < k of the warp for token t writes element t * k + j), and neither
    // is read before that.
    let ids = unsafe { dev.alloc::<u32>(out_len)? };
    // SAFETY: as for `ids`.
    let weights = unsafe { dev.alloc::<f32>(out_len)? };

    let (n_exp_i, k_i, norm_i) = (n_exp as i32, k as i32, i32::from(normalize));
    let mut b = func.builder();
    b.arg(&src);
    b.arg(&ids);
    b.arg(&weights);
    b.arg(&n_tok_i);
    b.arg(&n_exp_i);
    b.arg(&k_i);
    b.arg(&norm_i);
    let cfg = LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    // SAFETY: the seven arguments match `topk_softmax_f32`'s signature in
    // order and type (const float*, uint32_t*, float*, then four ints).
    // `src` holds exactly n_tok * n_exp floats (sliced above) and the kernel
    // reads row t only for t < n_tok and only experts e < n_exp; it writes
    // ids/weights at t * k + j for t < n_tok, j < k, inside the n_tok * k
    // elements allocated. n_exp <= 256 and k <= 32 were checked above, the
    // limits the kernel's per-lane arrays rely on. The kernel clamps every
    // logit to a finite value, so each pick is an expert < n_exp even for
    // NaN or infinite input (candle's expert kernels index by these ids). The launch is queued on
    // the device's stream, after the work that produced `logits`; the
    // buffers outlive it because candle's stream orders their reuse.
    unsafe { b.launch(cfg) }.w()?;
    drop(storage);

    let wrap = |s: CudaStorage| {
        Tensor::from_storage(Storage::Cuda(s), (n_tok, k), BackpropOp::none(), false)
    };
    Ok((
        wrap(CudaStorage::wrap_cuda_slice(ids, dev.clone())),
        wrap(CudaStorage::wrap_cuda_slice(weights, dev)),
    ))
}

/// Bytes of one q8_1 block (`half2` scale and sum, 32 `int8`).
const Q8_1_BLOCK_BYTES: usize = 36;
/// Elements per q8_1 block.
const Q8_1_BLOCK: usize = 32;

/// The kernel family for a weight type in `cuda/moe_ffn.cu`, with its block
/// size in elements.
fn moe_suffix(dtype: GgmlDType) -> Option<(&'static str, usize)> {
    match dtype {
        GgmlDType::Q8_0 => Some(("q8_0", 32)),
        GgmlDType::Q4K => Some(("q4k", 256)),
        GgmlDType::Q5K => Some(("q5k", 256)),
        GgmlDType::Q6K => Some(("q6k", 256)),
        _ => None,
    }
}

/// Whether `cuda/moe_ffn.cu` takes these shapes and types (see
/// [`crate::moe_ffn`]); `None` when it doesn't.
pub(crate) fn moe_ffn_supported(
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
        && gate.dtype() == up.dtype()
        && gate.shape() == up.shape()
        && down.shape().dims3().ok()? == (n_exp, width, ff)
        && w1 == width
        && [gate.device(), up.device(), down.device()]
            .iter()
            .all(|d| d.same_device(xs.device()));
    // one launch's grid takes at most 65535 (token, expert) pairs
    let (tokens, k) = ids.dims2().ok()?;
    let x_tokens = xs.dims2().ok()?.0;
    let pairs_fit =
        k > 0 && tokens == x_tokens && tokens.checked_mul(k).is_some_and(|p| p <= 65_535);
    let (_, gq) = moe_suffix(gate.dtype())?;
    let (_, dq) = moe_suffix(down.dtype())?;
    (ok && pairs_fit && n_exp > 0 && width > 0 && ff > 0 && width % gq == 0 && ff % dq == 0)
        .then_some(())
}

/// The device pointer of a weight stack `[n_exp, rows, cols]`, after checking
/// that its buffer holds every block the kernels may read.
fn weight_ptr<'a>(
    w: &'a QTensor,
    stream: &'a CudaStream,
) -> Result<(u64, candle_core::cuda::cudarc::driver::SyncOnDrop<'a>)> {
    let (n_exp, rows, cols) = w.shape().dims3()?;
    let dtype = w.dtype();
    let need = n_exp
        .checked_mul(rows)
        .and_then(|n| n.checked_mul(cols / dtype.block_size()))
        .and_then(|n| n.checked_mul(dtype.type_size()))
        .ok_or_else(|| candle_core::Error::msg("moe_ffn: expert stack size overflows"))?;
    if w.storage_size_in_bytes() < need {
        bail!(
            "moe_ffn: a {dtype:?} stack [{n_exp}, {rows}, {cols}] needs {need} bytes, its buffer has {}",
            w.storage_size_in_bytes()
        );
    }
    let (ptr, guard) = w.device_ptr_with_guard(stream)?;
    Ok((ptr as u64, guard))
}

fn int(n: usize, what: &str) -> Result<i32> {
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
    if t2 != tokens || weights.dims2()? != (tokens, k) || weights.dtype() != DType::F32 || k == 0 {
        bail!("moe_ffn kernel: ids/weights must be [{tokens}, k] u32/f32");
    }
    if tokens == 0 {
        return Tensor::zeros((0, width), DType::F32, xs.device());
    }
    let (gsuf, _) = moe_suffix(gate.dtype()).expect("checked above");
    let (dsuf, _) = moe_suffix(down.dtype()).expect("checked above");
    let pairs = tokens
        .checked_mul(k)
        .ok_or_else(|| candle_core::Error::msg("moe_ffn: pairs overflow"))?;
    let (k_i, n_exp_i, ff_i, width_i) = (
        int(k, "k")?,
        int(n_exp, "experts")?,
        int(ff, "ff")?,
        int(width, "width")?,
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
    let id = ids_c.as_cuda_slice::<u32>()?;
    let id = id.slice(ids_l.start_offset()..ids_l.start_offset() + pairs);
    let wt = w_c.as_cuda_slice::<f32>()?;
    let wt = wt.slice(w_l.start_offset()..w_l.start_offset() + pairs);

    let stream = dev.cuda_stream();
    let (gate_p, _g1) = weight_ptr(gate, &stream)?;
    let (up_p, _g2) = weight_ptr(up, &stream)?;
    let (down_p, _g3) = weight_ptr(down, &stream)?;

    let load = |name: String| dev.get_or_load_custom_func(&name, "aie_moe_ffn", ptx::MOE_FFN);
    let quantize = load("aie_quantize_q8_1".into())?;
    let gate_up = load(format!("aie_moe_gate_up_{gsuf}"))?;
    let down_k = load(format!("aie_moe_down_{dsuf}"))?;

    // SAFETY: allocation only. Each buffer is written in full by the launch
    // that follows it before any launch reads it: the quantize kernel writes
    // every block of its rows (one warp per 32-element block, cols % 32 == 0
    // since width and ff are multiples of a block size >= 32); gate_up writes
    // act[p * ff + row] for every p < pairs, row < ff; down writes
    // out[t * width + row] for every t < tokens, row < width.
    let mut xq = unsafe { dev.alloc::<u8>(xq_bytes)? };
    // SAFETY: as for `xq`.
    let mut act = unsafe { dev.alloc::<f32>(act_elems)? };
    // SAFETY: as for `xq`.
    let mut actq = unsafe { dev.alloc::<u8>(actq_bytes)? };
    // SAFETY: as for `xq`.
    let mut out = unsafe { dev.alloc::<f32>(x_elems)? };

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
    let mut b = quantize.builder();
    b.arg(&x);
    b.arg(&mut xq);
    b.arg(&width_i);
    // SAFETY: `aie_quantize_q8_1(const float* x, block_q8_1* y, int cols)`.
    // The grid covers rows < tokens (y) and ix < cols (threads past cols
    // return); it reads x[row * width + ix] inside the tokens * width floats
    // of `x` and writes block row * width/32 + ix/32, inside the
    // tokens * width / 32 blocks of `xq` (36 bytes each, as allocated).
    unsafe { b.launch(quant_cfg(tokens_u, width)?) }.w()?;

    // 2: gate, up -> act
    let mut b = gate_up.builder();
    b.arg(&gate_p);
    b.arg(&up_p);
    b.arg(&xq);
    b.arg(&id);
    b.arg(&mut act);
    b.arg(&k_i);
    b.arg(&n_exp_i);
    b.arg(&ff_i);
    b.arg(&width_i);
    // SAFETY: `aie_moe_gate_up_*(const void* gate, const void* up, const
    // block_q8_1* xq, const uint32_t* ids, float* act, int k, int n_exp, int
    // ff, int width)`, arguments in that order. Pair p < pairs reads ids[p]
    // (pairs ids), token p / k < tokens of `xq`, and for an id e < n_exp
    // (checked in the kernel) the row's width / qk blocks of expert e, inside
    // the n_exp * ff * width / qk blocks `weight_ptr` checked each stack's
    // buffer holds; gate and up have the same shape and type (checked). It
    // writes act[p * ff + row], row < ff, inside the pairs * ff floats.
    unsafe { b.launch(warp_rows(ff, pairs_u)?) }.w()?;

    // 3: act -> actq
    let mut b = quantize.builder();
    b.arg(&act);
    b.arg(&mut actq);
    b.arg(&ff_i);
    // SAFETY: as step 1, with pairs rows of ff (ff % 32 == 0).
    unsafe { b.launch(quant_cfg(pairs_u, ff)?) }.w()?;

    // 4: down, weighted sum -> out
    let mut b = down_k.builder();
    b.arg(&down_p);
    b.arg(&actq);
    b.arg(&id);
    b.arg(&wt);
    b.arg(&mut out);
    b.arg(&k_i);
    b.arg(&n_exp_i);
    b.arg(&width_i);
    b.arg(&ff_i);
    // SAFETY: `aie_moe_down_*(const void* down, const block_q8_1* actq, const
    // uint32_t* ids, const float* weights, float* out, int k, int n_exp, int
    // width, int ff)`, arguments in that order. Token t < tokens reads ids
    // and weights at t * k + j < pairs, actq row p < pairs, and for e < n_exp
    // the row's ff / qk blocks of expert e of the down stack, whose shape
    // [n_exp, width, ff] and buffer size were checked. It writes
    // out[t * width + row], row < width, inside tokens * width floats.
    unsafe { b.launch(warp_rows(width, tokens_u)?) }.w()?;

    drop((xs_s, ids_s, w_s));
    Ok(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev)),
        (tokens, width),
        BackpropOp::none(),
        false,
    ))
}
