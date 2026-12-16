//! Launching the kernels in `cuda/`. All of this crate's `unsafe` is here.

#![allow(unsafe_code)]

use candle_core::backend::BackendStorage;
use candle_core::cuda::cudarc::driver::{LaunchConfig, PushKernelArg};
use candle_core::cuda::{CudaDevice, WrapErr};
use candle_core::op::BackpropOp;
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
