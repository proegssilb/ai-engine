//! The one place a CUDA kernel is launched and the one place GPU memory is
//! allocated without zeroing it. Every other piece of this crate's CUDA
//! code is safe Rust, apart from a short `unsafe impl` per kernel (in
//! `cuda.rs`) that says what its CUDA code promises.
//!
//! A caller describes a launch as a list of [`Arg`]s. [`launch`] checks them
//! against the kernel's parameter list, asks the kernel how much of each
//! buffer this launch may touch ([`Kernel::extents`]), refuses to go on if a
//! buffer is shorter, and only then allocates the outputs and launches.

#![allow(unsafe_code)]

use candle_core::cuda::cudarc::driver::sys::{CUdevice_attribute, CUfunction_attribute};
use candle_core::cuda::cudarc::driver::{
    CudaSlice, CudaView, CudaViewMut, DevicePtr, DeviceRepr, DeviceSlice, LaunchConfig,
    PushKernelArg, SyncOnDrop,
};
use candle_core::cuda::{CudaDevice, WrapErr};
use candle_core::quantized::QTensor;
use candle_core::{Device, Result, bail};

/// The alignment `launch` requires of byte inputs (block structs are loaded
/// through wide types).
const BYTES_ALIGN: u64 = 16;

/// Dynamic shared memory a launch may ask for without raising the kernel's
/// limit (CUDA's default).
const DEFAULT_SHARED_BYTES: u32 = 48 * 1024;

/// The type of one parameter of a CUDA kernel. `...In` pointers are read
/// only; `...Out` pointers are written (and the kernel writes every element);
/// `...OutZeroed` pointers are written in places (any subset) and start as
/// zeros.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ty {
    /// `const float*`
    F32In,
    /// `const float2*`: an `f32` input at an 8-byte aligned address
    /// (`launch` checks)
    F32In2,
    /// `const half*`
    F16In,
    /// `const uint32_t*`
    U32In,
    /// `const void*` or a pointer to a block struct: counted in bytes
    BytesIn,
    /// `half*`: read and written in places (any subset), such as one row of
    /// a KV pool. Only reachable through a shared view of a tensor's
    /// storage ([`Arg::InOutF16`]).
    F16InOut,
    /// `float*`: read and written in places, like `F16InOut` (a sequence's
    /// recurrent state). Only reachable through [`Arg::InOutF32`]
    F32InOut,
    /// `float*`
    F32Out,
    /// `float*`, zero-filled before the launch
    F32OutZeroed,
    /// `uint32_t*`
    U32Out,
    /// `void*` or a pointer to a block struct: counted in bytes
    BytesOut,
    /// `int`
    I32,
    /// `unsigned int`
    U32,
    /// `float`
    F32,
    /// `long long` / `int64_t`
    I64,
    /// `uint3` holding llama.cpp's fast-division constants (`mp`, `L`, `d`)
    /// of a divisor
    Fastdiv,
    /// A pointer parameter the kernel is given as null (and, for this
    /// launch, never reads or writes)
    Null,
    /// llama.cpp's `fattn_bias_indexed` struct, all zero (no bias)
    NullBias,
}

/// One argument of a launch, in the order of the kernel's parameters.
pub(crate) enum Arg<'a> {
    /// An input buffer (`Ty::F32In`).
    InF32(CudaView<'a, f32>),
    /// An input buffer (`Ty::F16In`).
    InF16(CudaView<'a, half::f16>),
    /// An input buffer (`Ty::U32In`).
    InU32(CudaView<'a, u32>),
    /// An input buffer (`Ty::BytesIn`).
    InBytes(CudaView<'a, u8>),
    /// A quantized weight tensor on the GPU (`Ty::BytesIn`); its whole
    /// buffer counts as the length.
    InWeights(&'a QTensor),
    /// A buffer of the caller's the kernel writes in full
    /// (`Ty::F32Out`): no allocation happens. Its length must equal the
    /// kernel's extent exactly, as for an allocated output.
    IntoF32(CudaViewMut<'a, f32>),
    /// ... (`Ty::U32Out`)
    IntoU32(CudaViewMut<'a, u32>),
    /// ... (`Ty::BytesOut`); 16-byte aligned like an allocated one.
    IntoBytes(CudaViewMut<'a, u8>),
    /// A half-precision buffer the kernel writes only in places, held
    /// through a shared view because it belongs to a tensor (`Ty::F16InOut`):
    /// candle's own in-place ops (`scatter_set`, `slice_set`) write device
    /// memory through `&Tensor` the same way. Its length must be at least
    /// the kernel's extent.
    InOutF16(CudaView<'a, half::f16>),
    /// The same for an `f32` buffer (`Ty::F32InOut`).
    InOutF32(CudaView<'a, f32>),
    /// A new output buffer of this many elements, allocated by [`launch`]
    /// (`Ty::F32Out`).
    OutF32(usize),
    /// A new output buffer of this many elements, zero-filled by [`launch`]
    /// (`Ty::F32OutZeroed`); the kernel need not write all of it.
    OutF32Zeroed(usize),
    /// ... (`Ty::U32Out`)
    OutU32(usize),
    /// ... of this many bytes (`Ty::BytesOut`)
    OutBytes(usize),
    /// `Ty::I32`
    I32(i32),
    /// `Ty::U32`
    U32(u32),
    /// `Ty::F32`
    F32(f32),
    /// `Ty::I64`
    I64(i64),
    /// `Ty::Fastdiv`, for this divisor (not zero)
    Fastdiv(u32),
    /// `Ty::Null`
    Null,
    /// `Ty::NullBias`
    NullBias,
}

/// A `uint3` kernel parameter.
#[repr(C)]
#[derive(Clone, Copy)]
struct Uint3([u32; 3]);

// SAFETY: plain old data with the size and alignment of CUDA's `uint3`
// (three 4-byte words); any bit pattern is a valid `uint3`.
unsafe impl DeviceRepr for Uint3 {}

/// 40 zero bytes, aligned to 8: `fattn_bias_indexed` (two pointers and
/// three `int64_t`) with no bias.
#[repr(C)]
#[derive(Clone, Copy)]
struct Zeros40([u64; 5]);

// SAFETY: plain old data of the size and alignment of that struct; all
// zero is a valid value for it (null pointers and zero counts).
unsafe impl DeviceRepr for Zeros40 {}

/// llama.cpp's `init_fastdiv_values` (`fastdiv` in common.cuh divides by
/// the result): `(mp, L, d)` with `L = ceil(log2 d)`. `None` for a zero
/// divisor, or one above 2^31 (where `L` would be 32).
fn fastdiv_values(d: u32) -> Option<Uint3> {
    if d == 0 || d > 1 << 31 {
        return None;
    }
    let l = d.next_power_of_two().trailing_zeros();
    let mp = ((1u64 << 32) * ((1u64 << l) - u64::from(d)) / u64::from(d) + 1) as u32;
    Some(Uint3([mp, l, d]))
}

impl Arg<'_> {
    fn matches(&self, ty: Ty) -> bool {
        matches!(
            (self, ty),
            (Arg::InF32(_), Ty::F32In | Ty::F32In2)
                | (Arg::InF16(_), Ty::F16In)
                | (Arg::InU32(_), Ty::U32In)
                | (Arg::InBytes(_) | Arg::InWeights(_), Ty::BytesIn)
                | (Arg::InOutF16(_), Ty::F16InOut)
                | (Arg::InOutF32(_), Ty::F32InOut)
                | (Arg::IntoF32(_), Ty::F32Out)
                | (Arg::IntoU32(_), Ty::U32Out)
                | (Arg::IntoBytes(_), Ty::BytesOut)
                | (Arg::OutF32(_), Ty::F32Out)
                | (Arg::OutF32Zeroed(_), Ty::F32OutZeroed)
                | (Arg::OutU32(_), Ty::U32Out)
                | (Arg::OutBytes(_), Ty::BytesOut)
                | (Arg::I32(_), Ty::I32)
                | (Arg::U32(_), Ty::U32)
                | (Arg::F32(_), Ty::F32)
                | (Arg::I64(_), Ty::I64)
                | (Arg::Fastdiv(_), Ty::Fastdiv)
                | (Arg::Null, Ty::Null)
                | (Arg::NullBias, Ty::NullBias)
        )
    }

    /// Whether an input view lives on the device with this ordinal (other
    /// arguments are not tied to a device here).
    fn on_device(&self, ordinal: usize) -> bool {
        let of = |s: &std::sync::Arc<candle_core::cuda::cudarc::driver::CudaStream>| {
            s.context().ordinal() == ordinal
        };
        match self {
            Arg::InF32(v) => of(v.stream()),
            Arg::InF16(v) => of(v.stream()),
            Arg::InU32(v) => of(v.stream()),
            Arg::InBytes(v) => of(v.stream()),
            Arg::InOutF16(v) => of(v.stream()),
            Arg::InOutF32(v) => of(v.stream()),
            Arg::IntoF32(v) => of(v.stream()),
            Arg::IntoU32(v) => of(v.stream()),
            Arg::IntoBytes(v) => of(v.stream()),
            _ => true,
        }
    }

    /// How many elements (bytes for byte buffers) a pointer argument holds.
    fn len(&self) -> Option<usize> {
        match self {
            Arg::InF32(v) => Some(v.len()),
            Arg::InF16(v) => Some(v.len()),
            Arg::InU32(v) => Some(v.len()),
            Arg::InBytes(v) => Some(v.len()),
            Arg::InOutF16(v) => Some(v.len()),
            Arg::InOutF32(v) => Some(v.len()),
            Arg::IntoF32(v) => Some(v.len()),
            Arg::IntoU32(v) => Some(v.len()),
            Arg::IntoBytes(v) => Some(v.len()),
            Arg::InWeights(w) => Some(w.storage_size_in_bytes()),
            Arg::OutF32(n) | Arg::OutF32Zeroed(n) | Arg::OutU32(n) | Arg::OutBytes(n) => Some(*n),
            Arg::I32(_)
            | Arg::U32(_)
            | Arg::F32(_)
            | Arg::I64(_)
            | Arg::Fastdiv(_)
            | Arg::Null
            | Arg::NullBias => None,
        }
    }
}

/// An output buffer made by [`launch`].
pub(crate) enum Buf {
    F32(CudaSlice<f32>),
    U32(CudaSlice<u32>),
    Bytes(CudaSlice<u8>),
}

impl Buf {
    /// This buffer as an input to a later launch.
    pub(crate) fn as_arg(&self) -> Arg<'_> {
        match self {
            Buf::F32(s) => Arg::InF32(s.as_view()),
            Buf::U32(s) => Arg::InU32(s.as_view()),
            Buf::Bytes(s) => Arg::InBytes(s.as_view()),
        }
    }

    pub(crate) fn into_f32(self) -> Result<CudaSlice<f32>> {
        match self {
            Buf::F32(s) => Ok(s),
            _ => bail!("launch: expected an f32 buffer"),
        }
    }

    pub(crate) fn into_u32(self) -> Result<CudaSlice<u32>> {
        match self {
            Buf::U32(s) => Ok(s),
            _ => bail!("launch: expected a u32 buffer"),
        }
    }
}

/// A CUDA kernel: its code, its parameters, and how much of each buffer a
/// launch may touch.
///
/// # Safety
///
/// For the implementing type, all of these must hold:
///
/// - the PTX entry point named by [`entry`](Kernel::entry) in
///   [`PTX`](Kernel::PTX) takes exactly the parameters [`PARAMS`](Kernel::PARAMS),
///   in that order and of those types;
/// - for any args and launch configuration for which [`extents`](Kernel::extents)
///   returns `Ok(e)`, and any buffers whose lengths are at least `e` (one
///   entry per pointer parameter, in order, counted in elements, or bytes for
///   byte buffers), the kernel reads only below `e[i]` of an `...In` buffer
///   and reads or writes only below `e[i]` of an `...Out` buffer, whatever
///   the buffers contain; an `F16InOut` or `F32InOut` buffer is written (and
///   read) only below `e[i]`, in any subset of its elements, and the rest of the
///   buffer is left as it was;
/// - alignment: the kernel needs no more than 16-byte alignment of a byte
///   buffer (`launch` refuses a byte input or weight tensor whose address is
///   not a multiple of 16, and buffers it allocates are at least that
///   aligned). It needs only the natural alignment of an `f32` or `u32`
///   input, which `launch` does not check: a view is a whole allocation or
///   starts at an element offset of one. (A `float2` input is `Ty::F32In2`,
///   whose 8-byte alignment `launch` checks.) A `Ty::Null` parameter is
///   passed as a null pointer and a `Ty::NullBias` one as zeros, and for any
///   launch `extents` accepts the kernel does not dereference or use them;
/// - it writes nothing through an `...In` pointer;
/// - for those launches it writes every element of every `...Out` buffer
///   (so an uninitialised one is fully initialised afterwards). `launch`
///   allocates each `...Out` buffer with exactly the length the caller gave.
///   An `...OutZeroed` buffer is zero-filled by `launch` and the kernel may
///   write any subset of it (the bounds above still hold);
/// - dynamic shared memory: `extents` returns `Ok` only if
///   `cfg.shared_mem_bytes` is at least what the kernel uses for this launch.
///   `launch` raises the function's limit to `cfg.shared_mem_bytes` when that
///   is above CUDA's default of 48 KiB (the driver refuses a value the
///   device cannot give).
pub(crate) unsafe trait Kernel {
    /// The name the PTX is loaded under on the device.
    const MODULE: &'static str;
    /// The PTX text containing the entry point.
    const PTX: &'static str;
    /// The entry point's parameters.
    const PARAMS: &'static [Ty];

    /// The PTX text containing the entry point: [`PTX`](Kernel::PTX), unless
    /// the PTX is not available as a constant (candle's kernels, which are
    /// reached through a function; their `PTX` is empty).
    fn ptx(&self) -> &'static str {
        Self::PTX
    }

    /// The name [`ptx`](Kernel::ptx) is loaded under: [`MODULE`](Kernel::MODULE),
    /// unless the configuration picks another PTX.
    fn module(&self) -> &'static str {
        Self::MODULE
    }

    /// The entry point's name (it may depend on the kernel's configuration).
    fn entry(&self) -> String;

    /// For each pointer parameter in order, the length the launch may touch,
    /// or an error when the arguments or `cfg` are not ones the kernel
    /// supports. The arguments have already been matched to `PARAMS`, so
    /// the scalar arguments can be read with [`int`].
    fn extents(&self, args: &[Arg], cfg: &LaunchConfig) -> Result<Vec<usize>>;
}

/// The scalar argument `i` of a launch as a count. Errors for a negative
/// one or when argument `i` is not an `I32`/`U32`/`I64`.
pub(crate) fn int(args: &[Arg], i: usize) -> Result<usize> {
    let n = match args.get(i) {
        Some(Arg::I32(n)) => usize::try_from(*n).ok(),
        Some(Arg::U32(n)) => usize::try_from(*n).ok(),
        Some(Arg::I64(n)) => usize::try_from(*n).ok(),
        _ => None,
    };
    n.ok_or_else(|| candle_core::Error::msg(format!("launch: argument {i} is not a count")))
}

/// The divisor of a `Fastdiv` argument `i`.
pub(crate) fn divisor(args: &[Arg], i: usize) -> Result<usize> {
    match args.get(i) {
        Some(Arg::Fastdiv(d)) => Ok(*d as usize),
        _ => Err(candle_core::Error::msg(format!(
            "launch: argument {i} is not a divisor"
        ))),
    }
}

/// The product of counts; an error on overflow.
pub(crate) fn product(factors: &[usize]) -> Result<usize> {
    factors
        .iter()
        .try_fold(1usize, |a, f| a.checked_mul(*f))
        .ok_or_else(|| candle_core::Error::msg("launch: a buffer size overflows"))
}

/// The grid of a launch as three counts.
pub(crate) fn grid(cfg: &LaunchConfig) -> [usize; 3] {
    [cfg.grid_dim.0, cfg.grid_dim.1, cfg.grid_dim.2].map(|n| n as usize)
}

/// The block of a launch as three counts.
pub(crate) fn block(cfg: &LaunchConfig) -> [usize; 3] {
    [cfg.block_dim.0, cfg.block_dim.1, cfg.block_dim.2].map(|n| n as usize)
}

/// Launch `kernel` on `dev`'s stream and return its output buffers, in the
/// order of its `Out` arguments. Nothing is launched unless every pointer
/// input is at least as long, and every output exactly as long, as the
/// kernel's [`extents`](Kernel::extents) for this launch say. The inputs must be on `dev`.
/// Buffers given as `Into...` arguments are written in place (nothing is
/// allocated for them), so a launch with only those returns no buffers.
pub(crate) fn launch<K: Kernel>(
    dev: &CudaDevice,
    kernel: &K,
    args: &mut [Arg],
    cfg: LaunchConfig,
) -> Result<Vec<Buf>> {
    let entry = kernel.entry();
    if args.len() != K::PARAMS.len() || !args.iter().zip(K::PARAMS).all(|(a, t)| a.matches(*t)) {
        bail!("{entry}: the arguments do not match the kernel's parameters");
    }
    if !args
        .iter()
        .all(|a| a.on_device(dev.cuda_stream().context().ordinal()))
    {
        bail!("{entry}: an input buffer is on another device");
    }
    let stream = dev.cuda_stream();
    for (arg, ty) in args.iter().zip(K::PARAMS) {
        if let (Arg::InF32(v), Ty::F32In2) = (arg, ty) {
            let (ptr, _guard) = v.device_ptr(&stream);
            if !ptr.is_multiple_of(8) {
                bail!("{entry}: a float2 input buffer is not 8-byte aligned");
            }
        }
        if let Arg::InBytes(v) = arg {
            // reading the address only; the guard is dropped at once
            let (ptr, _guard) = v.device_ptr(&stream);
            if !ptr.is_multiple_of(BYTES_ALIGN) {
                bail!("{entry}: a byte input buffer is not {BYTES_ALIGN}-byte aligned");
            }
        }
        if let Arg::IntoBytes(v) = arg {
            let (ptr, _guard) = v.device_ptr(&stream);
            if !ptr.is_multiple_of(BYTES_ALIGN) {
                bail!("{entry}: a byte output buffer is not {BYTES_ALIGN}-byte aligned");
            }
        }
    }
    let lens: Vec<usize> = args.iter().filter_map(Arg::len).collect();
    let is_out: Vec<bool> = args
        .iter()
        .filter(|a| a.len().is_some())
        .map(|a| {
            matches!(
                a,
                Arg::OutF32(_)
                    | Arg::OutF32Zeroed(_)
                    | Arg::OutU32(_)
                    | Arg::OutBytes(_)
                    | Arg::IntoF32(_)
                    | Arg::IntoU32(_)
                    | Arg::IntoBytes(_)
            )
        })
        .collect();
    let extents = kernel.extents(args, &cfg)?;
    // Inputs may be longer than the launch needs. Outputs must be exactly
    // as long, because the kernel only writes up to its extent and anything
    // past it would stay uninitialised.
    if extents.len() != lens.len()
        || extents
            .iter()
            .zip(&lens)
            .zip(&is_out)
            .any(|((need, have), out)| if *out { have != need } else { have < need })
    {
        bail!(
            "{entry}: a buffer is shorter than this launch needs (has {lens:?}, needs {extents:?})"
        );
    }
    let func = dev.get_or_load_custom_func(&entry, kernel.module(), kernel.ptx())?;
    if cfg.shared_mem_bytes > DEFAULT_SHARED_BYTES {
        let bytes = i32::try_from(cfg.shared_mem_bytes)
            .map_err(|_| candle_core::Error::msg(format!("{entry}: too much shared memory")))?;
        func.set_attribute(
            CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            bytes,
        )
        .w()?;
    }

    // Weight tensors: their device pointers, valid while the guards live
    // (until the launch below is queued).
    let here = Device::Cuda(dev.clone());
    let mut weight_ptrs: Vec<u64> = Vec::new();
    let mut guards: Vec<SyncOnDrop<'_>> = Vec::new();
    for arg in args.iter() {
        if let Arg::InWeights(w) = arg {
            if !w.device().same_device(&here) {
                bail!("{entry}: a weight tensor is not on the launch's device");
            }
            let (ptr, guard) = w.device_ptr_with_guard(&stream)?;
            if !(ptr as u64).is_multiple_of(BYTES_ALIGN) {
                bail!("{entry}: a weight tensor is not {BYTES_ALIGN}-byte aligned");
            }
            weight_ptrs.push(ptr as u64);
            guards.push(guard);
        }
    }

    let alloc = |arg: &Arg| -> Result<Option<Buf>> {
        if let Arg::OutF32Zeroed(n) = arg {
            return Ok(Some(Buf::F32(dev.alloc_zeros::<f32>(*n)?)));
        }
        // SAFETY: allocation only. The memory is uninitialised until the
        // launch below, which writes every element of every `Out` buffer
        // (the `Kernel` contract; the kernel is only launched when `extents`
        // accepted these arguments), and nothing reads a buffer before that:
        // none is handed out or used as an input until the launch is queued.
        unsafe {
            Ok(match arg {
                Arg::OutF32(n) => Some(Buf::F32(dev.alloc::<f32>(*n)?)),
                Arg::OutU32(n) => Some(Buf::U32(dev.alloc::<u32>(*n)?)),
                Arg::OutBytes(n) => Some(Buf::Bytes(dev.alloc::<u8>(*n)?)),
                _ => None,
            })
        }
    };
    let mut outs: Vec<Buf> = Vec::new();
    for arg in args.iter() {
        outs.extend(alloc(arg)?);
    }

    let fastdivs: Vec<Uint3> = args
        .iter()
        .filter_map(|a| match a {
            Arg::Fastdiv(d) => Some(fastdiv_values(*d)),
            _ => None,
        })
        .collect::<Option<_>>()
        .ok_or_else(|| candle_core::Error::msg(format!("{entry}: a divisor is zero or too big")))?;
    let null_ptr: u64 = 0;
    let null_bias = Zeros40([0; 5]);
    let mut next_fastdiv = fastdivs.iter();
    let mut builder = stream.launch_builder(&func);
    let mut next_out = outs.iter_mut();
    let mut next_weight = weight_ptrs.iter();
    for arg in args.iter_mut() {
        match arg {
            Arg::InF32(v) => builder.arg(&*v),
            Arg::InF16(v) => builder.arg(&*v),
            Arg::InOutF16(v) => builder.arg(&*v),
            Arg::InOutF32(v) => builder.arg(&*v),
            Arg::IntoF32(v) => builder.arg(v),
            Arg::IntoU32(v) => builder.arg(v),
            Arg::IntoBytes(v) => builder.arg(v),
            Arg::InU32(v) => builder.arg(&*v),
            Arg::InBytes(v) => builder.arg(&*v),
            Arg::InWeights(_) => match next_weight.next() {
                Some(p) => builder.arg(p),
                None => bail!("{entry}: internal error: weight pointer missing"),
            },
            Arg::OutF32(_) | Arg::OutF32Zeroed(_) | Arg::OutU32(_) | Arg::OutBytes(_) => {
                match next_out.next() {
                    Some(Buf::F32(s)) => builder.arg(s),
                    Some(Buf::U32(s)) => builder.arg(s),
                    Some(Buf::Bytes(s)) => builder.arg(s),
                    None => bail!("{entry}: internal error: output buffer missing"),
                }
            }
            Arg::I32(x) => builder.arg(&*x),
            Arg::U32(x) => builder.arg(&*x),
            Arg::F32(x) => builder.arg(&*x),
            Arg::I64(x) => builder.arg(&*x),
            Arg::Fastdiv(_) => match next_fastdiv.next() {
                Some(v) => builder.arg(v),
                None => bail!("{entry}: internal error: divisor missing"),
            },
            Arg::Null => builder.arg(&null_ptr),
            Arg::NullBias => builder.arg(&null_bias),
        };
    }
    // SAFETY: the arguments were pushed in order and match `K::PARAMS` (the
    // `Kernel` contract says that is the entry point's signature), each
    // pointer argument is at least as long as the extent `K::extents`
    // returned for these arguments and this `cfg` (an `Into...` output
    // exactly as long, like an allocated one), and so by the contract the
    // kernel stays inside the buffers and fully writes the outputs. The
    // views and output slices are borrowed by the builder, and the weight
    // pointers' guards are alive, until this call returns; the launch is
    // queued on the device's stream, which orders it against the other uses
    // of these buffers.
    unsafe { builder.launch(cfg) }.w()?;
    drop(guards);
    Ok(outs)
}

/// How many blocks of `threads` threads (and no dynamic shared memory) of
/// `kernel` the device runs at once on one multiprocessor: what llama.cpp's
/// `launch_fattn` asks `cudaOccupancyMaxActiveBlocksPerMultiprocessor`.
pub(crate) fn max_blocks_per_sm<K: Kernel>(
    dev: &CudaDevice,
    kernel: &K,
    threads: usize,
) -> Result<usize> {
    let func = dev.get_or_load_custom_func(&kernel.entry(), kernel.module(), kernel.ptx())?;
    let threads = u32::try_from(threads)
        .map_err(|_| candle_core::Error::msg("occupancy: too many threads"))?;
    let blocks = func
        .occupancy_max_active_blocks_per_multiprocessor(threads, 0, None)
        .w()?;
    Ok(blocks as usize)
}

/// The number of multiprocessors of the device.
pub(crate) fn multiprocessor_count(dev: &CudaDevice) -> Result<usize> {
    let n = dev
        .cuda_stream()
        .context()
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
        .w()?;
    Ok(usize::try_from(n).unwrap_or(0))
}

/// The `N` outputs of a launch, or an error when there are not `N`.
pub(crate) fn take<const N: usize>(outs: Vec<Buf>) -> Result<[Buf; N]> {
    <[Buf; N]>::try_from(outs).map_err(|v| {
        candle_core::Error::msg(format!("launch: expected {N} outputs, got {}", v.len()))
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{Kernel, Ty, fastdiv_values};

    /// The `.param` declarations of `.entry name(` in `ptx`, as
    /// `(type, bytes)`, e.g. `("u64", 8)` or `("b8", 40)` for a by-value
    /// struct of 40 bytes. `None` when the entry is missing.
    fn ptx_params(ptx: &str, name: &str) -> Option<Vec<(String, usize)>> {
        let mut lines = ptx.lines();
        let header = format!(".entry {name}(");
        lines.find(|l| {
            l.trim_start().starts_with(".visible") && l.contains(&header)
                || l.trim_start().starts_with(&header)
        })?;
        let mut params = Vec::new();
        for l in lines {
            let l = l.trim();
            if l.starts_with(')') {
                return Some(params);
            }
            let words: Vec<&str> = l
                .trim_end_matches(',')
                .split_whitespace()
                .skip_while(|w| *w != ".param")
                .skip(1)
                .filter(|w| *w != ".align" && !w.chars().all(|c| c.is_ascii_digit()))
                .collect();
            let ty = words.first()?.trim_start_matches('.').to_string();
            let name = words.get(1)?;
            let bytes = match name.split_once('[') {
                Some((_, n)) => n.trim_end_matches(']').parse().ok()?,
                None => match ty.as_str() {
                    "u64" | "s64" | "b64" | "f64" => 8,
                    "u32" | "s32" | "b32" | "f32" => 4,
                    other => panic!("unexpected .param type {other}"),
                },
            };
            params.push((ty, bytes));
        }
        None
    }

    /// Whether PTX parameter `(ty, bytes)` is what `Ty` promises.
    fn ptx_param_fits(t: Ty, (ty, bytes): &(String, usize)) -> bool {
        let ty = ty.as_str();
        match t {
            Ty::F32In
            | Ty::F32In2
            | Ty::F16In
            | Ty::F16InOut
            | Ty::F32InOut
            | Ty::U32In
            | Ty::BytesIn
            | Ty::F32Out
            | Ty::F32OutZeroed
            | Ty::U32Out
            | Ty::BytesOut
            | Ty::Null => *bytes == 8 && ty == "u64",
            Ty::I32 | Ty::U32 => *bytes == 4 && matches!(ty, "u32" | "s32"),
            Ty::F32 => *bytes == 4 && ty == "f32",
            Ty::I64 => *bytes == 8 && matches!(ty, "u64" | "s64"),
            Ty::Fastdiv => *bytes == 12 && ty == "b8",
            Ty::NullBias => *bytes == 40 && ty == "b8",
        }
    }

    /// Check `K::PARAMS` against the `.param` list of the kernel's entry in
    /// its compiled PTX: same count, and the size and kind of each. Needs
    /// no GPU, so a drifted signature is caught without one.
    pub(crate) fn assert_signature<K: Kernel>(k: &K) {
        let entry = k.entry();
        let Some(params) = ptx_params(k.ptx(), &entry) else {
            panic!("{entry}: no such entry in the PTX");
        };
        assert_eq!(
            params.len(),
            K::PARAMS.len(),
            "{entry}: PTX has {} parameters, PARAMS {}: {params:?}",
            params.len(),
            K::PARAMS.len()
        );
        for (i, (t, p)) in K::PARAMS.iter().zip(&params).enumerate() {
            assert!(
                ptx_param_fits(*t, p),
                "{entry}: parameter {i} is {p:?} in the PTX but {t:?} in PARAMS"
            );
        }
    }

    /// llama.cpp's `fastdiv`: `(mulhi(n, mp) + n) >> L`.
    #[test]
    fn fastdiv_values_divide_like_llama_cpp() {
        for d in (1u32..2000).chain([4096, 65_535, 1_000_003, 1 << 31]) {
            let Some(super::Uint3([mp, l, dd])) = fastdiv_values(d) else {
                panic!("no values for {d}");
            };
            assert_eq!(dd, d);
            for n in (0u32..5000).chain([u32::MAX, u32::MAX - 1, 1 << 31, 123_456_789]) {
                let hi = ((u64::from(n) * u64::from(mp)) >> 32) as u32;
                let q = ((u64::from(hi) + u64::from(n)) >> l) as u32;
                assert_eq!(q, n / d, "{n} / {d}");
            }
        }
        assert!(fastdiv_values(0).is_none());
    }
}
