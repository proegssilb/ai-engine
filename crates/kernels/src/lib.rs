//! Fused GPU kernels for the candle backend, where candle's own ops cost
//! several launches (and memory round trips) for one step of a layer.
//!
//! Every public function here is safe and has a reference version made of
//! ordinary candle ops. The reference runs on the CPU, on a GPU when this
//! crate is built without `cuda`, and for any input a kernel doesn't take
//! (its limits are listed per function). The tests compare the two.
//!
//! # Bit-exact references
//!
//! On one GPU and build, two paths that run a decode step must give the same
//! bits (tolerance is only for comparing across hardware). The sums depend on
//! their order, so they do not get there by doing the same math: they launch
//! the same PTX. The reference for aie-candle's owned decode path is candle's
//! path under a test hook (`set_decode_reference`), which calls these kernels
//! for every decode op that sums or fuses (no cuBLAS). Without the hook, as in
//! production, candle's path runs candle's own ops, which are faster: a check
//! of the math, not of the bits, and so is prefill, which uses other kernels.
//!
//! What the launches depend on is fixed by the input alone: rotation cosines
//! and sines are made on the host (in f64) and read by the kernels, and the
//! split of the decode attention's keys between blocks depends on the 256-key
//! bucket only.
//!
//! # FMA
//!
//! nvcc fuses `a * b + c` into one rounding wherever it likes, which a
//! rewrite elsewhere can't see. In the kernels of the Qwen4 and owned decode
//! steps every multiply-add says which it is: `fmaf` where fused,
//! `__fmul_rn` and `__fadd_rn` (never fused) where not. llama.cpp's flash
//! attention and MMQ code is left to the compiler, so compare them only as
//! the same PTX.
//!
//! # Where the `unsafe` is
//!
//! In these places only, each with `SAFETY:` comments (enforced by the lints
//! below):
//!
//! - `launch.rs` holds the one generic launch helper: its two `unsafe`
//!   blocks are the uninitialised allocation of output buffers and the
//!   launch itself. The helper checks every buffer against the number of
//!   elements the kernel says this launch may touch before it does either.
//!   (It also raises a function's dynamic shared memory limit, and can zero
//!   an output buffer, both through safe calls.)
//! - `gpumem.rs` reads the memory pool's counters, which cudarc has no safe
//!   wrapper for (two read-only driver calls).
//! - `cuda.rs` (with the modules under `cuda/`) has one short `unsafe impl Kernel` per kernel, saying in plain
//!   words why its CUDA code stays inside those numbers and writes every
//!   output element. These are the claims to review when a `.cu` file
//!   changes.
//!
//! The kernels themselves are CUDA C in `cuda/`, compiled to PTX at build
//! time (`cuda/mmq/` holds llama.cpp's MMQ tile code, vendored unchanged). Each one's header comment states the limits the launch checks.

#![deny(unsafe_op_in_unsafe_fn)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod attention;
mod gpumem;
pub use gpumem::{GpuMemory, PoolStats, gpu_memory};
#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda")]
pub use cuda::owned;
#[cfg(feature = "cuda")]
mod launch;
mod moe;
pub mod probe;
pub mod qwen4;
mod routing;

pub use attention::{
    decode_attention, decode_attention_supported, decode_attention_takes, prefill_attention,
};
pub use moe::{moe_ffn, moe_prefill, moe_prefill_mmq};
pub use routing::{Routing, set_reference_nudge, topk_softmax};

use std::sync::atomic::{AtomicU8, Ordering};

/// 0: not read yet, 1: on, 2: off.
static ENABLED: AtomicU8 = AtomicU8::new(0);

/// Whether a kernel is used where it can be. On unless
/// `AIE_CANDLE_KERNELS=0` (read on first use) or [`set_enabled`] says
/// otherwise.
pub fn enabled() -> bool {
    match ENABLED.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let on = std::env::var("AIE_CANDLE_KERNELS").map_or(true, |v| v.trim() != "0");
            set_enabled(on);
            on
        }
    }
}

/// Turn every kernel on or off for the whole process (tests compare a model
/// with and without them).
pub fn set_enabled(on: bool) {
    ENABLED.store(if on { 1 } else { 2 }, Ordering::Relaxed);
}

/// One GPU test at a time: a test that captures a CUDA graph can be
/// invalidated by GPU work another test thread does meanwhile (as in the
/// daemon, where the device gate in aie-candle keeps them apart).
#[cfg(all(test, feature = "cuda"))]
pub(crate) fn gpu_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}
