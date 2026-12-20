//! Fused GPU kernels for the candle backend, where candle's own ops cost
//! several launches (and memory round trips) for one step of a layer.
//!
//! Every public function here is safe and has a reference version made of
//! ordinary candle ops. The reference runs on the CPU, on a GPU when this
//! crate is built without `cuda`, and for any input a kernel doesn't take
//! (its limits are listed per function). The tests compare the two.
//!
//! # Where the `unsafe` is
//!
//! Only in the private `cuda` module, and only of two kinds, each with a
//! `SAFETY:` comment (enforced by the lints below):
//!
//! - allocating GPU memory without zeroing it, for outputs the kernel then
//!   writes in full;
//! - launching a kernel, whose arguments must match its CUDA signature and
//!   whose reads and writes must stay inside the buffers it is given.
//!
//! The kernels themselves are CUDA C in `cuda/`, compiled to PTX at build
//! time. Each one's header comment states the limits the launch checks.

#![deny(unsafe_op_in_unsafe_fn)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod attention;
#[cfg(feature = "cuda")]
mod cuda;
mod moe;
mod routing;

pub use attention::decode_attention;
pub use moe::moe_ffn;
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
