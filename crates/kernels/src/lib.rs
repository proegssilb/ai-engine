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

#[cfg(feature = "cuda")]
mod cuda;
mod routing;

pub use routing::{Routing, topk_softmax};

/// Whether a kernel is used where it can be (`AIE_CANDLE_KERNELS=0` turns
/// every one off, for comparing against the reference). Read once.
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("AIE_CANDLE_KERNELS").map_or(true, |v| v.trim() != "0"))
}
