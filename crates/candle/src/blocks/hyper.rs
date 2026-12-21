//! Hyper-connections (`qwen4exp`): the residual is `streams` parallel
//! streams instead of one, and each sublayer reads a mix of them.
//!
//! Per sublayer (the token mixer, then the experts) the file holds:
//!
//! - `hc_<attn|ffn>_norm`: an RMS norm over each stream, with a gamma per
//!   stream and channel (the converter folded `1 + w` into it);
//! - `hc_<attn|ffn>_down_inject`: one matrix that is the "down" projection
//!   (`low_rank` rows) and the "inject" projection (`streams` rows) stacked,
//!   in that order. Both read the normalized streams, flattened;
//! - `hc_<attn|ffn>_up`: the "up" projection from the low rank back to one
//!   gate per stream and channel.
//!
//! The mix is `mean over streams of (norm(streams) * sigmoid(up(silu(down))))`
//! (down and inject are scaled by `1 / streams`); the block's output is
//! added to each stream scaled by `2 * sigmoid(inject)`. The final
//! [`HyperHead`] is the same mix with no inject, in place of an output norm.
//!
//! Not a [`Block`](super::Block): a block maps one input to one output, and
//! this wraps one. The weights sit in the sublayer ([`Sublayer::hyper`]) and
//! `Residual::Hyper` will run them.
//!
//! [`Sublayer::hyper`]: super::Sublayer

// The weights are read once the forward pass is written (milestone 2x).
#![allow(dead_code)]

use candle_core::Tensor;
use candle_core::quantized::QMatMul;

/// The hyper-connection around one sublayer.
pub(crate) struct HyperMix {
    /// `streams * n_embd` gammas, stream-major, as f32.
    pub(crate) norm: Tensor,
    /// `(low_rank + streams, streams * n_embd)`: down, then inject.
    pub(crate) down_inject: QMatMul,
    /// `(streams * n_embd, low_rank)`.
    pub(crate) up: QMatMul,
    pub(crate) streams: usize,
    pub(crate) low_rank: usize,
}

/// The final mixer of the head: the streams to one hidden state, which the
/// output matrix reads. There is no `output_norm` in a `qwen4exp` file.
pub(crate) struct HyperHead {
    /// `streams * n_embd` gammas, as f32.
    pub(crate) norm: Tensor,
    /// `(low_rank, streams * n_embd)`.
    pub(crate) down: QMatMul,
    /// `(streams * n_embd, low_rank)`.
    pub(crate) up: QMatMul,
}
