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
//! `Residual::Hyper` runs them.
//!
//! [`Sublayer::hyper`]: super::Sublayer

use crate::ops;
use aie_kernels::qwen4::Op as Elem;
use candle_core::Module;
use candle_core::quantized::QMatMul;
use candle_core::{Result, Tensor};
use candle_nn::ops::{sigmoid, silu};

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

/// The inject half of a sublayer's mix, on its way past the block.
pub(crate) enum Inject {
    /// `2 * sigmoid(inject / streams)`, `(rows, streams)`.
    Weights(Tensor),
    /// The projection as it is, `(rows, streams)`, for the kernel that
    /// scales, gates and adds in one launch.
    Raw(Tensor),
}

impl HyperMix {
    /// The block's input and the injection weights, from the residual `h`,
    /// `(rows, streams * n_embd)`: returns `(mixed, inject)`, `mixed` `(rows,
    /// n_embd)`. All f32. With `kernels`, by the owned path's launches.
    pub(crate) fn pre(&self, h: &Tensor, eps: f32, kernels: bool) -> Result<(Tensor, Inject)> {
        let rows = h.dim(0)?;
        let xn = stream_norm(h, &self.norm, self.streams, eps, kernels)?;
        // one matmul for down and inject, both scaled by 1 / streams
        let both = ops::matvec(&self.down_inject, &xn.flatten_from(1)?, kernels)?;
        let lo = both.narrow(1, 0, self.low_rank)?;
        let inject = both.narrow(1, self.low_rank, self.streams)?;
        let scale = 1.0 / self.streams as f64;
        if kernels && let Some(mixed) = mix_kernels(&xn, &lo, &self.up, scale as f32)? {
            return Ok((mixed, Inject::Raw(inject.contiguous()?)));
        }
        let mixed = gate_and_mean(&xn, &(lo * scale)?, &self.up, rows, self.streams)?;
        Ok((mixed, Inject::Weights(weights(&(inject * scale)?)?)))
    }

    /// The residual after the block: `h[s] + y * inject_w[s]` for every
    /// stream `s`. `h` is `(rows, streams * n_embd)`, `y` `(rows, n_embd)`.
    pub(crate) fn inject(&self, h: &Tensor, y: &Tensor, inject: &Inject) -> Result<Tensor> {
        let (rows, wide) = h.dims2()?;
        let scale = 1.0 / self.streams as f64;
        let inject_w = match inject {
            Inject::Weights(w) => w.clone(),
            Inject::Raw(raw) => {
                let out = aie_kernels::qwen4::hc_post(
                    &y.contiguous()?,
                    &h.contiguous()?,
                    raw,
                    scale as f32,
                    2.0,
                )?;
                match out {
                    Some(out) => return Ok(out),
                    None => weights(&(raw * scale)?)?,
                }
            }
        };
        let add = y
            .unsqueeze(1)?
            .broadcast_mul(&inject_w.unsqueeze(2)?)?
            .reshape((rows, wide))?;
        h + add
    }
}

/// `2 * sigmoid(inject)` centres the weights on 1: a zero inject adds the
/// output as it is.
fn weights(inject: &Tensor) -> Result<Tensor> {
    sigmoid(inject)? * 2.0
}

impl HyperHead {
    /// The streams `h`, `(rows, streams * n_embd)`, mixed to the hidden state
    /// the output matrix reads, `(rows, n_embd)`. Like [`HyperMix::pre`] with
    /// no inject.
    pub(crate) fn mix(
        &self,
        h: &Tensor,
        streams: usize,
        eps: f32,
        kernels: bool,
    ) -> Result<Tensor> {
        let rows = h.dim(0)?;
        let xn = stream_norm(h, &self.norm, streams, eps, kernels)?;
        let lo = ops::matvec(&self.down, &xn.flatten_from(1)?, kernels)?;
        let scale = 1.0 / streams as f64;
        if kernels && let Some(mixed) = mix_kernels(&xn, &lo, &self.up, scale as f32)? {
            return Ok(mixed);
        }
        gate_and_mean(&xn, &(lo * scale)?, &self.up, rows, streams)
    }
}

/// [`gate_and_mean`] by the owned path's launches, `lo` not yet scaled by
/// `scale`; `None` when a kernel doesn't take the shapes.
fn mix_kernels(xn: &Tensor, lo: &Tensor, up: &QMatMul, scale: f32) -> Result<Option<Tensor>> {
    let lo =
        aie_kernels::qwen4::elementwise(Elem::SiluScaled(scale), &lo.contiguous()?, None, None)?;
    let Some(lo) = lo else {
        return Ok(None);
    };
    let gate = ops::matvec(up, &lo, true)?;
    aie_kernels::qwen4::hc_pre(xn, &gate.contiguous()?, scale)
}

/// RMS norm of each stream on its own, times the per-stream, per-channel
/// gammas `norm` (`streams * n_embd`, already `1 + w`). `h` is
/// `(rows, streams * n_embd)`; the result is f32 `(rows, streams, n_embd)`.
fn stream_norm(
    h: &Tensor,
    norm: &Tensor,
    streams: usize,
    eps: f32,
    kernels: bool,
) -> Result<Tensor> {
    let (rows, wide) = h.dims2()?;
    let n = wide / streams;
    let h = h.to_dtype(candle_core::DType::F32)?;
    if kernels {
        // candle's `rms_norm` is the kernel the owned path launches
        let parts: Vec<Tensor> = (0..streams)
            .map(|s| {
                let gamma = norm.narrow(0, s * n, n)?.contiguous()?;
                ops::rms_norm(&h.narrow(1, s * n, n)?, &gamma, eps)?.unsqueeze(1)
            })
            .collect::<Result<_>>()?;
        return Tensor::cat(&parts, 1);
    }
    let x = h.reshape((rows, streams, n))?;
    let rms = (x.sqr()?.mean_keepdim(2)? + f64::from(eps))?.sqrt()?;
    x.broadcast_div(&rms)?
        .broadcast_mul(&norm.reshape((1, streams, n))?)
}

/// `mean over streams of (xn * sigmoid(up(silu(lo))))`: `xn` is the normed
/// streams `(rows, streams, n_embd)`, `lo` the scaled low-rank projection
/// `(rows, low_rank)`. Returns `(rows, n_embd)`.
fn gate_and_mean(
    xn: &Tensor,
    lo: &Tensor,
    up: &QMatMul,
    rows: usize,
    streams: usize,
) -> Result<Tensor> {
    let gate = up.forward(&silu(lo)?.contiguous()?)?;
    let gate = sigmoid(&gate)?.reshape((rows, streams, xn.dim(2)?))?;
    xn.broadcast_mul(&gate)?.mean(1)
}
