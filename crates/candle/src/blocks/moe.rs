//! Mixture-of-experts feed-forward blocks. The work is done by
//! `crate::moe` (experts as CPU jobs) and `crate::fused` (candle's fused CUDA
//! kernel); these blocks only fit them to the [`Block`] trait.

use super::dense_ffn::DenseFfn;
use super::step::StepCx;
use super::{Block, StateNeed};
use crate::config::Activation;
use crate::fused::FusedMoe;
use crate::moe::{Moe, fused_moe_prefill_rows};
use crate::placement::Place;
use candle_core::{Result, Tensor};
use std::any::Any;

/// Experts run as jobs on the CPU's thread pool (resident, on disk, or
/// partly on GPUs: `Moe` knows).
pub(crate) struct MoeFfn {
    pub(crate) moe: Moe,
    pub(crate) act: Activation,
}

impl Block for MoeFfn {
    fn kind(&self) -> &'static str {
        "moe"
    }

    fn state(&self) -> StateNeed {
        StateNeed::None
    }

    fn forward(&self, x: &Tensor, _cx: &mut StepCx<'_, '_>) -> Result<Tensor> {
        self.moe.forward(x, self.act)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Routed experts plus an ungated shared expert whose outputs are summed,
/// the feed-forward block of Flint's routed layers (`flint.cpp`: one
/// sublayer computes `moe(x) + shared(x)`; two sublayers would add the
/// residual twice). The routed part runs where the placement puts the
/// layer's experts, like [`MoeShared`](super::moe_shared::MoeShared), but
/// without its learned gate.
pub(crate) struct MoePlusShared {
    pub(crate) routed: Box<dyn Block>,
    /// Where the routed experts run; the sum stays on the layer's home.
    pub(crate) routed_place: Place,
    pub(crate) shared: DenseFfn,
}

impl Block for MoePlusShared {
    fn kind(&self) -> &'static str {
        "moe_plus_shared"
    }

    fn state(&self) -> StateNeed {
        StateNeed::None
    }

    /// `x` is `(n, n_embd)` on the layer's home (`cx.home`).
    fn forward(&self, x: &Tensor, cx: &mut StepCx<'_, '_>) -> Result<Tensor> {
        let routed_in = cx.weights.move_to(x.clone(), cx.home, self.routed_place)?;
        let routed = self.routed.forward(&routed_in, cx)?;
        let routed = cx.weights.move_to(routed, self.routed_place, cx.home)?;
        routed + self.shared.forward(x, cx)?
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Experts on a CUDA device, run by candle's fused kernel. It takes the
/// stacked expert tensors as they are, so nothing is cut or copied.
pub(crate) struct FusedMoeFfn {
    pub(crate) moe: FusedMoe,
}

impl Block for FusedMoeFfn {
    fn kind(&self) -> &'static str {
        "fused_moe"
    }

    fn state(&self) -> StateNeed {
        StateNeed::None
    }

    fn forward(&self, x: &Tensor, cx: &mut StepCx<'_, '_>) -> Result<Tensor> {
        // A run of several rows is the kernel's "prefill" path.
        // Only a long run of rows is a prefill: that kernel
        // dequantizes whole experts and tiles by experts, which
        // costs far more than the per-row kernel for a handful of
        // rows (a batch of decoding sequences).
        self.moe
            .forward(x, x.dim(0)? > fused_moe_prefill_rows(), cx.kernels(x))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
