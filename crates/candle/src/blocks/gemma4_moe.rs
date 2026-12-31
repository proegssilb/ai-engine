//! Gemma 4's mixture-of-experts feed-forward block (`gemma4.cpp`'s MoE
//! branch): a shared dense MLP and the routed experts, summed, each carrying
//! its own norms. Unlike the other MoE blocks, the router does not read the
//! experts' input: it reads the layer's attention output, weightless-RMS
//! normalized and scaled by `ffn_gate_inp.scale` (see [`Moe`]), while the
//! experts read `pre_ffw_norm_2` of it.
//!
//! The block takes the attention output `x` and returns the sum of the two
//! branches; the layer's standard `post_ffw_norm` and the residual addition
//! are the [`Sublayer`](super::Sublayer) and [`Residual`](super::Residual)'s
//! business, as for every feed-forward block.

use super::dense_ffn::DenseFfn;
use super::step::StepCx;
use super::{Block, RmsNorm, StateNeed};
use crate::moe::Moe;
use candle_core::{Result, Tensor};
use std::any::Any;

pub(crate) struct Gemma4Moe {
    /// The shared dense MLP's input norm (`ffn_norm`).
    pub(crate) norm_ffn: RmsNorm,
    /// The shared dense MLP (`ffn_gate/up/down`); every token goes through it.
    pub(crate) shared: DenseFfn,
    /// The shared MLP's output norm (`post_ffw_norm_1`).
    pub(crate) post_norm_1: RmsNorm,
    /// The routed experts' input norm (`pre_ffw_norm_2`).
    pub(crate) pre_norm_2: RmsNorm,
    /// The routed experts; their router reads `x`, not their input.
    pub(crate) moe: Moe,
    /// The routed experts' output norm (`post_ffw_norm_2`).
    pub(crate) post_norm_2: RmsNorm,
}

impl Block for Gemma4Moe {
    fn kind(&self) -> &'static str {
        "gemma4_moe"
    }

    fn state(&self) -> StateNeed {
        StateNeed::None
    }

    /// `x` is `(n, n_embd)` on the layer's home (`cx.home`): the attention
    /// output, before this layer's feed-forward.
    fn forward(&self, x: &Tensor, cx: &mut StepCx<'_, '_>) -> Result<Tensor> {
        let cfg = &cx.weights.cfg;
        let eps = cfg.rms_eps;
        // the shared dense MLP: norm, gated FFN, post norm 1
        let mlp = self.norm_ffn.forward(x, eps)?;
        let mlp = self.shared.forward(&mlp, cx)?;
        let mlp = self.post_norm_1.forward(&mlp, eps)?;
        // the routed experts: pre norm 2, then the experts (whose router reads
        // `x`), then post norm 2
        let routed = self.pre_norm_2.forward(x, eps)?;
        let routed = self.moe.forward_routed(&routed, x, cfg.act)?;
        let routed = self.post_norm_2.forward(&routed, eps)?;
        mlp + routed
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
