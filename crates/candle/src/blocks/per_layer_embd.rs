//! The per-layer embedding block of Gemma 4 E2B/E4B: the third sublayer of
//! every layer, added after the feed-forward one and before the layer's
//! output scale (`gemma4.cpp`'s "per-layer embedding").
//!
//! The trunk's start carries the projected per-layer table (one slice per
//! layer, in [`StepCx::per_layer`](super::step::StepCx::per_layer)); this
//! block gates the hidden state into that width, multiplies the gate with
//! the layer's slice, projects back and normalizes:
//! `post_norm(proj(gelu(inp_gate(x)) * slice))`, which joins the residual.

use super::step::StepCx;
use super::{Block, RmsNorm, StateNeed};
use crate::config::Activation;
use crate::ops;
use crate::placement::Place;
use candle_core::quantized::QMatMul;
use candle_core::{Result, Tensor, bail};
use std::any::Any;

/// One layer's per-layer embedding block: `inp_gate`, `proj` and their norm.
pub(crate) struct PerLayerEmbd {
    /// `blk.N.inp_gate.weight`: `(n_embd, n_pl)`.
    gate: QMatMul,
    /// `blk.N.proj.weight`: `(n_pl, n_embd)`.
    proj: QMatMul,
    /// `blk.N.post_norm.weight`, at the model's `rms_eps`.
    post_norm: RmsNorm,
    act: Activation,
}

impl Block for PerLayerEmbd {
    fn kind(&self) -> &'static str {
        "per_layer_embd"
    }

    fn state(&self) -> StateNeed {
        StateNeed::None
    }

    fn forward(&self, x: &Tensor, cx: &mut StepCx<'_, '_>) -> Result<Tensor> {
        let kernels = cx.kernels(x);
        let Some(full) = cx.per_layer else {
            bail!(
                "layer {}: the per-layer embedding block ran without its projected slices",
                cx.il
            );
        };
        // this layer's slice, `(rows, n_pl)`, on the block's place
        let slice = full.narrow(1, cx.il, 1)?.squeeze(1)?;
        let slice = cx.weights.move_to(slice, Place::Cpu, cx.home)?;
        let g = ops::activate(&ops::matvec(&self.gate, x, kernels)?, self.act)?;
        let p = ops::matvec(&self.proj, &(g * slice)?, kernels)?;
        self.post_norm.forward(&p, cx.weights.cfg.rms_eps)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// The block, from the weights the loader read by name.
pub(crate) fn load(
    gate: QMatMul,
    proj: QMatMul,
    post_norm: Tensor,
    act: Activation,
) -> PerLayerEmbd {
    PerLayerEmbd {
        gate,
        proj,
        post_norm: RmsNorm { weight: post_norm },
        act,
    }
}
