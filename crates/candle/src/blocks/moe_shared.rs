//! Routed experts plus a shared expert (`qwen4exp`'s feed-forward block).
//!
//! The routed part is the same stacked-experts machinery as Qwen 3 MoE
//! (`ffn_gate_inp`, `ffn_{gate,up,down}_exps`), placed as the placement says
//! (resident, on disk, on a GPU), held as the [`Block`] that
//! [`moe`](super::moe) makes. The shared expert is a dense gated
//! feed-forward block that every token goes through, scaled by a sigmoid
//! of one learned dot product with the input (`ffn_gate_inp_shexp`); the
//! block's output is the sum of the two.
//!
//! The router here picks with `gating` (softmax unless the file says
//! otherwise), which the Qwen 3 blocks do not read: whoever writes the
//! forward pass must check the routed block's `norm_topk_prob` and gating
//! against the goldens (`moe.topk_weights`).

// The weights are read once the forward pass is written (milestone 2x).
#![allow(dead_code)]

use super::step::StepCx;
use super::{Block, StateNeed, not_implemented};
use crate::config::{Activation, ExpertGating};
use crate::placement::Place;
use candle_core::quantized::QMatMul;
use candle_core::{Result, Tensor};
use std::any::Any;

pub(crate) struct MoeShared {
    /// The routed experts (`moe` or `fused_moe`).
    pub(crate) routed: Box<dyn Block>,
    /// Where the routed experts run: this block's own place, or the CPU
    /// when its layer is on a GPU (hybrid). The forward pass moves the rows
    /// there and the result back; the rest of the block is on the layer's home.
    pub(crate) routed_place: Place,
    pub(crate) gating: ExpertGating,
    pub(crate) shared_gate: QMatMul,
    pub(crate) shared_up: QMatMul,
    pub(crate) shared_down: QMatMul,
    /// `(n_embd)`: the shared expert's scalar gate, before the sigmoid.
    pub(crate) shared_gate_inp: Tensor,
    pub(crate) act: Activation,
}

impl Block for MoeShared {
    fn kind(&self) -> &'static str {
        "moe_shared"
    }

    fn state(&self) -> StateNeed {
        StateNeed::None
    }

    fn forward(&self, _x: &Tensor, _cx: &mut StepCx<'_, '_>) -> Result<Tensor> {
        Err(not_implemented(self.kind()))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
