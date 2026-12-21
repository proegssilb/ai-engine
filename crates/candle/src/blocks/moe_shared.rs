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
//! The router picks with softmax over all experts, then the top `n_used`,
//! whose weights are renormalized to sum to 1: what the routed block
//! (`crate::moe`) does for Qwen 3 and what transformers' `qwen4_moe` does
//! (`norm_topk_prob` is on; there is no extra scale). Another gating
//! function is refused when the forward pass runs.

use super::step::StepCx;
use super::{Block, StateNeed};
use crate::config::{Activation, ExpertGating};
use crate::ops;
use crate::placement::Place;
use candle_core::quantized::QMatMul;
use candle_core::{Result, Tensor, bail};
use candle_nn::Module;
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

    /// `x` is `(n, n_embd)` on the sublayer's place (`cx.home`).
    fn forward(&self, x: &Tensor, cx: &mut StepCx<'_, '_>) -> Result<Tensor> {
        if self.gating != ExpertGating::Softmax {
            bail!("moe_shared: only softmax expert gating is implemented");
        }
        // Routed experts: on the routed place, which is not the layer's home
        // when the experts are in RAM under a GPU layer (hybrid).
        let routed_in = cx.weights.move_to(x.clone(), cx.home, self.routed_place)?;
        let routed = self.routed.forward(&routed_in, cx)?;
        let routed = cx.weights.move_to(routed, self.routed_place, cx.home)?;

        // Shared expert: a gated MLP that every token goes through, scaled
        // per token by sigmoid(gate_inp . x).
        let hidden = (ops::activate(&self.shared_gate.forward(x)?, self.act)?
            * self.shared_up.forward(x)?)?;
        let shared = self.shared_down.forward(&hidden)?;
        let logit = x.matmul(&self.shared_gate_inp.unsqueeze(1)?)?; // (n, 1)
        let shared = shared.broadcast_mul(&candle_nn::ops::sigmoid(&logit)?)?;

        routed + shared
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
