//! The dense feed-forward block: `down(act(gate(x)) * up(x))`.

use super::step::StepCx;
use super::{Block, StateNeed};
use crate::config::Activation;
use crate::ops;
use candle_core::quantized::QMatMul;
use candle_core::{Result, Tensor};
use candle_nn::Module;
use std::any::Any;

/// A gated feed-forward block with three weight matrices. Its width is
/// whatever the file's matrices say; it keeps no state between steps.
pub(crate) struct DenseFfn {
    pub(crate) gate: QMatMul,
    pub(crate) up: QMatMul,
    pub(crate) down: QMatMul,
    pub(crate) act: Activation,
}

impl Block for DenseFfn {
    fn kind(&self) -> &'static str {
        "dense_ffn"
    }

    fn state(&self) -> StateNeed {
        StateNeed::None
    }

    fn forward(&self, x: &Tensor, _cx: &mut StepCx<'_, '_>) -> Result<Tensor> {
        let hidden = (ops::activate(&self.gate.forward(x)?, self.act)? * self.up.forward(x)?)?;
        self.down.forward(&hidden)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
