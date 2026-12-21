//! A block for tests of recurrent state (`LoadOptions::state_probe`).
//!
//! The real recurrent blocks do not exist yet, but the scheduler, the
//! session and the memory accounting have to be tested with a model that has
//! recurrent state. This block keeps one small state buffer per sequence, adds
//! the number of rows it has seen to it, and contributes nothing to the hidden
//! state, so the model's logits are those of the model without it.

use super::step::StepCx;
use super::{Block, StateNeed};
use crate::recurrent::StateBuf;
use candle_core::{Result, Tensor};
use std::any::Any;

/// Elements of the probe's buffer. A number that no other part of the
/// accounting has by chance.
pub(crate) const PROBE_ELEMS: usize = 4;

pub(crate) struct StateProbe;

impl Block for StateProbe {
    fn kind(&self) -> &'static str {
        "state_probe"
    }

    fn state(&self) -> StateNeed {
        StateNeed::Recurrent {
            buffers: vec![StateBuf::f32("rows", PROBE_ELEMS)],
        }
    }

    fn forward(&self, x: &Tensor, cx: &mut StepCx<'_, '_>) -> Result<Tensor> {
        for (i, span) in cx.spans.iter().enumerate() {
            let rows = cx.state_get(i, "rows")?;
            cx.state_set(i, "rows", &rows.affine(1.0, span.n as f64)?)?;
        }
        x.zeros_like()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
