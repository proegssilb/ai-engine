//! Gated DeltaNet: the linear-attention token mixer of three layers in four.
//!
//! The weights of one layer, in the shapes the file gives (candle lists rows
//! first):
//!
//! - `attn_qkv_gate` `(2 * key_dim + 2 * value_dim, n_embd)`: the converter
//!   stacked the projections of the queries, the keys and the values
//!   (`2 * key_dim + value_dim` rows, in that order), then the output
//!   gate's (`value_dim` rows);
//! - `ssm_conv1d` `(conv_dim, conv_kernel)`: a causal depthwise convolution
//!   over the query/key/value channels;
//! - `ssm_beta_alpha` `(2 * n_v_heads, n_embd)`: beta's rows, then alpha's;
//! - `ssm_a`, `ssm_dt.bias` `(n_v_heads)`: the decay's parameters;
//! - `ssm_norm` `(head_v_dim)`: the per-head norm of the output, gated by a
//!   sigmoid of the gate (always, in llama.cpp's graph);
//! - `ssm_out` `(n_embd, value_dim)`.

// The weights are read once the forward pass is written (milestone 2x).
#![allow(dead_code)]

use super::step::StepCx;
use super::{Block, StateNeed, not_implemented};
use candle_core::quantized::QMatMul;
use candle_core::{Result, Tensor};
use std::any::Any;

pub(crate) struct DeltaNet {
    pub(crate) qkv_gate: QMatMul,
    pub(crate) conv1d: Tensor,
    pub(crate) beta_alpha: QMatMul,
    pub(crate) a: Tensor,
    pub(crate) dt_bias: Tensor,
    pub(crate) norm: Tensor,
    pub(crate) out: QMatMul,
    pub(crate) n_k_heads: usize,
    pub(crate) n_v_heads: usize,
    /// Width of a key head and of a value head (`ssm.state_size`).
    pub(crate) head_dim: usize,
    pub(crate) conv_kernel: usize,
    pub(crate) rms_eps: f32,
}

impl Block for DeltaNet {
    fn kind(&self) -> &'static str {
        "delta_net"
    }

    /// TODO(PR 111): `StateNeed::Recurrent`: per sequence, a
    /// `(n_v_heads, head_dim, head_dim)` matrix and the last
    /// `conv_kernel - 1` columns of the convolution's input. Until the state
    /// store lands there is nothing to ask for.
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
