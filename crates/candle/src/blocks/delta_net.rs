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
use crate::config::SsmConfig;
use crate::recurrent::StateBuf;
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

impl DeltaNet {
    /// What one sequence keeps, from the file's `ssm.*` settings alone (the
    /// loader and the memory prediction both use this):
    ///
    /// - `ssm_state`: the delta-rule matrix, `(n_v_heads, head_dim, head_dim)`
    ///   f32 (llama.cpp's `n_embd_s`: `head_v_dim * head_v_dim * num_v_heads`);
    /// - `conv`: the last `conv_kernel - 1` columns of the convolution's
    ///   input, `conv_dim` channels each (queries, keys, values: the first
    ///   `2 * key_dim + value_dim` rows of `attn_qkv_gate`, not the gate's).
    pub(crate) fn state_buffers(s: &SsmConfig) -> Vec<StateBuf> {
        vec![
            StateBuf::f32("ssm_state", s.n_v_heads * s.state_size * s.state_size),
            StateBuf::f32("conv", (s.conv_kernel - 1) * s.conv_dim()),
        ]
    }
}

impl Block for DeltaNet {
    fn kind(&self) -> &'static str {
        "delta_net"
    }

    fn state(&self) -> StateNeed {
        StateNeed::Recurrent {
            buffers: Self::state_buffers(&SsmConfig {
                conv_kernel: self.conv_kernel,
                state_size: self.head_dim,
                n_k_heads: self.n_k_heads,
                n_v_heads: self.n_v_heads,
                inner_size: self.n_v_heads * self.head_dim,
            }),
        }
    }

    fn forward(&self, _x: &Tensor, _cx: &mut StepCx<'_, '_>) -> Result<Tensor> {
        Err(not_implemented(self.kind()))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
