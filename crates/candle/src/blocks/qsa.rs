//! QSA: sparse attention of every fourth layer. An indexer scores blocks of
//! `compress_ratio` cached tokens for each query, and the attention reads
//! only the `top_k` best (plus the unfinished block at the end).
//!
//! Shapes as the file gives them (candle lists rows first):
//!
//! - `attn_q` `(2 * n_head * head_dim, n_embd)`: the queries and the output
//!   gate **interleaved per head** (head 0's query, head 0's gate, head
//!   1's query, ...): a block that wants them apart must un-interleave;
//! - `attn_k`, `attn_v` `(n_kv_head * head_dim, n_embd)`;
//! - `attn_output` `(n_embd, n_head * head_dim)`;
//! - `attn_q_norm`, `attn_k_norm` `(head_dim)`;
//! - the indexer: `q_proj` `(n_head * key_length, n_embd)`, `k_proj`
//!   `(key_length, n_embd)` (one key head), and a norm `(key_length)` each
//!   for the queries and the keys.

// The weights are read once the forward pass is written (milestone 2x).
#![allow(dead_code)]

use super::step::StepCx;
use super::{Block, StateNeed, not_implemented};
use candle_core::quantized::QMatMul;
use candle_core::{Result, Tensor};
use std::any::Any;

/// The indexer that picks which cached tokens a query reads.
pub(crate) struct Indexer {
    pub(crate) q_proj: QMatMul,
    pub(crate) k_proj: QMatMul,
    pub(crate) q_norm: Tensor,
    pub(crate) k_norm: Tensor,
    pub(crate) n_head: usize,
    pub(crate) head_dim: usize,
    /// Tokens kept per query.
    pub(crate) top_k: usize,
}

pub(crate) struct Qsa {
    pub(crate) wq: QMatMul,
    pub(crate) wk: QMatMul,
    pub(crate) wv: QMatMul,
    pub(crate) wo: QMatMul,
    pub(crate) q_norm: Tensor,
    pub(crate) k_norm: Tensor,
    pub(crate) indexer: Indexer,
    pub(crate) n_head: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    /// Tokens per block of pooled indexer keys.
    pub(crate) compress_ratio: usize,
    pub(crate) rms_eps: f32,
}

impl Block for Qsa {
    fn kind(&self) -> &'static str {
        "qsa"
    }

    /// The keys and values, like any attention. TODO: the indexer keeps
    /// its own cache of one key per token (and its pooled blocks), which no
    /// [`StateNeed`] describes yet.
    fn state(&self) -> StateNeed {
        StateNeed::Kv {
            n_kv_head: self.n_kv_head,
            head_dim: self.head_dim,
        }
    }

    fn forward(&self, _x: &Tensor, _cx: &mut StepCx<'_, '_>) -> Result<Tensor> {
        Err(not_implemented(self.kind()))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
