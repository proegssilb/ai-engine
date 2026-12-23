//! The whole-GPU MoE layer: candle-transformers' `FusedMoeGGUF`, with the
//! routing (softmax, top k, weights) done by one `aie-kernels` launch instead
//! of seven candle ops. For a few tokens (decode) the experts run in
//! `aie_kernels::moe_ffn` too; a prefill uses `aie_kernels::moe_prefill`, and
//! candle's `moe_gemm_gguf` for what the kernels don't take.

use crate::ops;
use candle_core::quantized::{QMatMul, QTensor};
use candle_core::{D, DType, Result, Tensor};
use candle_nn::{Activation, Linear, Module};
use std::sync::Arc;

/// Whether a prefill's experts run on MMQ tiles (`aie_kernels::moe_prefill_mmq`,
/// the default; it declines off Volta and the tiled kernel takes over) or
/// only on the 8-pair tiles (`AIE_CANDLE_MOE_PREFILL=tiled`).
fn use_mmq_prefill() -> bool {
    static MMQ: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *MMQ.get_or_init(|| {
        !std::env::var("AIE_CANDLE_MOE_PREFILL")
            .is_ok_and(|v| v.trim().eq_ignore_ascii_case("tiled"))
    })
}

pub(crate) struct FusedMoe {
    /// The router, `[experts, width]` in F32.
    pub gate: Linear,
    pub gate_experts: Arc<QTensor>,
    pub up_experts: Arc<QTensor>,
    pub down_experts: Arc<QTensor>,
    pub act: Activation,
    /// Divide the picked experts' weights by their sum.
    pub norm_topk_prob: bool,
    pub num_experts_per_tok: usize,
    /// What the kernel's prefill path rounds its input to.
    pub dtype: DType,
}

impl FusedMoe {
    /// `xs` is `[tokens, width]`; `is_prefill` picks `moe_gemm_gguf`'s
    /// many-rows kernel.
    pub fn forward(&self, xs: &Tensor, is_prefill: bool, kernels: bool) -> Result<Tensor> {
        let (num_tokens, hidden_dim) = xs.dims2()?;
        let original_dtype = xs.dtype();
        let xs = xs.to_dtype(DType::F32)?;
        let logits = if kernels {
            // the owned path's router launch, not cuBLAS
            let router = QMatMul::Tensor(self.gate.weight().clone());
            ops::matvec(&router, &xs, true)?
        } else {
            self.gate.forward(&xs)?
        };
        let routing =
            aie_kernels::topk_softmax(&logits, self.num_experts_per_tok, self.norm_topk_prob)?;
        // Our own kernels (they are SiLU-gated): four launches for a few
        // tokens, tiles of tokens per expert for a prefill; otherwise
        // candle's moe_gemm_gguf below.
        if matches!(self.act, Activation::Silu) {
            let (g, u, d) = (&self.gate_experts, &self.up_experts, &self.down_experts);
            let ys = if is_prefill {
                // MMQ tiles on request (Volta, Q4_K/Q5_K/Q6_K/Q8_0), else
                // or when they decline, the 8-pair tiles
                let mmq = if use_mmq_prefill() {
                    aie_kernels::moe_prefill_mmq(&xs, &routing, g, u, d)?
                } else {
                    None
                };
                match mmq {
                    Some(ys) => Some(ys),
                    None => aie_kernels::moe_prefill(&xs, &routing, g, u, d)?,
                }
            } else {
                aie_kernels::moe_ffn(&xs, &routing, g, u, d)?
            };
            if let Some(ys) = ys {
                return ys.to_dtype(original_dtype);
            }
        }
        // (expert, slot) pairs ordered by expert, as moe_gemm_gguf wants them
        let (expert_ids, sorted_token_ids) = routing.ids.flatten_all()?.sort_last_dim(true)?;
        let gemm = |input: &Tensor, experts: &QTensor, weights: &Option<Tensor>| {
            candle_nn::moe::moe_gemm_gguf(
                input,
                experts,
                weights,
                &sorted_token_ids,
                &expert_ids,
                self.num_experts_per_tok,
                is_prefill,
                self.dtype,
            )
        };
        let gate = gemm(&xs, &self.gate_experts, &None)?;
        let up = gemm(&xs, &self.up_experts, &None)?;
        let down_inputs = (up * gate.apply(&self.act)?)?;
        let ys = gemm(&down_inputs, &self.down_experts, &Some(routing.weights))?;
        let ys = ys.reshape((num_tokens, (), hidden_dim))?.sum(D::Minus2)?;
        ys.to_dtype(original_dtype)
    }
}
