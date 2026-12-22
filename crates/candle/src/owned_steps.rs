//! What the owned decode executor (`owned.rs`) records for one token: the
//! model's sublayers as owned steps, and each step's launches, as data.
//! Nothing here touches a GPU, so the list is made and tested on the CPU
//! (and compiles, partly unused, without `cuda`). `owned.rs` checks shapes,
//! types and places, and runs exactly this list.
//!
//! A new kind of block gets a [`StepKind`] variant, an arm in
//! [`StepKind::of`], its [`Op`]s, and their launches in `owned.rs`. Until
//! then a model that has it runs on candle's path.
#![cfg_attr(not(feature = "cuda"), allow(dead_code))]

use crate::blocks::attention::{Attention, Qkv};
use crate::blocks::moe::{FusedMoeFfn, MoeFfn};
use crate::blocks::{Block, Layer};

/// The owned step a sublayer's block maps to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StepKind {
    /// Self-attention with a KV cache; q, k and v are one stacked matrix
    /// (`qkv_parts` = 1) or three.
    Attention { qkv_parts: usize },
    /// Routed experts. Which block holds them (the fused one the kernels
    /// read, or the CPU's) is a matter of placement, checked by `owned.rs`.
    Moe,
}

impl StepKind {
    /// `Err(reason)` when there is no owned step for this block.
    fn of(block: &dyn Block) -> Result<StepKind, String> {
        let any = block.as_any();
        if let Some(a) = any.downcast_ref::<Attention>() {
            let qkv_parts = match a.qkv {
                Qkv::Fused { .. } => 1,
                Qkv::Split { .. } => 3,
            };
            Ok(StepKind::Attention { qkv_parts })
        } else if any.is::<FusedMoeFfn>() || any.is::<MoeFfn>() {
            Ok(StepKind::Moe)
        } else {
            Err(format!("owned decode unsupported: {}", block.kind()))
        }
    }
}

/// Where the residual stream is between layers: the input upload's embedding
/// row, or one of two buffers the layers alternate between. (Between the two
/// sublayers of a layer it is in a third buffer of its own.)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Resid {
    Embd,
    A,
    B,
}

/// One part of the step: at most a few launches into the arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Op {
    AttnNorm { input: Resid },
    QuantizeInput,
    QkvMatvec { part: usize },
    QNorm,
    KNorm,
    RopeQ,
    RopeK,
    QkvStore,
    Attend,
    QuantizeAttn,
    OutputMatvec,
    AttnAdd { input: Resid },
    FfnNorm,
    Experts,
    FfnAdd { output: Resid },
    FinalNorm { input: Resid },
    QuantizeHead,
    HeadMatvec,
}

impl Op {
    /// The kernels this op launches, in order (the experts' and weights'
    /// kernels have the weight type as a suffix, left out here).
    pub(crate) fn launches(self) -> &'static [&'static str] {
        match self {
            Op::AttnNorm { .. } | Op::QNorm | Op::KNorm | Op::FfnNorm | Op::FinalNorm { .. } => {
                &["rmsnorm_f32"]
            }
            Op::QuantizeInput | Op::QuantizeAttn | Op::QuantizeHead => &["quantize_q8_1"],
            Op::QkvMatvec { .. } | Op::OutputMatvec | Op::HeadMatvec => &["mul_mat_vec_q8_1"],
            Op::RopeQ | Op::RopeK => &["rope_f32"],
            Op::QkvStore => &["aie_owned_qkv_store"],
            Op::Attend => &[
                "aie_fattn_gather_f16",
                "flash_attn_mask_to_KV_max",
                "flash_attn_tile",
                "flash_attn_combine_results",
            ],
            Op::AttnAdd { .. } | Op::FfnAdd { .. } => &["aie_owned_add"],
            Op::Experts => &[
                "aie_owned_matvec_f32",
                "topk_softmax_f32",
                "aie_quantize_q8_1",
                "aie_moe_gate_up",
                "aie_quantize_q8_1",
                "aie_moe_down",
            ],
        }
    }
}

/// An [`Op`] and the sublayer whose weights it reads (the head's ops are of
/// layer `n_layer`, sublayer 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Planned {
    pub(crate) layer: usize,
    pub(crate) sub: usize,
    pub(crate) op: Op,
}

/// One sublayer as an owned step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Step {
    pub(crate) layer: usize,
    pub(crate) sub: usize,
    pub(crate) kind: StepKind,
}

/// The model's sublayers as owned steps. `Err(reason)` when a block has no
/// owned step, or a layer is not arranged as the owned path runs it: then
/// the whole model is for candle's path.
pub(crate) fn steps(layers: &[Layer]) -> Result<Vec<Step>, String> {
    // unsupported blocks first: the more useful reason
    let mut all = Vec::new();
    for (layer, l) in layers.iter().enumerate() {
        for (sub, s) in l.sublayers.iter().enumerate() {
            let kind = StepKind::of(s.block.as_ref())?;
            all.push(Step { layer, sub, kind });
        }
    }
    for (il, l) in layers.iter().enumerate() {
        let no = |what: &str| Err(format!("owned decode unsupported: layer {il}: {what}"));
        let mut kinds = all.iter().filter(|s| s.layer == il).map(|s| s.kind);
        if !matches!(
            (kinds.next(), kinds.next(), kinds.next()),
            (Some(StepKind::Attention { .. }), Some(StepKind::Moe), None)
        ) {
            return no("its blocks are not attention then experts");
        }
        for s in &l.sublayers {
            if s.pre_norm.is_none() || s.post_norm.is_some() || s.hyper.is_some() {
                return no("its norms are not Qwen 3's");
            }
            if let Some(a) = s.block.as_any().downcast_ref::<Attention>()
                && (a.q_norm.is_none() || a.k_norm.is_none())
            {
                return no("its attention has no q/k norms");
            }
        }
    }
    Ok(all)
}

/// Every op of one token's step, in launch order: the layers, then the head.
/// `steps` must be what [`steps`] returned for `n_layer` layers.
pub(crate) fn program(steps: &[Step], n_layer: usize) -> Vec<Planned> {
    let mut out = Vec::new();
    // the stream starts as the embedding in the input buffer (read-only),
    // then alternates between the two residual buffers
    let mut at = Resid::Embd;
    for &Step { layer, sub, kind } in steps {
        let mut push = |op| out.push(Planned { layer, sub, op });
        match kind {
            StepKind::Attention { qkv_parts } => {
                push(Op::AttnNorm { input: at });
                push(Op::QuantizeInput);
                for part in 0..qkv_parts {
                    push(Op::QkvMatvec { part });
                }
                for op in [
                    Op::QNorm,
                    Op::KNorm,
                    Op::RopeQ,
                    Op::RopeK,
                    Op::QkvStore,
                    Op::Attend,
                    Op::QuantizeAttn,
                    Op::OutputMatvec,
                    Op::AttnAdd { input: at },
                ] {
                    push(op);
                }
            }
            StepKind::Moe => {
                at = if at == Resid::A { Resid::B } else { Resid::A };
                push(Op::FfnNorm);
                push(Op::Experts);
                push(Op::FfnAdd { output: at });
            }
        }
    }
    for op in [
        Op::FinalNorm { input: at },
        Op::QuantizeHead,
        Op::HeadMatvec,
    ] {
        out.push(Planned {
            layer: n_layer,
            sub: 0,
            op,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ops of a three-layer model with separate q/k/v: their order, and
    /// which buffer each layer reads and writes (launch names alone, as in
    /// `tests/owned_steps.rs`, don't show that).
    #[test]
    fn the_program_alternates_the_residual_buffers() {
        let steps: Vec<Step> = (0..3)
            .flat_map(|layer| {
                [
                    (0, StepKind::Attention { qkv_parts: 3 }),
                    (1, StepKind::Moe),
                ]
                .map(|(sub, kind)| Step { layer, sub, kind })
            })
            .collect();
        let got = program(&steps, 3);

        let mut want = Vec::new();
        use Resid::{A, B, Embd};
        for (layer, input, output) in [(0, Embd, A), (1, A, B), (2, B, A)] {
            for (sub, ops) in [
                (
                    0,
                    vec![
                        Op::AttnNorm { input },
                        Op::QuantizeInput,
                        Op::QkvMatvec { part: 0 },
                        Op::QkvMatvec { part: 1 },
                        Op::QkvMatvec { part: 2 },
                        Op::QNorm,
                        Op::KNorm,
                        Op::RopeQ,
                        Op::RopeK,
                        Op::QkvStore,
                        Op::Attend,
                        Op::QuantizeAttn,
                        Op::OutputMatvec,
                        Op::AttnAdd { input },
                    ],
                ),
                (1, vec![Op::FfnNorm, Op::Experts, Op::FfnAdd { output }]),
            ] {
                want.extend(ops.into_iter().map(|op| Planned { layer, sub, op }));
            }
        }
        let head = [Op::FinalNorm { input: A }, Op::QuantizeHead, Op::HeadMatvec];
        want.extend(head.map(|op| Planned {
            layer: 3,
            sub: 0,
            op,
        }));
        assert_eq!(got, want);
    }
}
