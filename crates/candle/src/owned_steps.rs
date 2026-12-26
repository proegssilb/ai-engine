//! What the owned decode executor (`owned.rs`) records for one token: the
//! model's sublayers as owned steps, and each step's launches, as data.
//! Nothing here touches a GPU, so the list is made and tested on the CPU
//! (and compiles, partly unused, without `cuda`). `owned.rs` checks shapes,
//! types and places, and runs exactly this list.
//!
//! A new kind of block gets a [`StepKind`] variant, an arm in
//! [`StepKind::of`], its [`Op`]s, and their launches in `owned.rs`
//! (`qwen4exp`'s are in `owned_qwen4.rs`). Until then a model that has it
//! runs on candle's path.
//!
//! Two layer shapes are known: Qwen 3's (attention, experts) with a plain
//! residual, and `qwen4exp`'s (an optional PLE step, DeltaNet or sparse
//! attention, experts) with hyper-connections: a sublayer with `streams > 0`
//! is wrapped in the mix before it ([`Op::HcNorm`] to [`Op::HcMix`]) and the
//! injection after it ([`Op::HcPost`]), and the head mixes the streams the
//! same way. An op names what is computed; whether a matrix is quantized or
//! f32 is `owned.rs`'s to see (the launches listed here are the quantized
//! ones).
#![cfg_attr(not(feature = "cuda"), allow(dead_code))]

use crate::blocks::attention::{Attention, Qkv};
use crate::blocks::delta_net::DeltaNet;
use crate::blocks::moe::{FusedMoeFfn, MoeFfn};
use crate::blocks::moe_shared::MoeShared;
use crate::blocks::ple::Ple;
use crate::blocks::qsa::Qsa;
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
    /// Routed experts plus the shared expert (`qwen4exp`).
    MoeShared,
    /// The gated delta rule and its convolution.
    DeltaNet,
    /// Sparse attention with `heads` query heads.
    Qsa { heads: usize },
    /// The per-layer n-gram embeddings.
    Ple,
}

impl StepKind {
    /// `Err(reason)` when there is no owned step for this block.
    fn of(block: &dyn Block) -> Result<StepKind, String> {
        let any = block.as_any();
        if let Some(a) = any.downcast_ref::<Attention>() {
            if a.gate.is_some() || !a.rope {
                return Err(
                    "owned decode unsupported: attention with an output gate or without rope"
                        .into(),
                );
            }
            let qkv_parts = match a.qkv {
                Qkv::Fused { .. } => 1,
                Qkv::Split { .. } => 3,
            };
            Ok(StepKind::Attention { qkv_parts })
        } else if any.is::<FusedMoeFfn>() || any.is::<MoeFfn>() {
            Ok(StepKind::Moe)
        } else if any.is::<MoeShared>() {
            Ok(StepKind::MoeShared)
        } else if any.is::<DeltaNet>() {
            Ok(StepKind::DeltaNet)
        } else if let Some(q) = any.downcast_ref::<Qsa>() {
            Ok(StepKind::Qsa { heads: q.n_head })
        } else if any.is::<Ple>() {
            Ok(StepKind::Ple)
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
    AttnNorm {
        input: Resid,
    },
    QuantizeInput,
    QkvMatvec {
        part: usize,
    },
    QNorm,
    KNorm,
    RopeQ,
    RopeK,
    QkvStore,
    Attend,
    QuantizeAttn,
    OutputMatvec,
    AttnAdd {
        input: Resid,
    },
    FfnNorm,
    Experts,
    FfnAdd {
        output: Resid,
    },
    FinalNorm {
        input: Resid,
    },
    QuantizeHead,
    HeadMatvec,

    // hyper-connections (`qwen4exp`)
    /// RMS norm of one residual stream, with its own gammas.
    HcNorm {
        input: Resid,
        stream: usize,
    },
    /// The normed streams, flattened, to q8_1.
    HcQuantizeStreams,
    /// The down (and inject) projection; the head's has no inject rows.
    HcDownInject,
    /// `silu(down / streams)`.
    HcSilu,
    HcQuantizeLo,
    HcUp,
    /// The gated mean of the streams: the block's input.
    HcMix,
    /// `h[s] + y * 2 sigmoid(inject[s] / streams)`.
    HcPost {
        input: Resid,
        output: Resid,
    },

    // the shared expert
    ShGateMatvec,
    ShUpMatvec,
    ShSilu,
    QuantizeShared,
    ShDownMatvec,
    ShGateDot,
    /// routed + shared * sigmoid(gate)
    ShAdd,

    // DeltaNet (the block input is quantized first)
    QkvGateMatvec,
    BetaAlphaMatvec,
    ConvStep,
    QL2Norm,
    KL2Norm,
    Beta,
    LogDecay,
    /// The delta rule: updates the sequence's matrix in place.
    Gdn,
    CoreNorm,
    CoreGate,
    QuantizeCore,
    CoreMatvec,

    // QSA
    QsaQgMatvec,
    QsaKMatvec,
    QsaVMatvec,
    IndexKMatvec,
    /// The indexer's queries: projection, norm, rotation. These and the two
    /// ops after [`Op::IndexStore`] are launched only for contexts past the
    /// length at which every block is kept.
    IndexQMatvec,
    IndexQNorm,
    RopePartialIndexQ,
    /// The indexer's score of each complete block's pooled key.
    IndexScore,
    /// The pool rows the attention reads: the best blocks and the tail.
    BlockSelect,
    /// RMS norm of one query head (queries and gates are interleaved).
    QsaQNorm {
        head: usize,
    },
    QsaKNorm,
    RopePartialQ,
    RopePartialK,
    QsaStore,
    /// The indexer's caches for the new token.
    IndexStore,
    QsaAttend,
    /// One head of the attention output times its sigmoid gate.
    QsaGate {
        head: usize,
    },
    QuantizeQsaOut,
    QsaOutMatvec,

    // PLE (the n-gram rows are in the input upload)
    PleQuantize,
    PleKeyMatvec,
    PleValueMatvec,
    PleKeyNorm {
        stream: usize,
    },
    PleQueryNorm {
        input: Resid,
        stream: usize,
    },
    PleDot {
        stream: usize,
    },
    PleGate {
        stream: usize,
    },
    PleConvNorm {
        stream: usize,
    },
    /// The dilated convolution, its history updated in place.
    PleConv,
    PleSum,
    PleAdd {
        input: Resid,
        output: Resid,
    },
}

impl Op {
    /// The kernels this op launches, in order (the experts' and weights'
    /// kernels have the weight type as a suffix, left out here).
    pub(crate) fn launches(self) -> &'static [&'static str] {
        match self {
            Op::AttnNorm { .. }
            | Op::QNorm
            | Op::KNorm
            | Op::FfnNorm
            | Op::FinalNorm { .. }
            | Op::HcNorm { .. }
            | Op::QL2Norm
            | Op::KL2Norm
            | Op::CoreNorm
            | Op::QsaQNorm { .. }
            | Op::QsaKNorm
            | Op::IndexQNorm
            | Op::PleKeyNorm { .. }
            | Op::PleQueryNorm { .. }
            | Op::PleConvNorm { .. } => &["rmsnorm_f32"],
            Op::QuantizeInput
            | Op::QuantizeAttn
            | Op::QuantizeHead
            | Op::HcQuantizeStreams
            | Op::HcQuantizeLo
            | Op::QuantizeShared
            | Op::QuantizeCore
            | Op::QuantizeQsaOut
            | Op::PleQuantize => &["quantize_q8_1"],
            Op::QkvMatvec { .. }
            | Op::OutputMatvec
            | Op::HeadMatvec
            | Op::HcDownInject
            | Op::HcUp
            | Op::ShGateMatvec
            | Op::ShUpMatvec
            | Op::ShDownMatvec
            | Op::QkvGateMatvec
            | Op::BetaAlphaMatvec
            | Op::CoreMatvec
            | Op::QsaQgMatvec
            | Op::QsaKMatvec
            | Op::QsaVMatvec
            | Op::IndexKMatvec
            | Op::IndexQMatvec
            | Op::QsaOutMatvec
            | Op::PleKeyMatvec
            | Op::PleValueMatvec => &["mul_mat_vec_q8_1"],
            Op::ShGateDot | Op::PleDot { .. } => &["aie_owned_matvec_f32"],
            Op::HcSilu
            | Op::ShSilu
            | Op::ShAdd
            | Op::Beta
            | Op::LogDecay
            | Op::CoreGate
            | Op::QsaGate { .. }
            | Op::PleGate { .. } => &["aie_elementwise_f32"],
            Op::HcMix => &["aie_hc_pre_gated_f32"],
            Op::HcPost { .. } => &["aie_hc_post_gated_f32"],
            Op::ConvStep | Op::PleConv => &["aie_conv_step_f32"],
            Op::Gdn => &["aie_gdn"],
            Op::RopePartialQ | Op::RopePartialK | Op::RopePartialIndexQ => {
                &["aie_rope_partial_f32"]
            }
            Op::IndexScore => &["aie_index_score"],
            Op::BlockSelect => &["aie_block_select"],
            Op::IndexStore => &["aie_index_store"],
            Op::PleSum | Op::PleAdd { .. } => &["aie_owned_add"],
            Op::RopeQ | Op::RopeK => &["rope_f32"],
            Op::QkvStore | Op::QsaStore => &["aie_owned_qkv_store"],
            Op::Attend | Op::QsaAttend => &[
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
    /// Residual streams of the hyper-connection around it (0: none, a plain
    /// residual; for PLE, which has none but reads all streams, the model's).
    pub(crate) streams: usize,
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
            let streams = s.hyper.as_ref().map_or(0, |h| h.streams);
            all.push(Step {
                layer,
                sub,
                kind,
                streams,
            });
        }
    }
    // the hyper-connection streams of the model (0: plain residual)
    let streams = all.iter().map(|s| s.streams).max().unwrap_or(0);
    for step in all.iter_mut().filter(|s| s.kind == StepKind::Ple) {
        step.streams = streams;
    }
    for (il, l) in layers.iter().enumerate() {
        let no = |what: &str| {
            Err::<Vec<Step>, _>(format!("owned decode unsupported: layer {il}: {what}"))
        };
        if streams > 0 {
            if let Err(what) = qwen4_layer(&all, il, l, streams) {
                return no(&what);
            }
            continue;
        }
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

/// Whether layer `il` is arranged as `qwen4exp`'s: maybe PLE, the mixer and
/// the experts, the last two in hyper-connections of `streams` streams.
fn qwen4_layer(all: &[Step], il: usize, l: &Layer, streams: usize) -> Result<(), String> {
    let kinds: Vec<StepKind> = all
        .iter()
        .filter(|s| s.layer == il)
        .map(|s| s.kind)
        .collect();
    let rest = match kinds.as_slice() {
        [StepKind::Ple, rest @ ..] => rest,
        rest => rest,
    };
    if !matches!(
        rest,
        [
            StepKind::DeltaNet | StepKind::Qsa { .. },
            StepKind::MoeShared
        ]
    ) {
        return Err("its blocks are not (PLE,) DeltaNet or QSA, then experts".into());
    }
    for s in &l.sublayers {
        let ple = s.block.as_any().is::<Ple>();
        let hyper_ok = match &s.hyper {
            Some(h) => !ple && h.streams == streams,
            None => ple,
        };
        if s.pre_norm.is_some() || s.post_norm.is_some() || !hyper_ok {
            return Err("its norms and hyper-connections are not Qwen 4's".into());
        }
    }
    Ok(())
}

/// Every op of one token's step, in launch order: the layers, then the head.
/// `steps` must be what [`steps`] returned for `n_layer` layers.
pub(crate) fn program(steps: &[Step], n_layer: usize) -> Vec<Planned> {
    let mut out = Vec::new();
    // the stream starts as the embedding in the input buffer (read-only),
    // then alternates between the two residual buffers
    let mut at = Resid::Embd;
    let next = |at: Resid| if at == Resid::A { Resid::B } else { Resid::A };
    let mut head_streams = 0;
    for &Step {
        layer,
        sub,
        kind,
        streams,
    } in steps
    {
        head_streams = head_streams.max(streams);
        let mut push = |op| out.push(Planned { layer, sub, op });
        if kind == StepKind::Ple {
            let output = next(at);
            for op in [Op::PleQuantize, Op::PleKeyMatvec, Op::PleValueMatvec] {
                push(op);
            }
            for stream in 0..streams {
                push(Op::PleKeyNorm { stream });
                push(Op::PleQueryNorm { input: at, stream });
                push(Op::PleDot { stream });
                push(Op::PleGate { stream });
                push(Op::PleConvNorm { stream });
            }
            for op in [Op::PleConv, Op::PleSum] {
                push(op);
            }
            push(Op::PleAdd { input: at, output });
            at = output;
            continue;
        }
        if streams > 0 {
            for stream in 0..streams {
                push(Op::HcNorm { input: at, stream });
            }
            for op in [
                Op::HcQuantizeStreams,
                Op::HcDownInject,
                Op::HcSilu,
                Op::HcQuantizeLo,
                Op::HcUp,
                Op::HcMix,
            ] {
                push(op);
            }
        }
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
                at = next(at);
                push(Op::FfnNorm);
                push(Op::Experts);
                push(Op::FfnAdd { output: at });
            }
            StepKind::MoeShared => {
                for op in [
                    Op::Experts,
                    Op::QuantizeInput,
                    Op::ShGateMatvec,
                    Op::ShUpMatvec,
                    Op::ShSilu,
                    Op::QuantizeShared,
                    Op::ShDownMatvec,
                    Op::ShGateDot,
                    Op::ShAdd,
                ] {
                    push(op);
                }
            }
            StepKind::DeltaNet => {
                for op in [
                    Op::QuantizeInput,
                    Op::QkvGateMatvec,
                    Op::BetaAlphaMatvec,
                    Op::ConvStep,
                    Op::QL2Norm,
                    Op::KL2Norm,
                    Op::Beta,
                    Op::LogDecay,
                    Op::Gdn,
                    Op::CoreNorm,
                    Op::CoreGate,
                    Op::QuantizeCore,
                    Op::CoreMatvec,
                ] {
                    push(op);
                }
            }
            StepKind::Qsa { heads } => {
                for op in [
                    Op::QuantizeInput,
                    Op::QsaQgMatvec,
                    Op::QsaKMatvec,
                    Op::QsaVMatvec,
                    Op::IndexKMatvec,
                    Op::IndexQMatvec,
                    Op::IndexQNorm,
                    Op::RopePartialIndexQ,
                ] {
                    push(op);
                }
                for head in 0..heads {
                    push(Op::QsaQNorm { head });
                }
                for op in [
                    Op::QsaKNorm,
                    Op::RopePartialQ,
                    Op::RopePartialK,
                    Op::QsaStore,
                    Op::IndexStore,
                    Op::IndexScore,
                    Op::BlockSelect,
                    Op::QsaAttend,
                ] {
                    push(op);
                }
                for head in 0..heads {
                    push(Op::QsaGate { head });
                }
                for op in [Op::QuantizeQsaOut, Op::QsaOutMatvec] {
                    push(op);
                }
            }
            // handled above
            StepKind::Ple => {}
        }
        if streams > 0 {
            let output = next(at);
            push(Op::HcPost { input: at, output });
            at = output;
        }
    }
    let mut head = |op| {
        out.push(Planned {
            layer: n_layer,
            sub: 0,
            op,
        });
    };
    if head_streams > 0 {
        for stream in 0..head_streams {
            head(Op::HcNorm { input: at, stream });
        }
        for op in [
            Op::HcQuantizeStreams,
            Op::HcDownInject,
            Op::HcSilu,
            Op::HcQuantizeLo,
            Op::HcUp,
            Op::HcMix,
        ] {
            head(op);
        }
    } else {
        head(Op::FinalNorm { input: at });
    }
    head(Op::QuantizeHead);
    head(Op::HeadMatvec);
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
                .map(|(sub, kind)| Step {
                    layer,
                    sub,
                    kind,
                    streams: 0,
                })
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
