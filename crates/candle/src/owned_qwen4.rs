//! `qwen4exp` on the owned decode path: what the model must be like, the
//! buffers its steps work in, and the launches of its ops (`owned_steps.rs`
//! lists them; `owned.rs` runs the list, records and replays it). Every
//! size comes from the model; a matrix is quantized (`mul_mat_vec_*_q8_1`,
//! its input quantized by the list's own ops) or f32 (the BF16 and F32
//! tensors of a file, `aie_owned_matvec_f32` on the f32 input).
//!
//! **State.** DeltaNet's matrix and convolution history and PLE's history
//! are the sequence's slot of the pool's slabs, updated in place, and the
//! keys, values and indexer caches are the pool's rows: the same memory and
//! the same numbers as candle's path, so a sequence may go from one path to
//! the other between any two tokens. A recorded graph points into the slot's
//! views, so graphs are kept per state slot (and per pool and bucket).
//!
//! **QSA.** Up to the length at which the indexer stops keeping every block
//! ([`crate::owned_util::qsa_dense_keys`]) a step attends to all keys. In a
//! bucket past it, the step also scores the blocks' pooled keys and writes
//! the pool rows of the chosen positions to a device buffer, which the same
//! decode attention then gathers: candle's choice, the positions in the
//! order its mask reads them.
//!
//! **What candle's path still does:** prefill and batches, with candle's own
//! ops. For the tests, its decode step of one sequence can launch the same
//! kernels as these ops instead, and then both give the same bits on one GPU
//! and build (see aie-kernels' crate docs).

use super::{Arena, AttnPlanOpt, Ctx, Weights};
use crate::blocks::Sublayer;
use crate::blocks::delta_net::DeltaNet;
use crate::blocks::hyper::{HyperHead, HyperMix};
use crate::blocks::moe::FusedMoeFfn;
use crate::blocks::moe_shared::MoeShared;
use crate::blocks::ple::Ple;
use crate::blocks::qsa::Qsa;
use crate::config::Activation;
use crate::owned_steps::{Op, Planned, Resid, Step, StepKind};
use crate::owned_util::qsa_dense_keys;
use crate::placement::Place;
use aie_kernels::owned::{self, AttnScratch, MoeScratch};
use aie_kernels::qwen4::{self as fused, Op as Elem};
use candle_core::cuda::CudaDevice;
use candle_core::cuda::cudarc::driver::{CudaSlice, CudaView, CudaViewMut};
use candle_core::quantized::{QMatMul, QTensor};
use candle_core::{DType, Device, Result, Tensor, bail};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

/// A weight matrix as the step launches it.
pub(super) struct Matrix {
    w: Mat,
    rows: usize,
    cols: usize,
}

enum Mat {
    Quant(Arc<QTensor>),
    F32(Tensor),
}

impl Matrix {
    fn new(
        m: &QMatMul,
        rows: usize,
        cols: usize,
        device: &Device,
    ) -> std::result::Result<Matrix, String> {
        let shape = |dims: &[usize]| {
            if dims == [rows, cols] {
                Ok(())
            } else {
                Err(format!("a matrix is {dims:?}, expected [{rows}, {cols}]"))
            }
        };
        let w = match m {
            QMatMul::QTensor(q) => {
                shape(q.shape().dims())?;
                if !owned::matvec_supported(q.dtype())
                    || !cols.is_multiple_of(q.dtype().block_size())
                    || !q.device().is_cuda()
                {
                    return Err(format!("a matrix of type {:?}", q.dtype()));
                }
                Mat::Quant(q.clone())
            }
            QMatMul::Tensor(t) | QMatMul::TensorF16(t) => {
                shape(t.dims())?;
                if !t.device().same_device(device) {
                    return Err("a matrix is not on the GPU".into());
                }
                // (BF16 and F16 were made f32 at load; convert if not)
                let t = t
                    .to_dtype(DType::F32)
                    .and_then(|t| t.contiguous())
                    .map_err(|e| e.to_string())?;
                Mat::F32(t)
            }
        };
        Ok(Matrix { w, rows, cols })
    }

    /// `out = w * x`: `x` is `cols` f32 values, `xq` their q8_1 form (read
    /// by a quantized matrix only).
    fn apply(
        &self,
        dev: &CudaDevice,
        x: CudaView<f32>,
        xq: CudaView<u8>,
        out: CudaViewMut<f32>,
    ) -> Result<()> {
        match &self.w {
            Mat::Quant(w) => owned::matvec_q8_1(dev, w, xq, out, self.rows, self.cols),
            Mat::F32(w) => owned::matvec_f32(dev, w, x, out, self.rows, self.cols),
        }
    }
}

/// The matrices of one sublayer (its other tensors are read from the block).
enum Sub {
    Ple {
        key: Matrix,
        value: Matrix,
    },
    DeltaNet {
        qkv_gate: Matrix,
        beta_alpha: Matrix,
        out: Matrix,
    },
    Qsa {
        wq: Matrix,
        wk: Matrix,
        wv: Matrix,
        wo: Matrix,
        ik: Matrix,
        iq: Matrix,
    },
    Moe {
        gate: Matrix,
        up: Matrix,
        down: Matrix,
    },
}

struct HyperMats {
    down_inject: Matrix,
    up: Matrix,
}

/// Sizes of the delta rule.
#[derive(Clone, Copy)]
struct Ssm {
    nk: usize,
    nv: usize,
    d: usize,
    kernel: usize,
}

impl Ssm {
    fn key_dim(self) -> usize {
        self.nk * self.d
    }
    fn value_dim(self) -> usize {
        self.nv * self.d
    }
    fn conv_dim(self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
}

/// What QSA's sublayers need (they all share these).
#[derive(Clone, Copy)]
pub(super) struct QsaDims {
    pub(super) ratio: usize,
    key_len: usize,
    /// The values the head's and the indexer's keys rotate.
    pub(super) rot: usize,
    pub(super) index_rot: usize,
    /// The indexer's query heads.
    index_heads: usize,
    /// The blocks the indexer keeps.
    slots: usize,
    /// The most keys for which sparse attention is dense.
    pub(super) dense_keys: usize,
}

impl QsaDims {
    /// The keys the attention is padded to at most: the bucket of the
    /// longest choice.
    pub(super) fn attend_pad(&self) -> usize {
        self.dense_keys.next_multiple_of(super::BUCKET)
    }

    /// The values of a step's rotation rows: cos and sin of the position
    /// for the head's keys, the same for the indexer's, and the indexer's of
    /// the first position of the block the step completes.
    pub(super) fn rope_len(&self) -> usize {
        self.rot + 2 * self.index_rot
    }

    /// Whether a step of the bucket of `total_pad` keys chooses blocks.
    pub(super) fn selects(&self, total_pad: usize) -> bool {
        total_pad > self.dense_keys
    }
}

/// What a `qwen4exp` model is on the owned path, found once.
pub(super) struct Model {
    streams: usize,
    low_rank: usize,
    ssm: Ssm,
    ff_shared: usize,
    pub(super) qsa: Option<QsaDims>,
    /// The layers with PLE, in order, and the width of their tables' rows
    /// (all `n_embd`): each gets its own rows in the input upload, as each
    /// keeps its own previous tokens.
    pub(super) ple_layers: Vec<usize>,
    hyper: HashMap<(usize, usize), HyperMats>,
    subs: HashMap<(usize, usize), Sub>,
    head_down: Matrix,
    head_up: Matrix,
    head_out: Matrix,
}

impl Model {
    /// The width of the residual stream.
    pub(super) fn wide(&self, n_embd: usize) -> usize {
        self.streams * n_embd
    }

    /// The `u32` upload before the pool rows: `[slot, len]` and the
    /// indexer's step `[slot, pooled row, block slots...]`.
    pub(super) fn u_head(&self) -> usize {
        2 + 2 + self.qsa.map_or(0, |q| q.ratio)
    }
}

/// `Err` unless `t` is a contiguous f32 tensor of `n` values on the GPU.
fn on_gpu(t: &Tensor, n: usize, device: &Device, what: &str) -> std::result::Result<(), String> {
    if t.elem_count() == n
        && t.dtype() == DType::F32
        && t.is_contiguous()
        && t.device().same_device(device)
    {
        Ok(())
    } else {
        Err(format!(
            "{what} is not {n} f32 values on the GPU ({:?} {:?})",
            t.dtype(),
            t.dims()
        ))
    }
}

fn block<B: 'static>(s: &Sublayer) -> std::result::Result<&B, String> {
    s.block
        .as_any()
        .downcast_ref::<B>()
        .ok_or_else(|| format!("owned decode unsupported: {}", s.block.kind()))
}

/// [`block`] for the record step.
fn cblock<B: 'static>(s: &Sublayer) -> Result<&B> {
    block(s).map_err(candle_core::Error::msg)
}

/// `Err(reason)` when the owned path cannot run this `qwen4exp` model. The
/// places were checked by the caller, the arrangement of the layers by
/// `owned_steps::steps`, which gave `steps`.
pub(super) fn check(
    w: &Weights,
    steps: &[Step],
    ordinal: usize,
) -> std::result::Result<Model, String> {
    let c = &w.cfg;
    let Some(q) = c.qwen4.as_ref() else {
        return Err("a qwen4exp model without its configuration".into());
    };
    if c.act != Activation::Silu {
        return Err("the shared expert's activation is not SiLU".into());
    }
    let device = w.device(Place::Cuda(ordinal));
    let n = c.n_embd;
    let streams = q.hc_streams;
    if !(1..=fused::HC_MAX_STREAMS).contains(&streams) {
        return Err(format!("{streams} residual streams"));
    }
    let wide = streams * n;
    let lr = q.hc_low_rank;
    let ssm = Ssm {
        nk: q.ssm.n_k_heads,
        nv: q.ssm.n_v_heads,
        d: q.ssm.state_size,
        kernel: q.ssm.conv_kernel,
    };
    let (q_dim, kv_dim) = (c.n_head * c.head_dim, c.n_head_kv * c.head_dim);
    let mat = |m: &QMatMul, rows, cols| Matrix::new(m, rows, cols, device);
    let hyper_mats = |h: &HyperMix, il: usize| -> std::result::Result<HyperMats, String> {
        if h.streams != streams || h.low_rank != lr {
            return Err(format!("layer {il}: another hyper-connection shape"));
        }
        on_gpu(&h.norm, wide, device, "a hyper-connection norm")?;
        Ok(HyperMats {
            down_inject: mat(&h.down_inject, lr + streams, wide)?,
            up: mat(&h.up, wide, lr)?,
        })
    };

    let mut hyper = HashMap::new();
    let mut subs = HashMap::new();
    let mut ple_layers = Vec::new();
    let mut qsa: Option<QsaDims> = None;
    for &Step {
        layer: il,
        sub,
        kind,
        ..
    } in steps
    {
        let s = &w.layers[il].sublayers[sub];
        if s.place != Place::Cuda(ordinal) {
            return Err(format!("layer {il} has a sublayer off the GPU"));
        }
        let at = |what: String| format!("layer {il}: {what}");
        if let Some(h) = &s.hyper {
            hyper.insert((il, sub), hyper_mats(h, il).map_err(at)?);
        }
        let weights = match kind {
            StepKind::Ple => {
                let ple = block::<Ple>(s)?;
                let p = &ple.params;
                if p.n_heads() * p.head_dim != n || ple.table.width != p.head_dim {
                    return Err(at("PLE's heads do not make the embedding".into()));
                }
                if !fused::conv_step_supported(wide, p.conv_kernel, p.ngram_size) {
                    return Err(at("PLE's convolution is outside the kernel's limits".into()));
                }
                on_gpu(&ple.conv1d, wide * p.conv_kernel, device, "ple_conv1d").map_err(at)?;
                for (t, what) in [
                    (&ple.norm_conv, "ple_norm_conv"),
                    (&ple.norm_key, "ple_norm_key"),
                    (&ple.norm_query, "ple_norm_query"),
                ] {
                    on_gpu(t, wide, device, what).map_err(at)?;
                }
                ple_layers.push(il);
                Sub::Ple {
                    key: mat(&ple.key, wide, n).map_err(at)?,
                    value: mat(&ple.value, n, n).map_err(at)?,
                }
            }
            StepKind::DeltaNet => {
                let d: &DeltaNet = block(s)?;
                if (d.n_k_heads, d.n_v_heads, d.head_dim, d.conv_kernel)
                    != (ssm.nk, ssm.nv, ssm.d, ssm.kernel)
                {
                    return Err(at("another DeltaNet shape".into()));
                }
                if !fused::gdn_supported(ssm.nk, ssm.nv, ssm.d)
                    || !fused::conv_step_supported(ssm.conv_dim(), ssm.kernel, 1)
                {
                    return Err(at("DeltaNet's shape is outside the kernels' limits".into()));
                }
                on_gpu(&d.conv1d, ssm.conv_dim() * ssm.kernel, device, "ssm_conv1d").map_err(at)?;
                on_gpu(&d.a, ssm.nv, device, "ssm_a").map_err(at)?;
                on_gpu(&d.dt_bias, ssm.nv, device, "ssm_dt.bias").map_err(at)?;
                on_gpu(&d.norm, ssm.d, device, "ssm_norm").map_err(at)?;
                Sub::DeltaNet {
                    qkv_gate: mat(&d.qkv_gate, ssm.conv_dim() + ssm.value_dim(), n).map_err(at)?,
                    beta_alpha: mat(&d.beta_alpha, 2 * ssm.nv, n).map_err(at)?,
                    out: mat(&d.out, n, ssm.value_dim()).map_err(at)?,
                }
            }
            StepKind::Qsa { .. } => {
                let a: &Qsa = block(s)?;
                let ix = &a.indexer;
                let ratio = a.compress_ratio;
                let dims = QsaDims {
                    ratio,
                    key_len: ix.head_dim,
                    rot: a.rope_dim.min(c.head_dim),
                    index_rot: a.rope_dim.min(ix.head_dim),
                    index_heads: ix.n_head,
                    slots: ix.top_k / ratio.max(1),
                    dense_keys: qsa_dense_keys(ratio, ix.top_k),
                };
                if qsa.is_some_and(|d| {
                    (d.ratio, d.key_len, d.index_heads, d.dense_keys)
                        != (ratio, ix.head_dim, dims.index_heads, dims.dense_keys)
                        || (d.rot, d.index_rot) != (dims.rot, dims.index_rot)
                }) {
                    return Err(at("another sparse-attention shape".into()));
                }
                if !fused::rope_partial_supported(c.head_dim, dims.rot)
                    || !fused::rope_partial_supported(ix.head_dim, dims.index_rot)
                    || !fused::index_store_supported(ix.head_dim, ratio, dims.index_rot)
                    || !fused::index_score_supported(ix.n_head, ix.head_dim, ratio)
                    || !fused::block_select_supported(ratio, dims.slots)
                {
                    return Err(at("QSA's shape is outside the kernels' limits".into()));
                }
                if !AttnScratch::supported(device, c.n_head, c.n_head_kv, c.head_dim) {
                    return Err(at("decode attention is not supported".into()));
                }
                qsa = Some(dims);
                on_gpu(&a.q_norm, c.head_dim, device, "attn_q_norm").map_err(at)?;
                on_gpu(&a.k_norm, c.head_dim, device, "attn_k_norm").map_err(at)?;
                on_gpu(&ix.k_norm, ix.head_dim, device, "indexer.k_norm").map_err(at)?;
                on_gpu(&ix.q_norm, ix.head_dim, device, "indexer.q_norm").map_err(at)?;
                Sub::Qsa {
                    wq: mat(&a.wq, 2 * q_dim, n).map_err(at)?,
                    wk: mat(&a.wk, kv_dim, n).map_err(at)?,
                    wv: mat(&a.wv, kv_dim, n).map_err(at)?,
                    wo: mat(&a.wo, n, q_dim).map_err(at)?,
                    ik: mat(&ix.k_proj, ix.head_dim, n).map_err(at)?,
                    iq: mat(&ix.q_proj, ix.n_head * ix.head_dim, n).map_err(at)?,
                }
            }
            StepKind::MoeShared => {
                let m: &MoeShared = block(s)?;
                if m.routed_place != Place::Cuda(ordinal) {
                    return Err(at("the experts are not on the GPU".into()));
                }
                let Some(routed) = m.routed.as_any().downcast_ref::<FusedMoeFfn>() else {
                    return Err(at("the experts are not on the GPU".into()));
                };
                let r = &routed.moe;
                if !r.norm_topk_prob
                    || !MoeScratch::supported(
                        n,
                        c.n_ff_exp,
                        c.n_expert,
                        r.num_experts_per_tok,
                        r.gate.weight(),
                        &r.gate_experts,
                        &r.up_experts,
                        &r.down_experts,
                    )
                {
                    return Err(at("the experts' types or shapes".into()));
                }
                on_gpu(&m.shared_gate_inp, n, device, "ffn_gate_inp_shexp").map_err(at)?;
                let ff = q.n_ff_shexp;
                Sub::Moe {
                    gate: mat(&m.shared_gate, ff, n).map_err(at)?,
                    up: mat(&m.shared_up, ff, n).map_err(at)?,
                    down: mat(&m.shared_down, n, ff).map_err(at)?,
                }
            }
            StepKind::Attention { .. } | StepKind::Moe => {
                return Err(at("a Qwen 3 block in a qwen4exp model".into()));
            }
        };
        subs.insert((il, sub), weights);
    }
    let Some(head): Option<&HyperHead> = w.hyper_head.as_deref() else {
        return Err("the model has no head mixer".into());
    };
    on_gpu(&head.norm, wide, device, "output_hc_norm")?;
    Ok(Model {
        streams,
        low_rank: lr,
        ssm,
        ff_shared: q.n_ff_shexp,
        qsa,
        ple_layers,
        hyper,
        subs,
        head_down: mat(&head.down, lr, wide)?,
        head_up: mat(&head.up, wide, lr)?,
        head_out: mat(&w.output, w.output_rows(), n)?,
    })
}

/// The buffers of `qwen4exp`'s ops, made once.
pub(super) struct Buffers {
    // hyper-connections
    xn: CudaSlice<f32>,
    xn_q: CudaSlice<u8>,
    lo_inj: CudaSlice<f32>,
    lo: CudaSlice<f32>,
    lo_q: CudaSlice<u8>,
    gate: CudaSlice<f32>,
    // DeltaNet
    d_qg: CudaSlice<f32>,
    d_ba: CudaSlice<f32>,
    d_conv: CudaSlice<f32>,
    d_q: CudaSlice<f32>,
    d_k: CudaSlice<f32>,
    d_beta: CudaSlice<f32>,
    d_g: CudaSlice<f32>,
    d_core: CudaSlice<f32>,
    d_norm: CudaSlice<f32>,
    d_gated: CudaSlice<f32>,
    d_gated_q: CudaSlice<u8>,
    /// `1 / sqrt(d)`, `d` of them: with `rms_norm` it scales a vector to
    /// length 1.
    unit: Tensor,
    // QSA
    qg: CudaSlice<f32>,
    raw_k: CudaSlice<f32>,
    // the indexer's queries (projected, normed, rotated), the blocks'
    // scores, and the chosen pool rows and their number
    iq: CudaSlice<f32>,
    iqn: CudaSlice<f32>,
    iqr: CudaSlice<f32>,
    scores: CudaSlice<f32>,
    pub(super) sel_rows: CudaSlice<u32>,
    pub(super) sel_len: CudaSlice<u32>,
    qsa_out: CudaSlice<f32>,
    qsa_out_q: CudaSlice<u8>,
    // the shared expert
    sg: CudaSlice<f32>,
    su: CudaSlice<f32>,
    sh: CudaSlice<f32>,
    sh_q: CudaSlice<u8>,
    sh_out: CudaSlice<f32>,
    logit: CudaSlice<f32>,
    // PLE
    emb_q: CudaSlice<u8>,
    p_key: CudaSlice<f32>,
    p_val: CudaSlice<f32>,
    p_kn: CudaSlice<f32>,
    p_qn: CudaSlice<f32>,
    p_dot: CudaSlice<f32>,
    p_gated: CudaSlice<f32>,
    p_y: CudaSlice<f32>,
    p_conv: CudaSlice<f32>,
    p_sum: CudaSlice<f32>,
    /// What an elementwise op is given for an input it does not read.
    dummy: CudaSlice<f32>,
}

impl Buffers {
    pub(super) fn new(
        dev: &CudaDevice,
        w: &Weights,
        m: &Model,
        max_pad: usize,
    ) -> std::result::Result<Buffers, String> {
        let e = |e: candle_core::Error| e.to_string();
        let c = &w.cfg;
        let (n, s, lr) = (c.n_embd, m.streams, m.low_rank);
        let wide = s * n;
        let ssm = m.ssm;
        let q_dim = c.n_head * c.head_dim;
        let key_len = m.qsa.map_or(1, |q| q.key_len);
        let index_dim = m.qsa.map_or(1, |q| q.index_heads * q.key_len);
        let blocks = m.qsa.map_or(1, |q| (max_pad / q.ratio).max(1));
        let chosen = m.qsa.map_or(1, |q| q.attend_pad());
        let u = |n: usize| dev.alloc_zeros::<u32>(n).map_err(e);
        let f = |n: usize| dev.alloc_zeros::<f32>(n).map_err(e);
        let b = |cols: usize| dev.alloc_zeros::<u8>(owned::q8_1_bytes(cols)).map_err(e);
        let unit = Tensor::from_vec(
            vec![(1.0 / (ssm.d as f64).sqrt()) as f32; ssm.d],
            ssm.d,
            &Device::Cuda(dev.clone()),
        )
        .map_err(e)?;
        Ok(Buffers {
            xn: f(wide)?,
            xn_q: b(wide)?,
            lo_inj: f(lr + s)?,
            lo: f(lr)?,
            lo_q: b(lr)?,
            gate: f(wide)?,
            d_qg: f(ssm.conv_dim() + ssm.value_dim())?,
            d_ba: f(2 * ssm.nv)?,
            d_conv: f(ssm.conv_dim())?,
            d_q: f(ssm.key_dim())?,
            d_k: f(ssm.key_dim())?,
            d_beta: f(ssm.nv)?,
            d_g: f(ssm.nv)?,
            d_core: f(ssm.value_dim())?,
            d_norm: f(ssm.value_dim())?,
            d_gated: f(ssm.value_dim())?,
            d_gated_q: b(ssm.value_dim())?,
            unit,
            qg: f(2 * q_dim)?,
            raw_k: f(key_len)?,
            iq: f(index_dim)?,
            iqn: f(index_dim)?,
            iqr: f(index_dim)?,
            scores: f(blocks)?,
            sel_rows: u(chosen)?,
            sel_len: u(1)?,
            qsa_out: f(q_dim)?,
            qsa_out_q: b(q_dim)?,
            sg: f(m.ff_shared)?,
            su: f(m.ff_shared)?,
            sh: f(m.ff_shared)?,
            sh_q: b(m.ff_shared)?,
            sh_out: f(n)?,
            logit: f(1)?,
            emb_q: b(n)?,
            p_key: f(wide)?,
            p_val: f(n)?,
            p_kn: f(wide)?,
            p_qn: f(wide)?,
            p_dot: f(s)?,
            p_gated: f(wide)?,
            p_y: f(wide)?,
            p_conv: f(wide)?,
            p_sum: f(wide)?,
            dummy: f(1)?,
        })
    }
}

/// The launches of one of `qwen4exp`'s ops (all but the input's quantize, the
/// routed experts and the head's quantize, which `owned.rs` runs as for any
/// model).
pub(super) fn record_op(
    cx: &Ctx<'_>,
    m: &Model,
    a: &mut Arena,
    attn_plan: AttnPlanOpt<'_>,
    planned: Planned,
) -> Result<()> {
    let Planned { layer: il, sub, op } = planned;
    let (w, pool, dev) = (cx.w, cx.pool, cx.dev);
    let c = &w.cfg;
    let (n, hd) = (c.n_embd, c.head_dim);
    let (q_dim, kv_dim) = (c.n_head * hd, c.n_head_kv * hd);
    let (streams, lr, wide) = (m.streams, m.low_rank, m.wide(n));
    let ssm = m.ssm;
    let head = il == c.n_layer;
    let sublayer = || -> Result<&Sublayer> {
        w.layers
            .get(il)
            .and_then(|l| l.sublayers.get(sub))
            .ok_or_else(|| candle_core::Error::msg(format!("owned decode: no sublayer {il}.{sub}")))
    };
    let missing = || candle_core::Error::msg(format!("owned decode: no weights for {il}.{sub}"));
    let weights = || m.subs.get(&(il, sub)).ok_or_else(missing);
    let hyper = || m.hyper.get(&(il, sub)).ok_or_else(missing);
    let state = |name: &str| pool.state_tensor(cx.kv, il, name);

    let Arena {
        h_a,
        h_b,
        f_in,
        u_in,
        x,
        qkv,
        qn,
        kn,
        qr,
        kr,
        q16,
        attn,
        o,
        moe_out,
        logits,
        attn_scratch,
        xq,
        q4,
        ..
    } = a;
    let Some(b) = q4.as_mut() else {
        bail!("owned decode: no qwen4 buffers");
    };
    // a layer's input (a macro, so each use borrows only its field)
    macro_rules! stream {
        ($at:expr, $range:expr) => {{
            let r: Range<usize> = $range;
            match $at {
                Resid::Embd => f_in.slice(r),
                Resid::A => h_a.slice(r),
                Resid::B => h_b.slice(r),
            }
        }};
    }
    // a layer's input and its output, which are never the same buffer
    macro_rules! in_out {
        ($input:expr, $output:expr, $range:expr) => {{
            let r: Range<usize> = $range;
            match ($input, $output) {
                (Resid::Embd, Resid::A) => (f_in.slice(r), h_a.as_view_mut()),
                (Resid::Embd, Resid::B) => (f_in.slice(r), h_b.as_view_mut()),
                (Resid::A, Resid::B) => (h_a.slice(r), h_b.as_view_mut()),
                (Resid::B, Resid::A) => (h_b.slice(r), h_a.as_view_mut()),
                _ => bail!("owned decode: a layer cannot write what it reads"),
            }
        }};
    }
    let part = |s: usize| s * n..(s + 1) * n;
    // the norm's weight for one stream
    let gamma = |t: &Tensor, s: usize| t.narrow(0, s * n, n);
    let pool_of = || pool.layer(il);

    match op {
        Op::HcNorm { input, stream: s } => {
            let norm = if head {
                &w.hyper_head.as_ref().ok_or_else(missing)?.norm
            } else {
                &sublayer()?.hyper.as_ref().ok_or_else(missing)?.norm
            };
            owned::rms_norm(
                dev,
                stream!(input, part(s)),
                &gamma(norm, s)?,
                b.xn.slice_mut(part(s)),
                1,
                n,
                c.rms_eps,
            )?;
        }
        Op::HcQuantizeStreams => {
            owned::quantize_q8_1(dev, b.xn.as_view(), b.xn_q.as_view_mut(), wide)?;
        }
        Op::HcDownInject => {
            let (down, rows) = if head {
                (&m.head_down, lr)
            } else {
                (&hyper()?.down_inject, lr + streams)
            };
            down.apply(
                dev,
                b.xn.as_view(),
                b.xn_q.as_view(),
                b.lo_inj.slice_mut(0..rows),
            )?;
        }
        Op::HcSilu => owned::elementwise(
            dev,
            Elem::SiluScaled(1.0 / streams as f32),
            b.lo_inj.slice(0..lr),
            b.dummy.as_view(),
            b.dummy.as_view(),
            b.lo.as_view_mut(),
        )?,
        Op::HcQuantizeLo => {
            owned::quantize_q8_1(dev, b.lo.as_view(), b.lo_q.as_view_mut(), lr)?;
        }
        Op::HcUp => {
            let up = if head { &m.head_up } else { &hyper()?.up };
            up.apply(dev, b.lo.as_view(), b.lo_q.as_view(), b.gate.as_view_mut())?;
        }
        Op::HcMix => owned::hc_pre(
            dev,
            b.xn.as_view(),
            b.gate.as_view(),
            x.as_view_mut(),
            1,
            streams,
            n,
            1.0 / streams as f32,
        )?,
        Op::HcPost { input, output } => {
            let (from, to) = in_out!(input, output, 0..wide);
            owned::hc_post(
                dev,
                o.as_view(),
                from,
                b.lo_inj.slice(lr..lr + streams),
                streams,
                to,
                1,
                streams,
                n,
                1.0 / streams as f32,
                2.0,
            )?;
        }

        // ---- the shared expert (the routed ones ran before) ----
        Op::ShGateMatvec | Op::ShUpMatvec | Op::ShDownMatvec => {
            let Sub::Moe { gate, up, down } = weights()? else {
                return Err(missing());
            };
            match op {
                Op::ShGateMatvec => {
                    gate.apply(dev, x.as_view(), xq.as_view(), b.sg.as_view_mut())?
                }
                Op::ShUpMatvec => up.apply(dev, x.as_view(), xq.as_view(), b.su.as_view_mut())?,
                _ => down.apply(
                    dev,
                    b.sh.as_view(),
                    b.sh_q.as_view(),
                    b.sh_out.as_view_mut(),
                )?,
            }
        }
        Op::ShSilu => owned::elementwise(
            dev,
            Elem::SiluMul,
            b.sg.as_view(),
            b.su.as_view(),
            b.dummy.as_view(),
            b.sh.as_view_mut(),
        )?,
        Op::QuantizeShared => {
            owned::quantize_q8_1(dev, b.sh.as_view(), b.sh_q.as_view_mut(), m.ff_shared)?;
        }
        Op::ShGateDot => {
            let moe: &MoeShared = cblock(sublayer()?)?;
            owned::with_f32(&moe.shared_gate_inp, |g| {
                owned::dot_f32(dev, g, x.as_view(), b.logit.as_view_mut())
            })?;
        }
        Op::ShAdd => owned::elementwise(
            dev,
            Elem::AddMulSigmoid,
            moe_out.as_view(),
            b.sh_out.as_view(),
            b.logit.as_view(),
            o.as_view_mut(),
        )?,

        // ---- DeltaNet ----
        Op::QkvGateMatvec | Op::BetaAlphaMatvec | Op::CoreMatvec => {
            let Sub::DeltaNet {
                qkv_gate,
                beta_alpha,
                out,
            } = weights()?
            else {
                return Err(missing());
            };
            match op {
                Op::QkvGateMatvec => {
                    qkv_gate.apply(dev, x.as_view(), xq.as_view(), b.d_qg.as_view_mut())?
                }
                Op::BetaAlphaMatvec => {
                    beta_alpha.apply(dev, x.as_view(), xq.as_view(), b.d_ba.as_view_mut())?
                }
                _ => out.apply(
                    dev,
                    b.d_gated.as_view(),
                    b.d_gated_q.as_view(),
                    o.as_view_mut(),
                )?,
            }
        }
        Op::ConvStep => {
            let d: &DeltaNet = cblock(sublayer()?)?;
            let history = state("conv")?;
            owned::with_f32(&d.conv1d, |cw| {
                owned::conv_step(
                    dev,
                    b.d_qg.slice(0..ssm.conv_dim()),
                    cw,
                    history,
                    b.d_conv.as_view_mut(),
                    ssm.kernel,
                    1,
                    true,
                )
            })?;
        }
        Op::QL2Norm | Op::KL2Norm => {
            let kd = ssm.key_dim();
            let (at, out) = if op == Op::QL2Norm {
                (0..kd, &mut b.d_q)
            } else {
                (kd..2 * kd, &mut b.d_k)
            };
            // x / sqrt(mean(x^2) + 1e-6 / d) / sqrt(d) = x / |x| (+ 1e-6)
            owned::rms_norm(
                dev,
                b.d_conv.slice(at),
                &b.unit,
                out.as_view_mut(),
                ssm.nk,
                ssm.d,
                (1e-6 / ssm.d as f64) as f32,
            )?;
        }
        Op::Beta => owned::elementwise(
            dev,
            Elem::SigmoidScaled(1.0),
            b.d_ba.slice(0..ssm.nv),
            b.dummy.as_view(),
            b.dummy.as_view(),
            b.d_beta.as_view_mut(),
        )?,
        Op::LogDecay => {
            let d: &DeltaNet = cblock(sublayer()?)?;
            owned::with_f32(&d.dt_bias, |bias| {
                owned::with_f32(&d.a, |decay| {
                    owned::elementwise(
                        dev,
                        Elem::SoftplusScale,
                        b.d_ba.slice(ssm.nv..2 * ssm.nv),
                        bias,
                        decay,
                        b.d_g.as_view_mut(),
                    )
                })
            })?;
        }
        Op::Gdn => {
            let kd = ssm.key_dim();
            let matrix = state("ssm_state")?;
            owned::gdn(
                dev,
                b.d_q.as_view(),
                b.d_k.as_view(),
                b.d_conv.slice(2 * kd..ssm.conv_dim()),
                b.d_g.as_view(),
                b.d_beta.as_view(),
                matrix,
                b.d_core.as_view_mut(),
                ssm.nk,
                ssm.nv,
                ssm.d,
                (1.0 / (ssm.d as f64).sqrt()) as f32,
            )?;
        }
        Op::CoreNorm => {
            let d: &DeltaNet = cblock(sublayer()?)?;
            owned::rms_norm(
                dev,
                b.d_core.as_view(),
                &d.norm,
                b.d_norm.as_view_mut(),
                ssm.nv,
                ssm.d,
                c.rms_eps,
            )?;
        }
        Op::CoreGate => owned::elementwise(
            dev,
            Elem::MulSigmoid,
            b.d_norm.as_view(),
            b.d_qg
                .slice(ssm.conv_dim()..ssm.conv_dim() + ssm.value_dim()),
            b.dummy.as_view(),
            b.d_gated.as_view_mut(),
        )?,
        Op::QuantizeCore => owned::quantize_q8_1(
            dev,
            b.d_gated.as_view(),
            b.d_gated_q.as_view_mut(),
            ssm.value_dim(),
        )?,

        // ---- QSA ----
        Op::IndexQMatvec
        | Op::IndexQNorm
        | Op::RopePartialIndexQ
        | Op::IndexScore
        | Op::BlockSelect
            if !m.qsa.is_some_and(|q| q.selects(cx.total_pad)) => {}
        Op::QsaQgMatvec
        | Op::QsaKMatvec
        | Op::QsaVMatvec
        | Op::IndexKMatvec
        | Op::IndexQMatvec
        | Op::QsaOutMatvec => {
            let Sub::Qsa {
                wq,
                wk,
                wv,
                wo,
                ik,
                iq,
            } = weights()?
            else {
                return Err(missing());
            };
            let (input, inputq) = (x.as_view(), xq.as_view());
            match op {
                Op::QsaQgMatvec => wq.apply(dev, input, inputq, b.qg.as_view_mut())?,
                Op::QsaKMatvec => {
                    wk.apply(dev, input, inputq, qkv.slice_mut(q_dim..q_dim + kv_dim))?
                }
                Op::QsaVMatvec => wv.apply(
                    dev,
                    input,
                    inputq,
                    qkv.slice_mut(q_dim + kv_dim..q_dim + 2 * kv_dim),
                )?,
                Op::IndexKMatvec => ik.apply(dev, input, inputq, b.raw_k.as_view_mut())?,
                Op::IndexQMatvec => iq.apply(dev, input, inputq, b.iq.as_view_mut())?,
                _ => wo.apply(
                    dev,
                    b.qsa_out.as_view(),
                    b.qsa_out_q.as_view(),
                    o.as_view_mut(),
                )?,
            }
        }
        Op::QsaQNorm { head: h } => {
            let q: &Qsa = cblock(sublayer()?)?;
            // the matrix stacks each head's query and gate
            owned::rms_norm(
                dev,
                b.qg.slice(2 * h * hd..(2 * h + 1) * hd),
                &q.q_norm,
                qn.slice_mut(h * hd..(h + 1) * hd),
                1,
                hd,
                c.rms_eps,
            )?;
        }
        Op::QsaKNorm => {
            let q: &Qsa = cblock(sublayer()?)?;
            owned::rms_norm(
                dev,
                qkv.slice(q_dim..q_dim + kv_dim),
                &q.k_norm,
                kn.as_view_mut(),
                c.n_head_kv,
                hd,
                c.rms_eps,
            )?;
        }
        Op::RopePartialQ | Op::RopePartialK => {
            let q = m.qsa.ok_or_else(missing)?;
            // the head's rows of the rotation upload come first
            let at = wide + m.ple_layers.len() * n;
            let half = q.rot / 2;
            let (input, out, heads) = if op == Op::RopePartialQ {
                (qn.as_view(), qr.as_view_mut(), c.n_head)
            } else {
                (kn.as_view(), kr.as_view_mut(), c.n_head_kv)
            };
            owned::rope_partial(
                dev,
                input,
                f_in.slice(at..at + half),
                f_in.slice(at + half..at + 2 * half),
                out,
                1,
                heads,
                hd,
                q.rot,
            )?;
        }
        Op::QsaStore => {
            let (k_pool, v_pool) = pool_of();
            owned::qkv_store(
                dev,
                qr.as_view(),
                kr.as_view(),
                qkv.slice(q_dim + kv_dim..q_dim + 2 * kv_dim),
                u_in.slice(0..1),
                k_pool,
                v_pool,
                q16.as_view_mut(),
            )?;
        }
        Op::IndexStore => {
            let q = m.qsa.ok_or_else(missing)?;
            let a: &Qsa = cblock(sublayer()?)?;
            let (Some(aux), Some((pooled, _))) = (pool.aux_tensor(il), pool.pooled_tensor(il))
            else {
                bail!("owned decode: layer {il} has no indexer caches");
            };
            // the block's first position, the last rows of the upload
            let at = wide + m.ple_layers.len() * n + q.rot + q.index_rot;
            let half = q.index_rot / 2;
            owned::with_f32(&a.indexer.k_norm, |norm| {
                owned::index_store(
                    dev,
                    b.raw_k.as_view(),
                    u_in.slice(2..4 + q.ratio),
                    norm,
                    aux,
                    pooled,
                    q.ratio,
                    f_in.slice(at..at + half),
                    f_in.slice(at + half..at + 2 * half),
                    c.rms_eps,
                )
            })?;
        }
        Op::IndexQNorm => {
            let q = m.qsa.ok_or_else(missing)?;
            let a: &Qsa = cblock(sublayer()?)?;
            owned::rms_norm(
                dev,
                b.iq.as_view(),
                &a.indexer.q_norm,
                b.iqn.as_view_mut(),
                q.index_heads,
                q.key_len,
                c.rms_eps,
            )?;
        }
        Op::RopePartialIndexQ => {
            let q = m.qsa.ok_or_else(missing)?;
            let at = wide + m.ple_layers.len() * n + q.rot;
            let half = q.index_rot / 2;
            owned::rope_partial(
                dev,
                b.iqn.as_view(),
                f_in.slice(at..at + half),
                f_in.slice(at + half..at + 2 * half),
                b.iqr.as_view_mut(),
                1,
                q.index_heads,
                q.key_len,
                q.index_rot,
            )?;
        }
        Op::IndexScore => {
            let q = m.qsa.ok_or_else(missing)?;
            let Some((pooled, stride)) = pool.pooled_tensor(il) else {
                bail!("owned decode: layer {il} has no indexer caches");
            };
            let head = m.u_head();
            owned::index_score(
                dev,
                b.iqr.as_view(),
                pooled,
                u_in.slice(head..head + cx.total_pad),
                u_in.slice(1..2),
                b.scores.slice_mut(0..cx.total_pad / q.ratio),
                q.index_heads,
                q.ratio,
                stride,
            )?;
        }
        Op::BlockSelect => {
            let q = m.qsa.ok_or_else(missing)?;
            let head = m.u_head();
            owned::block_select(
                dev,
                b.scores.slice(0..cx.total_pad / q.ratio),
                u_in.slice(head..head + cx.total_pad),
                u_in.slice(1..2),
                b.sel_rows.as_view_mut(),
                b.sel_len.as_view_mut(),
                q.ratio,
                q.slots,
            )?;
        }
        Op::QsaAttend => {
            let (Some(scratch), Some(plan)) = (attn_scratch.as_mut(), attn_plan) else {
                bail!("owned decode: no attention buffers");
            };
            let (k_pool, v_pool) = pool_of();
            let head = m.u_head();
            // every key's row, or the chosen ones
            let (rows, len) = if m.qsa.is_some_and(|q| q.selects(cx.total_pad)) {
                (b.sel_rows.slice(0..plan.total_pad), b.sel_len.as_view())
            } else {
                (u_in.slice(head..head + plan.total_pad), u_in.slice(1..2))
            };
            scratch.attend(
                dev,
                plan,
                q16.as_view(),
                k_pool,
                v_pool,
                rows,
                len,
                (1.0 / (hd as f64).sqrt()) as f32,
                attn.as_view_mut(),
            )?;
        }
        Op::QsaGate { head: h } => owned::elementwise(
            dev,
            Elem::MulSigmoid,
            attn.slice(h * hd..(h + 1) * hd),
            b.qg.slice((2 * h + 1) * hd..(2 * h + 2) * hd),
            b.dummy.as_view(),
            b.qsa_out.slice_mut(h * hd..(h + 1) * hd),
        )?,
        Op::QuantizeQsaOut => {
            owned::quantize_q8_1(dev, b.qsa_out.as_view(), b.qsa_out_q.as_view_mut(), q_dim)?
        }

        // ---- PLE ----
        Op::PleQuantize | Op::PleKeyMatvec | Op::PleValueMatvec => {
            let Some(i) = m.ple_layers.iter().position(|&l| l == il) else {
                return Err(missing());
            };
            // the layer's rows of the input upload, after the streams
            let at = wide + i * n..wide + (i + 1) * n;
            if op == Op::PleQuantize {
                owned::quantize_q8_1(dev, f_in.slice(at), b.emb_q.as_view_mut(), n)?;
            } else {
                let Sub::Ple { key, value } = weights()? else {
                    return Err(missing());
                };
                let (mat, out) = if op == Op::PleKeyMatvec {
                    (key, &mut b.p_key)
                } else {
                    (value, &mut b.p_val)
                };
                mat.apply(dev, f_in.slice(at), b.emb_q.as_view(), out.as_view_mut())?;
            }
        }
        Op::PleKeyNorm { stream: s } => {
            let p: &Ple = cblock(sublayer()?)?;
            owned::rms_norm(
                dev,
                b.p_key.slice(part(s)),
                &gamma(&p.norm_key, s)?,
                b.p_kn.slice_mut(part(s)),
                1,
                n,
                c.rms_eps,
            )?;
        }
        Op::PleQueryNorm { input, stream: s } => {
            let p: &Ple = cblock(sublayer()?)?;
            owned::rms_norm(
                dev,
                stream!(input, part(s)),
                &gamma(&p.norm_query, s)?,
                b.p_qn.slice_mut(part(s)),
                1,
                n,
                c.rms_eps,
            )?;
        }
        Op::PleDot { stream: s } => owned::dot_f32(
            dev,
            b.p_kn.slice(part(s)),
            b.p_qn.slice(part(s)),
            b.p_dot.slice_mut(s..s + 1),
        )?,
        Op::PleGate { stream: s } => owned::elementwise(
            dev,
            Elem::MulSignedSqrtGate((1.0 / (n as f64).sqrt()) as f32),
            b.p_val.as_view(),
            b.dummy.as_view(),
            b.p_dot.slice(s..s + 1),
            b.p_gated.slice_mut(part(s)),
        )?,
        Op::PleConvNorm { stream: s } => {
            let p: &Ple = cblock(sublayer()?)?;
            owned::rms_norm(
                dev,
                b.p_gated.slice(part(s)),
                &gamma(&p.norm_conv, s)?,
                b.p_y.slice_mut(part(s)),
                1,
                n,
                c.rms_eps,
            )?;
        }
        Op::PleConv => {
            let p: &Ple = cblock(sublayer()?)?;
            let history = state("ple_conv")?;
            owned::with_f32(&p.conv1d, |cw| {
                owned::conv_step(
                    dev,
                    b.p_y.as_view(),
                    cw,
                    history,
                    b.p_conv.as_view_mut(),
                    p.params.conv_kernel,
                    p.params.ngram_size,
                    true,
                )
            })?;
        }
        Op::PleSum => owned::add(
            dev,
            b.p_gated.as_view(),
            b.p_conv.as_view(),
            b.p_sum.as_view_mut(),
        )?,
        Op::PleAdd { input, output } => {
            let (from, to) = in_out!(input, output, 0..wide);
            owned::add(dev, from, b.p_sum.as_view(), to)?;
        }
        // the head's output matrix (quantized or f32)
        Op::HeadMatvec => {
            m.head_out
                .apply(dev, x.as_view(), xq.as_view(), logits.as_view_mut())?;
        }
        other => bail!("owned decode: {other:?} is not a qwen4 op"),
    }
    Ok(())
}
