//! The owned GPU decode executor: one token of one sequence, with no
//! per-operation overhead of candle's.
//!
//! Candle's path for a decoding token is about 1,500 launches that each
//! allocate their output, a handful of host uploads, and no graph. This
//! path allocates every intermediate buffer once (the "arena": typed
//! `CudaSlice`s on candle's stream), runs the step as a fixed list of
//! launches into them, records that list into a CUDA graph per attention
//! bucket and replays it.
//!
//! Per token, the host does: dequantize the embedding row (as the candle
//! path), compute the rotation rows, upload `[embedding | cos | sin]` and
//! `[slot, len, rows...]` into fixed device slots (two copies), replay the
//! graph and read the logits back (one copy). The kernels see nothing that
//! changes by value from token to token: the position's data are in the
//! device slots, and what depends on the context length (the attention
//! kernels' grid, strides and `max_len`) is the bucket's, a multiple of 256
//! keys, one graph per bucket.
//!
//! Active unless `AIE_OWNED_DECODE=0`, on one GPU with every layer and
//! expert resident, for a sequence adding one token, and for
//! a Qwen 3 MoE or `qwen4exp` model (the latter's parts are in
//! `owned_qwen4.rs`: recurrent state, sparse attention, PLE); every other
//! step is the candle path, unchanged. In a batch, the sequences of a
//! `qwen4exp` model that add one token run here one after the other; a batch
//! of a Qwen 3 MoE model is candle's. What
//! is launched, and in which order, is `crate::owned_steps`' list; a model
//! with a block that has no step there is off, with the reason printed. The
//! KV pool and the sequence's bookkeeping stay the source of truth: this
//! path writes the new key and value into the same pool rows (so a step can
//! be candle's after one of ours and the other way round).
//!
//! This is a child module of `weights` (to read its private types).

#[path = "owned_qwen4.rs"]
mod qwen4;

use super::{Arch, Device, Place, QMatMul, Weights};
use crate::blocks::Sublayer;
use crate::blocks::attention::{Attention, Qkv};
use crate::blocks::moe::FusedMoeFfn;
use crate::blocks::moe_shared::MoeShared;
use crate::blocks::ple::{Ple, ngram_rows};
use crate::fused::FusedMoe;
use crate::kv::{BlockPool, SeqKv};
use crate::owned_steps::{self, Op, Planned, Resid, StepKind};
use crate::owned_util::{BUCKET, CaptureBackoff, GRAPHS_CAPTURED, GRAPHS_EVICTED, GRAPHS_LIVE};
use crate::owned_util::{GRAPH_BYTES, Lru, Switch, check_slots, graph_cap};
use aie_kernels::owned::{self, AttnPlan, AttnScratch, Graph, MoeScratch};
use candle_core::cuda::cudarc::driver::CudaSlice;
use candle_core::cuda::{CudaDevice, WrapErr};
use candle_core::quantized::QTensor;
use candle_core::{Result, Tensor, bail};
use std::collections::HashSet;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Keys per bucket (the attention kernels' padding).
/// The longest context the buffers are made for unless `AIE_OWNED_MAX_CTX`
/// says otherwise (for `qwen4exp`: unless the model's file or that says
/// otherwise); longer sequences run on candle's path.
const DEFAULT_MAX_CTX: usize = 32 * 1024;

/// Whether steps are recorded into graphs and replayed (a test turns it off
/// to run the same launches directly).
static GRAPHS: Switch = Switch::new();

/// Graph replays so far, in this process.
static REPLAYS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many owned steps ran by replaying a graph (for tests).
pub fn owned_graph_replays() -> u64 {
    REPLAYS.load(std::sync::atomic::Ordering::Relaxed)
}

/// With `Some(false)`, run every owned step's launches directly, with no
/// graph (`None`: the default, graphs). For tests that compare the two.
pub fn set_owned_graphs(on: Option<bool>) {
    GRAPHS.set(on);
}

/// `AIE_OWNED_DECODE` (read once), or what [`set_owned_decode`] says.
static ASKED: Switch = Switch::new();

/// Decode steps run on the owned path so far, in this process.
static STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many decode steps have run on the owned path in this process (for
/// tests that must know the owned path really ran).
pub fn owned_decode_steps() -> u64 {
    STEPS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Turn the owned decode path on or off for the whole process (`None`: back
/// to the environment). For tests that compare the two paths on one model.
pub fn set_owned_decode(on: Option<bool>) {
    ASKED.set(on);
}

/// Whether the owned path is asked for: yes unless `AIE_OWNED_DECODE=0`
/// (read once), or what [`set_owned_decode`] says.
fn asked() -> bool {
    ASKED.get(|| std::env::var("AIE_OWNED_DECODE").map_or(true, |v| v.trim() != "0"))
}

/// GPU memory the owned path's graphs may come to hold (0 when it isn't asked
/// for). An estimate, and one that never fails a load: graphs are captured
/// while generating, and dropped when memory runs short.
pub fn owned_graph_memory() -> u64 {
    if !asked() {
        return 0;
    }
    let cap = std::env::var("AIE_OWNED_MAX_GRAPHS").ok();
    graph_cap(usize::MAX, cap.as_deref()) as u64 * GRAPH_BYTES
}

/// Where the owned path stands for one model: not looked at yet, off (and
/// why), or ready.
enum State {
    Untried,
    Off,
    On(Box<Exec>),
}

/// `Owned::status`: not looked at yet.
const UNTRIED: u8 = 0;
/// `Owned::status`: the owned path cannot run (the reason was printed).
const OFF: u8 = 1;
/// `Owned::status`: ready.
const ON: u8 = 2;

pub(super) struct Owned {
    /// Mirrors `state` so that a model that cannot use the owned path never
    /// takes a lock for it.
    status: AtomicU8,
    state: Mutex<State>,
}

impl Owned {
    pub(super) fn new() -> Owned {
        Owned {
            status: AtomicU8::new(UNTRIED),
            state: Mutex::new(State::Untried),
        }
    }

    /// Drop the recorded graphs, to give their memory back; later steps
    /// capture them again.
    pub(super) fn drop_graphs(&self) {
        if self.status.load(Ordering::Acquire) != ON {
            return;
        }
        // (counted as a step, or a picture being encoded wouldn't let it in)
        let _gate = super::gate_for_step();
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let State::On(exec) = &mut *state {
            // (nothing queued may still use them)
            let _ = exec.plan.dev.cuda_stream().synchronize();
            exec.graphs.clear();
            GRAPHS_LIVE.store(0, Ordering::Relaxed);
            // (captures that failed most likely failed for the memory that is
            // free again now)
            if exec.backoff.reset() {
                eprintln!(
                    "aie-candle: owned decode: graph capture resumed (graph memory was freed)"
                );
            }
        }
    }

    /// Decide once whether the owned path may be used for this model, and
    /// say so (when it was asked for). Called at the first step, with the
    /// state locked.
    fn resolve(&self, state: &mut State, w: &Weights) {
        if !matches!(*state, State::Untried) {
            return;
        }
        match Plan::check(w).and_then(|plan| Exec::new(w, plan)) {
            Ok(exec) => {
                eprintln!(
                    "aie-candle: owned decode is on (GPU {}, {} layers, graphs per {BUCKET}-key bucket, up to {} keys)",
                    exec.plan.ordinal, w.cfg.n_layer, exec.arena.max_keys
                );
                *state = State::On(Box::new(exec));
                self.status.store(ON, Ordering::Release);
            }
            Err(why) => {
                eprintln!("aie-candle: owned decode is off: {why}");
                *state = State::Off;
                self.status.store(OFF, Ordering::Release);
            }
        }
    }

    /// Run one decoding token on the owned path when it applies:
    /// `Ok(Some(logits))`, or `Ok(None)` when the step is for candle's path
    /// (nothing has been changed then). The caller has reserved the blocks.
    ///
    /// The step holds the process-wide device gate exclusive (see `GATE`),
    /// then the state: with the gate, nothing else uses the stream, and the
    /// state's lock is never contended.
    pub(super) fn try_step(
        &self,
        w: &Weights,
        pool: &BlockPool,
        kv: &mut SeqKv,
        token: u32,
        want_logits: bool,
    ) -> Result<Option<Option<Vec<f32>>>> {
        if !asked() || self.status.load(Ordering::Acquire) == OFF {
            return Ok(None);
        }
        // declared first, so dropped last
        let _gate = super::gate_for_step();
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.resolve(&mut state, w);
        let State::On(exec) = &mut *state else {
            return Ok(None);
        };
        let start = kv.len();
        // an image's row takes its embedding, which candle's path puts there
        if kv.images.takes_embedding(start) || !exec.accepts(w, pool, kv, start) {
            return Ok(None);
        }
        let logits = exec.run(w, pool, kv, token, want_logits).inspect_err(|_| {
            // whatever of the step was queued still writes the sequence's
            // state and KV rows: let it finish before the caller frees them
            let _ = exec.plan.dev.cuda_stream().synchronize();
        })?;
        // the length, and the recurrent state the graph updated in place
        pool.finish_step(kv, start + 1);
        STEPS.fetch_add(1, Ordering::Relaxed);
        Ok(Some(logits))
    }
}

/// What the model must be like, found once: which GPU, and the sizes.
struct Plan {
    dev: CudaDevice,
    ordinal: usize,
    /// The whole step, in launch order.
    program: Vec<Planned>,
    /// What a `qwen4exp` model needs beyond that.
    q4: Option<qwen4::Model>,
}

impl Plan {
    /// `Err(reason)` when the owned path cannot run this model.
    fn check(w: &Weights) -> std::result::Result<Plan, String> {
        let c = &w.cfg;
        // first, so that a model with other blocks says which
        let steps = owned_steps::steps(&w.layers)?;
        if !matches!(c.arch, Arch::Qwen3Moe | Arch::Qwen4Exp) {
            return Err("the model is not qwen3moe or qwen4exp".into());
        }
        if c.rope_interleaved
            || c.sliding_window.is_some()
            || c.logit_softcap.is_some()
            || c.embed_scale.is_some()
        {
            return Err("the model uses a feature the owned path lacks".into());
        }
        if !aie_kernels::enabled() {
            return Err("the kernels are off (AIE_CANDLE_KERNELS=0)".into());
        }
        // one GPU for everything but the embeddings (which stay in RAM)
        let Place::Cuda(ordinal) = w.out_place else {
            return Err("the output head is not on a GPU".into());
        };
        if w.embd_place != Place::Cpu {
            return Err("the embeddings are not in RAM".into());
        }
        if !w.homes.iter().all(|p| *p == Place::Cuda(ordinal)) {
            return Err("the layers are not all on one GPU".into());
        }
        let Device::Cuda(dev) = w.device(Place::Cuda(ordinal)) else {
            return Err("the GPU's device is not CUDA".into());
        };
        if c.arch == Arch::Qwen4Exp {
            let q4 = qwen4::check(w, &steps, ordinal)?;
            return Ok(Plan {
                dev: dev.clone(),
                ordinal,
                program: owned_steps::program(&steps, c.n_layer),
                q4: Some(q4),
            });
        }
        if !aie_kernels::decode_attention_supported(
            w.device(Place::Cuda(ordinal)),
            c.n_head,
            c.n_head_kv,
            c.head_dim,
        ) {
            return Err("decode attention is not supported for this model or GPU".into());
        }
        let (q_dim, kv_dim) = (c.n_head * c.head_dim, c.n_head_kv * c.head_dim);
        let quant = |m: &QMatMul, rows: usize, cols: usize| -> bool {
            matches!(m, QMatMul::QTensor(q)
                if owned::matvec_supported(q.dtype())
                    && q.shape().dims() == [rows, cols]
                    && cols.is_multiple_of(256)
                    && q.device().is_cuda())
        };
        for &owned_steps::Step {
            layer: il,
            sub,
            kind,
            ..
        } in &steps
        {
            let sublayer = &w.layers[il].sublayers[sub];
            match kind {
                StepKind::Attention { .. } => {
                    let attn = attention(sublayer)?;
                    let qkv_ok = match &attn.qkv {
                        Qkv::Fused { w: qkv, .. } => quant(qkv, q_dim + 2 * kv_dim, c.n_embd),
                        Qkv::Split { wq, wk, wv } => {
                            quant(wq, q_dim, c.n_embd)
                                && quant(wk, kv_dim, c.n_embd)
                                && quant(wv, kv_dim, c.n_embd)
                        }
                    };
                    if !qkv_ok || !quant(&attn.wo, c.n_embd, q_dim) {
                        return Err(format!(
                            "layer {il}: attention weights are not a supported quantized type"
                        ));
                    }
                }
                StepKind::Moe => {
                    if sublayer.place != Place::Cuda(ordinal) {
                        return Err(format!("layer {il}'s experts are not on the GPU"));
                    }
                    let m = experts(sublayer)?;
                    if !m.norm_topk_prob
                        || !MoeScratch::supported(
                            c.n_embd,
                            c.n_ff_exp,
                            c.n_expert,
                            m.num_experts_per_tok,
                            m.gate.weight(),
                            &m.gate_experts,
                            &m.up_experts,
                            &m.down_experts,
                        )
                    {
                        return Err(format!("layer {il}: the experts' types or shapes"));
                    }
                }
                // (`steps` makes these for qwen4exp's layers only)
                StepKind::MoeShared | StepKind::DeltaNet | StepKind::Qsa { .. } | StepKind::Ple => {
                    return Err(format!("layer {il}: a Qwen 4 block"));
                }
            }
        }
        if !quant(&w.output, w.output_rows(), c.n_embd) {
            return Err("the output head is not a supported quantized type".into());
        }
        if w.output_norm.is_none() {
            return Err("the model has no output norm".into());
        }
        Ok(Plan {
            dev: dev.clone(),
            ordinal,
            program: owned_steps::program(&steps, c.n_layer),
            q4: None,
        })
    }
}

/// Every buffer of the step, made once.
struct Arena {
    /// Residual stream, in and out of each layer (layers alternate).
    h_a: CudaSlice<f32>,
    h_b: CudaSlice<f32>,
    /// Inputs, uploaded per token: `[embedding | PLE rows | rotation rows]` and
    /// `[slot, len, rows...]`.
    f_in: CudaSlice<f32>,
    u_in: CudaSlice<u32>,
    x: CudaSlice<f32>,
    xq: CudaSlice<u8>,
    qkv: CudaSlice<f32>,
    qn: CudaSlice<f32>,
    kn: CudaSlice<f32>,
    qr: CudaSlice<f32>,
    kr: CudaSlice<f32>,
    q16: CudaSlice<f32>,
    attn: CudaSlice<f32>,
    o: CudaSlice<f32>,
    h_mid: CudaSlice<f32>,
    moe_out: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    /// `None` for a model without attention of any kind.
    attn_scratch: Option<AttnScratch>,
    moe: MoeScratch,
    q4: Option<qwen4::Buffers>,
    /// The most keys a step here has, and that rounded up to a bucket.
    max_keys: usize,
    max_pad: usize,
}

impl Arena {
    fn new(w: &Weights, plan: &Plan) -> std::result::Result<Arena, String> {
        let e = |e: candle_core::Error| e.to_string();
        let c = &w.cfg;
        let dev = &plan.dev;
        // sized by the longest context asked for, not by any pool: what a
        // pool's size changes (the rows' extent) is an argument of the
        // launches, which graphs are recorded per pool for
        // (Qwen 4's sparse attention reads no more keys the longer the
        // context gets, so only small buffers grow with it)
        let model_ctx = c.qwen4.as_ref().and_then(|q| q.context_length);
        let max_keys = std::env::var("AIE_OWNED_MAX_CTX")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .or(model_ctx)
            .unwrap_or(DEFAULT_MAX_CTX)
            .max(1);
        let max_pad = max_keys.next_multiple_of(BUCKET);
        // the most keys the attention reads
        let attend_pad = plan
            .q4
            .as_ref()
            .and_then(|q| q.qsa)
            .map_or(max_pad, |q| max_pad.min(q.attend_pad()));
        let attention = plan.q4.as_ref().is_none_or(|q| q.qsa.is_some());
        // the residual stream, and the input upload before cos and sin
        let width = plan.q4.as_ref().map_or(c.n_embd, |q| q.wide(c.n_embd));
        let ples = plan.q4.as_ref().map_or(0, |q| q.ple_layers.len());
        let u_head = plan.q4.as_ref().map_or(2, |q| q.u_head());
        // the rotation rows of the upload: see `Exec::run`
        let rope_len = match plan.q4.as_ref().map(|q| q.qsa) {
            None => c.head_dim,
            Some(qsa) => qsa.map_or(0, |q| q.rope_len()),
        };
        let (q_dim, kv_dim) = (c.n_head * c.head_dim, c.n_head_kv * c.head_dim);
        let rows = w.output_rows();
        let f = |n: usize| dev.alloc_zeros::<f32>(n).map_err(e);
        Ok(Arena {
            h_a: f(width)?,
            h_b: f(width)?,
            f_in: f(width + ples * c.n_embd + rope_len)?,
            u_in: dev.alloc_zeros::<u32>(u_head + max_pad).map_err(e)?,
            x: f(c.n_embd)?,
            xq: dev
                .alloc_zeros::<u8>(owned::q8_1_bytes(c.n_embd.max(q_dim)))
                .map_err(e)?,
            qkv: f(q_dim + 2 * kv_dim)?,
            qn: f(q_dim)?,
            kn: f(kv_dim)?,
            qr: f(q_dim)?,
            kr: f(kv_dim)?,
            q16: f(q_dim)?,
            attn: f(q_dim)?,
            o: f(c.n_embd)?,
            h_mid: f(c.n_embd)?,
            moe_out: f(c.n_embd)?,
            logits: f(rows)?,
            attn_scratch: if attention {
                let s = AttnScratch::new(dev, c.n_head, c.n_head_kv, c.head_dim, attend_pad);
                Some(s.map_err(e)?)
            } else {
                None
            },
            moe: MoeScratch::new(dev, c.n_embd, c.n_ff_exp, c.n_expert, c.n_expert_used)
                .map_err(e)?,
            q4: plan
                .q4
                .as_ref()
                .map(|q| qwen4::Buffers::new(dev, w, q, max_pad))
                .transpose()?,
            max_keys,
            max_pad,
        })
    }
}

/// The executor: the arena, and the graphs recorded per pool and bucket.
struct Exec {
    plan: Plan,
    arena: Arena,
    /// A graph per (pool, bucket, state slot). A graph points into one
    /// pool's tensors and bakes in its extent, and into one sequence's slot
    /// of the pool's state (0 for a model without state).
    graphs: Lru<(u64, usize, usize), Graph>,
    /// Whether any step has run yet (the first runs eagerly, loading every
    /// module, before anything is captured).
    warm: bool,
    /// Pauses captures for a while after repeated failures.
    backoff: CaptureBackoff,
    /// Pools found usable, and pools and reasons already reported.
    pools_ok: HashSet<u64>,
    noted: HashSet<(u64, &'static str)>,
    rows_host: Vec<u32>,
}

/// What an op's launches read besides the buffers.
struct Ctx<'a> {
    w: &'a Weights,
    pool: &'a BlockPool,
    kv: &'a SeqKv,
    dev: &'a CudaDevice,
    /// The step's bucket: the keys of the context, padded (0 without
    /// attention).
    total_pad: usize,
}

/// The bucket's attention plan, for a model with attention.
type AttnPlanOpt<'a> = Option<&'a AttnPlan>;

impl Exec {
    fn new(w: &Weights, plan: Plan) -> std::result::Result<Exec, String> {
        let arena = Arena::new(w, &plan)?;
        // one sequence's state slot at a time, mostly: room for a few
        let slots = if plan.q4.is_some() { 4 } else { 1 };
        let cap = graph_cap(
            (arena.max_pad / BUCKET).saturating_mul(slots),
            std::env::var("AIE_OWNED_MAX_GRAPHS").ok().as_deref(),
        );
        Ok(Exec {
            plan,
            arena,
            graphs: Lru::new(cap),
            warm: false,
            backoff: CaptureBackoff::default(),
            pools_ok: HashSet::new(),
            noted: HashSet::new(),
            rows_host: Vec::new(),
        })
    }

    /// Say `msg` once per `key`.
    fn note(&mut self, key: (u64, &'static str), msg: impl FnOnce() -> String) {
        if self.noted.insert(key) {
            eprintln!(
                "aie-candle: owned decode: {}; those steps use candle's path",
                msg()
            );
        }
    }

    /// Whether this step (the token at position `start` of a sequence in
    /// `pool`) can run on the owned path; says why once when it cannot.
    fn accepts(&mut self, w: &Weights, pool: &BlockPool, kv: &SeqKv, start: usize) -> bool {
        if pool.has_state() && (self.plan.q4.is_none() || pool.state_slot(kv).is_none()) {
            return false;
        }
        if start + 1 > self.arena.max_keys {
            let max = self.arena.max_keys;
            self.note((0, "context"), || {
                format!("the context passed {max} keys (AIE_OWNED_MAX_CTX)")
            });
            return false;
        }
        let id = pool.id();
        if self.pools_ok.contains(&id) {
            return true;
        }
        if self.noted.contains(&(id, "pool")) {
            return false;
        }
        match check_pool(w, &self.plan, pool) {
            Ok(()) => {
                self.pools_ok.insert(id);
                true
            }
            Err(why) => {
                self.note((id, "pool"), || why);
                false
            }
        }
    }

    /// One token: upload what changes, run (replay) the step, read the
    /// logits when `want_logits`.
    fn run(
        &mut self,
        w: &Weights,
        pool: &BlockPool,
        kv: &mut SeqKv,
        token: u32,
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let c = &w.cfg;
        let dev = self.plan.dev.clone();
        let start = kv.len();
        let keys = start + 1;
        let attention = self.arena.attn_scratch.is_some();
        let total_pad = if attention {
            keys.next_multiple_of(BUCKET)
        } else {
            0
        };
        let key = (pool.id(), total_pad, pool.state_slot(kv).unwrap_or(0));

        // inputs: [embedding | PLE rows | cos and sin rows] and
        // [slot, len, (indexer step), rows...]
        let embd = w.embed(&[token])?.flatten_all()?.to_vec1::<f32>()?;
        // every stream starts as the embedding
        let streams = self
            .plan
            .q4
            .as_ref()
            .map_or(1, |q| q.wide(c.n_embd) / c.n_embd);
        let mut f_host = embd.repeat(streams);
        // the PLE layers' n-gram rows, hashed and read from the file here
        let mut new_prev = Vec::new();
        for &il in self.plan.q4.iter().flat_map(|q| &q.ple_layers) {
            let ple = w.layers[il]
                .find::<Ple>()
                .ok_or_else(|| candle_core::Error::msg("owned decode: a PLE layer lost PLE"))?;
            let prev = pool.state_ids(kv, il, "ple_prev")?;
            let (rows, next) = ngram_rows(&ple.params, prev, &[token], start);
            new_prev.push((il, next));
            let emb = ple.table.read_rows(&rows, &Device::Cpu)?;
            f_host.extend(emb.flatten_all()?.to_vec1::<f32>()?);
        }
        // the rotation rows, `mrope_row`'s of the candle path (without
        // sections, and so for Qwen 3 MoE, `rope_row`'s)
        let sections = c.qwen4.as_ref().map_or([0; 4], |q| q.rope_sections);
        let mut row = |position: [usize; 3], dim: usize| {
            let (cos, sin) =
                crate::ops::mrope_row(position, dim, c.rope_base, c.rope_scale, sections);
            f_host.extend(cos);
            f_host.extend(sin);
        };
        match self.plan.q4.as_ref().map(|q| q.qsa) {
            None => row(kv.images.position(start), c.head_dim),
            // QSA: the head's keys, the indexer's queries, and the indexer's
            // key of the block this token completes, at its first position
            Some(Some(q)) => {
                let complete = (start + 1).is_multiple_of(q.ratio);
                let first = if complete { start + 1 - q.ratio } else { 0 };
                row(kv.images.position(start), q.rot);
                row(kv.images.position(start), q.index_rot);
                row(kv.images.position(first), q.index_rot);
            }
            Some(None) => {}
        }

        let slot = pool.slot_of(kv, start);
        self.rows_host.clear();
        self.rows_host.push(slot);
        self.rows_host.push(keys as u32);
        // the pool rows the step writes or reads
        let mut touched = vec![slot];
        if let Some(q) = &self.plan.q4 {
            // the indexer's step: [slot, pooled row, the block's slots]; a
            // block is pooled by the token completing it
            self.rows_host.push(slot);
            let ratio = q.qsa.map_or(0, |d| d.ratio);
            let complete = ratio > 0 && keys.is_multiple_of(ratio);
            let mut block = vec![slot; ratio];
            let mut row = u32::MAX;
            if complete {
                let first = keys - ratio;
                for (i, b) in block.iter_mut().enumerate() {
                    *b = pool.slot_of(kv, first + i);
                }
                touched.extend(&block);
                if let Some((t, stride)) = self
                    .plan
                    .program
                    .iter()
                    .find(|p| p.op == Op::IndexStore)
                    .and_then(|p| pool.pooled_tensor(p.layer))
                {
                    row = slot / stride as u32;
                    check_slots([row], t.dim(0)?).map_err(candle_core::Error::msg)?;
                }
            }
            self.rows_host.push(row);
            self.rows_host.extend(block);
        }
        if attention {
            let rows = pool.gather_slots(kv, keys, total_pad);
            touched.extend(&rows);
            self.rows_host.extend(rows);
        }
        // the kernels skip a row outside the pool without a word
        check_slots(touched, pool.capacity()).map_err(candle_core::Error::msg)?;
        let arena = &mut self.arena;
        dev.memcpy_htod(&f_host, &mut arena.f_in.slice_mut(0..f_host.len()))?;
        dev.memcpy_htod(
            &self.rows_host,
            &mut arena.u_in.slice_mut(0..self.rows_host.len()),
        )?;

        let cx = Ctx {
            w,
            pool,
            kv,
            dev: &dev,
            total_pad,
        };
        let qsa = self.plan.q4.as_ref().and_then(|q| q.qsa);
        // past the dense length the attention reads a choice of at most that
        // many keys: its plan is the same for every such bucket
        let attend_keys = qsa.map_or(keys, |q| keys.min(q.dense_keys));
        if qsa.is_some_and(|q| q.selects(total_pad)) {
            // not while a graph is being captured
            owned::load_select_kernels(&dev)?;
        }
        let attn_plan = |a: &Arena| -> Result<Option<AttnPlan>> {
            a.attn_scratch
                .as_ref()
                .map(|s| s.plan(attend_keys))
                .transpose()
        };
        if GRAPHS.get(|| true) && self.warm {
            if !self.graphs.contains(&key) && self.backoff.allows(Instant::now()) {
                let plan = attn_plan(arena)?;
                // for the memory log: what one graph takes from the driver
                let free = || Some(dev.cuda_stream().context().mem_get_info().ok()?.0 as i64);
                let before = crate::gpu::memory_log_interval().and_then(|_| free());
                let recorded =
                    owned::capture(&dev, || record(&cx, arena, &self.plan, plan.as_ref()));
                match recorded {
                    Ok(g) => {
                        if self.backoff.reset() {
                            eprintln!("aie-candle: owned decode: graph capture resumed");
                        }
                        if self.graphs.insert(key, g).is_some() {
                            GRAPHS_EVICTED.fetch_add(1, Ordering::Relaxed);
                        }
                        GRAPHS_CAPTURED.fetch_add(1, Ordering::Relaxed);
                        GRAPHS_LIVE.store(self.graphs.len() as u64, Ordering::Relaxed);
                        if let Some((before, after)) = before.zip(free()) {
                            eprintln!(
                                "aie-candle: gpu memory: captured a graph (bucket {total_pad}, state slot {}); {} kept; free fell by {} KiB",
                                key.2,
                                self.graphs.len(),
                                (before - after) / 1024
                            );
                        }
                    }
                    Err(e) => {
                        let then = match self.backoff.failed(Instant::now()) {
                            Some(pause) => format!(
                                "graph capture paused for {} s (graphs already captured are still replayed)",
                                pause.as_secs()
                            ),
                            None => "trying again later".to_owned(),
                        };
                        eprintln!(
                            "aie-candle: owned decode: capturing a graph failed ({e}; {} in a row); running its launches directly, {then}",
                            self.backoff.failures()
                        );
                    }
                }
            }
            if let Some(g) = self.graphs.get(&key) {
                g.launch()?;
                REPLAYS.fetch_add(1, Ordering::Relaxed);
            } else {
                let plan = attn_plan(arena)?;
                record(&cx, arena, &self.plan, plan.as_ref())?;
            }
        } else {
            let plan = attn_plan(arena)?;
            record(&cx, arena, &self.plan, plan.as_ref())?;
            self.warm = true;
        }
        let logits = if want_logits {
            Some(dev.clone_dtoh(&arena.logits)?)
        } else {
            // the host buffers above are reused by the next step
            dev.cuda_stream().synchronize().w()?;
            None
        };
        for (il, prev) in new_prev {
            pool.set_state_ids(kv, il, "ple_prev", &prev)?;
        }
        Ok(logits)
    }
}

/// Whether `pool`'s layers are f16 tensors on this GPU of the shape the
/// kernels read.
fn check_pool(w: &Weights, plan: &Plan, pool: &BlockPool) -> std::result::Result<(), String> {
    let c = &w.cfg;
    // the layers that read and write the pool
    let kv_layers = plan.program.iter().filter_map(|p| match p.op {
        Op::Attend | Op::QsaAttend => Some(p.layer),
        _ => None,
    });
    for il in kv_layers {
        let (k, v) = pool.layer(il);
        let ok = |t: &Tensor| {
            t.dtype() == candle_core::DType::F16
                && t.is_contiguous()
                && t.device().same_device(w.device(Place::Cuda(plan.ordinal)))
                && t.dims() == [pool.capacity(), c.n_head_kv, c.head_dim]
        };
        if !ok(k) || !ok(v) {
            return Err("this KV pool is not f16 on the GPU".into());
        }
    }
    // the sparse-attention layers' indexer caches
    for p in &plan.program {
        if p.op != Op::IndexStore {
            continue;
        }
        let ok = |t: &Tensor| {
            t.dtype() == candle_core::DType::F16
                && t.is_contiguous()
                && t.device().same_device(w.device(Place::Cuda(plan.ordinal)))
        };
        let caches = pool.aux_tensor(p.layer).zip(pool.pooled_tensor(p.layer));
        if !caches.is_some_and(|(aux, (pooled, _))| ok(aux) && ok(pooled)) {
            return Err("this pool's indexer caches are not f16 on the GPU".into());
        }
    }
    Ok(())
}

/// The whole step as launches into the arena: `plan.program`, op by op.
/// Allocates nothing on the GPU, copies nothing and waits for nothing, so it
/// can be captured.
fn record(cx: &Ctx<'_>, a: &mut Arena, plan: &Plan, attn_plan: AttnPlanOpt<'_>) -> Result<()> {
    let (w, pool) = (cx.w, cx.pool);
    let dev = &plan.dev;
    let c = &w.cfg;
    let (n_embd, hd) = (c.n_embd, c.head_dim);
    let (q_dim, kv_dim) = (c.n_head * hd, c.n_head_kv * hd);
    for &planned in &plan.program {
        let Planned { layer: il, sub, op } = planned;
        // qwen4exp's ops, its head's matrix included; it shares the three
        // below that are any model's
        if let Some(q4) = &plan.q4
            && !matches!(op, Op::QuantizeInput | Op::Experts | Op::QuantizeHead)
        {
            qwen4::record_op(cx, q4, a, attn_plan, planned)?;
            continue;
        }
        // the sublayer whose weights the op reads (the head ops have none)
        let sublayer = || -> Result<&Sublayer> {
            w.layers
                .get(il)
                .and_then(|l| l.sublayers.get(sub))
                .ok_or_else(|| {
                    candle_core::Error::msg(format!("owned decode: no sublayer {il}.{sub}"))
                })
        };
        let attn = || attention(sublayer()?).map_err(candle_core::Error::msg);
        let pre_norm = || -> Result<&Tensor> {
            match &sublayer()?.pre_norm {
                Some(n) => Ok(&n.weight),
                None => bail!("owned decode: layer {il} has no pre-norms"),
            }
        };
        // a layer's input (a macro, so each use borrows only its field)
        macro_rules! stream {
            ($at:expr) => {
                match $at {
                    Resid::Embd => a.f_in.slice(0..n_embd),
                    Resid::A => a.h_a.as_view(),
                    Resid::B => a.h_b.as_view(),
                }
            };
        }
        match op {
            Op::AttnNorm { input } => owned::rms_norm(
                dev,
                stream!(input),
                pre_norm()?,
                a.x.as_view_mut(),
                1,
                n_embd,
                c.rms_eps,
            )?,
            Op::QuantizeInput | Op::QuantizeHead => owned::quantize_q8_1(
                dev,
                a.x.as_view(),
                a.xq.slice_mut(0..owned::q8_1_bytes(n_embd)),
                n_embd,
            )?,
            // one matvec for stacked q/k/v, three for separate ones, each
            // writing its rows of `qkv` (the activations are quantized once)
            Op::QkvMatvec { part } => {
                let (wt, at, rows) = qkv_part(attn()?, part, q_dim, kv_dim)?;
                owned::matvec_q8_1(
                    dev,
                    wt,
                    a.xq.slice(0..owned::q8_1_bytes(n_embd)),
                    a.qkv.slice_mut(at..at + rows),
                    rows,
                    n_embd,
                )?;
            }
            Op::QNorm => {
                let Some(qn_w) = &attn()?.q_norm else {
                    bail!("owned decode: layer {il} has no q norm");
                };
                owned::rms_norm(
                    dev,
                    a.qkv.slice(0..q_dim),
                    qn_w,
                    a.qn.as_view_mut(),
                    c.n_head,
                    hd,
                    c.rms_eps,
                )?;
            }
            Op::KNorm => {
                let Some(kn_w) = &attn()?.k_norm else {
                    bail!("owned decode: layer {il} has no k norm");
                };
                owned::rms_norm(
                    dev,
                    a.qkv.slice(q_dim..q_dim + kv_dim),
                    kn_w,
                    a.kn.as_view_mut(),
                    c.n_head_kv,
                    hd,
                    c.rms_eps,
                )?;
            }
            Op::RopeQ => owned::rope(
                dev,
                a.qn.as_view(),
                a.f_in.slice(n_embd..n_embd + hd / 2),
                a.f_in.slice(n_embd + hd / 2..n_embd + hd),
                a.qr.as_view_mut(),
                c.n_head,
                hd,
            )?,
            Op::RopeK => owned::rope(
                dev,
                a.kn.as_view(),
                a.f_in.slice(n_embd..n_embd + hd / 2),
                a.f_in.slice(n_embd + hd / 2..n_embd + hd),
                a.kr.as_view_mut(),
                c.n_head_kv,
                hd,
            )?,
            Op::QkvStore => {
                let (k_pool, v_pool) = pool.layer(il);
                owned::qkv_store(
                    dev,
                    a.qr.as_view(),
                    a.kr.as_view(),
                    a.qkv.slice(q_dim + kv_dim..q_dim + 2 * kv_dim),
                    a.u_in.slice(0..1),
                    k_pool,
                    v_pool,
                    a.q16.as_view_mut(),
                )?;
            }
            Op::Attend => {
                let (k_pool, v_pool) = pool.layer(il);
                let (Some(scratch), Some(attn_plan)) = (a.attn_scratch.as_mut(), attn_plan) else {
                    bail!("owned decode: no attention buffers");
                };
                scratch.attend(
                    dev,
                    attn_plan,
                    a.q16.as_view(),
                    k_pool,
                    v_pool,
                    a.u_in.slice(2..2 + attn_plan.total_pad),
                    a.u_in.slice(1..2),
                    c.attn_scale,
                    a.attn.as_view_mut(),
                )?;
            }
            Op::QuantizeAttn => owned::quantize_q8_1(
                dev,
                a.attn.as_view(),
                a.xq.slice_mut(0..owned::q8_1_bytes(q_dim)),
                q_dim,
            )?,
            Op::OutputMatvec => {
                let QMatMul::QTensor(wo) = &attn()?.wo else {
                    bail!("owned decode: the attention output matrix is not quantized");
                };
                owned::matvec_q8_1(
                    dev,
                    wo,
                    a.xq.slice(0..owned::q8_1_bytes(q_dim)),
                    a.o.as_view_mut(),
                    n_embd,
                    q_dim,
                )?;
            }
            Op::AttnAdd { input } => {
                owned::add(dev, stream!(input), a.o.as_view(), a.h_mid.as_view_mut())?;
            }
            Op::FfnNorm => owned::rms_norm(
                dev,
                a.h_mid.as_view(),
                pre_norm()?,
                a.x.as_view_mut(),
                1,
                n_embd,
                c.rms_eps,
            )?,
            Op::Experts => {
                let m = experts(sublayer()?).map_err(candle_core::Error::msg)?;
                a.moe.forward(
                    dev,
                    a.x.as_view(),
                    m.gate.weight(),
                    &m.gate_experts,
                    &m.up_experts,
                    &m.down_experts,
                    a.moe_out.as_view_mut(),
                )?;
            }
            // the layer's output goes to the buffer that is not its input
            // (the embedding's buffer is read-only here)
            Op::FfnAdd { output } => {
                let out = match output {
                    Resid::A => a.h_a.as_view_mut(),
                    Resid::B => a.h_b.as_view_mut(),
                    Resid::Embd => bail!("owned decode: a layer cannot write the input buffer"),
                };
                owned::add(dev, a.h_mid.as_view(), a.moe_out.as_view(), out)?;
            }
            Op::FinalNorm { input } => {
                let Some(output_norm) = &w.output_norm else {
                    bail!("owned decode: the model has no output norm");
                };
                owned::rms_norm(
                    dev,
                    stream!(input),
                    output_norm,
                    a.x.as_view_mut(),
                    1,
                    n_embd,
                    c.rms_eps,
                )?;
            }
            Op::HeadMatvec => {
                let QMatMul::QTensor(out_w) = &w.output else {
                    bail!("owned decode: the output head is not quantized");
                };
                owned::matvec_q8_1(
                    dev,
                    out_w,
                    a.xq.slice(0..owned::q8_1_bytes(n_embd)),
                    a.logits.as_view_mut(),
                    w.output_rows(),
                    n_embd,
                )?;
            }
            other => bail!("owned decode: {other:?} is not an op of this model"),
        }
    }
    Ok(())
}

/// The attention block of a sublayer planned as attention.
fn attention(sublayer: &Sublayer) -> std::result::Result<&Attention, String> {
    sublayer
        .block
        .as_any()
        .downcast_ref::<Attention>()
        .ok_or_else(|| format!("owned decode unsupported: {}", sublayer.block.kind()))
}

/// The experts of a sublayer planned as experts, as the kernels read them
/// (the fused block: the experts are on a GPU).
fn experts(sublayer: &Sublayer) -> std::result::Result<&FusedMoe, String> {
    let block = sublayer.block.as_any();
    // qwen4exp's routed experts are inside the block with the shared one
    let block = match block.downcast_ref::<MoeShared>() {
        Some(m) => m.routed.as_any(),
        None => block,
    };
    block
        .downcast_ref::<FusedMoeFfn>()
        .map(|b| &b.moe)
        .ok_or_else(|| format!("owned decode unsupported: {}", sublayer.block.kind()))
}

/// Matrix `part` of a layer's q/k/v (the one stacked matrix, or q, k and v
/// apart), with the rows `at..at + rows` of the q/k/v buffer it writes.
fn qkv_part(
    attn: &Attention,
    part: usize,
    q_dim: usize,
    kv_dim: usize,
) -> Result<(&Arc<QTensor>, usize, usize)> {
    let (m, at, rows) = match (&attn.qkv, part) {
        (Qkv::Fused { w, .. }, 0) => (w, 0, q_dim + 2 * kv_dim),
        (Qkv::Split { wq, .. }, 0) => (wq, 0, q_dim),
        (Qkv::Split { wk, .. }, 1) => (wk, q_dim, kv_dim),
        (Qkv::Split { wv, .. }, 2) => (wv, q_dim + kv_dim, kv_dim),
        _ => bail!("owned decode: there is no q/k/v matrix {part}"),
    };
    let QMatMul::QTensor(q) = m else {
        bail!("owned decode: the q/k/v matrices are not quantized");
    };
    Ok((q, at, rows))
}
