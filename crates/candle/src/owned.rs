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
//! path), compute the rotation row, upload `[embedding | cos | sin]` and
//! `[slot, len, rows...]` into fixed device slots (two copies), replay the
//! graph and read the logits back (one copy). The kernels see nothing that
//! changes by value from token to token: the position's data are in the
//! device slots, and what depends on the context length (the attention
//! kernels' grid, strides and `max_len`) is the bucket's, a multiple of 256
//! keys, one graph per bucket.
//!
//! Active only when `AIE_OWNED_DECODE=1`, on one GPU with every layer and
//! expert resident, for batches of one sequence adding one token, and for
//! a Qwen 3 MoE model; every other step is the candle path, unchanged. The
//! KV pool and the sequence's bookkeeping stay the source of truth: this
//! path writes the new key and value into the same pool rows (so a step can
//! be candle's after one of ours and the other way round).
//!
//! This is a child module of `weights` (to read its private types).

use super::{Arch, Device, Place, QMatMul, Weights};
use crate::blocks::attention::{Attention, Qkv};
use crate::blocks::moe::FusedMoeFfn;
use crate::blocks::{Layer, Sublayer};
use crate::kv::{BlockPool, SeqKv};
use crate::owned_util::{Lru, Switch, check_slots};
use aie_kernels::owned::{self, AttnPlan, AttnScratch, Graph, MoeScratch};
use candle_core::cuda::cudarc::driver::CudaSlice;
use candle_core::cuda::{CudaDevice, WrapErr};
use candle_core::quantized::QTensor;
use candle_core::{Result, Tensor, bail};
use std::collections::HashSet;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

/// Keys per bucket (the attention kernels' padding).
const BUCKET: usize = 256;
/// The longest context the buffers are made for unless `AIE_OWNED_MAX_CTX`
/// says otherwise; longer sequences run on candle's path.
const DEFAULT_MAX_CTX: usize = 32 * 1024;
/// The most graphs kept (one per pool and bucket); the least recently used
/// goes first. The cap is the context's buckets, up to this.
const MAX_GRAPHS: usize = 128;
/// Failed captures tolerated before graphs are given up for good.
const MAX_CAPTURE_FAILURES: u8 = 3;

/// `AIE_OWNED_DECODE=1` (read once), or what [`set_owned_decode`] says.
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

/// Whether the owned path is asked for: `AIE_OWNED_DECODE=1` (read once)
/// unless [`set_owned_decode`] says otherwise.
fn asked() -> bool {
    ASKED.get(|| std::env::var("AIE_OWNED_DECODE").is_ok_and(|v| v.trim() == "1"))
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
                    exec.plan.ordinal,
                    w.cfg.n_layer,
                    exec.max_pad()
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
        let _gate = super::GATE.write().unwrap_or_else(|e| e.into_inner());
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.resolve(&mut state, w);
        let State::On(exec) = &mut *state else {
            return Ok(None);
        };
        let start = kv.len();
        if !exec.accepts(w, pool, start) {
            return Ok(None);
        }
        let logits = exec.run(w, pool, kv, token, want_logits)?;
        pool.mark_written(kv, start + 1);
        STEPS.fetch_add(1, Ordering::Relaxed);
        Ok(Some(logits))
    }
}

/// What the model must be like, found once: which GPU, and the sizes.
struct Plan {
    dev: CudaDevice,
    ordinal: usize,
}

impl Plan {
    /// `Err(reason)` when the owned path cannot run this model.
    fn check(w: &Weights) -> std::result::Result<Plan, String> {
        let c = &w.cfg;
        if c.arch != Arch::Qwen3Moe {
            return Err("the model is not qwen3moe".into());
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
        for (il, l) in w.layers.iter().enumerate() {
            let Some(p) = LayerParts::of(l) else {
                return Err(format!(
                    "layer {il}: its blocks are not attention then fused experts"
                ));
            };
            if p.ffn_sub.place != Place::Cuda(ordinal) {
                return Err(format!("layer {il}'s experts are not on the GPU"));
            }
            let (attn, m) = (p.attn, p.moe);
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
            if attn.q_norm.is_none() || attn.k_norm.is_none() || p.attn_sub.post_norm.is_some() {
                return Err(format!("layer {il}: norms are not Qwen 3's"));
            }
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
        if !quant(&w.output, w.output_rows(), c.n_embd) {
            return Err("the output head is not a supported quantized type".into());
        }
        Ok(Plan {
            dev: dev.clone(),
            ordinal,
        })
    }
}

/// Every buffer of the step, made once.
struct Arena {
    /// Residual stream, in and out of each layer (layers alternate).
    h_a: CudaSlice<f32>,
    h_b: CudaSlice<f32>,
    /// Inputs, uploaded per token: `[embedding | cos | sin]` and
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
    attn_scratch: AttnScratch,
    moe: MoeScratch,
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
        let max_ctx = std::env::var("AIE_OWNED_MAX_CTX")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_MAX_CTX)
            .max(1);
        let max_pad = max_ctx.next_multiple_of(BUCKET);
        let (q_dim, kv_dim) = (c.n_head * c.head_dim, c.n_head_kv * c.head_dim);
        let rows = w.output_rows();
        let f = |n: usize| dev.alloc_zeros::<f32>(n).map_err(e);
        Ok(Arena {
            h_a: f(c.n_embd)?,
            h_b: f(c.n_embd)?,
            f_in: f(c.n_embd + c.head_dim)?,
            u_in: dev.alloc_zeros::<u32>(2 + max_pad).map_err(e)?,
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
            attn_scratch: AttnScratch::new(dev, c.n_head, c.n_head_kv, c.head_dim, max_pad)
                .map_err(e)?,
            moe: MoeScratch::new(dev, c.n_embd, c.n_ff_exp, c.n_expert, c.n_expert_used)
                .map_err(e)?,
            max_pad,
        })
    }
}

/// The executor: the arena, and the graphs recorded per pool and bucket.
struct Exec {
    plan: Plan,
    arena: Arena,
    /// A graph per (pool, bucket), with the plan it was recorded with. A
    /// graph points into one pool's tensors and bakes in its extent.
    graphs: Lru<(u64, usize), (Graph, AttnPlan)>,
    /// Whether any step has run yet (the first runs eagerly, loading every
    /// module, before anything is captured).
    warm: bool,
    /// How many captures failed. After [`MAX_CAPTURE_FAILURES`], launches
    /// run directly from then on.
    capture_failures: u8,
    /// Pools found usable, and pools and reasons already reported.
    pools_ok: HashSet<u64>,
    noted: HashSet<(u64, &'static str)>,
    rows_host: Vec<u32>,
}

impl Exec {
    fn new(w: &Weights, plan: Plan) -> std::result::Result<Exec, String> {
        let arena = Arena::new(w, &plan)?;
        let cap = (arena.max_pad / BUCKET).clamp(1, MAX_GRAPHS);
        Ok(Exec {
            plan,
            arena,
            graphs: Lru::new(cap),
            warm: false,
            capture_failures: 0,
            pools_ok: HashSet::new(),
            noted: HashSet::new(),
            rows_host: Vec::new(),
        })
    }

    fn max_pad(&self) -> usize {
        self.arena.max_pad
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
    fn accepts(&mut self, w: &Weights, pool: &BlockPool, start: usize) -> bool {
        if start + 1 > self.arena.max_pad {
            let max = self.arena.max_pad;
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
        kv: &SeqKv,
        token: u32,
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let c = &w.cfg;
        let dev = self.plan.dev.clone();
        let arena = &mut self.arena;
        let start = kv.len();
        let keys = start + 1;
        let total_pad = keys.next_multiple_of(BUCKET);
        let key = (pool.id(), total_pad);

        // inputs: [embedding | cos | sin] and [slot, len, rows...]
        let mut f_host = w.embed(&[token])?.flatten_all()?.to_vec1::<f32>()?;
        let (cos, sin) = crate::ops::rope_row(start, c.head_dim, c.rope_base, c.rope_scale, None);
        f_host.extend(cos);
        f_host.extend(sin);
        self.rows_host.clear();
        self.rows_host.push(pool.slot_of(kv, start));
        self.rows_host.push(keys as u32);
        self.rows_host
            .extend(pool.gather_slots(kv, keys, total_pad));
        // the kernels skip a row outside the pool without a word
        check_slots(
            self.rows_host
                .iter()
                .skip(2)
                .copied()
                .chain(self.rows_host.first().copied()),
            pool.capacity(),
        )
        .map_err(candle_core::Error::msg)?;
        dev.memcpy_htod(&f_host, &mut arena.f_in)?;
        dev.memcpy_htod(&self.rows_host, &mut arena.u_in.slice_mut(0..2 + total_pad))?;

        if self.capture_failures < MAX_CAPTURE_FAILURES && self.warm {
            if !self.graphs.contains(&key) {
                let plan = arena.attn_scratch.plan(&dev, keys)?;
                let recorded = owned::capture(&dev, || record(w, pool, arena, &dev, &plan));
                match recorded {
                    Ok(g) => {
                        self.graphs.insert(key, (g, plan));
                    }
                    Err(e) => {
                        self.capture_failures += 1;
                        let n = self.capture_failures;
                        let then = if n >= MAX_CAPTURE_FAILURES {
                            "giving up on graphs"
                        } else {
                            "trying again later"
                        };
                        eprintln!(
                            "aie-candle: owned decode: capturing a graph failed ({e}; failure {n} of {MAX_CAPTURE_FAILURES}); running its launches directly, {then}"
                        );
                    }
                }
            }
            if let Some((g, _)) = self.graphs.get(&key) {
                g.launch()?;
            } else {
                let plan = arena.attn_scratch.plan(&dev, keys)?;
                record(w, pool, arena, &dev, &plan)?;
            }
        } else {
            let plan = arena.attn_scratch.plan(&dev, keys)?;
            record(w, pool, arena, &dev, &plan)?;
            self.warm = true;
        }
        if want_logits {
            Ok(Some(dev.clone_dtoh(&arena.logits)?))
        } else {
            // the host buffers above are reused by the next step
            dev.cuda_stream().synchronize().w()?;
            Ok(None)
        }
    }
}

/// Whether `pool`'s layers are f16 tensors on this GPU of the shape the
/// kernels read.
fn check_pool(w: &Weights, plan: &Plan, pool: &BlockPool) -> std::result::Result<(), String> {
    let c = &w.cfg;
    for il in 0..c.n_layer {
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
    Ok(())
}

/// The whole step as launches into the arena. Allocates nothing, copies
/// nothing and waits for nothing, so it can be captured.
fn record(
    w: &Weights,
    pool: &BlockPool,
    a: &mut Arena,
    dev: &CudaDevice,
    plan: &AttnPlan,
) -> Result<()> {
    let c = &w.cfg;
    let (n_embd, hd) = (c.n_embd, c.head_dim);
    let (q_dim, kv_dim) = (c.n_head * hd, c.n_head_kv * hd);
    let scale = c.attn_scale;
    // the residual stream starts as the embedding in the input buffer
    // (`f_in[..n_embd]`), then alternates between `h_a` and `h_b`
    let mut in_f_in = true;
    let mut cur_is_a = true;
    for (il, layer) in w.layers.iter().enumerate() {
        let Some(parts) = LayerParts::of(layer) else {
            bail!("owned decode: layer {il} is not attention then fused experts");
        };
        let m = parts.moe;
        let (Some(attn_norm), Some(ffn_norm)) = (&parts.attn_sub.pre_norm, &parts.ffn_sub.pre_norm)
        else {
            bail!("owned decode: layer {il} has no pre-norms");
        };
        let (qkv_parts, n_parts, wo) = layer_attention(parts.attn, q_dim, kv_dim)?;
        let (k_pool, v_pool) = pool.layer(il);
        // the layer's input (a macro, so each use borrows only its field)
        macro_rules! hin {
            () => {
                if in_f_in {
                    a.f_in.slice(0..n_embd)
                } else if cur_is_a {
                    a.h_a.as_view()
                } else {
                    a.h_b.as_view()
                }
            };
        }

        // attention
        owned::rms_norm(
            dev,
            hin!(),
            &attn_norm.weight,
            a.x.as_view_mut(),
            1,
            n_embd,
            c.rms_eps,
        )?;
        owned::quantize_q8_1(
            dev,
            a.x.as_view(),
            a.xq.slice_mut(0..owned::q8_1_bytes(n_embd)),
            n_embd,
        )?;
        // one matvec for stacked q/k/v, three for separate ones, each
        // writing its rows of `qkv` (the activations are quantized once)
        for &(wt, at, rows) in &qkv_parts[..n_parts] {
            owned::matvec_q8_1(
                dev,
                wt,
                a.xq.slice(0..owned::q8_1_bytes(n_embd)),
                a.qkv.slice_mut(at..at + rows),
                rows,
                n_embd,
            )?;
        }
        let (Some(qn_w), Some(kn_w)) = (&parts.attn.q_norm, &parts.attn.k_norm) else {
            bail!("owned decode: layer {il} has no q/k norms");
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
        owned::rms_norm(
            dev,
            a.qkv.slice(q_dim..q_dim + kv_dim),
            kn_w,
            a.kn.as_view_mut(),
            c.n_head_kv,
            hd,
            c.rms_eps,
        )?;
        let cos = a.f_in.slice(n_embd..n_embd + hd / 2);
        let sin = a.f_in.slice(n_embd + hd / 2..n_embd + hd);
        owned::rope(
            dev,
            a.qn.as_view(),
            cos.slice(..),
            sin.slice(..),
            a.qr.as_view_mut(),
            c.n_head,
            hd,
        )?;
        owned::rope(
            dev,
            a.kn.as_view(),
            cos,
            sin,
            a.kr.as_view_mut(),
            c.n_head_kv,
            hd,
        )?;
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
        a.attn_scratch.attend(
            dev,
            plan,
            a.q16.as_view(),
            k_pool,
            v_pool,
            a.u_in.slice(2..2 + plan.total_pad),
            a.u_in.slice(1..2),
            scale,
            a.attn.as_view_mut(),
        )?;
        owned::quantize_q8_1(
            dev,
            a.attn.as_view(),
            a.xq.slice_mut(0..owned::q8_1_bytes(q_dim)),
            q_dim,
        )?;
        owned::matvec_q8_1(
            dev,
            wo,
            a.xq.slice(0..owned::q8_1_bytes(q_dim)),
            a.o.as_view_mut(),
            n_embd,
            q_dim,
        )?;
        owned::add(dev, hin!(), a.o.as_view(), a.h_mid.as_view_mut())?;

        // the experts
        owned::rms_norm(
            dev,
            a.h_mid.as_view(),
            &ffn_norm.weight,
            a.x.as_view_mut(),
            1,
            n_embd,
            c.rms_eps,
        )?;
        a.moe.forward(
            dev,
            a.x.as_view(),
            m.gate.weight(),
            &m.gate_experts,
            &m.up_experts,
            &m.down_experts,
            a.moe_out.as_view_mut(),
        )?;
        // the layer's output goes to the buffer that is not its input (the
        // embedding's buffer is read-only here, so the first goes to `h_a`)
        let to_a = in_f_in || !cur_is_a;
        if to_a {
            owned::add(
                dev,
                a.h_mid.as_view(),
                a.moe_out.as_view(),
                a.h_a.as_view_mut(),
            )?;
        } else {
            owned::add(
                dev,
                a.h_mid.as_view(),
                a.moe_out.as_view(),
                a.h_b.as_view_mut(),
            )?;
        }
        in_f_in = false;
        cur_is_a = to_a;
    }

    // the output head
    let Some(output_norm) = &w.output_norm else {
        bail!("owned decode: the model has no output norm");
    };
    let last = if cur_is_a {
        a.h_a.as_view()
    } else {
        a.h_b.as_view()
    };
    owned::rms_norm(
        dev,
        last,
        output_norm,
        a.x.as_view_mut(),
        1,
        n_embd,
        c.rms_eps,
    )?;
    owned::quantize_q8_1(
        dev,
        a.x.as_view(),
        a.xq.slice_mut(0..owned::q8_1_bytes(n_embd)),
        n_embd,
    )?;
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
    )
}

/// One matrix that writes rows `at..at + rows` of the q/k/v buffer.
/// A layer of exactly [attention, fused experts], the shape the owned path
/// runs, with its two sublayers and blocks.
struct LayerParts<'a> {
    attn_sub: &'a Sublayer,
    attn: &'a Attention,
    ffn_sub: &'a Sublayer,
    moe: &'a crate::fused::FusedMoe,
}

impl<'a> LayerParts<'a> {
    fn of(layer: &'a Layer) -> Option<Self> {
        let [attn_sub, ffn_sub] = layer.sublayers.as_slice() else {
            return None;
        };
        let attn = attn_sub.block.as_any().downcast_ref::<Attention>()?;
        let moe = &ffn_sub.block.as_any().downcast_ref::<FusedMoeFfn>()?.moe;
        Some(Self {
            attn_sub,
            attn,
            ffn_sub,
            moe,
        })
    }
}

type QkvPart<'a> = (&'a Arc<QTensor>, usize, usize);

/// A layer's q/k/v matrices (one stacked matrix, or q, k and v apart: the
/// first `n` entries are used) and its output matrix.
fn layer_attention(
    attn: &Attention,
    q_dim: usize,
    kv_dim: usize,
) -> Result<([QkvPart<'_>; 3], usize, &Arc<QTensor>)> {
    let QMatMul::QTensor(wo) = &attn.wo else {
        bail!("owned decode: the attention output matrix is not quantized");
    };
    match &attn.qkv {
        Qkv::Fused {
            w: QMatMul::QTensor(qkv),
            ..
        } => {
            let all = (qkv, 0, q_dim + 2 * kv_dim);
            Ok(([all, all, all], 1, wo))
        }
        Qkv::Split {
            wq: QMatMul::QTensor(wq),
            wk: QMatMul::QTensor(wk),
            wv: QMatMul::QTensor(wv),
        } => Ok((
            [
                (wq, 0, q_dim),
                (wk, q_dim, kv_dim),
                (wv, q_dim + kv_dim, kv_dim),
            ],
            3,
            wo,
        )),
        _ => bail!("owned decode: the q/k/v matrices are not quantized"),
    }
}
