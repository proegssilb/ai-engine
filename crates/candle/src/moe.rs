//! The mixture-of-experts feed-forward block of `qwen3moe`, run on the CPU.
//!
//! Why not one `QMatMul` per expert matrix? A token goes to 8 of 128 experts,
//! so a decode step is 24 small matrix products per layer, and every one of
//! them wakes candle's thread pool and waits for it. Here the expert weights
//! are cut into small row chunks, and a whole layer step is run as **two pool
//! jobs** (gate and up, then down) over (expert, chunk) work items.
//!
//! The pieces:
//! - [`ChunkedMat`]: one weight matrix as a list of row chunks.
//! - [`run_job`]: runs `n` work items on candle's thread pool as one job.
//! - [`run_chunked`]: the two jobs of one layer step.
//! - [`Moe`]: the router and the experts of one layer.
//!
//! [`MoeMode::PerExpert`] keeps the plain way (three `QMatMul`s per expert,
//! no chunks) selectable, to compare the two on one machine.

use crate::MoeMode;
use crate::cache::{ExpertCache, Key};
use crate::config::Activation;
use crate::ops;
use crate::usage::Usage;
use candle_core::quantized::ggml_file::qtensor_from_ggml;
use candle_core::quantized::{GgmlDType, QMatMul, QTensor, QuantizedType};
use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{Linear, Module};
use half::f16;
use std::borrow::Cow;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

/// About how many weights one chunk holds by default. A work item is the
/// dot products of one chunk: small enough to share out evenly over the
/// threads, big enough that the activation's quantization, which candle's
/// matmul redoes for every chunk call, stays a small part of it.
///
/// Measured on Qwen3-30B-A3B shapes (128 experts, 2048 -> 768 -> 2048,
/// Q4_K gate/up, Q6_K down): at 131072 weights the quantization of the
/// activation was over half of each item; 524288 made a 64-token prefill
/// layer 1.6x faster in isolation. End to end on an 8-core Ryzen 5800X with
/// the real model, prefill went from 34 to 45 tok/s (1048576: 45.5) and
/// decode stayed at ~7.7 tok/s, since most decode time is outside the MoE.
/// `AIE_CANDLE_MOE_CHUNK_WEIGHTS=<n>` overrides it (read once; chunks are
/// cut when the model loads).
const DEFAULT_CHUNK_WEIGHTS: usize = 524_288;

/// The chunk size in weights ([`DEFAULT_CHUNK_WEIGHTS`] unless the
/// environment says otherwise).
pub(crate) fn chunk_weights() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("AIE_CANDLE_MOE_CHUNK_WEIGHTS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&n| n > 0)
            .unwrap_or(DEFAULT_CHUNK_WEIGHTS)
    })
}

/// llama.cpp keeps the sum of the chosen experts' probabilities at least this
/// large before dividing by it (`ggml_clamp` in its `build_moe_ffn`).
const MIN_TOP_SUM: f32 = 6.103_515_6e-5;

/// One weight matrix `(rows, cols)` cut into runs of rows. Each chunk is its
/// own list of typed blocks, built by candle from raw bytes (so no unsafe code
/// is needed here).
pub(crate) struct ChunkedMat {
    chunks: Vec<Box<dyn QuantizedType>>,
    /// Rows in every chunk but possibly the last. A multiple of 4, because
    /// candle's kernels work on groups of 4 rows.
    chunk_rows: usize,
    rows: usize,
    cols: usize,
}

impl ChunkedMat {
    /// Cut the matrix stored in `bytes` (`dtype` blocks, row after row) into
    /// chunks of about `chunk_weights` weights.
    ///
    /// This **copies** the bytes into the chunks' own blocks.
    fn new(dtype: GgmlDType, bytes: &[u8], rows: usize, cols: usize, chunk_weights: usize) -> Self {
        let row_bytes = cols / dtype.block_size() * dtype.type_size();
        let chunk_rows = ((chunk_weights / cols) & !3).max(4);
        let chunks = (0..rows)
            .step_by(chunk_rows)
            .map(|r0| {
                let r1 = (r0 + chunk_rows).min(rows);
                dtype.from_data(Cow::Borrowed(&bytes[r0 * row_bytes..r1 * row_bytes]))
            })
            .collect();
        ChunkedMat {
            chunks,
            chunk_rows,
            rows,
            cols,
        }
    }

    /// Cut every expert out of a stacked `(experts, rows, cols)` tensor.
    ///
    /// Takes the stack by value: the chunks hold a copy of the weights, so
    /// the caller must not keep the stack alive next to them (see
    /// `Weights::load`).
    fn from_stack(stack: QTensor, chunk_weights: usize) -> Result<Vec<ChunkedMat>> {
        let (n, rows, cols) = stack.shape().dims3()?;
        let data = stack.data()?;
        let size = data.len() / n;
        Ok((0..n)
            .map(|e| {
                let bytes = &data[e * size..(e + 1) * size];
                ChunkedMat::new(stack.dtype(), bytes, rows, cols, chunk_weights)
            })
            .collect())
    }

    /// Chunk `c` covers rows `r0..r1` of the matrix.
    fn range(&self, c: usize) -> (usize, usize) {
        let r0 = c * self.chunk_rows;
        (r0, (r0 + self.chunk_rows).min(self.rows))
    }

    /// `x` is `(n, cols)`, row-major; chunk `c` of `x * W^T` is `(n, r1 - r0)`.
    fn matmul_chunk(&self, c: usize, n: usize, x: &[f32]) -> Vec<f32> {
        let (r0, r1) = self.range(c);
        let mut out = vec![0f32; n * (r1 - r0)];
        self.chunks[c]
            .matmul_t((n, self.cols, r1 - r0), x, &mut out)
            .expect("expert chunk matmul: shapes are checked when loading");
        out
    }
}

/// Run `f(0..n_items)`, each item once, spread over candle's thread pool as
/// ONE job.
///
/// Candle's matmuls cannot be called from the pool's calling thread inside a
/// job (they would take the pool's call lock again), so the calling thread
/// sits out of the job; on a worker thread they run inline, on one thread.
/// After the job, the calling thread drains whatever is left, so a pool
/// without workers (one thread) still gets all the work done.
fn run_job<F: Fn(usize) + Sync>(n_items: usize, f: F) {
    let cursor = AtomicUsize::new(0);
    let drain = || {
        loop {
            let i = cursor.fetch_add(1, Ordering::Relaxed);
            if i >= n_items {
                break;
            }
            f(i);
        }
    };
    candle_core::utils::barrier_pool().execute(|_| {
        let is_worker = std::thread::current()
            .name()
            .is_some_and(|n| n.starts_with("candle-bp-"));
        if is_worker {
            drain();
        }
    });
    drain();
}

/// The `gate` activation of one value.
fn activate_f32(x: f32, act: Activation) -> f32 {
    match act {
        Activation::Silu => x / (1.0 + (-x).exp()),
        // the tanh approximation, as candle's `gelu`; under the GELU rounding
        // switch, llama.cpp's CPU build computes it through an fp16 table
        // ([`crate::testhooks::ggml::GELU`]), as [`ops::activate`] does
        Activation::GeluTanh if crate::testhooks::ggml_rounding(crate::testhooks::ggml::GELU) => {
            ggml_gelu_scalar(x)
        }
        Activation::GeluTanh => {
            let c = (2.0 / std::f32::consts::PI).sqrt();
            0.5 * x * (1.0 + (c * (x + 0.044_715 * x * x * x)).tanh())
        }
    }
}

/// [`ops`]'s `ggml_gelu`, per value: the input and the result rounded to fp16.
fn ggml_gelu_scalar(x: f32) -> f32 {
    if x <= -10.0 {
        0.0
    } else if x >= 10.0 {
        x
    } else {
        let x = f16::from_f32(x).to_f32();
        let s = (2.0 / std::f32::consts::PI).sqrt();
        let y = 0.5 * x * (1.0 + (s * x * (1.0 + 0.044715 * x * x)).tanh());
        f16::from_f32(y).to_f32()
    }
}

/// An expert that got tokens in this layer.
struct Active {
    /// The expert's index.
    e: usize,
    /// The tokens sent to it, and their weights for this expert.
    tokens: Vec<usize>,
    weights: Vec<f32>,
    /// The tokens' activations, row-major `(tokens, n_embd)`.
    xe: Vec<f32>,
}

/// The `(gate, up, down)` matrices of one expert.
type Expert = (ChunkedMat, ChunkedMat, ChunkedMat);

/// An [`Expert`] borrowed.
type ExpertRef<'a> = (&'a ChunkedMat, &'a ChunkedMat, &'a ChunkedMat);

/// The experts that `routed` sends tokens to: `routed[e]` holds the tokens
/// sent to expert `e` and their weights.
fn active_experts(routed: Vec<(Vec<usize>, Vec<f32>)>, x: &[f32], n_embd: usize) -> Vec<Active> {
    routed
        .into_iter()
        .enumerate()
        .filter(|(_, (tokens, _))| !tokens.is_empty())
        .map(|(e, (tokens, weights))| {
            let mut xe = Vec::with_capacity(tokens.len() * n_embd);
            for &t in &tokens {
                xe.extend_from_slice(&x[t * n_embd..(t + 1) * n_embd]);
            }
            Active {
                e,
                tokens,
                weights,
                xe,
            }
        })
        .collect()
}

/// All the selected experts of one layer, as two pool jobs: (gate, up, and
/// the activation of the gate times the up) over (expert, row chunk) items,
/// then down over the same kind of items. Gathering the hidden rows between
/// the jobs and the weighted sum after them are plain loops.
///
/// Candle's `matmul_t` quantizes the activation on every call and takes no
/// pre-quantized one (the quantized block types have private fields, so
/// safe code cannot build or pass them), so each item pays that again; the
/// larger chunks ([`chunk_weights`]) are what keeps it small.
///
/// `x` is `(n_tokens, n_embd)` row-major; the result has the same shape.
fn run_chunked(
    experts: &[Expert],
    routed: Vec<(Vec<usize>, Vec<f32>)>,
    x: &[f32],
    n_embd: usize,
    act: Activation,
) -> Vec<f32> {
    run_chunked_with(
        &|e| experts.get(e).map(|(g, u, d)| (g, u, d)),
        routed,
        x,
        n_embd,
        act,
    )
    .expect("every expert is loaded")
}

/// [`run_chunked`] with the experts given by `expert(e)`, which is only
/// called for experts that got tokens.
fn run_chunked_with<'a>(
    expert: &dyn Fn(usize) -> Option<ExpertRef<'a>>,
    routed: Vec<(Vec<usize>, Vec<f32>)>,
    x: &[f32],
    n_embd: usize,
    act: Activation,
) -> Result<Vec<f32>> {
    let n_tokens = x.len() / n_embd;
    let active = active_experts(routed, x, n_embd);
    if active.is_empty() {
        return Ok(vec![0f32; n_tokens * n_embd]);
    }
    // Resolve every expert here, before any pool job: a missing one is an
    // error, and a panic inside a job would poison candle's global pool.
    let ex: Vec<ExpertRef<'a>> = active
        .iter()
        .map(|a| {
            expert(a.e)
                .ok_or_else(|| candle_core::Error::msg(format!("expert {} was not loaded", a.e)))
        })
        .collect::<Result<_>>()?;
    let expert = |ai: usize| ex[ai];

    // Job 1: hidden = act(gate x) * (up x), one item per (expert, chunk).
    // Gate and up have the same shape, so they share the chunk layout.
    let n_chunks = expert(0).0.chunks.len();
    let inter = expert(0).0.rows;
    let hidden_parts: Vec<OnceLock<Vec<f32>>> = (0..active.len() * n_chunks)
        .map(|_| OnceLock::new())
        .collect();
    run_job(hidden_parts.len(), |i| {
        let ai = i / n_chunks;
        let a = &active[ai];
        let c = i % n_chunks;
        let (gate, up, _) = expert(ai);
        let mut g = gate.matmul_chunk(c, a.tokens.len(), &a.xe);
        let u = up.matmul_chunk(c, a.tokens.len(), &a.xe);
        for (g, u) in g.iter_mut().zip(&u) {
            *g = activate_f32(*g, act) * u;
        }
        let _ = hidden_parts[i].set(g);
    });

    // Gather each expert's chunks into rows of `inter` values.
    let hidden: Vec<Vec<f32>> = active
        .iter()
        .enumerate()
        .map(|(ai, a)| {
            let n = a.tokens.len();
            let mut h = vec![0f32; n * inter];
            for c in 0..n_chunks {
                let (r0, r1) = expert(ai).0.range(c);
                let w = r1 - r0;
                let part = hidden_parts[ai * n_chunks + c].get().expect("job 1 ran");
                for t in 0..n {
                    h[t * inter + r0..t * inter + r1].copy_from_slice(&part[t * w..(t + 1) * w]);
                }
            }
            h
        })
        .collect();

    // Job 2: the down projection, one item per (expert, chunk).
    let n_down = expert(0).2.chunks.len();
    let out_parts: Vec<OnceLock<Vec<f32>>> = (0..active.len() * n_down)
        .map(|_| OnceLock::new())
        .collect();
    run_job(out_parts.len(), |i| {
        let ai = i / n_down;
        let a = &active[ai];
        let down = &expert(ai).2;
        let _ = out_parts[i].set(down.matmul_chunk(i % n_down, a.tokens.len(), &hidden[ai]));
    });

    // The weighted sum of the experts' outputs, per token.
    let mut out = vec![0f32; n_tokens * n_embd];
    for (ai, a) in active.iter().enumerate() {
        for c in 0..n_down {
            let (r0, r1) = expert(ai).2.range(c);
            let w = r1 - r0;
            let part = out_parts[ai * n_down + c].get().expect("job 2 ran");
            for (ti, &t) in a.tokens.iter().enumerate() {
                let dst = &mut out[t * n_embd + r0..t * n_embd + r1];
                for (d, s) in dst.iter_mut().zip(&part[ti * w..(ti + 1) * w]) {
                    *d += a.weights[ti] * s;
                }
            }
        }
    }
    Ok(out)
}

/// The `n_used` best experts of one token with their weights, best first.
/// `probs` are the router's softmax over all experts.
///
/// Equal probabilities keep the lower expert first. The weights are the
/// probabilities renormalized to sum to 1 (Qwen 3 MoE), the sum clamped away
/// from zero as llama.cpp does.
fn top_experts(probs: &[f32], n_used: usize) -> Vec<(usize, f32)> {
    let mut order: Vec<usize> = (0..probs.len()).collect();
    // a stable sort: ties stay in index order
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
    let top = &order[..n_used];
    let sum = top.iter().map(|&e| probs[e]).sum::<f32>().max(MIN_TOP_SUM);
    top.iter().map(|&e| (e, probs[e] / sum)).collect()
}

/// The router's input transform of a Gemma 4 mixture-of-experts layer: the
/// router reads a weightless-RMS-normalized, then scaled, hidden state
/// (`gemma4.cpp` scales by `1 / sqrt(n_embd)` and multiplies by
/// `ffn_gate_inp.scale`), while the experts read their own normalized input.
struct RouterInput {
    /// `ffn_gate_inp.scale`, `(n_embd)`.
    scale: Tensor,
    /// The weightless RMS norm's epsilon.
    eps: f32,
}

/// A mixture-of-experts feed-forward block, run on the CPU: each token goes
/// to its top experts, and each expert that got tokens runs on just those
/// tokens.
pub struct Moe {
    /// Router: `(n_expert, n_embd)`.
    router: Linear,
    /// The router's matrix again as plain floats, for one-token steps (a
    /// candle matmul that small would go through the thread pools, which
    /// costs more than the product).
    router_rows: Vec<f32>,
    /// Gemma 4 normalizes and scales the router's input; `None` for the
    /// other models, whose router reads the experts' input directly.
    router_input: Option<RouterInput>,
    experts: Experts,
    n_used: usize,
    /// Where to count which experts get tokens: the layer's number and the
    /// model's counts (none = not counted).
    usage: Option<(usize, Arc<Usage>)>,
    /// Compact stacks of the layer's GPU experts, one per device (phase 4e);
    /// empty when no expert is on a GPU.
    gpu: Vec<GpuStack>,
}

/// The experts of one layer, in the form [`MoeMode`] asked for.
enum Experts {
    Chunked(Vec<Expert>),
    Plain(Vec<(QMatMul, QMatMul, QMatMul)>),
    /// Experts that stay in the GGUF file and are read when selected.
    Streamed(Box<Streamed>),
}

impl Experts {
    fn len(&self) -> usize {
        match self {
            Experts::Chunked(v) => v.len(),
            Experts::Plain(v) => v.len(),
            Experts::Streamed(s) => s.n_expert,
        }
    }
}

impl Moe {
    /// `gate`, `up` and `down` hold each expert's matrix, all in one mode.
    pub fn new(
        router: Tensor,
        gate: ExpertSet,
        up: ExpertSet,
        down: ExpertSet,
        n_used: usize,
    ) -> Result<Moe> {
        let router_rows = router.flatten_all()?.to_vec1::<f32>()?;
        let experts = match (gate.0, up.0, down.0) {
            (Sets::Chunked(g), Sets::Chunked(u), Sets::Chunked(d)) => Experts::Chunked(
                g.into_iter()
                    .zip(u)
                    .zip(d)
                    .map(|((g, u), d)| (g, u, d))
                    .collect(),
            ),
            (Sets::Plain(g), Sets::Plain(u), Sets::Plain(d)) => Experts::Plain(
                g.into_iter()
                    .zip(u)
                    .zip(d)
                    .map(|((g, u), d)| (g, u, d))
                    .collect(),
            ),
            _ => candle_core::bail!("the experts of a layer must all be loaded in one mode"),
        };
        Ok(Moe {
            router: Linear::new(router, None),
            router_rows,
            router_input: None,
            experts,
            n_used,
            usage: None,
            gpu: Vec::new(),
        })
    }

    /// Count the experts this block picks in `usage`, as layer `layer`.
    pub(crate) fn with_usage(mut self, layer: usize, usage: Arc<Usage>) -> Moe {
        self.usage = Some((layer, usage));
        self
    }

    /// Serve the experts in `gpu` from their compact GPU stacks. The block's
    /// own table must have no resident matrices for them (a GPU expert is not
    /// also in RAM), which [`Moe::new_split`] does not check: the loader
    /// builds both from one placement.
    pub(crate) fn with_gpu(mut self, gpu: Vec<GpuStack>) -> Moe {
        self.gpu = gpu;
        self
    }

    /// Normalize and scale the router's input (Gemma 4): see [`RouterInput`].
    pub(crate) fn with_router_input(mut self, scale: Tensor, eps: f32) -> Moe {
        self.router_input = Some(RouterInput { scale, eps });
        self
    }

    /// A block whose experts stay in the file: `gate`, `up` and `down` say
    /// where each stack is. Nothing is read until a token selects an expert.
    pub fn new_streamed(
        router: Tensor,
        gate: StackSource,
        up: StackSource,
        down: StackSource,
        n_used: usize,
        layer: usize,
        cache: Arc<DiskCache>,
    ) -> Result<Moe> {
        let n_expert = gate.n_expert;
        Moe::new_split(
            router,
            [gate, up, down],
            (0..n_expert).map(|_| None).collect(),
            n_used,
            layer,
            cache,
        )
    }

    /// A block with some experts in memory and the rest in the file
    /// (placement per expert): `resident[e]` is expert `e`'s three matrices
    /// (gate, up, down), or `None` when it stays in the file, where
    /// `stacks` says it is. A table with no `None` is an all-RAM layer, with
    /// every `None` a streamed one. The outputs are the same either way: a
    /// resident expert is the chunks a read would have made.
    pub(crate) fn new_split(
        router: Tensor,
        stacks: [StackSource; 3],
        resident: Vec<Option<(ChunkedMat, ChunkedMat, ChunkedMat)>>,
        n_used: usize,
        layer: usize,
        cache: Arc<DiskCache>,
    ) -> Result<Moe> {
        let [gate, up, down] = stacks;
        let n_expert = gate.n_expert;
        if resident.len() != n_expert {
            candle_core::bail!(
                "the residency table has {} entries for {n_expert} experts",
                resident.len()
            );
        }
        let resident: Vec<Option<StreamedExpert>> = resident
            .into_iter()
            .map(|r| r.map(|(g, u, d)| (Arc::new(g), Arc::new(u), Arc::new(d))))
            .collect();
        if up.n_expert != n_expert || down.n_expert != n_expert {
            candle_core::bail!("the expert stacks of a layer must have the same number of experts");
        }
        let router_rows = router.flatten_all()?.to_vec1::<f32>()?;
        Ok(Moe {
            router: Linear::new(router, None),
            router_rows,
            router_input: None,
            experts: Experts::Streamed(Box::new(Streamed {
                stacks: [gate, up, down],
                n_expert,
                resident,
                layer: u32::try_from(layer).unwrap_or(u32::MAX),
                cache,
            })),
            n_used,
            usage: None,
            gpu: Vec::new(),
        })
    }

    /// The router's input: Gemma 4 normalizes it (weightless RMS) and scales
    /// it by `1 / sqrt(n_embd)` and `ffn_gate_inp.scale`; the other models
    /// read it as it is. In f32 either way, as the router runs on the host.
    fn router_input<'a>(&self, x: &'a Tensor) -> Result<Cow<'a, Tensor>> {
        let Some(ri) = &self.router_input else {
            return Ok(Cow::Borrowed(x));
        };
        let (_, n_embd) = x.dims2()?;
        let x = x.to_dtype(DType::F32)?;
        let ones = Tensor::ones(n_embd, DType::F32, x.device())?;
        let normed = ops::rms_norm(&x, &ones, ri.eps)?;
        let inv = f64::from(1.0f32 / (n_embd as f32).sqrt());
        let scaled = (normed.broadcast_mul(&ri.scale)? * inv)?;
        Ok(Cow::Owned(scaled))
    }

    /// The router's softmax over the experts, per token: `(n, n_expert)`.
    fn router_probs(&self, x: &Tensor) -> Result<Vec<Vec<f32>>> {
        let (n, n_embd) = x.dims2()?;
        let x = self.router_input(x)?;
        let x = &x;
        if n != 1 {
            return candle_nn::ops::softmax_last_dim(&self.router.forward(x)?)?.to_vec2();
        }
        let x: Vec<f32> = x.flatten_all()?.to_vec1()?;
        let mut p: Vec<f32> = self
            .router_rows
            .chunks_exact(n_embd)
            .map(|row| row.iter().zip(&x).map(|(r, x)| r * x).sum())
            .collect();
        let max = p.iter().copied().fold(f32::MIN, f32::max);
        p.iter_mut().for_each(|v| *v = (*v - max).exp());
        let sum: f32 = p.iter().sum();
        p.iter_mut().for_each(|v| *v /= sum);
        Ok(vec![p])
    }

    /// `x` is `(n, n_embd)`.
    pub fn forward(&self, x: &Tensor, act: Activation) -> Result<Tensor> {
        self.forward_routed(x, x, act)
    }

    /// [`Moe::forward`] with the router's input given separately: Gemma 4
    /// routes on the layer's attention output while the experts read their own
    /// normalized input (`x`). The two are the same tensor for the other
    /// models.
    pub fn forward_routed(&self, x: &Tensor, router_x: &Tensor, act: Activation) -> Result<Tensor> {
        let (n, _) = x.dims2()?;
        let probs = self.router_probs(router_x)?;
        // for each expert: the tokens sent to it and their weights
        let mut routed: Vec<(Vec<usize>, Vec<f32>)> = vec![(vec![], vec![]); self.experts.len()];
        for (token, p) in probs.iter().enumerate() {
            for (e, w) in top_experts(p, self.n_used) {
                routed[e].0.push(token);
                routed[e].1.push(w);
            }
        }
        if let Some((layer, usage)) = &self.usage {
            usage.record(
                *layer,
                routed
                    .iter()
                    .enumerate()
                    .filter(|(_, (t, _))| !t.is_empty())
                    .map(|(e, _)| e),
            );
        }
        // The GPU experts' share first: their kernels are queued on the
        // devices now and read back after the CPU's share is done, so the
        // two overlap. The experts they run leave `routed` (the weights are
        // already the router's, normalized over all of a token's experts).
        let mut on_gpu: Vec<Tensor> = Vec::new();
        for g in &self.gpu {
            let mut pairs = Vec::new();
            for (e, (tokens, weights)) in routed.iter_mut().enumerate() {
                if let Some(slot) = g.slot(e).filter(|_| !tokens.is_empty()) {
                    let all = tokens.drain(..).zip(weights.drain(..));
                    pairs.extend(all.map(|(t, w)| (t as u32, slot, w)));
                }
            }
            if !pairs.is_empty() {
                on_gpu.push(g.run(x, &pairs, n > fused_moe_prefill_rows(), act)?);
            }
        }
        let cpu = self.forward_cpu(x, routed, act)?;
        let mut out = cpu;
        for part in on_gpu {
            out = (out + part.to_device(x.device())?)?;
        }
        Ok(out)
    }

    /// The CPU's share of [`Moe::forward`]: `routed` holds the experts that
    /// are not on a GPU.
    fn forward_cpu(
        &self,
        x: &Tensor,
        routed: Vec<(Vec<usize>, Vec<f32>)>,
        act: Activation,
    ) -> Result<Tensor> {
        let (n, n_embd) = x.dims2()?;
        match &self.experts {
            Experts::Chunked(experts) => {
                let xv: Vec<f32> = x.flatten_all()?.to_vec1()?;
                let out = run_chunked(experts, routed, &xv, n_embd, act);
                Tensor::from_vec(out, (n, n_embd), x.device())
            }
            Experts::Plain(experts) => run_per_expert(experts, routed, x, act),
            Experts::Streamed(s) => {
                let xv: Vec<f32> = x.flatten_all()?.to_vec1()?;
                // only the selected cold experts are read, for this call; the
                // resident ones are already here
                let wanted: Vec<usize> = routed
                    .iter()
                    .enumerate()
                    .filter(|(e, (t, _))| !t.is_empty() && s.resident[*e].is_none())
                    .map(|(e, _)| e)
                    .collect();
                let loaded = s.read(&wanted)?;
                let get = |e: usize| {
                    s.resident
                        .get(e)
                        .and_then(|x| x.as_ref())
                        .or_else(|| loaded.get(e).and_then(|x| x.as_ref()))
                        .map(|(g, u, d)| (&**g, &**u, &**d))
                };
                let out = run_chunked_with(&get, routed, &xv, n_embd, act)?;
                Tensor::from_vec(out, (n, n_embd), x.device())
            }
        }
    }
}

/// Where bytes can be read from at an offset, without a cursor: a file
/// (`FileExt::read_exact_at`), or a test's wrapper that counts or breaks reads.
pub trait ReadAt: Send + Sync {
    /// Fill `buf` from `offset`, or fail (a short read is an error).
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()>;

    /// `len` bytes from `offset`, in a new buffer.
    fn read_vec_at(&self, len: usize, offset: u64) -> std::io::Result<Vec<u8>> {
        let mut buf = vec![0u8; len];
        self.read_exact_at(&mut buf, offset)?;
        Ok(buf)
    }
}

impl ReadAt for std::fs::File {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
        std::os::unix::fs::FileExt::read_exact_at(self, buf, offset)
    }
}

/// One stacked experts tensor `(n_expert, rows, cols)` inside a file.
#[derive(Clone)]
pub struct StackSource {
    pub source: Arc<dyn ReadAt>,
    /// For error messages: the file and the tensor.
    pub label: String,
    /// Absolute offset of the first byte of the stack in the file.
    pub offset: u64,
    pub dtype: GgmlDType,
    pub n_expert: usize,
    pub rows: usize,
    pub cols: usize,
}

impl StackSource {
    /// Bytes of one expert's matrix.
    pub fn expert_bytes(&self) -> u64 {
        // checked when the stack is opened (`stack_sizes`)
        (self.rows * (self.cols / self.dtype.block_size().max(1)) * self.dtype.type_size()) as u64
    }

    /// Read expert `e`'s matrix and cut it into chunks.
    pub(crate) fn read_expert(&self, e: usize) -> std::result::Result<ChunkedMat, String> {
        let buf = self.read_expert_bytes(e)?;
        Ok(ChunkedMat::new(
            self.dtype,
            &buf,
            self.rows,
            self.cols,
            chunk_weights(),
        ))
    }

    /// Read the raw bytes of expert `e`'s matrix.
    pub(crate) fn read_expert_bytes(&self, e: usize) -> std::result::Result<Vec<u8>, String> {
        let size = self.expert_bytes();
        let at = (e as u64)
            .checked_mul(size)
            .and_then(|o| o.checked_add(self.offset))
            .ok_or_else(|| format!("expert {e} of {}: offset overflows", self.label))?;
        if e >= self.n_expert {
            return Err(format!(
                "expert {e} of {}: the stack has {} experts",
                self.label, self.n_expert
            ));
        }
        let len = usize::try_from(size)
            .map_err(|_| format!("expert {e} of {}: {size} bytes do not fit", self.label))?;
        self.source.read_vec_at(len, at).map_err(|err| {
            format!(
                "reading expert {e} of {} ({size} bytes at {at}): {err}",
                self.label
            )
        })
    }
}

/// The cache of the experts read from disk, shared by all layers.
pub(crate) type DiskCache = ExpertCache<ChunkedMat>;

/// The experts of one layer that stay on disk (some or all): gate, up, down.
struct Streamed {
    stacks: [StackSource; 3],
    n_expert: usize,
    /// By expert: its matrices when it is kept in memory, `None` when it is
    /// read from the file when selected.
    resident: Vec<Option<StreamedExpert>>,
    layer: u32,
    cache: Arc<DiskCache>,
}

impl Streamed {
    /// Get the experts in `wanted` (as one pool job over expert and matrix:
    /// from the cache, or read from the file), into a table indexed by
    /// expert number that is `None` for the rest.
    ///
    /// The job blocks only on the cache's single-flight wait, which ends
    /// when another thread's plain file read does (see `cache.rs`).
    fn read(&self, wanted: &[usize]) -> Result<Vec<Option<StreamedExpert>>> {
        type Part = std::result::Result<Arc<ChunkedMat>, String>;
        let parts: Vec<OnceLock<Part>> = (0..wanted.len() * 3).map(|_| OnceLock::new()).collect();
        run_job(parts.len(), |i| {
            let r = match (self.stacks.get(i % 3), wanted.get(i / 3)) {
                (Some(stack), Some(&e)) => {
                    let key = Key {
                        layer: self.layer,
                        stack: (i % 3) as u8,
                        expert: u32::try_from(e).unwrap_or(u32::MAX),
                    };
                    self.cache
                        .get_or_load(key, stack.expert_bytes(), || stack.read_expert(e))
                }
                _ => Err("an expert read was out of range".to_string()),
            };
            if let Some(part) = parts.get(i) {
                let _ = part.set(r);
            }
        });
        let mut table: Vec<Option<StreamedExpert>> = (0..self.n_expert).map(|_| None).collect();
        let mut parts = parts.into_iter();
        for &e in wanted {
            let mut next = || -> Result<Arc<ChunkedMat>> {
                parts
                    .next()
                    .and_then(|p| p.into_inner())
                    .ok_or_else(|| candle_core::Error::msg("an expert read did not run"))?
                    .map_err(candle_core::Error::msg)
            };
            let triple = (next()?, next()?, next()?);
            if let Some(slot) = table.get_mut(e) {
                *slot = Some(triple);
            }
        }
        Ok(table)
    }
}

/// The three matrices of an expert read from disk, shared with the cache.
type StreamedExpert = (Arc<ChunkedMat>, Arc<ChunkedMat>, Arc<ChunkedMat>);

/// Above this many rows a fused-MoE call uses the kernel made for prefill;
/// up to it, the per-row kernel (see `Weights::forward_batch`). Measured on a
/// V100, the prefill kernel (it dequantizes whole experts) was ~2.8x slower
/// than the per-row one at 33 to 37 rows, so the default is well above that.
/// `AIE_CANDLE_FUSED_MOE_PREFILL_ROWS=<n>` overrides it, to find the
/// crossover on a given GPU (`32` was the earlier default).
pub(crate) fn fused_moe_prefill_rows() -> usize {
    static ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| {
        std::env::var("AIE_CANDLE_FUSED_MOE_PREFILL_ROWS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(DEFAULT_FUSED_MOE_PREFILL_ROWS)
    })
}

const DEFAULT_FUSED_MOE_PREFILL_ROWS: usize = 128;

/// The hot experts of one layer on one GPU (phase 4e): the matrices of the
/// chosen experts stacked as `(slots, rows, cols)` for gate, up and down,
/// built once when loading and never written again, and the table from
/// expert number to slot.
///
/// The router and the choice of experts stay on the host
/// ([`Moe::forward`]); this only runs the (token, slot, weight) pairs it is
/// handed. The kernel is candle's `moe_gemm_gguf`, called on the compact
/// stack with the slot numbers in place of expert numbers, as if each pair
/// were its own token (`topk = 1`) so that a token with some experts here
/// and some elsewhere needs no padding. On a device that is not a CUDA one
/// (the CPU standing in for a GPU in tests) a plain loop computes the same
/// thing from the same tensors.
pub(crate) struct GpuStack {
    device: Device,
    /// By expert number: its slot, or -1 when it is not on this device.
    lookup: Vec<i32>,
    /// Gate, up and down, each `(slots, rows, cols)` on `device`.
    stacks: [Arc<QTensor>; 3],
}

impl GpuStack {
    /// `ids` are the experts whose matrices fill the slots in order (slot
    /// `i` is expert `ids[i]`), out of `n_expert`; `stacks` are gate, up and
    /// down, each with `ids.len()` slots, on `device`.
    pub(crate) fn new(
        device: Device,
        n_expert: usize,
        ids: &[usize],
        stacks: [QTensor; 3],
    ) -> Result<GpuStack> {
        let mut lookup = vec![-1i32; n_expert];
        for (slot, &e) in ids.iter().enumerate() {
            match lookup.get_mut(e) {
                Some(l) if *l < 0 => *l = slot as i32,
                Some(_) => candle_core::bail!("expert {e} is on a GPU twice"),
                None => candle_core::bail!("expert {e} is on a GPU but the layer has {n_expert}"),
            }
        }
        for s in &stacks {
            if s.shape().dims3()?.0 != ids.len() {
                candle_core::bail!("a GPU expert stack does not have {} slots", ids.len());
            }
        }
        Ok(GpuStack {
            device,
            lookup,
            stacks: stacks.map(Arc::new),
        })
    }

    /// The slot of expert `e` on this device.
    pub(crate) fn slot(&self, e: usize) -> Option<u32> {
        self.lookup.get(e).and_then(|s| u32::try_from(*s).ok())
    }

    /// Run `pairs` = (token, slot, weight) on the device, for the host
    /// activations `x` `(n_tokens, n_embd)`. Returns the weighted sum per
    /// token, `(n_tokens, n_embd)`, still on the device: the work is queued
    /// but not waited for.
    pub(crate) fn run(
        &self,
        x: &Tensor,
        pairs: &[(u32, u32, f32)],
        prefill: bool,
        act: Activation,
    ) -> Result<Tensor> {
        let (n_tokens, n_embd) = x.dims2()?;
        let n = pairs.len();
        let dev = &self.device;
        let tokens = Tensor::from_vec(pairs.iter().map(|p| p.0).collect::<Vec<_>>(), n, dev)?;
        let slots = Tensor::from_vec(pairs.iter().map(|p| p.1).collect::<Vec<_>>(), n, dev)?;
        let weights = Tensor::from_vec(pairs.iter().map(|p| p.2).collect::<Vec<_>>(), (n, 1), dev)?;
        // one row per pair, grouped by slot (the kernel's expert order)
        let rows = x.to_device(dev)?.index_select(&tokens, 0)?;
        let (slot_ids, pair_ids) = slots.sort_last_dim(true)?;
        let [gate, up, down] = &self.stacks;
        let g = grouped_matmul(gate, &rows, None, &pair_ids, &slot_ids, prefill)?;
        let u = grouped_matmul(up, &rows, None, &pair_ids, &slot_ids, prefill)?;
        let hidden = (ops::activate(&g, act)? * u)?;
        let y = grouped_matmul(down, &hidden, Some(&weights), &pair_ids, &slot_ids, prefill)?;
        Tensor::zeros((n_tokens, n_embd), DType::F32, dev)?.index_add(&tokens, &y, 0)
    }
}

/// `out[r] = (input[r] * stack[slot]^T) * weight[r]` for every row `r` named
/// in `pair_ids`, where `slot_ids[i]` is the slot of row `pair_ids[i]`
/// (sorted by slot), `(rows, stack rows)`; the weight is left out when
/// `weights` is `None`. On CUDA this is candle's fused kernel.
fn grouped_matmul(
    stack: &QTensor,
    input: &Tensor,
    weights: Option<&Tensor>,
    pair_ids: &Tensor,
    slot_ids: &Tensor,
    prefill: bool,
) -> Result<Tensor> {
    if input.device().is_cuda() {
        let w = weights.cloned();
        // the kernel's prefill path takes F16 (a V100 has no BF16)
        return candle_nn::moe::moe_gemm_gguf(
            input,
            stack,
            &w,
            pair_ids,
            slot_ids,
            1,
            prefill,
            DType::F16,
        );
    }
    let (n, cols) = input.dims2()?;
    let (n_slots, rows, _) = stack.shape().dims3()?;
    let data = stack.data()?;
    let size = data.len() / n_slots.max(1);
    let x: Vec<f32> = input.flatten_all()?.to_vec1()?;
    let w: Option<Vec<f32>> = weights.map(|w| w.flatten_all()?.to_vec1()).transpose()?;
    let (pair_ids, slot_ids): (Vec<u32>, Vec<u32>) = (pair_ids.to_vec1()?, slot_ids.to_vec1()?);
    let mut out = vec![0f32; n * rows];
    let mut i = 0;
    while i < slot_ids.len() {
        let slot = slot_ids[i] as usize;
        let end = slot_ids[i..]
            .iter()
            .position(|s| *s as usize != slot)
            .map_or(slot_ids.len(), |p| i + p);
        if slot >= n_slots {
            candle_core::bail!("slot {slot} of a stack of {n_slots}");
        }
        let bytes = &data[slot * size..(slot + 1) * size];
        let q = qtensor_from_ggml(stack.dtype(), bytes, vec![rows, cols], &Device::Cpu)?;
        let m = QMatMul::from_qtensor(q)?;
        let picked = &pair_ids[i..end];
        let gathered: Vec<f32> = picked
            .iter()
            .flat_map(|&r| {
                x[r as usize * cols..(r as usize + 1) * cols]
                    .iter()
                    .copied()
            })
            .collect();
        let xe = Tensor::from_vec(gathered, (picked.len(), cols), &Device::Cpu)?;
        let y: Vec<Vec<f32>> = m.forward(&xe)?.to_vec2()?;
        for (&r, y) in picked.iter().zip(y) {
            let scale = w.as_ref().map_or(1.0, |w| w[r as usize]);
            let dst = &mut out[r as usize * rows..(r as usize + 1) * rows];
            for (d, v) in dst.iter_mut().zip(y) {
                *d = v * scale;
            }
        }
        i = end;
    }
    Tensor::from_vec(out, (n, rows), input.device())
}

/// The experts of one layer, as a plain loop: each expert that got tokens
/// runs three `QMatMul`s on just those tokens. `routed[e]` holds the tokens
/// sent to expert `e` and their weights.
fn run_per_expert(
    experts: &[(QMatMul, QMatMul, QMatMul)],
    routed: Vec<(Vec<usize>, Vec<f32>)>,
    x: &Tensor,
    act: Activation,
) -> Result<Tensor> {
    let (n, n_embd) = x.dims2()?;
    let mut out = Tensor::zeros((n, n_embd), DType::F32, x.device())?;
    for (e, (tokens, weights)) in routed.into_iter().enumerate() {
        if tokens.is_empty() {
            continue;
        }
        let m = tokens.len();
        let tokens: Vec<u32> = tokens.into_iter().map(|t| t as u32).collect();
        let idx = Tensor::from_vec(tokens, m, x.device())?;
        let w = Tensor::from_vec(weights, (m, 1), x.device())?;
        let xe = x.index_select(&idx, 0)?;
        let (gate, up, down) = &experts[e];
        let hidden = (ops::activate(&gate.forward(&xe)?, act)? * up.forward(&xe)?)?;
        let y = down.forward(&hidden)?.broadcast_mul(&w)?;
        out = out.index_add(&idx, &y, 0)?;
    }
    Ok(out)
}

/// The matrices of one kind (gate, up or down) of every expert of a layer,
/// handed from the loader to [`Moe::new`].
pub struct ExpertSet(Sets);

enum Sets {
    Chunked(Vec<ChunkedMat>),
    Plain(Vec<QMatMul>),
}

/// Cut the experts out of a stacked `(experts, rows, cols)` tensor, which is
/// dropped when this returns.
///
/// In [`MoeMode::OneJob`] the chunks hold their own copy of the weights, so a
/// stack kept next to them would double the memory of the experts (tens of
/// GB on a real model). Callers pass the stack by value and load the next one
/// only afterwards. [`MoeMode::PerExpert`] builds no chunks, only one
/// `QMatMul` per expert.
pub fn split_experts(stack: QTensor, mode: MoeMode, device: &Device) -> Result<ExpertSet> {
    match mode {
        MoeMode::OneJob => Ok(ExpertSet(Sets::Chunked(ChunkedMat::from_stack(
            stack,
            chunk_weights(),
        )?))),
        MoeMode::PerExpert => {
            let (n, rows, cols) = stack.shape().dims3()?;
            let data = stack.data()?;
            let size = data.len() / n;
            let one = |e: usize| {
                let bytes = &data[e * size..(e + 1) * size];
                let q = qtensor_from_ggml(stack.dtype(), bytes, vec![rows, cols], device)?;
                QMatMul::from_qtensor(q)
            };
            Ok(ExpertSet(Sets::Plain(
                (0..n).map(one).collect::<Result<_>>()?,
            )))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops;
    use candle_core::quantized::QMatMul;
    use candle_core::{DType, Device};
    use std::sync::Arc;

    /// Timing of one Qwen3-30B-A3B-shaped layer (128 experts, 8 used,
    /// 2048 -> 768 -> 2048), CPU only. Run with
    /// `cargo test -p aie-candle --release -- --ignored --nocapture shape_bench`.
    #[test]
    #[ignore]
    fn shape_bench() {
        let (n_embd, inter, n_expert, n_used) = (2048, 768, 128, 8);
        let down_dtype = match std::env::var("BENCH_DOWN").as_deref() {
            Ok("q4k") => GgmlDType::Q4K,
            _ => GgmlDType::Q6K,
        };
        let distinct = 8;
        let chunk_w: usize = std::env::var("BENCH_CHUNK")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(chunk_weights);
        let g: Vec<QTensor> = (0..distinct)
            .map(|i| matrix(GgmlDType::Q4K, inter, n_embd, i))
            .collect();
        let d: Vec<QTensor> = (0..distinct)
            .map(|i| matrix(down_dtype, n_embd, inter, 100 + i))
            .collect();
        let experts: Vec<Expert> = (0..n_expert)
            .map(|e| {
                let i = e % distinct as usize;
                let mk = |q: &QTensor, r, c| {
                    ChunkedMat::new(q.dtype(), &q.data().unwrap(), r, c, chunk_w)
                };
                (
                    mk(&g[i], inter, n_embd),
                    mk(&g[(i + 1) % distinct as usize], inter, n_embd),
                    mk(&d[i], n_embd, inter),
                )
            })
            .collect();
        for &n_tokens in &[1usize, 8, 64] {
            let x = noise(n_tokens * n_embd, 5);
            let mk_routed = || {
                let mut routed: Vec<(Vec<usize>, Vec<f32>)> = vec![(vec![], vec![]); n_expert];
                let mut s = 12345u32;
                for t in 0..n_tokens {
                    let mut chosen = vec![];
                    while chosen.len() < n_used {
                        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        let e = (s >> 8) as usize % n_expert;
                        if !chosen.contains(&e) {
                            chosen.push(e);
                            routed[e].0.push(t);
                            routed[e].1.push(1.0 / n_used as f32);
                        }
                    }
                }
                routed
            };
            let run = || run_chunked(&experts, mk_routed(), &x, n_embd, Activation::Silu);
            run();
            let reps = if n_tokens <= 8 { 20 } else { 4 };
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                std::hint::black_box(run());
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
            println!(
                "shape_bench n_tokens={n_tokens}: {ms:.2} ms/layer, {:.1} tok/s MoE-only x48 layers",
                n_tokens as f64 / (ms * 48.0 / 1e3)
            );
        }
    }

    #[test]
    fn top_experts_best_first_and_normalized() {
        let top = top_experts(&[0.1, 0.5, 0.3, 0.1], 2);
        assert_eq!(top.iter().map(|t| t.0).collect::<Vec<_>>(), [1, 2]);
        assert!((top[0].1 - 0.5 / 0.8).abs() < 1e-6);
        assert!((top[1].1 - 0.3 / 0.8).abs() < 1e-6);
    }

    #[test]
    fn top_experts_ties_keep_the_lower_index() {
        let top = top_experts(&[0.2, 0.3, 0.3, 0.2], 3);
        assert_eq!(top.iter().map(|t| t.0).collect::<Vec<_>>(), [1, 2, 0]);
        let top = top_experts(&[0.25; 4], 2);
        assert_eq!(top.iter().map(|t| t.0).collect::<Vec<_>>(), [0, 1]);
    }

    #[test]
    fn top_experts_clamps_a_tiny_sum() {
        let top = top_experts(&[0.0, 0.0, 0.0], 2);
        assert_eq!(top.iter().map(|t| t.0).collect::<Vec<_>>(), [0, 1]);
        assert!(top.iter().all(|t| t.1 == 0.0));
        let top = top_experts(&[1e-5, 1e-5, 0.0], 2);
        assert!((top[0].1 - 1e-5 / MIN_TOP_SUM).abs() < 1e-6);
    }

    /// A small deterministic pseudo-random sequence in `-1..1`.
    fn noise(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / (1u32 << 23) as f32 - 1.0
            })
            .collect()
    }

    /// A random quantized `(rows, cols)` matrix.
    fn matrix(dtype: GgmlDType, rows: usize, cols: usize, seed: u32) -> QTensor {
        let t = Tensor::from_vec(noise(rows * cols, seed), (rows, cols), &Device::Cpu).unwrap();
        QTensor::quantize(&t, dtype).unwrap()
    }

    /// The chunked and the plain version of the same random matrix.
    fn both(dtype: GgmlDType, rows: usize, cols: usize, seed: u32) -> (ChunkedMat, QMatMul) {
        let q = matrix(dtype, rows, cols, seed);
        // tiny chunks: 4 rows of `cols` weights each
        let chunked = ChunkedMat::new(dtype, &q.data().unwrap(), rows, cols, 4 * cols);
        (chunked, QMatMul::from_arc(Arc::new(q)).unwrap())
    }

    fn check(dtype: GgmlDType, n_tokens: usize, tol: f32) {
        let (h, inter, n_expert) = (64, 32, 3);
        let act = Activation::Silu;
        let mut experts = vec![];
        let mut plain = vec![];
        for e in 0..n_expert as u32 {
            let (g, gm) = both(dtype, inter, h, 10 * e + 1);
            let (u, um) = both(dtype, inter, h, 10 * e + 2);
            let (d, dm) = both(dtype, h, inter, 10 * e + 3);
            assert!(g.chunks.len() > 1 && d.chunks.len() > 1, "several chunks");
            experts.push((g, u, d));
            plain.push((gm, um, dm));
        }
        let x = noise(n_tokens * h, 99);
        // every token goes to experts 0 and 2 (or to 1 alone), other weights
        let mut routed = vec![(vec![], vec![]); n_expert];
        for t in 0..n_tokens {
            if t % 2 == 0 {
                routed[0].0.push(t);
                routed[0].1.push(0.7);
                routed[2].0.push(t);
                routed[2].1.push(0.3);
            } else {
                routed[1].0.push(t);
                routed[1].1.push(1.0);
            }
        }
        let got = run_chunked(&experts, routed.clone(), &x, h, act);

        // the same with one QMatMul per expert matrix
        let dev = Device::Cpu;
        let xt = Tensor::from_vec(x, (n_tokens, h), &dev).unwrap();
        let mut want = Tensor::zeros((n_tokens, h), DType::F32, &dev).unwrap();
        for (e, (tokens, weights)) in routed.into_iter().enumerate() {
            if tokens.is_empty() {
                continue;
            }
            let m = tokens.len();
            let idx =
                Tensor::from_vec(tokens.iter().map(|&t| t as u32).collect(), m, &dev).unwrap();
            let w = Tensor::from_vec(weights, (m, 1), &dev).unwrap();
            let xe = xt.index_select(&idx, 0).unwrap();
            let (g, u, d) = &plain[e];
            let hidden = (ops::activate(&g.forward(&xe).unwrap(), act).unwrap()
                * u.forward(&xe).unwrap())
            .unwrap();
            let y = d.forward(&hidden).unwrap().broadcast_mul(&w).unwrap();
            want = want.index_add(&idx, &y, 0).unwrap();
        }
        let want: Vec<f32> = want.flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(got.len(), want.len());
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() <= tol * scale, "{g} vs {w} (scale {scale})");
        }
    }

    #[test]
    fn chunked_q8_0_matches_plain_one_token() {
        check(GgmlDType::Q8_0, 1, 2e-2);
    }

    #[test]
    fn chunked_q8_0_matches_plain_several_tokens() {
        check(GgmlDType::Q8_0, 5, 2e-2);
    }

    #[test]
    fn chunked_f32_matches_plain_one_token() {
        check(GgmlDType::F32, 1, 1e-4);
    }

    #[test]
    fn chunked_f32_matches_plain_several_tokens() {
        check(GgmlDType::F32, 5, 1e-4);
    }

    /// A compact stack of experts 1 and 3 out of 4, run on pairs, gives what
    /// the chunked CPU path gives for those experts, and the lookup maps
    /// the others to nothing.
    #[test]
    fn gpu_stack_matches_the_cpu_path_for_its_experts() {
        for (dtype, tol) in [(GgmlDType::F32, 1e-4), (GgmlDType::Q8_0, 2e-2)] {
            let (h, inter, n_expert, n_tokens) = (64, 32, 4, 6);
            let act = Activation::Silu;
            let mats: Vec<[QTensor; 3]> = (0..n_expert as u32)
                .map(|e| {
                    [
                        matrix(dtype, inter, h, 10 * e + 1),
                        matrix(dtype, inter, h, 10 * e + 2),
                        matrix(dtype, h, inter, 10 * e + 3),
                    ]
                })
                .collect();
            let ids = [1usize, 3];
            let stack = |k: usize, rows: usize, cols: usize| {
                let bytes: Vec<u8> = ids
                    .iter()
                    .flat_map(|&e| mats[e][k].data().unwrap().to_vec())
                    .collect();
                qtensor_from_ggml(dtype, &bytes, vec![ids.len(), rows, cols], &Device::Cpu).unwrap()
            };
            let gpu = GpuStack::new(
                Device::Cpu,
                n_expert,
                &ids,
                [stack(0, inter, h), stack(1, inter, h), stack(2, h, inter)],
            )
            .unwrap();
            assert_eq!(
                (0..n_expert).map(|e| gpu.slot(e)).collect::<Vec<_>>(),
                [None, Some(0), None, Some(1)]
            );
            let x = noise(n_tokens * h, 7);
            // token t picks expert 3 (weight .6) and, on odd tokens, 1 (.4)
            let mut pairs = vec![];
            let mut routed = vec![(vec![], vec![]); n_expert];
            for t in 0..n_tokens {
                pairs.push((t as u32, 1, 0.6));
                routed[3].0.push(t);
                routed[3].1.push(0.6);
                if t % 2 == 1 {
                    pairs.push((t as u32, 0, 0.4));
                    routed[1].0.push(t);
                    routed[1].1.push(0.4);
                }
            }
            // an order that is not grouped by slot
            pairs.reverse();
            let xt = Tensor::from_vec(x.clone(), (n_tokens, h), &Device::Cpu).unwrap();
            let got: Vec<f32> = gpu
                .run(&xt, &pairs, false, act)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap();
            let experts: Vec<Expert> = mats
                .iter()
                .map(|[g, u, d]| {
                    let cm =
                        |q: &QTensor, r, c| ChunkedMat::new(dtype, &q.data().unwrap(), r, c, 4 * c);
                    (cm(g, inter, h), cm(u, inter, h), cm(d, h, inter))
                })
                .collect();
            let want = run_chunked(&experts, routed, &x, h, act);
            let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            assert_eq!(got.len(), want.len());
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() <= tol * scale, "{dtype:?}: {g} vs {w}");
            }
        }
    }

    #[test]
    fn gpu_stack_refuses_a_bad_expert_list() {
        let two = |n: usize| {
            let bytes = vec![0u8; n * 4 * 8 * 4];
            qtensor_from_ggml(GgmlDType::F32, &bytes, vec![n, 4, 8], &Device::Cpu).unwrap()
        };
        let stacks = || [two(2), two(2), two(2)];
        assert!(GpuStack::new(Device::Cpu, 4, &[1, 1], stacks()).is_err());
        assert!(GpuStack::new(Device::Cpu, 4, &[1, 4], stacks()).is_err());
        assert!(GpuStack::new(Device::Cpu, 4, &[1], stacks()).is_err());
        assert!(GpuStack::new(Device::Cpu, 4, &[1, 2], stacks()).is_ok());
    }

    #[test]
    fn chunk_rows_is_a_multiple_of_four() {
        let q = matrix(GgmlDType::F32, 10, 32, 5);
        let m = ChunkedMat::new(GgmlDType::F32, &q.data().unwrap(), 10, 32, 100);
        assert_eq!(m.chunk_rows, 4);
        assert_eq!(m.chunks.len(), 3);
        assert_eq!(m.range(2), (8, 10));
    }

    /// Every chunk of a matrix, including a short last one, gives the same
    /// numbers as the whole matrix, for block types with wide blocks.
    #[test]
    fn chunks_match_the_whole_matrix_for_every_block_size() {
        for (dtype, cols) in [
            (GgmlDType::Q4_0, 64),
            (GgmlDType::Q5_0, 64),
            (GgmlDType::Q8_0, 64),
            (GgmlDType::Q4K, 256),
            (GgmlDType::Q5K, 512),
            (GgmlDType::Q6K, 256),
        ] {
            for (rows, n_tokens) in [(10, 1), (10, 3), (13, 2), (3, 1)] {
                let q = matrix(dtype, rows, cols, 7);
                let whole = QMatMul::from_arc(Arc::new(matrix(dtype, rows, cols, 7))).unwrap();
                let m = ChunkedMat::new(dtype, &q.data().unwrap(), rows, cols, 4 * cols);
                let x = noise(n_tokens * cols, 3);
                let xt = Tensor::from_vec(x.clone(), (n_tokens, cols), &Device::Cpu).unwrap();
                let want: Vec<f32> = whole
                    .forward(&xt)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1()
                    .unwrap();
                let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
                for c in 0..m.chunks.len() {
                    let (r0, r1) = m.range(c);
                    let got = m.matmul_chunk(c, n_tokens, &x);
                    for t in 0..n_tokens {
                        for r in r0..r1 {
                            let (g, w) = (got[t * (r1 - r0) + r - r0], want[t * rows + r]);
                            assert!(
                                (g - w).abs() <= 1e-3 * scale,
                                "{dtype:?} rows {rows} tokens {n_tokens} chunk {c}: {g} vs {w}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Bytes that count what is read from them, and fail past their end.
    struct Counting {
        bytes: Vec<u8>,
        read: AtomicUsize,
        reads: AtomicUsize,
    }

    impl ReadAt for Counting {
        fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
            let (o, n) = (offset as usize, buf.len());
            let Some(src) = self.bytes.get(o..o + n) else {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            };
            buf.copy_from_slice(src);
            self.read.fetch_add(n, Ordering::Relaxed);
            self.reads.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
    }

    /// A random `(n_expert, rows, cols)` stack, quantized.
    fn stack(dtype: GgmlDType, n: usize, rows: usize, cols: usize, seed: u32) -> QTensor {
        let t =
            Tensor::from_vec(noise(n * rows * cols, seed), (n, rows, cols), &Device::Cpu).unwrap();
        QTensor::quantize(&t, dtype).unwrap()
    }

    fn source(q: &QTensor, pad: u64, trim: usize) -> (StackSource, Arc<Counting>) {
        let (n, rows, cols) = q.shape().dims3().unwrap();
        let mut bytes = vec![0xAB; pad as usize];
        bytes.extend_from_slice(&q.data().unwrap());
        bytes.truncate(bytes.len() - trim);
        let c = Arc::new(Counting {
            bytes,
            read: AtomicUsize::new(0),
            reads: AtomicUsize::new(0),
        });
        let s = StackSource {
            source: c.clone(),
            label: "test.gguf: stack".into(),
            offset: pad,
            dtype: q.dtype(),
            n_expert: n,
            rows,
            cols,
        };
        (s, c)
    }

    /// Experts read from a source give the same output as resident experts,
    /// and only the selected experts' bytes are read.
    #[test]
    fn streamed_experts_match_resident_and_read_only_the_selected() {
        let (h, inter, n_expert) = (64, 32, 6);
        let dtype = GgmlDType::Q8_0;
        let gate = stack(dtype, n_expert, inter, h, 1);
        let up = stack(dtype, n_expert, inter, h, 2);
        let down = stack(dtype, n_expert, h, inter, 3);
        let router = Tensor::from_vec(noise(n_expert * h, 4), (n_expert, h), &Device::Cpu).unwrap();
        let (sg, cg) = source(&gate, 17, 0);
        let (su, cu) = source(&up, 5, 0);
        let (sd, cd) = source(&down, 0, 0);
        let per_expert = sg.expert_bytes() + su.expert_bytes() + sd.expert_bytes();
        let streamed = Moe::new_streamed(
            router.clone(),
            sg,
            su,
            sd,
            2,
            0,
            Arc::new(DiskCache::new(0)),
        )
        .unwrap();
        let resident = Moe::new(
            router,
            split_experts(gate, MoeMode::OneJob, &Device::Cpu).unwrap(),
            split_experts(up, MoeMode::OneJob, &Device::Cpu).unwrap(),
            split_experts(down, MoeMode::OneJob, &Device::Cpu).unwrap(),
            2,
        )
        .unwrap();
        for n_tokens in [1usize, 5] {
            let x = Tensor::from_vec(noise(n_tokens * h, 9), (n_tokens, h), &Device::Cpu).unwrap();
            let want: Vec<f32> = resident
                .forward(&x, Activation::Silu)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap();
            for c in [&cg, &cu, &cd] {
                c.read.store(0, Ordering::Relaxed);
                c.reads.store(0, Ordering::Relaxed);
            }
            let got: Vec<f32> = streamed
                .forward(&x, Activation::Silu)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap();
            assert_eq!(got, want, "{n_tokens} tokens");
            let read: usize = [&cg, &cu, &cd]
                .iter()
                .map(|c| c.read.load(Ordering::Relaxed))
                .sum();
            let reads = cg.reads.load(Ordering::Relaxed);
            // every selected expert once per matrix, and no more
            assert_eq!(read as u64, reads as u64 * per_expert, "{n_tokens} tokens");
            if n_tokens == 1 {
                assert_eq!(reads, 2, "one token selects two experts");
            }
            assert!((2..=n_expert).contains(&reads));
        }
    }

    /// With a cache, a repeated step reads nothing, whatever the budget the
    /// output is the same, and the counters say what happened.
    #[test]
    fn the_cache_serves_repeated_steps_and_never_changes_the_output() {
        let (h, inter, n_expert) = (64, 32, 6);
        let dtype = GgmlDType::Q8_0;
        let gate = stack(dtype, n_expert, inter, h, 1);
        let up = stack(dtype, n_expert, inter, h, 2);
        let down = stack(dtype, n_expert, h, inter, 3);
        let router = Tensor::from_vec(noise(n_expert * h, 4), (n_expert, h), &Device::Cpu).unwrap();
        let x = Tensor::from_vec(noise(5 * h, 9), (5, h), &Device::Cpu).unwrap();
        let run = |m: &Moe| -> Vec<f32> {
            m.forward(&x, Activation::Silu)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap()
        };
        let mut want = None;
        // none, a few experts, all of them
        for budget in [0u64, 3 * 2176, 1 << 20] {
            let (sg, cg) = source(&gate, 0, 0);
            let (su, _) = source(&up, 0, 0);
            let (sd, _) = source(&down, 0, 0);
            let cache = Arc::new(DiskCache::new(budget));
            let m = Moe::new_streamed(router.clone(), sg, su, sd, 2, 0, cache.clone()).unwrap();
            let first = run(&m);
            let read_once = cg.read.load(Ordering::Relaxed);
            let second = run(&m);
            assert_eq!(first, second, "budget {budget}");
            assert_eq!(*want.get_or_insert(first.clone()), first, "budget {budget}");
            let st = cache.stats();
            assert!(st.resident_bytes <= budget);
            let read_twice = cg.read.load(Ordering::Relaxed);
            match budget {
                0 => {
                    assert_eq!((st.hits, read_twice), (0, 2 * read_once));
                }
                1_048_576 => {
                    assert_eq!(read_twice, read_once, "the second step is all hits");
                    assert_eq!(st.hits, st.misses);
                    assert_eq!(st.evictions, 0);
                }
                _ => assert!(st.evictions > 0),
            }
        }
    }

    #[test]
    fn a_short_read_is_an_error_naming_the_stack() {
        let (h, inter, n_expert) = (64, 32, 4);
        let gate = stack(GgmlDType::Q8_0, n_expert, inter, h, 1);
        let up = stack(GgmlDType::Q8_0, n_expert, inter, h, 2);
        let down = stack(GgmlDType::Q8_0, n_expert, h, inter, 3);
        let router = Tensor::from_vec(noise(n_expert * h, 4), (n_expert, h), &Device::Cpu).unwrap();
        let (sg, _) = source(&gate, 0, 0);
        let (su, _) = source(&up, 0, 0);
        // the file ends in the middle of the last expert of `down`
        let (sd, _) = source(&down, 0, 10);
        // every expert is selected by one of 8 tokens, whatever the router
        let m = Moe::new_streamed(router, sg, su, sd, n_expert, 0, Arc::new(DiskCache::new(0)))
            .unwrap();
        let x = Tensor::from_vec(noise(8 * h, 9), (8, h), &Device::Cpu).unwrap();
        let e = m.forward(&x, Activation::Silu).unwrap_err().to_string();
        assert!(
            e.contains("test.gguf: stack") && e.contains("expert 3"),
            "{e}"
        );
    }

    #[test]
    fn run_job_runs_each_item_once() {
        let n = 1000;
        let counts: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
        run_job(n, |i| {
            counts[i].fetch_add(1, Ordering::Relaxed);
        });
        assert!(counts.iter().all(|c| c.load(Ordering::Relaxed) == 1));
        run_job(0, |_| panic!("no items"));
    }

    /// Several threads running jobs (with candle matmuls inside) at once.
    #[test]
    fn run_job_from_several_threads() {
        let (rows, cols) = (16, 64);
        let q = matrix(GgmlDType::Q8_0, rows, cols, 1);
        let m = ChunkedMat::new(GgmlDType::Q8_0, &q.data().unwrap(), rows, cols, 4 * cols);
        let x = noise(cols, 2);
        let want = (0..m.chunks.len())
            .flat_map(|c| m.matmul_chunk(c, 1, &x))
            .collect::<Vec<_>>();
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..50 {
                        let parts: Vec<OnceLock<Vec<f32>>> =
                            (0..m.chunks.len()).map(|_| OnceLock::new()).collect();
                        run_job(parts.len(), |i| {
                            parts[i].set(m.matmul_chunk(i, 1, &x)).unwrap();
                        });
                        let got: Vec<f32> = parts
                            .iter()
                            .flat_map(|p| p.get().unwrap().clone())
                            .collect();
                        assert_eq!(got, want);
                    }
                });
            }
        });
    }
}
