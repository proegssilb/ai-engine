//! candle-transformers 0.11.1's `models/quantized_qwen3_moe.rs` (MIT or
//! Apache-2.0, as candle), copied for the spike with one change: its MoE
//! layer (`FusedMoeGGUF`) runs only on CUDA, so on the CPU this one runs
//! each selected expert as its own quantized matmul ([`CpuMoe`]).

use candle_core::quantized::{QuantizedType, ggml_file::qtensor_from_ggml, gguf_file};
use candle_core::{DType, Device, Result, Tensor};
use candle_nn::Linear;
use candle_nn::kv_cache::KvCache;
use candle_nn::{Embedding, Module};
use candle_transformers::fused_moe::{FusedMoeGGUF, MoeCfg};
use candle_transformers::models::quantized_qwen3::{Gguf, RotaryEmbedding};
use candle_transformers::models::with_tracing::QMatMul;
use candle_transformers::quantized_nn::RmsNorm;
use candle_transformers::utils::repeat_kv;
use std::borrow::Cow;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
#[derive(Debug, Clone)]
struct Mlp {
    feed_forward_w1: QMatMul,
    feed_forward_w2: QMatMul,
    feed_forward_w3: QMatMul,
}

impl Module for Mlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let w1 = qmm(&self.feed_forward_w1, xs)?;
        let w3 = qmm(&self.feed_forward_w3, xs)?;
        qmm(&self.feed_forward_w2, &(candle_nn::ops::silu(&w1)? * w3)?)
    }
}

enum MoeOrMlp {
    FusedMoe(FusedMoeGGUF),
    CpuMoe(CpuMoe),
    Mlp(Mlp),
}

impl MoeOrMlp {
    fn forward(&self, xs: &Tensor, is_prefill: bool) -> Result<Tensor> {
        match self {
            Self::Mlp(m) => m.forward(xs),
            Self::FusedMoe(m) => m.forward(xs, is_prefill),
            Self::CpuMoe(m) => m.forward(xs),
        }
    }
}


/// How the expert weights are held (`AIE_SPIKE_MOE=old` picks `Old`).
enum Experts {
    /// (gate, up, down) per expert as `QMatMul`s: one candle matmul dispatch
    /// (and so one `BarrierPool` round trip) per expert per matrix.
    Old(Vec<(QMatMul, QMatMul, QMatMul)>),
    /// Row-chunked typed blocks, run as one pool job per layer step.
    Chunked(Vec<(ChunkedMat, ChunkedMat, ChunkedMat)>),
}

/// Pool-dispatch counters (decode tokens only, see `GGUFQWenMoE::forward`):
/// one `run_job` is one `BarrierPool` job; one `QMatMul` call at one row is
/// one job inside candle (`execute_static` / `execute_chunked`).
static JOBS: AtomicUsize = AtomicUsize::new(0);
static QMM: AtomicUsize = AtomicUsize::new(0);
static DEC_JOBS: AtomicUsize = AtomicUsize::new(0);
static DEC_QMM: AtomicUsize = AtomicUsize::new(0);
static DEC_TOKENS: AtomicUsize = AtomicUsize::new(0);

/// "pool jobs per decode token: ..." over all decode tokens so far.
pub fn dispatch_report() -> String {
    let n = DEC_TOKENS.load(Ordering::Relaxed).max(1) as f64;
    let (j, q) = (
        DEC_JOBS.load(Ordering::Relaxed) as f64 / n,
        DEC_QMM.load(Ordering::Relaxed) as f64 / n,
    );
    format!(
        "pool jobs per decode token: {:.1} = {j:.1} own (run_job) + {q:.1} candle QMatMul calls",
        j + q
    )
}

/// A `QMatMul` forward, counted.
fn qmm(m: &QMatMul, x: &Tensor) -> Result<Tensor> {
    QMM.fetch_add(1, Ordering::Relaxed);
    m.forward(x)
}

/// One expert matrix `(rows, cols)` cut into runs of rows, each its own
/// typed block vector (candle builds those from raw bytes, so no unsafe here).
struct ChunkedMat {
    chunks: Vec<Box<dyn QuantizedType>>,
    chunk_rows: usize,
    rows: usize,
}

impl ChunkedMat {
    /// Work item `c` covers rows `[c * chunk_rows, min(rows, ..))`.
    fn range(&self, c: usize) -> (usize, usize) {
        let r0 = c * self.chunk_rows;
        (r0, (r0 + self.chunk_rows).min(self.rows))
    }
}

/// Expert `e` of a stacked tensor as a [`ChunkedMat`]. Chunks hold about
/// 128K weights, so one item is a few microseconds of dot products while the
/// per-item quantization of the activation stays a small share.
fn expert_chunks(t: &candle_core::quantized::QTensor, e: usize) -> Result<ChunkedMat> {
    let (n, rows, cols) = t.shape().dims3()?;
    let data = t.data()?;
    let size = data.len() / n;
    Ok(chunked(t.dtype(), &data[e * size..(e + 1) * size], rows, cols, 131072))
}

/// A `(rows, cols)` matrix as row chunks of about `chunk_weights` weights.
fn chunked(
    dtype: candle_core::quantized::GgmlDType,
    bytes: &[u8],
    rows: usize,
    cols: usize,
    chunk_weights: usize,
) -> ChunkedMat {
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
    }
}

/// Several matrices that share their input row (q, k, v), one pool job.
fn gemv_job(mats: &[&ChunkedMat], x: &[f32]) -> Vec<Vec<f32>> {
    let starts: Vec<usize> = mats
        .iter()
        .scan(0, |acc, m| {
            let s = *acc;
            *acc += m.chunks.len();
            Some(s)
        })
        .collect();
    let total: usize = mats.iter().map(|m| m.chunks.len()).sum();
    let parts: Vec<OnceLock<Vec<f32>>> = (0..total).map(|_| OnceLock::new()).collect();
    run_job(total, |i| {
        let mi = starts.iter().rposition(|&s| s <= i).unwrap_or(0);
        let c = i - starts[mi];
        let m = mats[mi];
        let (r0, r1) = m.range(c);
        let mut out = vec![0f32; r1 - r0];
        m.chunks[c]
            .matmul_t((1, x.len(), r1 - r0), x, &mut out)
            .expect("gemv chunk");
        let _ = parts[i].set(out);
    });
    mats.iter()
        .enumerate()
        .map(|(mi, m)| {
            let mut v = Vec::with_capacity(m.rows);
            for c in 0..m.chunks.len() {
                v.extend_from_slice(parts[starts[mi] + c].get().expect("chunk"));
            }
            v
        })
        .collect()
}

/// Run `f(0..n_items)` once each, spread over candle's `BarrierPool` workers
/// as ONE job. The pool's calling thread sits out: it cannot call candle's
/// matmuls from inside the job (they would take the pool's call lock again),
/// while on a worker thread they run inline, single-threaded.
fn run_job<F: Fn(usize) + Sync>(n_items: usize, f: F) {
    JOBS.fetch_add(1, Ordering::Relaxed);
    let cursor = AtomicUsize::new(0);
    candle_core::utils::barrier_pool().execute(|_| {
        let worker = std::thread::current()
            .name()
            .is_some_and(|n| n.starts_with("candle-bp-"));
        if !worker {
            return;
        }
        loop {
            let i = cursor.fetch_add(1, Ordering::Relaxed);
            if i >= n_items {
                break;
            }
            f(i);
        }
    });
    // a pool without workers ran nothing above
    loop {
        let i = cursor.fetch_add(1, Ordering::Relaxed);
        if i >= n_items {
            break;
        }
        f(i);
    }
}

/// An expert that got tokens in this layer.
struct Active {
    e: usize,
    tokens: Vec<usize>,
    weights: Vec<f32>,
    /// The tokens' activations, row-major `(tokens, hidden)`.
    xe: Vec<f32>,
}

/// A MoE layer for the CPU: route each token to its top experts (softmax,
/// then the top `top_k`, renormalized when `norm`), then run every expert
/// that got tokens on just those tokens, as three quantized matmuls.
pub struct CpuMoe {
    gate: Linear,
    /// The router matrix `(experts, hidden)` as plain floats, for one-token
    /// steps (a candle matmul of that size goes through rayon/gemm threads
    /// that compete with the spinning pool workers).
    gate_rows: Vec<f32>,
    experts: Experts,
    top_k: usize,
    norm: bool,
}

/// Expert `e` of a stacked `(experts, rows, cols)` quantized tensor, as a
/// matmul of its own (the bytes of one expert are contiguous).
fn expert(t: &candle_core::quantized::QTensor, e: usize, device: &Device) -> Result<QMatMul> {
    let (n, rows, cols) = t.shape().dims3()?;
    let data = t.data()?;
    let size = data.len() / n;
    let q = qtensor_from_ggml(
        t.dtype(),
        &data[e * size..(e + 1) * size],
        vec![rows, cols],
        device,
    )?;
    QMatMul::from_weights(Arc::new(q))
}

impl CpuMoe {
    /// Route: softmax, top `top_k`, renormalized when `norm`. Returns
    /// `(token, expert, weight)` per selection, grouped by expert.
    fn route(&self, x: &Tensor, n_experts: usize) -> Result<Vec<(Vec<usize>, Vec<f32>)>> {
        let probs: Vec<Vec<f32>> = if x.dim(0)? == 1 && !self.gate_rows.is_empty() {
            let xv: Vec<f32> = x.flatten_all()?.to_vec1()?;
            let mut p: Vec<f32> = self
                .gate_rows
                .chunks_exact(xv.len())
                .map(|row| {
                    let mut acc = [0f32; 8];
                    for (r, x) in row.chunks_exact(8).zip(xv.chunks_exact(8)) {
                        for i in 0..8 {
                            acc[i] += r[i] * x[i];
                        }
                    }
                    acc.iter().sum()
                })
                .collect();
            let max = p.iter().copied().fold(f32::MIN, f32::max);
            p.iter_mut().for_each(|v| *v = (*v - max).exp());
            let sum: f32 = p.iter().sum();
            p.iter_mut().for_each(|v| *v /= sum);
            vec![p]
        } else {
            candle_nn::ops::softmax_last_dim(&self.gate.forward(x)?)?.to_vec2()?
        };
        let mut routed: Vec<(Vec<usize>, Vec<f32>)> = vec![(vec![], vec![]); n_experts];
        for (t, p) in probs.iter().enumerate() {
            let mut order: Vec<usize> = (0..p.len()).collect();
            order.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
            let top = &order[..self.top_k];
            let sum: f32 = if self.norm {
                top.iter().map(|&e| p[e]).sum()
            } else {
                1.0
            };
            for &e in top {
                routed[e].0.push(t);
                routed[e].1.push(p[e] / sum);
            }
        }
        Ok(routed)
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, l, h) = xs.dims3()?;
        let dtype = xs.dtype();
        let x = xs.reshape((b * l, h))?.to_dtype(DType::F32)?;
        match &self.experts {
            Experts::Old(experts) => {
                let routed = self.route(&x, experts.len())?;
                let mut ys = Tensor::zeros((b * l, h), DType::F32, x.device())?;
                for (e, (tokens, weights)) in routed.into_iter().enumerate() {
                    if tokens.is_empty() {
                        continue;
                    }
                    let n = tokens.len();
                    let tokens: Vec<u32> = tokens.into_iter().map(|t| t as u32).collect();
                    let idx = Tensor::from_vec(tokens, n, x.device())?;
                    let w = Tensor::from_vec(weights, (n, 1), x.device())?;
                    let xe = x.index_select(&idx, 0)?;
                    let (g, u, d) = &experts[e];
                    let hidden = (candle_nn::ops::silu(&g.forward(&xe)?)? * u.forward(&xe)?)?;
                    let out = d.forward(&hidden)?.broadcast_mul(&w)?;
                    ys = ys.index_add(&idx, &out, 0)?;
                }
                ys.reshape((b, l, h))?.to_dtype(dtype)
            }
            Experts::Chunked(experts) => {
                let routed = self.route(&x, experts.len())?;
                let xv: Vec<f32> = x.flatten_all()?.to_vec1()?;
                let ys = Self::run_chunked(experts, routed, &xv, h);
                Tensor::from_vec(ys?, (b, l, h), x.device())?.to_dtype(dtype)
            }
        }
    }

    /// All selected experts of the layer as two pool jobs: (gate, up, SiLU*mul)
    /// over (expert, row chunk) items, then (down) over the same kind of
    /// items; the weighted sum is a plain loop in between and after.
    fn run_chunked(
        experts: &[(ChunkedMat, ChunkedMat, ChunkedMat)],
        routed: Vec<(Vec<usize>, Vec<f32>)>,
        xv: &[f32],
        h: usize,
    ) -> Result<Vec<f32>> {
        let n_tokens = xv.len() / h;
        let active: Vec<Active> = routed
            .into_iter()
            .enumerate()
            .filter(|(_, (t, _))| !t.is_empty())
            .map(|(e, (tokens, weights))| {
                let mut xe = Vec::with_capacity(tokens.len() * h);
                for &t in &tokens {
                    xe.extend_from_slice(&xv[t * h..(t + 1) * h]);
                }
                Active {
                    e,
                    tokens,
                    weights,
                    xe,
                }
            })
            .collect();

        // job 1: hidden = silu(gate x) * (up x), per (expert, row chunk)
        let n_gate = experts[0].0.chunks.len();
        let inter = experts[0].0.rows;
        let hidden_chunks: Vec<OnceLock<Vec<f32>>> =
            (0..active.len() * n_gate).map(|_| OnceLock::new()).collect();
        run_job(hidden_chunks.len(), |i| {
            let a = &active[i / n_gate];
            let c = i % n_gate;
            let (g, u, _) = &experts[a.e];
            let (r0, r1) = g.range(c);
            let n = a.tokens.len();
            let mut gv = vec![0f32; n * (r1 - r0)];
            let mut uv = vec![0f32; n * (r1 - r0)];
            let mkn = (n, h, r1 - r0);
            g.chunks[c].matmul_t(mkn, &a.xe, &mut gv).expect("gate matmul");
            u.chunks[c].matmul_t(mkn, &a.xe, &mut uv).expect("up matmul");
            for (g, u) in gv.iter_mut().zip(&uv) {
                *g = *g / (1.0 + (-*g).exp()) * u;
            }
            let _ = hidden_chunks[i].set(gv);
        });
        let hidden: Vec<Vec<f32>> = active
            .iter()
            .enumerate()
            .map(|(ai, a)| {
                let n = a.tokens.len();
                let mut hv = vec![0f32; n * inter];
                for c in 0..n_gate {
                    let (r0, r1) = experts[a.e].0.range(c);
                    let w = r1 - r0;
                    let src = hidden_chunks[ai * n_gate + c].get().expect("chunk");
                    for t in 0..n {
                        hv[t * inter + r0..t * inter + r1].copy_from_slice(&src[t * w..(t + 1) * w]);
                    }
                }
                hv
            })
            .collect();

        // job 2: down projection per (expert, row chunk)
        let n_down = experts[0].2.chunks.len();
        let out_chunks: Vec<OnceLock<Vec<f32>>> =
            (0..active.len() * n_down).map(|_| OnceLock::new()).collect();
        run_job(out_chunks.len(), |i| {
            let ai = i / n_down;
            let c = i % n_down;
            let a = &active[ai];
            let d = &experts[a.e].2;
            let (r0, r1) = d.range(c);
            let mut out = vec![0f32; a.tokens.len() * (r1 - r0)];
            d.chunks[c]
                .matmul_t((a.tokens.len(), inter, r1 - r0), &hidden[ai], &mut out)
                .expect("down matmul");
            let _ = out_chunks[i].set(out);
        });

        let mut ys = vec![0f32; n_tokens * h];
        for (ai, a) in active.iter().enumerate() {
            for c in 0..n_down {
                let (r0, r1) = experts[a.e].2.range(c);
                let w = r1 - r0;
                let src = out_chunks[ai * n_down + c].get().expect("chunk");
                for (ti, &t) in a.tokens.iter().enumerate() {
                    let dst = &mut ys[t * h + r0..t * h + r1];
                    for (d, s) in dst.iter_mut().zip(&src[ti * w..(ti + 1) * w]) {
                        *d += a.weights[ti] * s;
                    }
                }
            }
        }
        Ok(ys)
    }
}

pub struct QuantizedAttention {
    attention_wq: QMatMul,
    attention_wk: QMatMul,
    attention_wv: QMatMul,
    attention_bq: Option<Tensor>,
    attention_bk: Option<Tensor>,
    attention_bv: Option<Tensor>,
    attention_wo: QMatMul,
    q_norm: Option<RmsNorm>,
    k_norm: Option<RmsNorm>,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    num_kv_groups: usize,
    rotary_emb: Arc<RotaryEmbedding>,
    dtype: DType,
    kv_cache: KvCache,
    /// q, k, v as row chunks for the one-token step (one pool job for all three).
    qkv: Option<[ChunkedMat; 3]>,
}

impl QuantizedAttention {
    #[allow(clippy::too_many_arguments)]
    pub fn new<R: std::io::Seek + std::io::Read>(
        gg: &mut Gguf<R>,
        prefix: &str,
        dtype: DType,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rms_norm_eps: f64,
        device: &Device,
        rotary_emb: Arc<RotaryEmbedding>,
    ) -> Result<Self> {
        let num_kv_groups = num_heads / num_kv_heads;
        let wq = gg.tensor(&format!("{prefix}.attn_q.weight"))?;
        let wk = gg.tensor(&format!("{prefix}.attn_k.weight"))?;
        let wv = gg.tensor(&format!("{prefix}.attn_v.weight"))?;
        // AIE_SPIKE_QKV=on: one pool job for q, k, v at one token instead of
        // three. Off by default: it runs on the plain vec_dot kernels, which
        // were slower than candle's repacked tile kernels on the 4-core
        // AVX512 container, even with the tile level forced to AVX2.
        let fuse = std::env::var("AIE_SPIKE_QKV").as_deref() == Ok("on");
        let qkv = if device.is_cpu() && fuse {
            let mk = |t: &candle_core::quantized::QTensor| -> Result<ChunkedMat> {
                let (rows, cols) = t.shape().dims2()?;
                Ok(chunked(t.dtype(), &t.data()?, rows, cols, 131072))
            };
            Some([mk(&wq)?, mk(&wk)?, mk(&wv)?])
        } else {
            None
        };
        let attention_wq = QMatMul::from_weights(Arc::new(wq))?;
        let attention_wk = QMatMul::from_weights(Arc::new(wk))?;
        let attention_wv = QMatMul::from_weights(Arc::new(wv))?;

        let attention_bq = gg.tensor(&format!("{prefix}.attn_q.bias"));
        let attention_bk = gg.tensor(&format!("{prefix}.attn_k.bias"));
        let attention_bv = gg.tensor(&format!("{prefix}.attn_v.bias"));

        let attention_bq = if let Ok(attention_bq) = attention_bq {
            Some(attention_bq.dequantize(device)?.to_dtype(DType::F32)?)
        } else {
            None
        };

        let attention_bk = if let Ok(attention_bk) = attention_bk {
            Some(attention_bk.dequantize(device)?.to_dtype(DType::F32)?)
        } else {
            None
        };

        let attention_bv = if let Ok(attention_bv) = attention_bv {
            Some(attention_bv.dequantize(device)?.to_dtype(DType::F32)?)
        } else {
            None
        };

        let attention_wo = gg.qmatmul(&format!("{prefix}.attn_output.weight"))?;
        let q_norm = Some(gg.rms_norm(&format!("{prefix}.attn_q_norm.weight"), rms_norm_eps)?);
        let k_norm = Some(gg.rms_norm(&format!("{prefix}.attn_k_norm.weight"), rms_norm_eps)?);
        // preallocated, written in place with slice_set (grows by 512 positions)
        let kv_cache = KvCache::new(2, 512);
        Ok(QuantizedAttention {
            attention_wq,
            attention_wk,
            attention_wv,
            attention_bq,
            attention_bk,
            attention_bv,
            attention_wo,
            q_norm,
            k_norm,
            n_head: num_heads,
            n_kv_head: num_kv_heads,
            head_dim,
            num_kv_groups,
            rotary_emb: rotary_emb.clone(),
            dtype,
            kv_cache,
            qkv,
        })
    }

    pub fn forward(
        &mut self,
        x: &Tensor,
        mask: Option<&Tensor>,
        input_pos: usize,
    ) -> Result<Tensor> {
        let (b, seq_len, _) = x.dims3()?;
        let in_dtype = x.dtype();
        let (q, k, v) = match &self.qkv {
            Some([mq, mk, mv]) if seq_len == 1 && x.dtype() == DType::F32 => {
                let xv: Vec<f32> = x.flatten_all()?.to_vec1()?;
                let mut out = gemv_job(&[mq, mk, mv], &xv).into_iter();
                let mut t = |n: usize| Tensor::from_vec(out.next().expect("part"), (1, 1, n), x.device());
                (t(mq.rows)?, t(mk.rows)?, t(mv.rows)?)
            }
            _ => (
                qmm(&self.attention_wq, x)?,
                qmm(&self.attention_wk, x)?,
                qmm(&self.attention_wv, x)?,
            ),
        };

        let q = if let Some(bq) = &self.attention_bq {
            q.broadcast_add(bq)?
        } else {
            q
        };

        let k = if let Some(bk) = &self.attention_bk {
            k.broadcast_add(bk)?
        } else {
            k
        };

        let v = if let Some(bv) = &self.attention_bv {
            v.broadcast_add(bv)?
        } else {
            v
        };

        let q = q
            .reshape((1, seq_len, self.n_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = k
            .reshape((1, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = v
            .reshape((1, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let (q, k) = if let (Some(q_norm), Some(k_norm)) = (&self.q_norm, &self.k_norm) {
            // Per‑head RMSNorm in qwen3
            let q_flat = q.flatten(0, 2)?; // (B*H, L, D) -> (BHL, D) after transpose later
            let k_flat = k.flatten(0, 2)?;

            // q_norm and k_norm weights stored in f32 format in qwen3 gguf
            let q_flat = q_norm.forward(&q_flat)?;
            let k_flat = k_norm.forward(&k_flat)?;

            let q = q_flat.reshape((1, self.n_head, seq_len, self.head_dim))?;
            let k = k_flat.reshape((1, self.n_kv_head, seq_len, self.head_dim))?;

            (q, k)
        } else {
            (q, k)
        };

        let (q, k, v) = (
            q.to_dtype(self.dtype)?,
            k.to_dtype(self.dtype)?,
            v.to_dtype(self.dtype)?,
        );

        let (q, k) = self.rotary_emb.apply(&q, &k, input_pos)?;

        let (k, v) = self.kv_cache.append(&k, &v)?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        if seq_len == 1 && mask.is_none() {
            // Decode: fold the query heads of one KV head into the matmul's rows
            // instead of copying the whole cache `num_kv_groups` times.
            let q = q.reshape((b, self.n_kv_head, self.num_kv_groups, self.head_dim))?;
            let scores = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
            let probs = candle_nn::ops::softmax_last_dim(&scores)?;
            let ctx = probs.matmul(&v)?; // (B, KV, groups, D)
            let ctx = ctx.reshape((b, 1, self.n_head * self.head_dim))?;
            return qmm(&self.attention_wo, &ctx.to_dtype(in_dtype)?);
        }

        let k = repeat_kv(k, self.num_kv_groups)?.contiguous()?;
        let v = repeat_kv(v, self.num_kv_groups)?.contiguous()?;

        let mut scores = (q.matmul(&k.transpose(2, 3)?)? * scale)?;

        if let Some(m) = mask {
            let m_dtype = m.dtype();
            let scores_dtype = scores.dtype();
            let mask = if m_dtype != scores_dtype {
                m.to_dtype(scores_dtype)?
            } else {
                m.clone()
            };
            scores = scores.broadcast_add(&mask)?;
        }

        let probs = candle_nn::ops::softmax_last_dim(&scores)?;
        let ctx = probs.matmul(&v)?; // (B, H, L, D)
        let reshaped_ctx =
            ctx.transpose(1, 2)?
                .reshape((b, seq_len, self.n_head * self.head_dim))?;

        qmm(&self.attention_wo, &reshaped_ctx.to_dtype(in_dtype)?)
    }
}

struct LayerWeights {
    self_attn: QuantizedAttention,
    attention_norm: RmsNorm,
    mlp: MoeOrMlp,
    ffn_norm: RmsNorm,
}

impl LayerWeights {
    fn forward_attn(&mut self, x: &Tensor, mask: Option<&Tensor>, offset: usize) -> Result<Tensor> {
        self.self_attn.forward(x, mask, offset)
    }
}

pub struct GGUFQWenMoE {
    tok_embeddings: Embedding,
    layers: Vec<LayerWeights>,
    norm: RmsNorm,
    output: QMatMul,
    dtype: DType,
    device: Device,
}

impl GGUFQWenMoE {
    pub fn from_gguf<R: std::io::Seek + std::io::Read>(
        ct: gguf_file::Content,
        reader: &mut R,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let mut gg = Gguf::new(ct, reader, device.clone());
        let md_get = |s: &str| match gg.metadata().get(s) {
            None => candle_core::bail!("cannot find {s} in metadata"),
            Some(v) => Ok(v),
        };
        let arch = md_get("general.architecture")?.to_string()?;

        let head_count =
            md_get(format!("{arch}.attention.head_count").as_str())?.to_u32()? as usize;
        let head_count_kv =
            md_get(format!("{arch}.attention.head_count_kv").as_str())?.to_u32()? as usize;

        let head_dim = md_get(format!("{arch}.attention.key_length").as_str());
        let embedding_length =
            md_get(format!("{arch}.embedding_length").as_str())?.to_u32()? as usize;
        let head_dim = if let Ok(head_dim) = head_dim {
            head_dim.to_u32()? as usize
        } else {
            embedding_length / head_count
        };
        let context_length = md_get(format!("{arch}.context_length").as_str())?.to_u32()? as usize;
        let block_count = md_get(format!("{arch}.block_count").as_str())?.to_u32()? as usize;
        let rms_norm_eps =
            md_get(format!("{arch}.attention.layer_norm_rms_epsilon").as_str())?.to_f32()? as f64;
        let rope_freq_base = md_get(format!("{arch}.rope.freq_base").as_str())
            .and_then(|m| m.to_f32())
            .unwrap_or(10000f32);
        let expert_shared_feed_forward_length =
            md_get(format!("{arch}.expert_shared_feed_forward_length").as_str());
        let shared_expert_intermediate_size = match expert_shared_feed_forward_length {
            Ok(length) => {
                if length.to_u32()? > 0 {
                    Some(length.to_u32()? as usize)
                } else {
                    None
                }
            }
            _ => None,
        };

        let moe_cfg = MoeCfg {
            moe_intermediate_size: md_get(format!("{arch}.expert_feed_forward_length").as_str())?
                .to_u32()? as usize,
            num_experts: md_get(format!("{arch}.expert_count").as_str())?.to_u32()? as usize,
            norm_topk_prob: shared_expert_intermediate_size.is_none(),
            num_experts_per_tok: md_get(format!("{arch}.expert_used_count").as_str())?.to_u32()?
                as usize,
            hidden_size: head_dim,
            act: candle_nn::Activation::Silu,
            decoder_sparse_step: None,
        };

        let tok_embeddings = gg.tensor("token_embd.weight")?;
        let tok_embeddings = tok_embeddings.dequantize(device)?;
        let norm = gg.rms_norm("output_norm.weight", rms_norm_eps)?;
        let output = match gg.qmatmul("output.weight") {
            Ok(v) => v,
            _ => {
                // use tie_word_embeddings
                gg.qmatmul("token_embd.weight")?
            }
        };

        let rotary_emb = Arc::new(RotaryEmbedding::new(
            dtype,
            head_dim,
            context_length,
            rope_freq_base as f64,
            device,
        )?);
        let mut layers = Vec::with_capacity(block_count);
        for layer_idx in 0..block_count {
            let prefix = format!("blk.{layer_idx}");
            let mlp = if moe_cfg.num_experts > 0
                && (layer_idx + 1) % moe_cfg.decoder_sparse_step.unwrap_or(1) == 0
            {
                let gate_ws = gg
                    .tensor(&format!("{prefix}.ffn_gate_inp.weight"))?
                    .dequantize(device)?
                    .to_dtype(DType::F32)?;
                let gate = Linear::new(gate_ws, None);
                let gate_experts = Arc::new(gg.tensor(&format!("{prefix}.ffn_gate_exps.weight"))?);
                let up_experts = Arc::new(gg.tensor(&format!("{prefix}.ffn_up_exps.weight"))?);
                let down_experts = Arc::new(gg.tensor(&format!("{prefix}.ffn_down_exps.weight"))?);
                if device.is_cpu() {
                    let old = std::env::var("AIE_SPIKE_MOE").is_ok_and(|v| v == "old");
                    let experts = if old {
                        Experts::Old(
                            (0..moe_cfg.num_experts)
                                .map(|e| {
                                    Ok((
                                        expert(&gate_experts, e, device)?,
                                        expert(&up_experts, e, device)?,
                                        expert(&down_experts, e, device)?,
                                    ))
                                })
                                .collect::<Result<Vec<_>>>()?,
                        )
                    } else {
                        Experts::Chunked(
                            (0..moe_cfg.num_experts)
                                .map(|e| {
                                    Ok((
                                        expert_chunks(&gate_experts, e)?,
                                        expert_chunks(&up_experts, e)?,
                                        expert_chunks(&down_experts, e)?,
                                    ))
                                })
                                .collect::<Result<Vec<_>>>()?,
                        )
                    };
                    MoeOrMlp::CpuMoe(CpuMoe {
                        gate_rows: if old || gate.weight().dim(1)? % 8 != 0 {
                            vec![]
                        } else {
                            gate.weight().flatten_all()?.to_vec1()?
                        },
                        gate,
                        experts,
                        top_k: moe_cfg.num_experts_per_tok,
                        norm: moe_cfg.norm_topk_prob,
                    })
                } else {
                    MoeOrMlp::FusedMoe(FusedMoeGGUF {
                        gate,
                        gate_experts,
                        up_experts,
                        down_experts,
                        act: candle_nn::Activation::Silu,
                        norm_topk_prob: moe_cfg.norm_topk_prob,
                        num_experts_per_tok: moe_cfg.num_experts_per_tok,
                        dtype,
                    })
                }
            } else {
                let mlp = {
                    let feed_forward_w1 = gg.qmatmul(&format!("{prefix}.ffn_gate.weight"))?;
                    let feed_forward_w2 = gg.qmatmul(&format!("{prefix}.ffn_down.weight"))?;
                    let feed_forward_w3 = gg.qmatmul(&format!("{prefix}.ffn_up.weight"))?;
                    Mlp {
                        feed_forward_w1,
                        feed_forward_w2,
                        feed_forward_w3,
                    }
                };
                MoeOrMlp::Mlp(mlp)
            };

            let attention_norm =
                gg.rms_norm(&format!("{prefix}.attn_norm.weight"), rms_norm_eps)?;
            let ffn_norm = gg.rms_norm(&format!("{prefix}.ffn_norm.weight"), rms_norm_eps)?;

            let self_attn = QuantizedAttention::new(
                &mut gg,
                &prefix,
                dtype,
                head_count,
                head_count_kv,
                head_dim,
                rms_norm_eps,
                device,
                rotary_emb.clone(),
            )?;
            layers.push(LayerWeights {
                self_attn,
                attention_norm,
                mlp,
                ffn_norm,
            });
        }

        Ok(Self {
            tok_embeddings: Embedding::new(tok_embeddings, embedding_length),
            layers,
            norm,
            output,
            dtype,
            device: device.clone(),
        })
    }

    /// Empty every layer's KV cache (added for the spike; upstream has
    /// no reset, so a new sequence needed a reload).
    pub fn clear_kv_cache(&mut self) {
        for l in &mut self.layers {
            l.self_attn.kv_cache.reset();
        }
    }

    pub fn forward(&mut self, x: &Tensor, offset: usize) -> Result<Tensor> {
        let mut xs = self.tok_embeddings.forward(x)?;
        let (_b, l) = x.dims2()?;
        let snap = (JOBS.load(Ordering::Relaxed), QMM.load(Ordering::Relaxed));

        let causal_mask = if l == 1 {
            None
        } else {
            Some(candle_transformers::utils::build_additive_causal_mask(
                l,
                offset,
                None,
                &self.device,
                self.dtype,
            )?)
        };

        for layer in self.layers.iter_mut() {
            let x = xs;
            let residual = &x;

            let x = layer.attention_norm.forward(&x)?;
            let attn = layer.forward_attn(&x, causal_mask.as_ref(), offset)?;
            let x = (attn + residual)?;

            // MLP
            let residual = &x;
            let x = layer.ffn_norm.forward(&x)?;
            let x = layer.mlp.forward(&x, causal_mask.is_some())?;
            let x = (x + residual)?;
            xs = x
        }

        let xs = xs.narrow(1, l - 1, 1)?;
        let xs = self.norm.forward(&xs)?;
        let logits = qmm(&self.output, &xs)?.to_dtype(DType::F32)?.squeeze(1);
        if l == 1 {
            DEC_JOBS.fetch_add(JOBS.load(Ordering::Relaxed) - snap.0, Ordering::Relaxed);
            DEC_QMM.fetch_add(QMM.load(Ordering::Relaxed) - snap.1, Ordering::Relaxed);
            DEC_TOKENS.fetch_add(1, Ordering::Relaxed);
        }
        logits
    }
}

/// `moe-check`: for each MoE layer of a GGUF, run the same random input
/// through the old (one `QMatMul` per expert matrix) and the new (row-chunked
/// typed blocks) expert paths and through an F64 reference on the dequantized
/// weights, with the same routing, and print max abs differences.
pub fn moe_check(path: &std::path::Path, tokens: usize) -> Result<()> {
    let device = Device::Cpu;
    let mut f = std::fs::File::open(path)?;
    let ct = gguf_file::Content::read(&mut f)?;
    let md = |k: &str| ct.metadata.get(k).and_then(|v| v.to_u32().ok()).map(|v| v as usize);
    let (n_exp, top_k, layers) = (
        md("qwen3moe.expert_count").ok_or_else(|| candle_core::Error::msg("no expert_count"))?,
        md("qwen3moe.expert_used_count").ok_or_else(|| candle_core::Error::msg("no expert_used_count"))?,
        md("qwen3moe.block_count").ok_or_else(|| candle_core::Error::msg("no block_count"))?,
    );
    let mut gg = Gguf::new(ct, &mut f, device.clone());
    println!("layer dtypes(gate/up/down) | max|ref| | new-old | new-ref | old-ref  (tokens={tokens})");
    for l in 0..layers {
        let p = format!("blk.{l}");
        let gate_ws = gg.tensor(&format!("{p}.ffn_gate_inp.weight"))?.dequantize(&device)?;
        let ge = Arc::new(gg.tensor(&format!("{p}.ffn_gate_exps.weight"))?);
        let ue = Arc::new(gg.tensor(&format!("{p}.ffn_up_exps.weight"))?);
        let de = Arc::new(gg.tensor(&format!("{p}.ffn_down_exps.weight"))?);
        let h = gate_ws.dim(1)?;
        let mk = |old: bool| -> Result<CpuMoe> {
            let experts = if old {
                Experts::Old(
                    (0..n_exp)
                        .map(|e| Ok((expert(&ge, e, &device)?, expert(&ue, e, &device)?, expert(&de, e, &device)?)))
                        .collect::<Result<Vec<_>>>()?,
                )
            } else {
                Experts::Chunked(
                    (0..n_exp)
                        .map(|e| Ok((expert_chunks(&ge, e)?, expert_chunks(&ue, e)?, expert_chunks(&de, e)?)))
                        .collect::<Result<Vec<_>>>()?,
                )
            };
            Ok(CpuMoe { gate: Linear::new(gate_ws.clone(), None), gate_rows: vec![], experts, top_k, norm: true })
        };
        let (old, new) = (mk(true)?, mk(false)?);
        // deterministic pseudo-random input, roughly unit scale like a normed hidden state
        let mut seed = 0x9E3779B97F4A7C15u64 ^ l as u64;
        let xv: Vec<f32> = (0..tokens * h)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 3.4
            })
            .collect();
        let x = Tensor::from_vec(xv.clone(), (1, tokens, h), &device)?;
        let (yo, yn) = (old.forward(&x)?, new.forward(&x)?);
        let (yo, yn): (Vec<f32>, Vec<f32>) = (yo.flatten_all()?.to_vec1()?, yn.flatten_all()?.to_vec1()?);
        // F64 reference on dequantized weights, same routing
        let deq = |t: &candle_core::quantized::QTensor| -> Result<Vec<f32>> {
            t.dequantize(&device)?.flatten_all()?.to_vec1()
        };
        let (gw, uw, dw) = (deq(&ge)?, deq(&ue)?, deq(&de)?);
        let inter = ge.shape().dims3()?.1;
        let routed = new.route(&x.reshape((tokens, h))?, n_exp)?;
        let mut yr = vec![0f64; tokens * h];
        for (e, (toks, ws)) in routed.iter().enumerate() {
            for (&t, &w) in toks.iter().zip(ws) {
                let xt = &xv[t * h..(t + 1) * h];
                let dot = |m: &[f32], rows: usize, cols: usize, v: &dyn Fn(usize) -> f64| -> Vec<f64> {
                    (0..rows)
                        .map(|r| (0..cols).map(|c| m[e * rows * cols + r * cols + c] as f64 * v(c)).sum())
                        .collect()
                };
                let g = dot(&gw, inter, h, &|c| xt[c] as f64);
                let u = dot(&uw, inter, h, &|c| xt[c] as f64);
                let hid: Vec<f64> = g.iter().zip(&u).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
                let o = dot(&dw, h, inter, &|c| hid[c]);
                for (d, o) in yr[t * h..(t + 1) * h].iter_mut().zip(&o) {
                    *d += w as f64 * o;
                }
            }
        }
        let maxd = |a: &[f32], b: &[f64]| a.iter().zip(b).fold(0f64, |m, (a, b)| m.max((*a as f64 - b).abs()));
        let yn64: Vec<f64> = yn.iter().map(|&v| v as f64).collect();
        let rms = |a: &[f32], b: &[f64]| {
            (a.iter().zip(b).map(|(a, b)| (*a as f64 - b).powi(2)).sum::<f64>() / a.len() as f64).sqrt()
        };
        println!(
            "{l:>3} {:?}/{:?}/{:?} | {:.4} | {:.2e} | {:.2e} | {:.2e} | rms err new {:.4e} old {:.4e}",
            ge.dtype(), ue.dtype(), de.dtype(),
            yr.iter().fold(0f64, |m, v| m.max(v.abs())),
            maxd(&yo, &yn64),
            maxd(&yn, &yr),
            maxd(&yo, &yr),
            rms(&yn, &yr),
            rms(&yo, &yr),
        );
    }
    Ok(())
}
