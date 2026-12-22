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

//! # The math, per token `t` and value head `h`
//!
//! With `S` a `(key_dim, value_dim)` matrix (the head's memory) and `q`, `k`,
//! `v` the head's query, key and value:
//!
//! ```text
//! S      <- exp(g_t) * S                  // forget a little (g_t <= 0)
//! v_old   = S^T k                         // what the memory answers to key k
//! S      <- S + k (beta_t * (v - v_old))^T // correct it towards v (the "delta rule")
//! out     = S^T q                         // read the memory with the query
//! ```
//!
//! where `g_t = softplus(alpha_t + dt_bias) * a` (`a` is stored negative, so
//! `g_t` is negative: the file's `ssm_a` is `-exp(A_log)`) and
//! `beta_t = sigmoid(beta_raw_t)`. `q` and `k` are scaled to length 1 first
//! (and `q` by another `1/sqrt(head_dim)`).
//!
//! # One token at a time, or a chunk at a time
//!
//! A single new token (decode) runs the recurrence above as written. More
//! (prefill) run it in chunks of [`CHUNK`] tokens, as Hugging Face's
//! `torch_chunk_gated_delta_rule` does: with `S0` the state at the start of a
//! chunk, `G_t` the sum of `g` from the chunk's start to token `t` and
//! `P[i, j] = exp(G_i - G_j)` for `j <= i` (0 above the diagonal), the
//! corrections `u_t = beta_t * (v_t - v_old)` of all the chunk's tokens solve
//! one unit lower triangular system,
//!
//! ```text
//! (I + A) U = beta*V - (beta*exp(G)*K) S0    A[i, j] = beta_i (k_i . k_j) P[i, j], j < i
//! Out       = (exp(G)*Q) S0 + ((Q K^T) * P) U
//! S         = exp(G_last) S0 + (exp(G_last - G)*K)^T U
//! ```
//!
//! so only the step from `S0` to the next chunk's `S` is sequential.
//!
//! # Conventions of the file (found by comparing with the goldens)
//!
//! - The converter reordered the value heads from "grouped by key head"
//!   (Hugging Face: value head `h` uses key head `h / ratio`) to "tiled"
//!   (value head `h` uses key head `h % n_k_heads`), in every tensor that has
//!   a value-head axis. So here key heads are repeated as `[K0, K1, K0, K1]`.
//!   Our `ssm_state` therefore holds value heads in that tiled order too.
//! - `ssm_state` is `(n_v_heads, head_dim_v, head_dim_k)` row-major: ggml's
//!   order, `M = S^T` in the math above (so `v_old = M k`, `out = M q`), which
//!   is what its delta-rule kernel updates in place; `conv`
//!   is `(conv_kernel - 1, conv_dim)`: one row per past token, oldest first.
//! - The convolution's tap `j` (column `j` of `ssm_conv1d`) multiplies the
//!   input `conv_kernel - 1 - j` tokens ago: the last column is "now".

use super::step::StepCx;
use super::{Block, StateNeed};
use crate::config::SsmConfig;
use crate::ops;
use crate::recurrent::StateBuf;
use aie_kernels::qwen4::{self as fused, Op as Elem};
use candle_core::quantized::QMatMul;
use candle_core::{DType, Device, Result, Tensor};
use candle_nn::ops::sigmoid;
use std::any::Any;

/// Tokens per chunk of the chunked delta rule (Hugging Face's and fla's).
const CHUNK: usize = 64;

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
    ///   f32, value axis before key axis (llama.cpp's `n_embd_s`: `head_v_dim * head_v_dim * num_v_heads`);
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

/// One sequence's recurrent state, as the tensors the math wants.
struct SeqState {
    /// `(n_v_heads, head_dim, head_dim)` (or flat: reshaped on use).
    ssm: Tensor,
    /// `(conv_kernel - 1, conv_dim)` (or flat).
    conv: Tensor,
}

/// `log(1 + exp(x))` without overflow for large `x`.
fn softplus(x: &Tensor) -> Result<Tensor> {
    // max(x, 0) + log(1 + exp(-|x|))
    x.relu()? + (x.abs()?.neg()?.exp()? + 1.0)?.log()?
}

/// `x / sqrt(sum(x^2) + eps)` over the last axis (Hugging Face's `l2norm`).
fn l2_norm(x: &Tensor) -> Result<Tensor> {
    let sq = x.sqr()?.sum_keepdim(candle_core::D::Minus1)?;
    x.broadcast_mul(&(sq + 1e-6)?.sqrt()?.recip()?)
}

/// The delta rule, token by token. `q`, `k`, `v` are `(n, nv, d)` (`q`
/// already scaled, `k` of length 1), `g` and `beta` `(n, nv)`, `m` the state
/// `(nv, d, d)`, value axis first (`S^T`). Returns the outputs `(n, nv * d)`
/// and the state after.
fn delta_rule_by_token(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    mut m: Tensor,
) -> Result<(Tensor, Tensor)> {
    let (n, nv, d) = q.dims3()?;
    let keep = g.exp()?;
    let mut outs = Vec::with_capacity(n);
    for t in 0..n {
        let at = |x: &Tensor| x.narrow(0, t, 1);
        let (q_t, k_t, v_t) = (at(q)?.squeeze(0)?, at(k)?.squeeze(0)?, at(v)?.squeeze(0)?);
        let keep_t = at(&keep)?.reshape((nv, 1, 1))?;
        let beta_t = at(beta)?.reshape((nv, 1))?;
        m = m.broadcast_mul(&keep_t)?;
        // what the memory says about k: sum over the key axis of M * k
        let v_old = m.broadcast_mul(&k_t.unsqueeze(1)?)?.sum(2)?;
        let delta = (v_t - v_old)?.broadcast_mul(&beta_t)?;
        // M += delta k^T (an outer product per head)
        m = (m + delta.unsqueeze(2)?.broadcast_mul(&k_t.unsqueeze(1)?)?)?;
        outs.push(
            m.broadcast_mul(&q_t.unsqueeze(1)?)?
                .sum(2)?
                .reshape((1, nv * d))?,
        );
    }
    Ok((Tensor::cat(&outs, 0)?, m))
}

/// An `(n, n)` f32 matrix of ones where `keep(row, column)`, zeros elsewhere.
fn mask(n: usize, dev: &Device, keep: impl Fn(usize, usize) -> bool) -> Result<Tensor> {
    let data: Vec<f32> = (0..n * n)
        .map(|at| f32::from(u8::from(keep(at / n, at % n))))
        .collect();
    Tensor::from_vec(data, (n, n), dev)
}

/// The inverse of `I + a`, for `a` `(.., n, n)` with zeros on and above the
/// diagonal. Blocks twice as large each round: the inverses `D` of the
/// diagonal blocks of size `w` give those of size `2w` as `D - D L D`, with
/// `L` the part of `a` below the two halves. (The series `I - a + a^2 - ...`
/// also ends, but its terms grow huge and cancel when keys repeat.)
fn unit_lower_inverse(a: &Tensor) -> Result<Tensor> {
    let dims = a.dims().to_vec();
    let n = dims[dims.len() - 1];
    let dev = a.device();
    let eye = mask(n, dev, |i, j| i == j)?;
    let mut inv = eye.broadcast_as(dims.as_slice())?.contiguous()?;
    let mut w = 1;
    while w < n {
        let below = mask(n, dev, |i, j| (i / w) % 2 == 1 && j / w + 1 == i / w)?;
        let l = a.broadcast_mul(&below)?;
        inv = (&inv - inv.matmul(&l)?.matmul(&inv)?)?;
        w *= 2;
    }
    Ok(inv)
}

/// [`delta_rule_by_token`] in chunks of at most `chunk` tokens (see the
/// module's docs): the work within a chunk is done for all chunks at once,
/// then the state goes from chunk to chunk.
fn delta_rule_chunked(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    m: Tensor,
    chunk: usize,
) -> Result<(Tensor, Tensor)> {
    let (n, nv, d) = q.dims3()?;
    // the math here is written with `S`, the state's transpose
    let mut s = m.t()?.contiguous()?;
    let dev = q.device();
    let c = chunk.min(n);
    let chunks = n.div_ceil(c);
    // The last chunk is filled up with tokens that do nothing: with beta,
    // k and g all zero they neither write to the state nor forget from it.
    let pad = chunks * c - n;
    let padded = |t: &Tensor| -> Result<Tensor> {
        if pad == 0 {
            return Ok(t.clone());
        }
        let mut dims = t.dims().to_vec();
        dims[0] = pad;
        Tensor::cat(&[t, &Tensor::zeros(dims, t.dtype(), dev)?], 0)
    };
    // (n, nv, d) -> (chunks, nv, c, d), and (n, nv) -> (chunks, nv, c)
    let split = |t: &Tensor| -> Result<Tensor> {
        padded(t)?
            .reshape((chunks, c, nv, d))?
            .permute((0, 2, 1, 3))?
            .contiguous()
    };
    let split_scalar = |t: &Tensor| -> Result<Tensor> {
        padded(t)?
            .reshape((chunks, c, nv))?
            .permute((0, 2, 1))?
            .contiguous()
    };
    let (q, k, v) = (split(q)?, split(k)?, split(v)?);
    let (g, beta) = (split_scalar(g)?, split_scalar(beta)?.unsqueeze(3)?);

    // G: the sum of g from the chunk's start, up to and with each token.
    let cum = g
        .reshape((chunks * nv, c))?
        .matmul(&mask(c, dev, |i, j| i <= j)?)?
        .reshape((chunks, nv, c))?;
    let last = cum.narrow(2, c - 1, 1)?;
    let since_start = cum.exp()?.unsqueeze(3)?;
    let until_end = last.broadcast_sub(&cum)?.exp()?.unsqueeze(3)?;
    let keep_chunk = last.exp()?.unsqueeze(3)?;
    // P[i, j] = exp(G_i - G_j) for j <= i. (Zeroed before `exp` too: above
    // the diagonal the difference is positive and could overflow.)
    let lower = mask(c, dev, |i, j| j <= i)?;
    let decay = cum
        .unsqueeze(3)?
        .broadcast_sub(&cum.unsqueeze(2)?)?
        .broadcast_mul(&lower)?
        .exp()?
        .broadcast_mul(&lower)?;

    let kt = k.t()?.contiguous()?;
    let k_beta = k.broadcast_mul(&beta)?;
    let strictly_lower = mask(c, dev, |i, j| j < i)?;
    let a = (k_beta.matmul(&kt)? * &decay)?.broadcast_mul(&strictly_lower)?;
    let inv = unit_lower_inverse(&a)?;
    // U = u0 - us S0
    let u0 = inv.matmul(&v.broadcast_mul(&beta)?)?;
    let us = inv.matmul(&k_beta.broadcast_mul(&since_start)?)?;
    let attn = (q.matmul(&kt)? * &decay)?;
    let q = q.broadcast_mul(&since_start)?;
    let k_end = k.broadcast_mul(&until_end)?;

    let mut outs = Vec::with_capacity(chunks);
    for i in 0..chunks {
        let at = |x: &Tensor| x.get(i)?.contiguous();
        let u = (at(&u0)? - at(&us)?.matmul(&s)?)?;
        outs.push((at(&q)?.matmul(&s)? + at(&attn)?.matmul(&u)?)?);
        let k_end_t = at(&k_end)?.t()?.contiguous()?;
        s = (s.broadcast_mul(&at(&keep_chunk)?)? + k_end_t.matmul(&u)?)?;
    }
    // chunks of (nv, c, d) -> (n, nv * d)
    let outs: Vec<Tensor> = outs
        .iter()
        .map(|o| o.transpose(0, 1)?.contiguous()?.reshape((c, nv * d)))
        .collect::<Result<_>>()?;
    let core = Tensor::cat(&outs, 0)?.narrow(0, 0, n)?.contiguous()?;
    Ok((core, s.t()?.contiguous()?))
}

impl DeltaNet {
    /// The part of the layer that has a memory, for one sequence's `n` new
    /// rows: `qkv` `(n, conv_dim)` (before the convolution), `beta` and
    /// `alpha` `(n, n_v_heads)` (before their functions). Returns the
    /// heads' outputs `(n, value_dim)` and the state after the rows.
    fn mix_seq(
        &self,
        qkv: &Tensor,
        beta: &Tensor,
        alpha: &Tensor,
        state: &SeqState,
    ) -> Result<(Tensor, SeqState)> {
        // One token (decode) has nothing to chunk.
        let chunk = if qkv.dim(0)? == 1 { None } else { Some(CHUNK) };
        self.mix_seq_by(qkv, beta, alpha, state, chunk)
    }

    /// [`mix_seq`](Self::mix_seq) with the way to run the delta rule chosen:
    /// token by token (`None`) or in chunks of at most `chunk` tokens.
    fn mix_seq_by(
        &self,
        qkv: &Tensor,
        beta: &Tensor,
        alpha: &Tensor,
        state: &SeqState,
        chunk: Option<usize>,
    ) -> Result<(Tensor, SeqState)> {
        let (n, conv_dim) = qkv.dims2()?;
        let (nk, nv, d) = (self.n_k_heads, self.n_v_heads, self.head_dim);
        let key_dim = nk * d;
        let hist = self.conv_kernel - 1;

        // 1. Causal convolution over the channels, one filter each. The
        // input is the `hist` previous rows (the state) then the new rows;
        // output row `t` is the sum over taps `j` of `w[:, j] * input[t + j]`.
        let past = state.conv.reshape((hist, conv_dim))?;
        let input = Tensor::cat(&[&past, qkv], 0)?;
        let w = self.conv1d.to_dtype(DType::F32)?;
        let mut conv_out: Option<Tensor> = None;
        for j in 0..self.conv_kernel {
            let tap = w.narrow(1, j, 1)?.reshape((1, conv_dim))?;
            let term = input.narrow(0, j, n)?.broadcast_mul(&tap)?;
            conv_out = Some(match conv_out {
                Some(acc) => (acc + term)?,
                None => term,
            });
        }
        let conv_out = conv_out.expect("conv_kernel is at least 1").silu()?;
        let new_conv = input.narrow(0, n, hist)?.contiguous()?;

        // 2. Split into queries, keys, values; one row of `d` numbers per head.
        let q = conv_out.narrow(1, 0, key_dim)?.reshape((n, nk, d))?;
        let k = conv_out.narrow(1, key_dim, key_dim)?.reshape((n, nk, d))?;
        let v = conv_out
            .narrow(1, 2 * key_dim, nv * d)?
            .reshape((n, nv, d))?;
        // Length-1 queries and keys; queries also shrink by 1/sqrt(d).
        let q = (l2_norm(&q)? / (d as f64).sqrt())?;
        let k = l2_norm(&k)?;
        // More value heads than key heads: repeat the key heads, tiled.
        let tile = |t: &Tensor| -> Result<Tensor> {
            let copies = vec![t; nv / nk];
            Tensor::cat(&copies, 1)
        };
        let (q, k) = (tile(&q)?, tile(&k)?);

        // 3. The per-token scalars: how much to keep (`exp(g)`) and how hard to write.
        let beta = sigmoid(beta)?;
        let g = softplus(&alpha.broadcast_add(&self.dt_bias)?)?.broadcast_mul(&self.a)?;

        // 4. The delta rule (the state is `(nv, d, d)`, `S^T`).
        let s = state.ssm.reshape((nv, d, d))?;
        let (core, s) = match chunk {
            None => delta_rule_by_token(&q, &k, &v, &g, &beta, s)?,
            Some(chunk) => delta_rule_chunked(&q, &k, &v, &g, &beta, s, chunk)?,
        };
        Ok((
            core,
            SeqState {
                ssm: s,
                conv: new_conv,
            },
        ))
    }

    /// [`mix_seq`](Self::mix_seq) of one token by the owned path's launches:
    /// `None` when a kernel doesn't take the sizes.
    fn mix_one_kernels(
        &self,
        qkv: &Tensor,
        beta: &Tensor,
        alpha: &Tensor,
        state: &SeqState,
    ) -> Result<Option<(Tensor, SeqState)>> {
        let (nk, nv, d) = (self.n_k_heads, self.n_v_heads, self.head_dim);
        let (kd, conv_dim) = (nk * d, qkv.dim(1)?);
        if !fused::gdn_supported(nk, nv, d)
            || !fused::conv_step_supported(conv_dim, self.conv_kernel, 1)
        {
            aie_kernels::probe::refused("gdn or conv_step (DeltaNet's sizes)")?;
            return Ok(None);
        }
        let flat = |t: &Tensor| t.flatten_all()?.contiguous();
        // the kernels update the state in place: copies of it
        let history = state.conv.flatten_all()?.force_contiguous()?;
        let matrix = state.ssm.flatten_all()?.force_contiguous()?;
        let conv1d = self.conv1d.to_dtype(DType::F32)?.contiguous()?;
        let Some(conv) = fused::conv_step(&flat(qkv)?, &conv1d, &history, 1, true)? else {
            return Ok(None);
        };
        // x / sqrt(mean(x^2) + 1e-6 / d) / sqrt(d) = x / |x| (+ 1e-6)
        let unit = Tensor::full((1.0 / (d as f64).sqrt()) as f32, d, qkv.device())?;
        let l2 = |at: usize| {
            let part = conv.narrow(0, at, kd)?.reshape((nk, d))?;
            ops::rms_norm(&part, &unit, (1e-6 / d as f64) as f32)
        };
        let (q, k) = (l2(0)?, l2(kd)?);
        let v = conv.narrow(0, 2 * kd, nv * d)?.reshape((nv, d))?;
        let beta = fused::elementwise(Elem::SigmoidScaled(1.0), &flat(beta)?, None, None)?;
        let g = fused::elementwise(
            Elem::SoftplusScale,
            &flat(alpha)?,
            Some(&self.dt_bias),
            Some(&self.a),
        )?;
        let (Some(beta), Some(g)) = (beta, g) else {
            return Ok(None);
        };
        let scale = (1.0 / (d as f64).sqrt()) as f32;
        let core = fused::gdn(&q, &k, &v.contiguous()?, &g, &beta, &matrix, scale)?;
        let Some(core) = core else {
            return Ok(None);
        };
        Ok(Some((
            core.reshape((1, nv * d))?,
            SeqState {
                ssm: matrix,
                conv: history,
            },
        )))
    }

    /// [`gated_norm`](Self::gated_norm) by the owned path's launches.
    fn gated_norm_kernels(&self, core: &Tensor, z: &Tensor) -> Result<Option<Tensor>> {
        let (rows, width) = core.dims2()?;
        let h = core.reshape((rows * self.n_v_heads, self.head_dim))?;
        let norm = ops::rms_norm(&h, &self.norm, self.rms_eps)?.reshape((rows, width))?;
        fused::elementwise(Elem::MulSigmoid, &norm, Some(&z.contiguous()?), None)
    }

    /// `norm(core) * weight * sigmoid(z)`, per head: `core` and `z` are
    /// `(rows, n_v_heads * head_dim)`. Same shape out.
    fn gated_norm(&self, core: &Tensor, z: &Tensor) -> Result<Tensor> {
        let (rows, width) = core.dims2()?;
        let d = self.head_dim;
        let h = core.reshape((rows * self.n_v_heads, d))?;
        let ms = h.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
        let h = h.broadcast_mul(&(ms + self.rms_eps as f64)?.sqrt()?.recip()?)?;
        let h = h.broadcast_mul(&self.norm.to_dtype(DType::F32)?.reshape((1, d))?)?;
        let gate = sigmoid(&z.reshape((rows * self.n_v_heads, d))?)?;
        (h * gate)?.reshape((rows, width))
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

    fn forward(&self, x: &Tensor, cx: &mut StepCx<'_, '_>) -> Result<Tensor> {
        let x = x.to_dtype(DType::F32)?;
        let kernels = cx.kernels(&x);
        // The projections have no memory: all the batch's rows at once.
        let qkv_gate = ops::matvec(&self.qkv_gate, &x, kernels)?;
        let ba = ops::matvec(&self.beta_alpha, &x, kernels)?;
        let conv_dim = 2 * self.n_k_heads * self.head_dim + self.n_v_heads * self.head_dim;
        let value_dim = self.n_v_heads * self.head_dim;
        let qkv = qkv_gate.narrow(1, 0, conv_dim)?;
        let z = qkv_gate.narrow(1, conv_dim, value_dim)?;
        let beta = ba.narrow(1, 0, self.n_v_heads)?;
        let alpha = ba.narrow(1, self.n_v_heads, self.n_v_heads)?;

        // The recurrent part runs one sequence at a time: each has its own
        // state and its own rows (`cx.spans`).
        let mut cores = Vec::with_capacity(cx.spans.len());
        for (i, span) in cx.spans.iter().enumerate() {
            let (row, n) = (span.row, span.n);
            let state = SeqState {
                ssm: cx.state_get(i, "ssm_state")?,
                conv: cx.state_get(i, "conv")?,
            };
            let (qkv, beta, alpha) = (
                qkv.narrow(0, row, n)?,
                beta.narrow(0, row, n)?,
                alpha.narrow(0, row, n)?,
            );
            let fused = if kernels {
                self.mix_one_kernels(&qkv, &beta, &alpha, &state)?
            } else {
                None
            };
            let (core, state) = match fused {
                Some(out) => out,
                None => self.mix_seq(&qkv, &beta, &alpha, &state)?,
            };
            cx.state_set(i, "ssm_state", &state.ssm)?;
            cx.state_set(i, "conv", &state.conv)?;
            cores.push(core);
        }
        let core = if cores.len() == 1 {
            cores.remove(0)
        } else {
            Tensor::cat(&cores, 0)?
        };

        // Gated RMS norm per head, then the output projection.
        let fused = if kernels {
            self.gated_norm_kernels(&core, &z)?
        } else {
            None
        };
        let y = match fused {
            Some(y) => y,
            None => self.gated_norm(&core, &z)?,
        };
        ops::matvec(&self.out, &y, kernels)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Module;

    /// A small DeltaNet with deterministic pseudo-random weights: 2 key
    /// heads, 4 value heads, heads of 4 numbers, convolution of width 4.
    fn tiny() -> DeltaNet {
        let dev = Device::Cpu;
        let (nk, nv, d, kernel) = (2, 4, 4, 4);
        let conv_dim = 2 * nk * d + nv * d;
        let mut seed = 12345u32;
        let mut rand = |shape: (usize, usize), scale: f32| {
            let v: Vec<f32> = (0..shape.0 * shape.1)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * scale
                })
                .collect();
            Tensor::from_vec(v, shape, &dev).unwrap()
        };
        DeltaNet {
            qkv_gate: QMatMul::Tensor(rand((conv_dim + nv * d, 8), 1.0)),
            conv1d: rand((conv_dim, kernel), 1.0),
            beta_alpha: QMatMul::Tensor(rand((2 * nv, 8), 1.0)),
            a: Tensor::new(&[-0.5f32, -1.0, -2.0, -0.1], &dev).unwrap(),
            dt_bias: Tensor::new(&[0.1f32, 0.2, 0.3, 0.4], &dev).unwrap(),
            norm: Tensor::ones(d, DType::F32, &dev).unwrap(),
            out: QMatMul::Tensor(rand((8, nv * d), 1.0)),
            n_k_heads: nk,
            n_v_heads: nv,
            head_dim: d,
            conv_kernel: kernel,
            rms_eps: 1e-6,
        }
    }

    fn zero_state(m: &DeltaNet) -> SeqState {
        let d = m.head_dim;
        let conv_dim = 2 * m.n_k_heads * d + m.n_v_heads * d;
        SeqState {
            ssm: Tensor::zeros((m.n_v_heads, d, d), DType::F32, &Device::Cpu).unwrap(),
            conv: Tensor::zeros((m.conv_kernel - 1, conv_dim), DType::F32, &Device::Cpu).unwrap(),
        }
    }

    /// The projected inputs of `n` rows, then the part with a memory.
    fn run(m: &DeltaNet, x: &Tensor, state: &SeqState) -> (Tensor, SeqState) {
        let conv_dim = 2 * m.n_k_heads * m.head_dim + m.n_v_heads * m.head_dim;
        let qkv_gate = m.qkv_gate.forward(x).unwrap();
        let ba = m.beta_alpha.forward(x).unwrap();
        let nv = m.n_v_heads;
        m.mix_seq(
            &qkv_gate.narrow(1, 0, conv_dim).unwrap(),
            &ba.narrow(1, 0, nv).unwrap(),
            &ba.narrow(1, nv, nv).unwrap(),
            state,
        )
        .unwrap()
    }

    fn flat(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1().unwrap()
    }

    /// Two sequences share a batch by each running its own rows with its own
    /// state. Interleaving their work (the second one's rows in between the
    /// first one's pieces) changes nothing for either.
    #[test]
    fn sequences_do_not_see_each_other() {
        let m = tiny();
        let dev = Device::Cpu;
        let xs = Tensor::randn(0f32, 1.0, (9, 8), &dev).unwrap();
        let ys = Tensor::randn(0f32, 1.0, (6, 8), &dev).unwrap();
        let part = |t: &Tensor, a, n| t.narrow(0, a, n).unwrap().contiguous().unwrap();

        // each alone, all rows at once
        let (x_alone, x_end) = run(&m, &xs, &zero_state(&m));
        let (y_alone, y_end) = run(&m, &ys, &zero_state(&m));

        // together: x in two pieces with y's work between them
        let (x1, sx) = run(&m, &part(&xs, 0, 5), &zero_state(&m));
        let (y_all, sy) = run(&m, &ys, &zero_state(&m));
        let (x2, sx) = run(&m, &part(&xs, 5, 4), &sx);
        let x_cat = Tensor::cat(&[x1, x2], 0).unwrap();

        let close = |a: &Tensor, b: &Tensor| {
            flat(a)
                .iter()
                .zip(flat(b))
                .all(|(p, q)| (p - q).abs() < 1e-5)
        };
        assert!(close(&x_cat, &x_alone));
        assert!(close(&y_all, &y_alone));
        assert!(close(&sx.ssm, &x_end.ssm) && close(&sx.conv, &x_end.conv));
        assert!(close(&sy.ssm, &y_end.ssm) && close(&sy.conv, &y_end.conv));
        // and the state really changed
        assert!(flat(&x_end.ssm).iter().any(|v| v.abs() > 1e-3));
    }

    /// Largest `|a - b|`, relative to the larger of 1 and the largest `|b|`.
    fn diff(a: &Tensor, b: &Tensor) -> f32 {
        assert_eq!(a.dims(), b.dims());
        let (a, b) = (flat(a), flat(b));
        let scale = b.iter().fold(1f32, |m, x| m.max(x.abs()));
        a.iter().zip(&b).fold(0f32, |m, (x, y)| {
            assert!(x.is_finite() && y.is_finite());
            m.max((x - y).abs())
        }) / scale
    }

    fn rows(n: usize, width: usize) -> Tensor {
        Tensor::randn(0f32, 1.0, (n, width), &Device::Cpu).unwrap()
    }

    /// Chunked and token by token agree, from an empty memory and from one
    /// that earlier tokens filled, whatever the length is to the chunk size.
    #[test]
    fn chunked_matches_token_by_token() {
        let m = tiny();
        let (nk, nv, d) = (m.n_k_heads, m.n_v_heads, m.head_dim);
        let conv_dim = 2 * nk * d + nv * d;
        let used = {
            let (qkv, ba) = (rows(13, conv_dim), rows(13, 2 * nv));
            let beta = ba.narrow(1, 0, nv).unwrap();
            let alpha = ba.narrow(1, nv, nv).unwrap();
            let (_, state) = m
                .mix_seq_by(&qkv, &beta, &alpha, &zero_state(&m), None)
                .unwrap();
            state
        };
        assert!(flat(&used.ssm).iter().any(|v| v.abs() > 1e-3));
        let mut worst = 0f32;
        for n in [1, 2, 7, 63, 64, 65, 128, 200] {
            for state in [&zero_state(&m), &used] {
                let qkv = rows(n, conv_dim);
                // alpha well below zero in places: decays near 1, so that
                // the memory reaches across chunks.
                let beta = rows(n, nv);
                let alpha = (rows(n, nv) - 3.0).unwrap();
                let run = |chunk| m.mix_seq_by(&qkv, &beta, &alpha, state, chunk).unwrap();
                let (out, end) = run(None);
                // the real chunk size, and small ones for more boundaries
                for chunk in [CHUNK, 5, 1] {
                    let (o, e) = run(Some(chunk));
                    let here = diff(&o, &out).max(diff(&e.ssm, &end.ssm));
                    assert!(here < 1e-4, "n {n}, chunk {chunk}: {here}");
                    assert_eq!(flat(&e.conv), flat(&end.conv));
                    worst = worst.max(here);
                }
            }
        }
        println!("chunked against token by token: max relative difference {worst:e}");
    }

    /// The hardest triangular system: one key over and over, written fully
    /// (`beta` near 1) and never forgotten.
    #[test]
    fn chunked_holds_for_repeated_keys() {
        let (n, nv, d) = (200, 4, 4);
        let dev = Device::Cpu;
        let q = (Tensor::ones((n, nv, d), DType::F32, &dev).unwrap() * 0.25).unwrap();
        let k = (Tensor::ones((n, nv, d), DType::F32, &dev).unwrap() * 0.5).unwrap();
        let v = Tensor::randn(0f32, 1.0, (n, nv, d), &dev).unwrap();
        let s = Tensor::randn(0f32, 1.0, (nv, d, d), &dev).unwrap();
        for (beta, g) in [(1.0f32, 0.0f32), (0.5, 0.0), (0.01, -0.001), (1.0, -200.0)] {
            let beta = Tensor::full(beta, (n, nv), &dev).unwrap();
            let g = Tensor::full(g, (n, nv), &dev).unwrap();
            let (o1, s1) = delta_rule_by_token(&q, &k, &v, &g, &beta, s.clone()).unwrap();
            let (o2, s2) = delta_rule_chunked(&q, &k, &v, &g, &beta, s.clone(), CHUNK).unwrap();
            assert!(diff(&o2, &o1) < 1e-4, "{}", diff(&o2, &o1));
            assert!(diff(&s2, &s1) < 1e-4, "{}", diff(&s2, &s1));
        }
    }

    /// Tokens per second of one layer's recurrent part (convolution and delta
    /// rule), both ways, on the CPU. The shapes default to Qwen4-35B-A3B's
    /// (`ssm.group_count`, `ssm.time_step_rank`, `ssm.state_size`); set
    /// `AIE_BENCH_K_HEADS`, `_V_HEADS`, `_HEAD_DIM` or `_CONV` for others.
    ///
    /// `cargo test --release -p aie-candle --lib bench_delta_rule -- --ignored --nocapture`
    #[test]
    #[ignore = "a benchmark"]
    fn bench_delta_rule() {
        let get = |name: &str, default: usize| {
            std::env::var(format!("AIE_BENCH_{name}"))
                .ok()
                .map_or(default, |v| v.parse().expect("a number"))
        };
        let mut m = tiny();
        m.n_k_heads = get("K_HEADS", 16);
        m.n_v_heads = get("V_HEADS", 32);
        m.head_dim = get("HEAD_DIM", 128);
        m.conv_kernel = get("CONV", 4);
        let (nv, d) = (m.n_v_heads, m.head_dim);
        let conv_dim = 2 * m.n_k_heads * d + nv * d;
        let cpu = Device::Cpu;
        m.conv1d = Tensor::randn(0f32, 0.5, (conv_dim, m.conv_kernel), &cpu).unwrap();
        m.a = Tensor::full(-1f32, nv, &cpu).unwrap();
        m.dt_bias = Tensor::zeros(nv, DType::F32, &cpu).unwrap();
        for n in [1, 8, 64, 256, 512] {
            let (qkv, beta, alpha) = (rows(n, conv_dim), rows(n, nv), rows(n, nv));
            let rate = |chunk| {
                let state = zero_state(&m);
                let start = std::time::Instant::now();
                let mut runs = 0;
                while runs == 0 || start.elapsed().as_secs_f64() < 2.0 {
                    m.mix_seq_by(&qkv, &beta, &alpha, &state, chunk).unwrap();
                    runs += 1;
                }
                (n * runs) as f64 / start.elapsed().as_secs_f64()
            };
            println!(
                "n {n:4}: token by token {:7.0} tok/s, chunked {:7.0} tok/s",
                rate(None),
                rate(Some(CHUNK))
            );
        }
    }
}
