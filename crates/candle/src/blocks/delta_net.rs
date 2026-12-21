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
//! # Conventions of the file (found by comparing with the goldens)
//!
//! - The converter reordered the value heads from "grouped by key head"
//!   (Hugging Face: value head `h` uses key head `h / ratio`) to "tiled"
//!   (value head `h` uses key head `h % n_k_heads`), in every tensor that has
//!   a value-head axis. So here key heads are repeated as `[K0, K1, K0, K1]`.
//!   Our `ssm_state` therefore holds value heads in that tiled order too.
//! - `ssm_state` is `(n_v_heads, head_dim_k, head_dim_v)` row-major; `conv`
//!   is `(conv_kernel - 1, conv_dim)`: one row per past token, oldest first.
//! - The convolution's tap `j` (column `j` of `ssm_conv1d`) multiplies the
//!   input `conv_kernel - 1 - j` tokens ago: the last column is "now".

use super::step::StepCx;
use super::{Block, StateNeed};
use crate::config::SsmConfig;
use crate::recurrent::StateBuf;
use candle_core::quantized::QMatMul;
use candle_core::{DType, Module, Result, Tensor};
use candle_nn::ops::sigmoid;
use std::any::Any;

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
    ///   f32 (llama.cpp's `n_embd_s`: `head_v_dim * head_v_dim * num_v_heads`);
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
        let keep = g.exp()?;

        // 4. The delta rule, token by token (`S` is `(nv, d, d)`).
        let mut s = state.ssm.reshape((nv, d, d))?;
        let mut outs = Vec::with_capacity(n);
        for t in 0..n {
            let at = |x: &Tensor| x.narrow(0, t, 1);
            let (q_t, k_t, v_t) = (
                at(&q)?.squeeze(0)?,
                at(&k)?.squeeze(0)?,
                at(&v)?.squeeze(0)?,
            );
            let keep_t = at(&keep)?.reshape((nv, 1, 1))?;
            let beta_t = at(&beta)?.reshape((nv, 1))?;
            s = s.broadcast_mul(&keep_t)?;
            // what the memory says about k: sum over the key axis of S * k
            let v_old = s.broadcast_mul(&k_t.unsqueeze(2)?)?.sum(1)?;
            let delta = (v_t - v_old)?.broadcast_mul(&beta_t)?;
            // S += k delta^T (an outer product per head)
            s = (s + k_t.unsqueeze(2)?.broadcast_mul(&delta.unsqueeze(1)?)?)?;
            outs.push(
                s.broadcast_mul(&q_t.unsqueeze(2)?)?
                    .sum(1)?
                    .reshape((1, nv * d))?,
            );
        }
        let core = Tensor::cat(&outs, 0)?;
        Ok((
            core,
            SeqState {
                ssm: s,
                conv: new_conv,
            },
        ))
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
        // The projections have no memory: all the batch's rows at once.
        let qkv_gate = self.qkv_gate.forward(&x)?;
        let ba = self.beta_alpha.forward(&x)?;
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
            let (core, state) = self.mix_seq(
                &qkv.narrow(0, row, n)?,
                &beta.narrow(0, row, n)?,
                &alpha.narrow(0, row, n)?,
                &state,
            )?;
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
        let y = self.gated_norm(&core, &z)?;
        self.out.forward(&y)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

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
}
