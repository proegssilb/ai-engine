//! PLE: per-layer embeddings from hashed n-grams (`qwen4exp`).
//!
//! The previous tokens of each position (an n-gram, restarted after the
//! end-of-text token) are hashed into rows of one huge table
//! (`per_layer_token_embd`: `head_dim` wide, a few hundred million rows). The
//! rows are mixed with a short causal convolution and the layer's key/value
//! projections and added to the residual streams of the layers listed in
//! `ple.layers`.
//!
//! **The table never goes on a GPU and is never read whole.** A step reads a
//! few rows per token, so the loader keeps a [`PleTable`] (the file, an
//! offset, a type, a size) and nothing else; the bytes stay in the file and
//! the page cache. The table is counted as [`Allocated::table_disk`], not as
//! weights. The small tensors (key, value, convolution, norms) load as usual.
//!
//! # Interface (what the hyper-connection residual wires)
//!
//! PLE is **not** a one-stream block. It is the first sublayer of its layer,
//! with no norm, no [`HyperMix`](super::hyper::HyperMix) and no post-norm
//! (`Sublayer { pre_norm: None, post_norm: None, hyper: None }`), and:
//!
//! - **input** `x`: the layer's full residual, `(rows, streams * n_embd)`,
//!   stream-major (`layer.{i}.in` in the goldens), f32. It is the *query* of
//!   the gate. Nothing normalizes it first;
//! - **output**: what PLE adds to the streams, `(rows, streams * n_embd)`,
//!   `gated + silu(conv)` (`layer.{i}.ple.out`). `Residual::Hyper` computes
//!   `h = h + block.forward(h)` for it, as `Residual::Plain` does;
//! - the token ids come from `cx.work[seq].tokens` (the new tokens of each
//!   sequence, rows `cx.spans[seq]`), the number of earlier tokens from
//!   `cx.spans[seq].start`.
//!
//! Math, per row (`H = n_embd`, `S = streams`): the n-gram rows `emb`
//! (`n_heads * head_dim = H` wide) give `key = norm_key(key_proj(emb))` and
//! `value = value_proj(emb)`; per stream `s = <key_s, norm_query(x)_s> /
//! sqrt(H)`, `gate_s = sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))`,
//! `gated_s = gate_s * value`; `y = norm_conv(gated)` goes through the
//! depthwise causal convolution (taps dilated by `ngram_size`, then silu);
//! the output is `gated + silu(conv(y))`.
//!
//! [`Allocated::table_disk`]: crate::accounting::Allocated::table_disk

use super::step::StepCx;
use super::{Block, StateNeed};
use crate::config::PleConfig;
use crate::ops;
use crate::recurrent::StateBuf;
use aie_kernels::qwen4::{self as fused, Op as Elem};
use candle_core::quantized::ggml_file::qtensor_from_ggml;
use candle_core::quantized::{GgmlDType, QMatMul};
use candle_core::{D, DType, Device, Module, Result, Tensor, bail};
use std::any::Any;
use std::fs::File;
use std::sync::Arc;

/// How the rows of the table are stored: a type candle has, or IQ4_NL, which
/// it lacks and [`dequantize_iq4_nl`] decodes.
#[derive(Clone, Copy, Debug)]
pub(crate) enum RowType {
    Candle(GgmlDType),
    Iq4Nl,
}

impl RowType {
    /// (values per block, bytes per block).
    fn block(self) -> (usize, usize) {
        match self {
            RowType::Candle(t) => (t.block_size().max(1), t.type_size()),
            RowType::Iq4Nl => (IQ4_NL_VALUES, IQ4_NL_BYTES),
        }
    }
}

/// Rows of the n-gram table, read from the file when needed.
pub(crate) struct PleTable {
    pub(crate) file: Arc<File>,
    /// For error messages: the file and the tensor.
    pub(crate) label: String,
    /// Absolute offset of the first byte of the table in the file.
    pub(crate) offset: u64,
    pub(crate) dtype: RowType,
    pub(crate) n_rows: usize,
    /// Values per row.
    pub(crate) width: usize,
}

impl PleTable {
    /// Bytes of one row (a row is whole blocks: checked when it was opened).
    pub(crate) fn row_bytes(&self) -> usize {
        let (values, bytes) = self.dtype.block();
        self.width / values * bytes
    }

    /// The stored bytes of row `row` (not decoded) into `buf`, which must be
    /// [`row_bytes`](Self::row_bytes) long.
    pub(crate) fn read_row(&self, row: usize, buf: &mut [u8]) -> Result<()> {
        if row >= self.n_rows {
            bail!("{}: row {row} of {}", self.label, self.n_rows);
        }
        if buf.len() != self.row_bytes() {
            bail!(
                "{}: a buffer of {} bytes for a row of {}",
                self.label,
                buf.len(),
                self.row_bytes()
            );
        }
        let at = self.offset + (row * self.row_bytes()) as u64;
        std::os::unix::fs::FileExt::read_exact_at(&*self.file, buf, at)
            .map_err(|e| candle_core::Error::msg(format!("{}: {e}", self.label)))
    }
}

impl PleTable {
    /// The rows `rows`, decoded to f32 on `device`: `(rows.len(), width)`.
    /// Types: F32, F16, BF16, IQ4_NL and every quantization candle has.
    ///
    /// The rows are all over a table far bigger than RAM, so most are not in
    /// the page cache for a text not seen before. All are announced to the
    /// kernel first, so the disk fetches them side by side; read one by one
    /// without that, a prompt spends most of its time waiting.
    pub(crate) fn read_rows(&self, rows: &[usize], device: &Device) -> Result<Tensor> {
        let rb = self.row_bytes();
        if rows.len() > 1 {
            for &row in rows.iter().filter(|&&r| r < self.n_rows) {
                // a hint: without it the reads below are only slower
                let at = self.offset + (row * rb) as u64;
                let _ = aie_sys::read_ahead(&self.file, at, rb as u64);
            }
        }
        let mut raw = vec![0u8; rows.len() * rb];
        for (&row, buf) in rows.iter().zip(raw.chunks_exact_mut(rb)) {
            self.read_row(row, buf)?;
        }
        let shape = (rows.len(), self.width);
        match self.dtype {
            RowType::Candle(t) => {
                let q = qtensor_from_ggml(t, &raw, vec![shape.0, shape.1], &Device::Cpu)?;
                q.dequantize(&Device::Cpu)?.to_device(device)
            }
            RowType::Iq4Nl => {
                let mut values = Vec::with_capacity(shape.0 * shape.1);
                dequantize_iq4_nl(&raw, &mut values)?;
                Tensor::from_vec(values, shape, device)
            }
        }
    }
}

/// The PLE weights of one layer.
pub(crate) struct Ple {
    pub(crate) table: Arc<PleTable>,
    /// `(streams * n_embd, n_embd)`.
    pub(crate) key: QMatMul,
    /// `(n_embd, n_embd)`.
    pub(crate) value: QMatMul,
    /// The depthwise convolution over `streams * n_embd` channels, as stored
    /// (`conv_kernel` taps per channel, in the file's order).
    pub(crate) conv1d: Tensor,
    /// `streams * n_embd` gammas each, as f32.
    pub(crate) norm_conv: Tensor,
    pub(crate) norm_key: Tensor,
    pub(crate) norm_query: Tensor,
    /// The hash's parameters, the sizes of the table's heads, the token ids.
    pub(crate) params: PleConfig,
}

impl Ple {
    /// What one sequence keeps, given the model's `ple.*` settings and the
    /// width of the streams (`hc_streams * n_embd`, the convolution's channels):
    ///
    /// - `ple_conv`: the convolution's history, `(conv_kernel - 1) * ngram_size`
    ///   columns (its taps are dilated by the n-gram size, llama.cpp's `hist`)
    ///   of `hc_dim` channels;
    /// - `ple_prev`: the last `ngram_size - 1` token ids, which the hash needs
    ///   (llama.cpp reads them from the KV cells; there is no KV here). Kept
    ///   on the host, where the hash runs. Zeros at the start: the block
    ///   treats a sequence shorter than the window by its length, not by the
    ///   stored values.
    pub(crate) fn state_buffers(p: &PleConfig, hc_dim: usize) -> Vec<StateBuf> {
        vec![
            StateBuf::f32("ple_conv", (p.conv_kernel - 1) * p.ngram_size * hc_dim),
            StateBuf::host_u32("ple_prev", p.ngram_size - 1),
        ]
    }
}

impl Ple {
    /// [`forward_seq`](Self::forward_seq) of one token by the owned path's
    /// launches; `None` when a kernel doesn't take the sizes.
    fn forward_one_kernels(
        &self,
        x: &Tensor,
        tokens: &[u32],
        start: usize,
        (prev, conv_hist): (&[u32], &Tensor),
        n_embd: usize,
        eps: f32,
    ) -> Result<Option<(Tensor, Vec<u32>, Tensor)>> {
        let p = &self.params;
        let hc_dim = x.dim(1)?;
        let streams = hc_dim / n_embd;
        if !fused::conv_step_supported(hc_dim, p.conv_kernel, p.ngram_size) {
            aie_kernels::probe::refused("conv_step (PLE's sizes)")?;
            return Ok(None);
        }
        let (rows, new_prev) = ngram_rows(p, prev, tokens, start);
        let emb = self.table.read_rows(&rows, x.device())?;
        let emb = emb.reshape((1, p.n_heads() * p.head_dim))?;
        let key = ops::matvec(&self.key, &emb, true)?;
        let value = ops::matvec(&self.value, &emb, true)?;
        // one stream of a `(1, hc_dim)` row, normed with its own gammas
        let norm = |t: &Tensor, gamma: &Tensor, s: usize| -> Result<Tensor> {
            let gamma = gamma.narrow(0, s * n_embd, n_embd)?.contiguous()?;
            let part = match t.dim(1)? {
                w if w == n_embd => t.clone(),
                _ => t.narrow(1, s * n_embd, n_embd)?,
            };
            ops::rms_norm(&part, &gamma, eps)
        };
        let scale = (1.0 / (n_embd as f64).sqrt()) as f32;
        let mut gated = Vec::with_capacity(streams);
        let mut ys = Vec::with_capacity(streams);
        for s in 0..streams {
            let k = norm(&key, &self.norm_key, s)?;
            let q = norm(x, &self.norm_query, s)?;
            let dot = ops::matvec(&QMatMul::Tensor(k), &q, true)?;
            let g = fused::elementwise(
                Elem::MulSignedSqrtGate(scale),
                &value.contiguous()?,
                None,
                Some(&dot),
            )?;
            let Some(g) = g else {
                return Ok(None);
            };
            ys.push(norm(&g, &self.norm_conv, s)?);
            gated.push(g);
        }
        let gated = Tensor::cat(&gated, 1)?;
        let y = Tensor::cat(&ys, 1)?.flatten_all()?;
        // the kernel updates the history in place: a copy of it
        let history = conv_hist.flatten_all()?.force_contiguous()?;
        let conv1d = self.conv1d.reshape((hc_dim, p.conv_kernel))?;
        let conv1d = conv1d.to_dtype(DType::F32)?.contiguous()?;
        let conv = fused::conv_step(&y, &conv1d, &history, p.ngram_size, true)?;
        let Some(conv) = conv else {
            return Ok(None);
        };
        let out = (gated + conv.reshape((1, hc_dim))?)?;
        let history = history.reshape(conv_hist.shape())?;
        Ok(Some((out, new_prev, history)))
    }

    /// One sequence's contribution: `x` is its rows of the residual,
    /// `(n, hc_dim)`; `tokens` its new token ids; `start` how many tokens
    /// came before them; `prev` and `conv_hist` the state before this step.
    fn forward_seq(
        &self,
        x: &Tensor,
        tokens: &[u32],
        start: usize,
        (prev, conv_hist): (&[u32], &Tensor),
        n_embd: usize,
        eps: f32,
    ) -> Result<(Tensor, Vec<u32>, Tensor)> {
        let p = &self.params;
        let dev = x.device();
        let n = tokens.len();
        let hc_dim = x.dim(1)?;
        let streams = hc_dim / n_embd;

        // 1. hash the n-grams and read their rows: `(n, n_heads * head_dim)`
        let (rows, new_prev) = ngram_rows(p, prev, tokens, start);
        let emb = self.table.read_rows(&rows, dev)?;
        let emb = emb.reshape((n, p.n_heads() * p.head_dim))?;

        // 2. gate: per stream, key . query, signed square root, sigmoid
        let key = grouped_rms_norm(&self.key.forward(&emb)?, &self.norm_key, streams, eps)?;
        let value = self.value.forward(&emb)?; // (n, H)
        let query = grouped_rms_norm(x, &self.norm_query, streams, eps)?;
        let s = (key.reshape((n, streams, n_embd))? * query.reshape((n, streams, n_embd))?)?
            .sum_keepdim(D::Minus1)?
            .affine(1.0 / (n_embd as f64).sqrt(), 0.0)?; // (n, S, 1)
        let sign = (s.gt(0f32)?.to_dtype(DType::F32)? - s.lt(0f32)?.to_dtype(DType::F32)?)?;
        let gate =
            candle_nn::ops::sigmoid(&(s.abs()?.clamp(1e-6, f64::INFINITY)?.sqrt()? * sign)?)?;
        let gated = gate
            .broadcast_mul(&value.unsqueeze(1)?)? // (n, S, H)
            .reshape((n, hc_dim))?;

        // 3. depthwise causal convolution, taps dilated by the n-gram size:
        //    out[t] = sum_k w[k] * y[t - (K-1-k) * dilation]. `padded` is the
        //    history then this step's rows, so tap k reads `padded[k*d + t]`.
        let y = grouped_rms_norm(&gated, &self.norm_conv, streams, eps)?;
        let k = p.conv_kernel;
        let hist = (k - 1) * p.ngram_size;
        let padded = Tensor::cat(&[conv_hist, &y], 0)?;
        let w = self.conv1d.reshape((hc_dim, k))?;
        let mut conv = None;
        for tap in 0..k {
            let part = padded
                .narrow(0, tap * p.ngram_size, n)?
                .broadcast_mul(&w.narrow(1, tap, 1)?.reshape((1, hc_dim))?)?;
            conv = Some(match conv {
                None => part,
                Some(c) => (c + part)?,
            });
        }
        let conv = candle_nn::ops::silu(&conv.expect("conv_kernel is not zero"))?;
        let new_hist = padded.narrow(0, n, hist)?.contiguous()?;

        Ok(((gated + conv)?, new_prev, new_hist))
    }
}

impl Block for Ple {
    fn kind(&self) -> &'static str {
        "ple"
    }

    fn state(&self) -> StateNeed {
        StateNeed::Recurrent {
            buffers: Self::state_buffers(
                &self.params,
                self.conv1d.elem_count() / self.params.conv_kernel,
            ),
        }
    }

    /// See the module's "Interface": `x` and the result are
    /// `(rows, streams * n_embd)`. State: `ple_conv` is the convolution's
    /// history `(hist, hc_dim)` (oldest row first), `ple_prev` the previous
    /// `ngram_size - 1` token ids, oldest first.
    fn forward(&self, x: &Tensor, cx: &mut StepCx<'_, '_>) -> Result<Tensor> {
        let p = &self.params;
        let (rows, hc_dim) = x.dims2()?;
        let x = x.to_dtype(DType::F32)?;
        let n_embd = cx.weights.cfg.n_embd;
        if hc_dim % n_embd != 0 || self.conv1d.elem_count() != hc_dim * p.conv_kernel {
            bail!("ple: input is {hc_dim} wide, the weights are for another width");
        }
        let hist = (p.conv_kernel - 1) * p.ngram_size;
        let eps = cx.weights.cfg.rms_eps;
        let kernels = cx.kernels(&x);
        let mut out = Vec::with_capacity(cx.spans.len());
        let mut at = 0;
        for (seq, span) in cx.spans.iter().enumerate() {
            if span.row != at {
                bail!("ple: sequences' rows are not in order");
            }
            at += span.n;
            let tokens = cx.work[seq].tokens;
            if tokens.len() != span.n {
                bail!("ple: {} tokens for {} rows", tokens.len(), span.n);
            }
            let prev = cx.state_ids(seq, "ple_prev")?.to_vec();
            let conv_hist = cx
                .state_get(seq, "ple_conv")?
                .to_dtype(DType::F32)?
                .reshape((hist, hc_dim))?;
            let xs = x.narrow(0, span.row, span.n)?;
            let state = (&prev[..], &conv_hist);
            let fused = if kernels {
                self.forward_one_kernels(&xs, tokens, span.start, state, n_embd, eps)?
            } else {
                None
            };
            let (y, new_prev, new_hist) = match fused {
                Some(out) => out,
                None => self.forward_seq(&xs, tokens, span.start, state, n_embd, eps)?,
            };
            cx.set_state_ids(seq, "ple_prev", &new_prev)?;
            cx.state_set(seq, "ple_conv", &new_hist.flatten_all()?)?;
            out.push(y);
        }
        if at != rows {
            bail!("ple: the sequences cover {at} of {rows} rows");
        }
        match out.len() {
            1 => Ok(out.remove(0)),
            _ => Tensor::cat(&out, 0),
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// RMS norm over each stream (`n_embd` values) of `x`, `(rows, streams *
/// n_embd)`, times `gamma` (one per channel, `streams * n_embd`).
fn grouped_rms_norm(x: &Tensor, gamma: &Tensor, streams: usize, eps: f32) -> Result<Tensor> {
    let (rows, width) = x.dims2()?;
    let g = x.reshape((rows, streams, width / streams))?;
    let ms = g.sqr()?.mean_keepdim(D::Minus1)?;
    let normed = g.broadcast_div(&(ms + f64::from(eps))?.sqrt()?)?;
    normed.reshape((rows, width))?.broadcast_mul(gamma)
}

/// The table rows of the new `tokens` of a sequence that had `start` tokens
/// (`n_heads` rows each, in order), and the "previous tokens" after them:
/// the last `ngram_size - 1` of `prev` then `tokens` (zeros fill up). `prev`
/// is that list before the step. The owned decode path hashes with this too.
pub(crate) fn ngram_rows(
    p: &PleConfig,
    prev: &[u32],
    tokens: &[u32],
    start: usize,
) -> (Vec<usize>, Vec<u32>) {
    let n_prev = p.ngram_size - 1;
    let known = start.min(n_prev);
    let mut ids = prev[n_prev - known..].to_vec();
    ids.extend_from_slice(tokens);
    let mut rows = Vec::with_capacity(tokens.len() * p.n_heads());
    for g in known..known + tokens.len() {
        rows.extend(hash_rows(p, &ids, g));
    }
    let mut all = prev.to_vec();
    all.extend_from_slice(tokens);
    let new_prev = all[all.len() - n_prev..].to_vec();
    (rows, new_prev)
}

/// The table rows of the token at index `g` of `ids` (earlier tokens of its
/// sequence first, then the new ones): one per head, `n_heads` in all.
///
/// llama.cpp's `llm_graph_input_qwen4exp_ple::set_input` and the reference's
/// `Qwen4MoeTextNGramEmbedding`: the window is the token and its
/// `ngram_size - 1` predecessors; an end-of-text token (or the start of the
/// sequence) cuts it, and everything beyond the cut reads as end-of-text
/// (the end-of-text token itself does not cut its own window). For each
/// order `n` from 2, `mixed = xor over j < n of ctx[j] * multiplier[j]` (64
/// bits, wrapping), and head `h` of that order reads row
/// `mixed % vocab[h] + offset[h]`.
pub(crate) fn hash_rows(p: &PleConfig, ids: &[u32], g: usize) -> Vec<usize> {
    let eos = u64::from(p.eos_token_id);
    let mut ctx = vec![u64::from(ids[g])];
    let mut cut = false;
    for s in 1..p.ngram_size {
        let t = if cut || s > g {
            None
        } else {
            Some(u64::from(ids[g - s]))
        };
        cut = t.is_none_or(|t| t == eos);
        ctx.push(if cut { eos } else { t.unwrap_or(eos) });
    }
    let mut rows = Vec::with_capacity(p.n_heads());
    for n in 2..=p.ngram_size {
        let mixed = ctx[1..n]
            .iter()
            .zip(&p.layer_multipliers[1..n])
            .fold(ctx[0].wrapping_mul(p.layer_multipliers[0]), |m, (t, k)| {
                m ^ t.wrapping_mul(*k)
            });
        for h in (n - 2) * p.heads_per_ngram..(n - 1) * p.heads_per_ngram {
            rows.push((mixed % p.head_vocab_sizes[h] + p.head_offsets[h]) as usize);
        }
    }
    rows
}

/// Values and bytes of one IQ4_NL block.
pub(crate) const IQ4_NL_VALUES: usize = 32;
pub(crate) const IQ4_NL_BYTES: usize = 18;

/// The values a 4-bit IQ4_NL index stands for (ggml's `kvalues_iq4nl`).
const IQ4_NL_KVALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// IQ4_NL (candle has no such type): 32 values per 18-byte block, an f16
/// scale and 16 bytes of two 4-bit indices into a table of 16 non-linear
/// values. Low nibbles are values 0..16 of the block, high nibbles 16..32
/// (ggml-quants.c `dequantize_row_iq4_nl`). Appends to `out`.
pub(crate) fn dequantize_iq4_nl(bytes: &[u8], out: &mut Vec<f32>) -> Result<()> {
    if !bytes.len().is_multiple_of(IQ4_NL_BYTES) {
        bail!("IQ4_NL data of {} bytes is not whole blocks", bytes.len());
    }
    for b in bytes.as_chunks::<IQ4_NL_BYTES>().0 {
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let mut values = [0f32; IQ4_NL_VALUES];
        let (lo, hi) = values.split_at_mut(IQ4_NL_VALUES / 2);
        for ((&q, lo), hi) in b[2..].iter().zip(lo).zip(hi) {
            *lo = d * f32::from(IQ4_NL_KVALUES[usize::from(q & 15)]);
            *hi = d * f32::from(IQ4_NL_KVALUES[usize::from(q >> 4)]);
        }
        out.extend(values);
    }
    Ok(())
}

/// IEEE half to single.
fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((h >> 10) & 31);
    let frac = f32::from(h & 1023);
    match exp {
        0 => sign * frac * 2f32.powi(-24),
        31 if frac == 0.0 => sign * f32::INFINITY,
        31 => f32::NAN,
        _ => sign * (1.0 + frac / 1024.0) * 2f32.powi(exp - 15),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// A row is read from where the table's bytes are, and nowhere else.
    #[test]
    fn rows_are_read_from_the_file() {
        let path = std::env::temp_dir().join(format!("aie-ple-table-{}", std::process::id()));
        // 5 junk bytes, then 3 rows of 4 f32
        let mut f = File::create(&path).unwrap();
        f.write_all(&[9; 5]).unwrap();
        for v in 0..12u32 {
            f.write_all(&(v as f32).to_le_bytes()).unwrap();
        }
        drop(f);
        let table = PleTable {
            file: Arc::new(File::open(&path).unwrap()),
            label: "test".into(),
            offset: 5,
            dtype: RowType::Candle(GgmlDType::F32),
            n_rows: 3,
            width: 4,
        };
        assert_eq!(table.row_bytes(), 16);
        let mut buf = [0u8; 16];
        table.read_row(2, &mut buf).unwrap();
        let row: Vec<f32> = buf
            .chunks(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(row, [8.0, 9.0, 10.0, 11.0]);
        assert!(table.read_row(3, &mut buf).is_err());
        assert!(table.read_row(0, &mut buf[..8]).is_err());
        let _ = std::fs::remove_file(&path);
    }

    /// The hash against a plain-Python transcription of the reference
    /// (`Qwen4MoeTextNGramEmbedding.forward`, signed 64-bit `torch.remainder`)
    /// on made-up constants (multipliers below 2^63 / vocabulary, as the real ones are, so
    /// signed and unsigned arithmetic agree): ids [5, 9, 200, 7, 31, 248000, 12], where 7 is
    /// the end-of-text token, so token 4's window is cut after itself.
    #[test]
    fn hash_rows_match_the_reference() {
        let p = PleConfig {
            layers: vec![1],
            ngram_size: 3,
            heads_per_ngram: 3,
            conv_kernel: 4,
            eos_token_id: 7,
            image_token_id: None,
            head_dim: 4,
            layer_multipliers: vec![5124095575371, 2241791814513, 20496381767251],
            head_offsets: vec![0, 101, 204, 311, 420, 533],
            head_vocab_sizes: vec![101, 103, 107, 109, 113, 127],
        };
        let ids = [5, 9, 200, 7, 31, 248000, 12];
        let want: [[usize; 6]; 7] = [
            [30, 126, 232, 367, 507, 635],
            [55, 125, 276, 401, 466, 597],
            [12, 194, 218, 388, 456, 534],
            [21, 119, 228, 398, 448, 576],
            [22, 123, 214, 385, 424, 615],
            [21, 158, 283, 412, 478, 640],
            [49, 104, 286, 335, 472, 612],
        ];
        for (g, w) in want.iter().enumerate() {
            assert_eq!(hash_rows(&p, &ids, g), w, "token {g}");
        }
    }

    /// IQ4_NL: scale 0.5, bytes `j | (15 - j) << 4`; low nibbles are values
    /// 0..16 of the block, high nibbles 16..32, each `0.5 * kvalues[nibble]`.
    #[test]
    fn iq4_nl_block_dequantizes() {
        let mut block = vec![0x00, 0x38];
        block.extend((0..16u8).map(|j| j | ((15 - j) << 4)));
        let mut out = Vec::new();
        dequantize_iq4_nl(&block, &mut out).unwrap();
        assert_eq!(out.len(), 32);
        assert_eq!(out[0], -63.5); // kvalues[0] = -127
        assert_eq!(out[8], 0.5); // kvalues[8] = 1
        assert_eq!(out[15], 56.5); // kvalues[15] = 113
        assert_eq!(out[16], 56.5); // high nibble of byte 0 is 15
        assert_eq!(out[24], -5.0); // high nibble of byte 8 is 7: -10
        assert_eq!(out[31], -63.5);
        assert!(dequantize_iq4_nl(&block[..17], &mut out).is_err());
    }

    /// A table of IQ4_NL rows: 18 bytes per 32 values, rows read by index.
    #[test]
    fn iq4_nl_rows_are_read_and_decoded() {
        let path = std::env::temp_dir().join(format!("aie-ple-iq4-{}", std::process::id()));
        // 3 rows of 64 values (2 blocks): in row r every index is r, scale 1
        let mut bytes = Vec::new();
        for r in 0..3u8 {
            for _ in 0..2 {
                bytes.extend(0x3C00u16.to_le_bytes());
                bytes.extend([r * 0x11; 16]);
            }
        }
        std::fs::write(&path, &bytes).unwrap();
        let table = PleTable {
            file: Arc::new(File::open(&path).unwrap()),
            label: "test".into(),
            offset: 0,
            dtype: RowType::Iq4Nl,
            n_rows: 3,
            width: 64,
        };
        assert_eq!(table.row_bytes(), 36);
        let t = table.read_rows(&[2, 0], &Device::Cpu).unwrap();
        assert_eq!(t.dims(), [2, 64]);
        let v: Vec<Vec<f32>> = t.to_vec2().unwrap();
        assert_eq!(v, [vec![-83.0; 64], vec![-127.0; 64]]);
        assert!(table.read_rows(&[3], &Device::Cpu).is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn f16_decodes() {
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert!(f16_to_f32(0x7C00).is_infinite());
    }

    /// `read_rows` decodes F32, F16, BF16 and a quantized type (Q5_0: scale
    /// f16, 4 high bits, 16 bytes of low nibbles; 32 values in 22 bytes).
    #[test]
    fn rows_are_decoded() {
        let path = std::env::temp_dir().join(format!("aie-ple-dec-{}", std::process::id()));
        // f16 1.0 = 0x3C00, bf16 1.0 = 0x3F80
        let f16: Vec<u8> = [0x3C00u16, 0xC000]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let bf16: Vec<u8> = [0x3F80u16, 0xC000]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        // Q5_0 block: d = 2.0, qh = 0 (fifth bits clear), nibble q -> d * (q - 16)
        let mut q5 = vec![0x00, 0x40, 0, 0, 0, 0];
        q5.extend((0..16u8).map(|j| j | ((15 - j) << 4)));
        let cases: [(GgmlDType, usize, Vec<u8>); 3] = [
            (GgmlDType::F16, 2, f16),
            (GgmlDType::BF16, 2, bf16),
            (GgmlDType::Q5_0, 32, q5),
        ];
        for (dtype, width, bytes) in cases {
            std::fs::write(&path, &bytes).unwrap();
            let table = PleTable {
                file: Arc::new(File::open(&path).unwrap()),
                label: "test".into(),
                offset: 0,
                dtype: RowType::Candle(dtype),
                n_rows: 1,
                width,
            };
            let t = table.read_rows(&[0, 0], &Device::Cpu).unwrap();
            let v: Vec<f32> = t.flatten_all().unwrap().to_vec1().unwrap();
            match dtype {
                GgmlDType::Q5_0 => {
                    assert_eq!(v[0], -32.0); // 2.0 * (0 - 16)
                    assert_eq!(v[1], -30.0);
                    assert_eq!(v[16], -2.0); // high nibble of byte 0: 15
                    assert_eq!(v[32], -32.0); // the second copy of the row
                }
                _ => assert_eq!(v, [1.0, -2.0, 1.0, -2.0], "{dtype:?}"),
            }
        }
        let _ = std::fs::remove_file(&path);
    }
}
