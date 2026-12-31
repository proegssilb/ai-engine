//! QSA: sparse attention of every fourth layer. An indexer scores blocks of
//! `compress_ratio` cached tokens for each query, and the attention reads
//! only the `top_k` best (plus the unfinished block at the end).
//!
//! Shapes as the file gives them (candle lists rows first):
//!
//! - `attn_q` `(2 * n_head * head_dim, n_embd)`: the queries and the output
//!   gate **interleaved per head** (head 0's query, head 0's gate, head
//!   1's query, ...): a block that wants them apart must un-interleave;
//! - `attn_k`, `attn_v` `(n_kv_head * head_dim, n_embd)`;
//! - `attn_output` `(n_embd, n_head * head_dim)`;
//! - `attn_q_norm`, `attn_k_norm` `(head_dim)`;
//! - the indexer: `q_proj` `(n_head * key_length, n_embd)`, `k_proj`
//!   `(key_length, n_embd)` (one key head), and a norm `(key_length)` each
//!   for the queries and the keys.

use super::step::StepCx;
use super::{Block, StateNeed};
use crate::kv::{BLOCK_SIZE, BlockPool, SeqKv, pooled_stride};
use crate::ops;
use crate::owned_util::{BUCKET, qsa_dense_keys};
use aie_kernels::qwen4::{self as fused, Op as Elem};
use candle_core::quantized::QMatMul;
use candle_core::{DType, Device, Result, Tensor, bail};
use candle_nn::Module;
use std::any::Any;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// The indexer that picks which cached tokens a query reads.
pub(crate) struct Indexer {
    pub(crate) q_proj: QMatMul,
    pub(crate) k_proj: QMatMul,
    pub(crate) q_norm: Tensor,
    pub(crate) k_norm: Tensor,
    pub(crate) n_head: usize,
    pub(crate) head_dim: usize,
    /// Tokens kept per query.
    pub(crate) top_k: usize,
}

pub(crate) struct Qsa {
    pub(crate) wq: QMatMul,
    pub(crate) wk: QMatMul,
    pub(crate) wv: QMatMul,
    pub(crate) wo: QMatMul,
    pub(crate) q_norm: Tensor,
    pub(crate) k_norm: Tensor,
    pub(crate) indexer: Indexer,
    pub(crate) n_head: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    /// Tokens per block of pooled indexer keys.
    pub(crate) compress_ratio: usize,
    /// How many leading values of a head are rotated (the rest pass
    /// through), for the attention and for the indexer alike.
    pub(crate) rope_dim: usize,
    /// How M-RoPE shares the rotated pairs among time, height and width.
    pub(crate) rope_sections: [usize; 4],
    pub(crate) rope_base: f32,
    pub(crate) rope_scale: f32,
    pub(crate) rms_eps: f32,
    /// Test hook: keep the selection of the last step (see
    /// [`record_selection`](Self::record_selection)).
    pub(crate) record: Recorder,
}

/// What the test hook keeps of the last step's selection.
#[derive(Default)]
pub(crate) struct Recorder {
    on: AtomicBool,
    last: Mutex<Option<(usize, Vec<i64>)>>,
}

impl Qsa {
    pub(crate) fn record_selection(&self, on: bool) {
        self.record.on.store(on, Ordering::Relaxed);
    }

    /// `(width, flat rows)` of the last step's selection, see
    /// `BlockSession::last_selection`. With several sequences in a step it
    /// is the last one's.
    pub(crate) fn last_selection(&self) -> Option<(usize, Vec<i64>)> {
        self.record.last.lock().ok()?.clone()
    }

    /// The model's rotation (M-RoPE) of the first `rope_dim` values of each
    /// head of `x`, `(1, heads, n, d)`, for tokens at `positions`, each
    /// `[t, h, w]` (see `Images::position`): a rotation of pairs `(x[i], x[i +
    /// rope_dim / 2])`. The values past `rope_dim` are left alone.
    fn rotate(&self, x: &Tensor, positions: &[[usize; 3]]) -> Result<Tensor> {
        let d = x.dim(3)?;
        let rot = self.rope_dim.min(d);
        let (cos, sin) = ops::mrope_tables_at(
            positions,
            rot,
            self.rope_base,
            self.rope_scale,
            self.rope_sections,
            x.device(),
        )?;
        let head = x.narrow(3, 0, rot)?.contiguous()?;
        let head = ops::rope(&head, &cos, &sin, false)?;
        if rot == d {
            Ok(head)
        } else {
            Tensor::cat(&[head, x.narrow(3, rot, d - rot)?], 3)
        }
    }

    /// The indexer's pooled keys of some complete blocks, `(n, key_length)`,
    /// from their tokens' raw keys, `(n * ratio, key_length)`; `first` is
    /// the first block's number in `seq`. A block's key is the mean of its raw keys,
    /// normed, then rotated to the position of the block's first token, and
    /// rounded to f16: llama.cpp keeps the pooled keys (like the raw ones) in
    /// an f16 cache. So does the pool, and a block is pooled once, by the
    /// step that completes it.
    fn pool_keys(&self, raw: &Tensor, seq: &SeqKv, first: usize) -> Result<Tensor> {
        let ratio = self.compress_ratio;
        let n_blocks = raw.dim(0)? / ratio;
        let ix = &self.indexer;
        let mean = (raw.reshape((n_blocks, ratio, ix.head_dim))?.sum(1)? / ratio as f64)?;
        let normed = ops::rms_norm(&mean, &ix.k_norm, self.rms_eps)?;
        let firsts: Vec<[usize; 3]> = (first..first + n_blocks)
            .map(|b| seq.images.position(b * ratio))
            .collect();
        // (n_blocks, d) -> (1, 1, n_blocks, d)
        let rotated = self.rotate(&normed.reshape((1, 1, n_blocks, ix.head_dim))?, &firsts)?;
        ops::round_f16(&rotated.reshape((n_blocks, ix.head_dim))?)
    }

    /// The positions each of `n` queries (the first at position `start`)
    /// attends to, as `n` rows of [`width`](Self::selection_width) entries.
    ///
    /// A query at position `p` may see the blocks that are complete with
    /// its own token, `(p + 1) / ratio` of them, in order of the indexer's
    /// score `sum over heads of relu(q . k) / sqrt(key_length)`; it keeps
    /// the best `top_k / ratio`, then also the unfinished block's tokens up
    /// to itself. As in transformers, the first part has one slot of
    /// `ratio` entries per kept block, in score order, and a slot with no
    /// block left to give is -1 throughout; the tail follows, padded to
    /// `ratio - 1` entries with -1.
    ///
    /// `q` is the normed, rotated indexer queries, `(n, heads, key_length)`,
    /// and `n_pooled` the blocks of `seq` that have a pooled key in layer
    /// `il`. The keys are read and scored a run of blocks at a time, so the
    /// device holds at most [`score_bytes`] of scores, whatever the context.
    fn select(
        &self,
        q: &Tensor,
        pool: &BlockPool,
        il: usize,
        seq: &SeqKv,
        n_pooled: usize,
        start: usize,
    ) -> Result<Vec<i64>> {
        let ratio = self.compress_ratio;
        let ix = &self.indexer;
        let n = q.dim(0)?;
        let slots = ix.top_k / ratio;
        let width = self.selection_width();
        // scores[r][b], row-major (n, n_pooled)
        let mut scores = vec![0f32; n * n_pooled];
        let step = (score_bytes() / (n * ix.n_head * 4)).max(1);
        for from in (0..n_pooled).step_by(step) {
            let nb = step.min(n_pooled - from);
            let k = pool.gather_pooled(il, seq, ratio, from, from + nb)?;
            let s = q
                .reshape((n * ix.n_head, ix.head_dim))?
                .matmul(&k.t()?)?
                .relu()?
                .reshape((n, ix.n_head, nb))?
                .sum(1)?
                / (ix.head_dim as f64).sqrt();
            let s = s?.flatten_all()?.to_vec1::<f32>()?;
            for (all, part) in scores.chunks_mut(n_pooled).zip(s.chunks(nb)) {
                all[from..from + nb].copy_from_slice(part);
            }
        }
        let mut out = vec![-1i64; n * width];
        let mut order: Vec<usize> = Vec::with_capacity(n_pooled);
        for r in 0..n {
            let row = &mut out[r * width..(r + 1) * width];
            let seen = start + r + 1; // tokens up to and including the query
            let complete = (seen / ratio).min(n_pooled);
            order.clear();
            order.extend(0..complete);
            // best first; the lower block wins an exact tie
            let s = &scores[r * n_pooled..(r + 1) * n_pooled];
            let best_first = |&a: &usize, &b: &usize| s[b].total_cmp(&s[a]).then(a.cmp(&b));
            if complete > slots && slots > 0 {
                order.select_nth_unstable_by(slots - 1, best_first);
                order.truncate(slots);
            }
            order.sort_unstable_by(best_first);
            for (slot, &b) in order.iter().take(slots).enumerate() {
                for j in 0..ratio {
                    row[slot * ratio + j] = (b * ratio + j) as i64;
                }
            }
            for (j, p) in (complete * ratio..seen).enumerate() {
                row[slots * ratio + j] = p as i64;
            }
            // the loader refuses a budget below one block, so a row is never
            // empty; but an empty row would be all -inf (NaN), so keep the
            // query's own position whatever the configuration
            if row.iter().all(|&p| p < 0) {
                row[0] = (seen - 1) as i64;
            }
        }
        Ok(out)
    }

    /// Whether a decode step's attention can run on the owned path's kernels:
    /// their limits, and the layer's caches in f16 on the GPU.
    fn kernels_take(&self, pool: &BlockPool, il: usize, device: &Device) -> bool {
        let ix = &self.indexer;
        let ratio = self.compress_ratio;
        let f16 = |t: &Tensor| t.dtype() == DType::F16 && t.device().same_device(device);
        let (k, v) = pool.layer(il);
        let caches = pool.aux_tensor(il).zip(pool.pooled_tensor(il));
        f16(k)
            && f16(v)
            && caches.is_some_and(|(aux, (pooled, _))| f16(aux) && f16(pooled))
            && fused::rope_partial_supported(self.head_dim, self.rope_dim.min(self.head_dim))
            && fused::rope_partial_supported(ix.head_dim, self.rope_dim.min(ix.head_dim))
            && fused::index_store_supported(ix.head_dim, ratio, self.rope_dim.min(ix.head_dim))
            && fused::index_score_supported(ix.n_head, ix.head_dim, ratio)
            && fused::block_select_supported(ratio, ix.top_k / ratio)
            && aie_kernels::decode_attention_takes(
                device,
                self.n_head,
                self.n_kv_head,
                self.head_dim,
            )
    }

    /// The attention of a decode step by the owned path's launches, in its
    /// order, for the projections of all rows: `q` and `k` normed `(rows,
    /// heads, head_dim)`, `v` likewise, `raw_k` `(rows, key_length)` and the
    /// normed indexer queries `iq` `(rows, index_heads, key_length)`. Each
    /// sequence stores its token, pools the block it completes, and attends
    /// to every key while there are few, else to the keys the indexer picks.
    /// Returns `(rows, n_head * head_dim)`.
    fn attend_kernels(
        &self,
        cx: &mut StepCx<'_, '_>,
        (q, k, v): (&Tensor, &Tensor, &Tensor),
        raw_k: &Tensor,
        iq: &Tensor,
    ) -> Result<Tensor> {
        let il = cx.il;
        let device = q.device().clone();
        let ix = &self.indexer;
        let ratio = self.compress_ratio;
        let dense = qsa_dense_keys(ratio, ix.top_k);
        let index_rot = self.rope_dim.min(ix.head_dim);
        // one row per token, each at its sequence's position
        let mut positions = vec![[0; 3]; q.dim(0)?];
        for (span, w) in cx.spans.iter().zip(cx.work.iter()) {
            positions[span.row] = w.kv.images.position(span.start);
        }
        let rotate = |x: &Tensor| -> Result<Tensor> {
            let rot = self.rope_dim.min(x.dim(2)?);
            let (cos, sin) = ops::mrope_tables_at(
                &positions,
                rot,
                self.rope_base,
                self.rope_scale,
                self.rope_sections,
                &device,
            )?;
            ran(fused::rope_partial(&x.contiguous()?, &cos, &sin, rot)?)
        };
        let q = ops::round_f16(&rotate(q)?)?;
        let k = ops::round_f16(&rotate(k)?)?;
        let v = ops::round_f16(v)?;
        let iq = rotate(iq)?;

        let mut outs = Vec::with_capacity(cx.spans.len());
        for (span, w) in cx.spans.iter().zip(cx.work.iter_mut()) {
            let (row, start, total) = (span.row, span.start, span.start + 1);
            // (1, heads, d) -> (1, heads, 1, d)
            let stored = |t: &Tensor| {
                t.narrow(0, row, 1)?
                    .transpose(0, 1)?
                    .unsqueeze(0)?
                    .contiguous()
            };
            cx.pool.write(il, w.kv, start, &stored(&k)?, &stored(&v)?)?;

            // the indexer's caches: [slot, pooled row, the block's slots]
            let pool = &*cx.pool;
            let (Some(aux), Some((pooled, stride))) = (pool.aux_tensor(il), pool.pooled_tensor(il))
            else {
                bail!("qsa: layer {il} has no indexer caches");
            };
            let slot = pool.slot_of(w.kv, start);
            let complete = total.is_multiple_of(ratio);
            let first = if complete { total - ratio } else { 0 };
            let mut step = vec![slot, u32::MAX];
            if complete {
                step[1] = slot / stride as u32;
                step.extend((first..total).map(|p| pool.slot_of(w.kv, p)));
            } else {
                step.resize(2 + ratio, slot);
            }
            let step = Tensor::from_vec(step, 2 + ratio, &device)?;
            let (cos, sin) = ops::mrope_row(
                w.kv.images.position(first),
                index_rot,
                self.rope_base,
                self.rope_scale,
                self.rope_sections,
            );
            let cos = Tensor::from_vec(cos, index_rot / 2, &device)?;
            let sin = Tensor::from_vec(sin, index_rot / 2, &device)?;
            let key = raw_k.narrow(0, row, 1)?.flatten_all()?.contiguous()?;
            ran(fused::index_store(
                &key,
                &step,
                &ix.k_norm,
                aux,
                pooled,
                ratio,
                &cos,
                &sin,
                self.rms_eps,
            )?)?;

            // the keys to attend to, as the owned path chooses them: by the
            // bucket, not by the number of keys
            let total_pad = total.next_multiple_of(BUCKET);
            let max_len = total.min(dense).next_multiple_of(BUCKET);
            let iqs = iq.narrow(0, row, 1)?.squeeze(0)?.contiguous()?;
            if self.record.on.load(Ordering::Relaxed) {
                let sel = self.select(&iqs.unsqueeze(0)?, pool, il, w.kv, total / ratio, start)?;
                if let Ok(mut last) = self.record.last.lock() {
                    *last = Some((self.selection_width(), sel));
                }
            }
            let slots = pool.gather_slots(w.kv, total, total_pad);
            let slots = Tensor::from_vec(slots, total_pad, &device)?;
            let len = Tensor::from_vec(vec![total as u32], 1, &device)?;
            let (rows, len) = if total_pad > dense {
                let scores = ran(fused::index_score(
                    &iqs,
                    pooled,
                    &slots,
                    &len,
                    total_pad / ratio,
                    ratio,
                    stride,
                )?)?;
                let (rows, len) = ran(fused::block_select(
                    &scores,
                    &slots,
                    &len,
                    ratio,
                    ix.top_k / ratio,
                )?)?;
                let pad = max_len - rows.elem_count();
                let rows = if pad == 0 {
                    rows
                } else {
                    Tensor::cat(&[rows, Tensor::zeros(pad, DType::U32, &device)?], 0)?
                };
                (rows, len)
            } else {
                (slots, len)
            };
            let (k_pool, v_pool) = pool.layer(il);
            outs.push(ran(aie_kernels::decode_attention(
                &q.narrow(0, row, 1)?.contiguous()?,
                k_pool,
                v_pool,
                &rows,
                &len,
                max_len,
                (1.0 / (self.head_dim as f64).sqrt()) as f32,
                None,
            )?)?);
        }
        Tensor::cat(&outs, 0)
    }

    /// The attention of prefill queries over the keys `sel` picked for them
    /// (`(m, width)`, as [`select`](Self::select) gives them), on the decode
    /// path's flash-attention kernel: each query is a "sequence" of it, with
    /// its own list of pool rows, so only the picked keys are read, in place
    /// in the f16 pool. The queries go [`gather_queries`] at a time, which
    /// bounds the kernel's gather buffers. `q` is `(m, n_head, head_dim)`.
    ///
    /// `Ok(None)` when the kernel does not take this (not a Volta GPU, or
    /// kernels off).
    fn attend_picked_kernel(
        &self,
        pool: &BlockPool,
        il: usize,
        seq: &SeqKv,
        q: &Tensor,
        sel: &[i64],
        total: usize,
    ) -> Result<Option<Tensor>> {
        let (k_pool, v_pool) = pool.layer(il);
        if !crate::blocks::attention::prefill_attn_kernel()
            || k_pool.dtype() != DType::F16
            || !aie_kernels::decode_attention_takes(
                q.device(),
                self.n_head,
                self.n_kv_head,
                self.head_dim,
            )
        {
            return Ok(None);
        }
        let device = q.device();
        let width = self.selection_width();
        let m = q.dim(0)?;
        // as the decode step pads them
        let max_len = width.min(total).next_multiple_of(BUCKET);
        let at_once = gather_queries(max_len, self.n_kv_head, self.head_dim);
        let scale = (1.0 / (self.head_dim as f64).sqrt()) as f32;
        let mut outs = Vec::with_capacity(m.div_ceil(at_once));
        let mut picks: Vec<usize> = Vec::with_capacity(width);
        for from in (0..m).step_by(at_once) {
            let n = at_once.min(m - from);
            let mut rows = vec![0u32; n * max_len];
            let mut lens = Vec::with_capacity(n);
            let these = &sel[from * width..(from + n) * width];
            for (row, sel) in rows.chunks_mut(max_len).zip(these.chunks(width)) {
                picks.clear();
                picks.extend(sel.iter().filter(|&&p| p >= 0).map(|&p| p as usize));
                // in position order, as the decode step's choice is
                picks.sort_unstable();
                for (slot, &p) in row.iter_mut().zip(&picks) {
                    *slot = pool.slot_of(seq, p);
                }
                lens.push(picks.len() as u32);
            }
            let rows = Tensor::from_vec(rows, n * max_len, device)?;
            let lens = Tensor::from_vec(lens, n, device)?;
            let qs = q.narrow(0, from, n)?.contiguous()?;
            outs.push(ran(aie_kernels::decode_attention(
                &qs, k_pool, v_pool, &rows, &lens, max_len, scale, None,
            )?)?);
        }
        Ok(Some(Tensor::cat(&outs, 0)?))
    }

    /// The same with candle's ops: queries go in groups (see
    /// [`union_groups`]) that attend together over the union of their picks,
    /// each query masked to its own. `q` is `(1, n_head, m, head_dim)`.
    fn attend_picked(
        &self,
        pool: &BlockPool,
        il: usize,
        seq: &SeqKv,
        q: &Tensor,
        sel: &[i64],
        total: usize,
    ) -> Result<Vec<Tensor>> {
        let width = self.selection_width();
        let max_cells = (score_bytes() / (self.n_head * 4)).max(1);
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let (device, pool_device) = (q.device(), pool.layer(il).0.device());
        let mut outs = Vec::new();
        for group in union_groups(sel, width, total, max_cells, UNION_WIDTHS * width) {
            let (from, m) = (group.queries.start, group.queries.len());
            let slots: Vec<u32> = group.keys.iter().map(|&p| pool.slot_of(seq, p)).collect();
            let n_keys = slots.len();
            let slots = Tensor::from_vec(slots, n_keys, pool_device)?;
            let (k, v) = pool.gather_rows(il, &slots, 1)?;
            let mut mask = vec![f32::NEG_INFINITY; m * n_keys];
            let these = &sel[from * width..(from + m) * width];
            for (row, picks) in mask.chunks_mut(n_keys).zip(these.chunks(width)) {
                for &p in picks.iter().filter(|&&p| p >= 0) {
                    // the union holds every pick
                    if let Ok(at) = group.keys.binary_search(&(p as usize)) {
                        row[at] = 0.0;
                    }
                }
            }
            let mask = Tensor::from_vec(mask, (m, n_keys), device)?;
            let qs = q.narrow(2, from, m)?.contiguous()?;
            outs.push(ops::attention(&qs, &k, &v, Some(&mask), scale, None)?);
        }
        Ok(outs)
    }

    /// Entries per query in [`select`](Self::select)'s rows.
    fn selection_width(&self) -> usize {
        let ratio = self.compress_ratio;
        self.indexer.top_k / ratio * ratio + ratio - 1
    }
}

/// The most queries of one sequence whose choice is scored, and that
/// attention takes, at once.
pub(crate) const QSA_ATTN_ROWS: usize = 512;

/// The bytes of one f32 score matrix of prefill: the indexer's, and the
/// candle attention's `(n_head, queries, keys)`, of which a few copies are
/// alive at once. Queries and keys are cut into pieces that keep within it,
/// so that prefill memory does not grow with the context.
pub(crate) const QSA_SCORE_BYTES: usize = 64 << 20;

/// The bytes the flash-attention kernel may gather at once for prefill
/// queries: each query gets a copy of the keys and values it picked.
pub(crate) const QSA_GATHER_BYTES: usize = 256 << 20;

/// The most keys a group of queries of candle's prefill attention reads, in
/// selections: a query pays for every key of its group, not only its own.
pub(crate) const UNION_WIDTHS: usize = 4;

static SCORE_BYTES: AtomicUsize = AtomicUsize::new(0);
static DENSE_PREFILL: AtomicBool = AtomicBool::new(false);

/// Test hook: with `dense`, prefill attends to all keys with the choice as a
/// mask (the reference for the bounded paths); `score_bytes` replaces
/// [`QSA_SCORE_BYTES`] (0: the default), to cut small models into pieces.
pub fn set_qsa_prefill_test(dense: bool, score_bytes: usize) {
    DENSE_PREFILL.store(dense, Ordering::Relaxed);
    SCORE_BYTES.store(score_bytes, Ordering::Relaxed);
}

fn score_bytes() -> usize {
    match SCORE_BYTES.load(Ordering::Relaxed) {
        0 => QSA_SCORE_BYTES,
        n => n,
    }
}

/// How many prefill queries, each with `max_len` picked keys of its own, the
/// kernel attends at once (two f16 halves each for a key's and a value's
/// elements).
pub(crate) fn gather_queries(max_len: usize, n_kv: usize, head_dim: usize) -> usize {
    (QSA_GATHER_BYTES / (max_len * n_kv * head_dim * 4).max(1)).clamp(1, QSA_ATTN_ROWS)
}

/// Queries that attend together, and the positions any of them picked,
/// ascending.
#[derive(Debug, PartialEq)]
struct Group {
    queries: std::ops::Range<usize>,
    keys: Vec<usize>,
}

/// Cut the queries of `sel` (rows of `width` positions below `total`, -1 for
/// none) into runs for which `queries * keys` is at most `max_cells`, and
/// `keys` (the union of their picks) at most `max_keys`; a query alone is a
/// group whatever its picks.
fn union_groups(
    sel: &[i64],
    width: usize,
    total: usize,
    max_cells: usize,
    max_keys: usize,
) -> Vec<Group> {
    let mut groups = Vec::new();
    let mut held = vec![false; total];
    let mut keys: Vec<usize> = Vec::new();
    let mut from = 0;
    let n = sel.len() / width;
    let close = |from: usize, to: usize, keys: &mut Vec<usize>, held: &mut [bool]| {
        let mut keys = std::mem::take(keys);
        keys.sort_unstable();
        for &p in &keys {
            held[p] = false;
        }
        Group {
            queries: from..to,
            keys,
        }
    };
    for (r, picks) in sel.chunks(width).enumerate() {
        let picks = || picks.iter().filter(|&&p| p >= 0).map(|&p| p as usize);
        let new = picks().filter(|&p| !held[p]).count();
        let len = keys.len() + new;
        if r > from && (len > max_keys || (r - from + 1) * len > max_cells) {
            groups.push(close(from, r, &mut keys, &mut held));
            from = r;
        }
        for p in picks() {
            if !held[p] {
                held[p] = true;
                keys.push(p);
            }
        }
    }
    if from < n {
        groups.push(close(from, n, &mut keys, &mut held));
    }
    groups
}

/// A kernel's result, where its limits were checked beforehand.
fn ran<T>(out: Option<T>) -> Result<T> {
    match out {
        Some(t) => Ok(t),
        None => bail!("qsa: a kernel refused the step"),
    }
}

/// Cached indexer values per token: the raw key, and its share of the pooled
/// keys (one row for every `ratio` pool rows, see `kv::pooled_stride`).
pub(crate) fn aux_width(key_length: usize, ratio: usize) -> usize {
    key_length + key_length.div_ceil(pooled_stride(BLOCK_SIZE, ratio))
}

/// An additive mask `(n, total)`: 0 at the positions each row of `sel`
/// (`(n, width)`, -1 for none) lists, minus infinity elsewhere.
fn selection_mask(sel: &[i64], width: usize, total: usize, device: &Device) -> Result<Tensor> {
    let n = sel.len() / width;
    let mut data = vec![f32::NEG_INFINITY; n * total];
    for (row, picks) in data.chunks_mut(total).zip(sel.chunks(width)) {
        for &p in picks.iter().filter(|&&p| p >= 0) {
            row[p as usize] = 0.0;
        }
    }
    Tensor::from_vec(data, (n, total), device)
}

impl Block for Qsa {
    fn kind(&self) -> &'static str {
        "qsa"
    }

    /// The keys and values, like any attention. The indexer's raw keys, one
    /// per token, live in the pool's aux rows of this layer, and their means,
    /// one per block, in its pooled rows (see `BlockPool::with_aux` and
    /// `with_pooled`, sized by `Weights::new_pool`); `aux_width` declares both
    /// for memory accounting.
    fn state(&self) -> StateNeed {
        StateNeed::Kv {
            n_kv_head: self.n_kv_head,
            head_dim: self.head_dim,
            aux_width: aux_width(self.indexer.head_dim, self.compress_ratio),
        }
    }

    /// Gated attention over the tokens the indexer picks, for the batch's
    /// rows `x`, `(rows, n_embd)`. The projections work on all rows at once;
    /// each sequence then stores its keys, values and raw indexer keys and
    /// attends over its own cache to the positions the indexer picks. While
    /// those can be all there are (and for a decode step) that is dense
    /// attention with a -inf mask; past it, prefill reads only the picked
    /// keys, so that its memory does not grow with the context.
    fn forward(&self, x: &Tensor, cx: &mut StepCx<'_, '_>) -> Result<Tensor> {
        let il = cx.il;
        let rows = x.dim(0)?;
        let (nh, nkv, hd) = (self.n_head, self.n_kv_head, self.head_dim);
        let ix = &self.indexer;

        let wanted = cx.kernels(x);
        let kernels = wanted && self.kernels_take(cx.pool, il, x.device());
        if wanted && !kernels {
            aie_kernels::probe::refused("QSA's kernels")?;
        }
        let mul = |w: &QMatMul, x: &Tensor| ops::matvec(w, x, kernels);

        // attn_q holds, per head, the query then the output gate
        let qg = mul(&self.wq, x)?.reshape((rows, nh, 2 * hd))?;
        let q = qg.narrow(2, 0, hd)?;
        let gate = qg
            .narrow(2, hd, hd)?
            .contiguous()?
            .reshape((rows, nh * hd))?;
        let q = ops::rms_norm(&q, &self.q_norm, self.rms_eps)?;
        let k = mul(&self.wk, x)?.reshape((rows, nkv, hd))?;
        let k = ops::rms_norm(&k, &self.k_norm, self.rms_eps)?;
        let v = mul(&self.wv, x)?.reshape((rows, nkv, hd))?;
        // the indexer: raw keys to cache, normed (and then rotated) queries
        let raw_k = mul(&ix.k_proj, x)?;
        let iq = mul(&ix.q_proj, x)?.reshape((rows, ix.n_head, ix.head_dim))?;
        let iq = ops::rms_norm(&iq, &ix.q_norm, self.rms_eps)?;

        if kernels {
            let out = self.attend_kernels(cx, (&q, &k, &v), &raw_k, &iq)?;
            let out = ran(fused::elementwise(
                Elem::MulSigmoid,
                &out,
                Some(&gate.contiguous()?),
                None,
            )?)?;
            return ops::matvec(&self.wo, &out, true);
        }

        // (rows, heads, d) -> (1, heads, rows, d)
        let heads_first = |t: &Tensor| t.transpose(0, 1)?.unsqueeze(0)?.contiguous();
        let (q, k, v) = (heads_first(&q)?, heads_first(&k)?, heads_first(&v)?);
        let raw_k = ops::round_f16(&raw_k)?;

        let scale = 1.0 / (hd as f64).sqrt();
        let mut outs = Vec::with_capacity(cx.spans.len());
        for (span, w) in cx.spans.iter().zip(cx.work.iter_mut()) {
            let (start, n, total) = (span.start, span.n, span.start + span.n);
            let positions: Vec<[usize; 3]> =
                (start..total).map(|i| w.kv.images.position(i)).collect();
            let part = |t: &Tensor, dim: usize| t.narrow(dim, span.row, n);
            let qs = self.rotate(&part(&q, 2)?, &positions)?;
            let ks = self.rotate(&part(&k, 2)?, &positions)?;
            let vs = part(&v, 2)?;
            // llama.cpp keeps K and V in f16, and its flash attention rounds
            // the queries too; do the same, as `Attention` does
            let (qs, ks, vs) = (
                ops::round_f16(&qs)?,
                ops::round_f16(&ks)?,
                ops::round_f16(&vs)?,
            );
            cx.pool.write(il, w.kv, start, &ks, &vs)?;
            cx.pool.write_aux(il, w.kv, start, &part(&raw_k, 0)?)?;

            // pool the blocks these tokens complete, then read them all
            let ratio = self.compress_ratio;
            let (done, complete) = (start / ratio, total / ratio);
            if complete > done {
                let raw = cx
                    .pool
                    .gather_aux_range(il, w.kv, done * ratio, complete * ratio)?;
                let new = self.pool_keys(&raw, w.kv, done)?;
                for b in done..complete {
                    let row = new.narrow(0, b - done, 1)?;
                    cx.pool.write_pooled(il, w.kv, (b + 1) * ratio - 1, &row)?;
                }
            }
            // (n, heads, d) -> (1, heads, n, d) to rotate, and back
            let iqs = part(&iq, 0)?.transpose(0, 1)?.unsqueeze(0)?.contiguous()?;
            let iqs = self
                .rotate(&iqs, &positions)?
                .squeeze(0)?
                .transpose(0, 1)?
                .contiguous()?;
            // Dense attention reads every key: only while the indexer keeps
            // every block, or for a decode step. Its scores are (heads,
            // queries, keys) and its mask (queries, keys).
            let dense = cx.decode
                || total <= qsa_dense_keys(ratio, ix.top_k)
                || DENSE_PREFILL.load(Ordering::Relaxed);
            let all = if dense {
                Some(cx.pool.gather(il, &cx.pool.runs(w.kv, total))?)
            } else {
                None
            };
            let mut picked = Vec::new();
            for from in (0..n).step_by(QSA_ATTN_ROWS) {
                let m = QSA_ATTN_ROWS.min(n - from);
                let iqs = iqs.narrow(0, from, m)?.contiguous()?;
                let sel = self.select(&iqs, cx.pool, il, w.kv, complete, start + from)?;
                let qs = qs.narrow(2, from, m)?.contiguous()?;
                if let Some((k_all, v_all)) = &all {
                    let mask = selection_mask(&sel, self.selection_width(), total, x.device())?;
                    outs.push(ops::attention(&qs, k_all, v_all, Some(&mask), scale, None)?);
                } else {
                    // (m, heads, d) for the kernel; not for a decode step,
                    // whose kernels are `attend_kernels`
                    let rows_first = qs.squeeze(0)?.transpose(0, 1)?.contiguous()?;
                    match self.attend_picked_kernel(cx.pool, il, w.kv, &rows_first, &sel, total)? {
                        Some(o) => outs.push(o),
                        None => {
                            outs.extend(self.attend_picked(cx.pool, il, w.kv, &qs, &sel, total)?)
                        }
                    }
                }
                picked.extend(sel);
            }
            if self.record.on.load(Ordering::Relaxed)
                && let Ok(mut last) = self.record.last.lock()
            {
                *last = Some((self.selection_width(), picked));
            }
        }
        let out = if outs.len() == 1 {
            outs.remove(0)
        } else {
            Tensor::cat(&outs, 0)?
        };
        let out = (out * candle_nn::ops::sigmoid(&gate)?)?;
        self.wo.forward(&out)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every query is in one group, in order, with all its picks among the
    /// group's keys, and the groups keep within both limits.
    #[test]
    fn union_groups_keep_within_their_limits() {
        let (width, total) = (6, 200);
        let sel: Vec<i64> = (0..50 * width)
            .map(|i| match i % 7 {
                0 => -1,
                _ => ((i * 37) % total) as i64,
            })
            .collect();
        for (max_cells, max_keys) in [(1, 1), (64, 24), (500, 40), (1 << 20, 1 << 20)] {
            let groups = union_groups(&sel, width, total, max_cells, max_keys);
            let mut next = 0;
            for g in &groups {
                assert_eq!(g.queries.start, next);
                next = g.queries.end;
                assert!(g.keys.windows(2).all(|w| w[0] < w[1]));
                if g.queries.len() > 1 {
                    assert!(g.queries.len() * g.keys.len() <= max_cells);
                    assert!(g.keys.len() <= max_keys);
                }
                for r in g.queries.clone() {
                    for &p in sel[r * width..(r + 1) * width].iter().filter(|&&p| p >= 0) {
                        assert!(g.keys.binary_search(&(p as usize)).is_ok());
                    }
                }
            }
            assert_eq!(next, 50);
        }
    }
}
