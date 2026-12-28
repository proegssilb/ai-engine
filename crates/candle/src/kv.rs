//! The key/value cache, kept in fixed-size blocks.
//!
//! # Why blocks
//!
//! The first version of this cache gave each conversation one growing buffer
//! per layer. That is simple, but it cannot serve several conversations from
//! one chunk of memory: every buffer has to be big enough for its owner's
//! longest context. Here the memory is cut into **blocks** of
//! [`BLOCK_SIZE`] token positions, and a conversation owns a list of blocks
//! ([`SeqKv`], a "sequence") that it takes from a shared [`BlockPool`] when it
//! needs room and gives back when it is rolled back or done. The scheduler
//! of a later phase will hand blocks to many sequences; today each session
//! has a pool of its own.
//!
//! One block id stands for the same positions in **every layer**: layer `l`
//! keeps its keys and values of block `b` in row `b` of its own tensors. So a
//! sequence needs only one list of block ids, not one per layer.
//!
//! # Rolling back
//!
//! [`BlockPool::truncate`] keeps the first `n` positions of a sequence. It
//! lowers the length and returns the blocks that no longer hold a kept
//! position; it never touches the data (stale values in the last kept block
//! are overwritten by later writes, and reads stop at the length). This works
//! for every architecture, because the cache holds only keys and values, and
//! keys and values of a position don't depend on what comes after it.
//!
//! A model with recurrent layers (see [`crate::recurrent`]) cannot do that:
//! their state can only go back to a snapshot, so `truncate` may keep fewer
//! positions than asked, and says how many it kept.
//!
//! # Sliding windows
//!
//! A layer with a sliding window attends only to the last `window` positions,
//! so the pool keeps a second, smaller space of blocks for those layers, and a
//! sequence a second list, indexed like the first one but with holes: after a
//! step, [`BlockPool::give_back`] frees the blocks that no later position can
//! see. The exception is what a sequence has pinned ([`BlockPool::pin`]): the
//! window as it was a little before the end of its prompt ([`PIN_TAIL`]),
//! which is where the next turn of a chat goes back to (the reply's thinking
//! is stripped, the template adds its marks). So a model with sliding layers
//! can't be cut at any length either: `truncate` keeps the longest one not
//! past `n` whose window is still there.
//!
//! [`sliding_pool_blocks`] says how big that second space is. A sequence's
//! worst need is [`sliding_seq_blocks`]: the window it decodes in and the one
//! it has pinned. Models without sliding layers have neither space nor list.

use crate::images::Images;
use crate::recurrent::{Buf, SeqState, StateLayout, StateSlabs};
use candle_core::{DType, Device, Error, Result, Tensor};
use std::fmt;

/// How many pool rows share one pooled row, for runs of `ratio` positions.
/// When the runs divide the blocks, each block has `block_size / ratio` pooled
/// rows of its own; otherwise a run may cross blocks, and every pool row gets
/// one, so that two sequences never share one.
pub(crate) fn pooled_stride(block_size: usize, ratio: usize) -> usize {
    if ratio != 0 && block_size.is_multiple_of(ratio) {
        ratio
    } else {
        1
    }
}

/// Token positions per block. A bigger block wastes more of the last, partly
/// filled one; a smaller one makes longer block lists and more, smaller copies.
pub const BLOCK_SIZE: usize = 16;

/// The number of a block, the same in every layer (of one of the two spaces).
pub type BlockId = u32;

/// How far before its pin a sequence can still be cut.
pub const PIN_TAIL: usize = 64;

/// The position a sliding layer reads keys from, for a token after which the
/// sequence has `len`: the start of the block its window starts in.
pub(crate) fn window_start(len: usize, window: usize) -> usize {
    len.saturating_sub(window) / BLOCK_SIZE * BLOCK_SIZE
}

/// The most blocks of the sliding space one sequence holds between steps, or
/// while it adds one token: its window, and the pinned one.
pub(crate) fn sliding_seq_blocks(window: usize, block_size: usize) -> usize {
    // one more each, as neither starts at a block border
    let live = window.div_ceil(block_size) + 1;
    let pinned = (window - 1 + PIN_TAIL).div_ceil(block_size) + 1;
    live + pinned
}

/// The blocks a step of `chunk` prompt tokens can hold on top of that.
pub(crate) fn sliding_chunk_blocks(chunk: usize, block_size: usize) -> usize {
    chunk.div_ceil(block_size) + 1
}

/// The size of the sliding space, for a pool of `n_blocks` blocks used by
/// `seqs` sequences of at most `n_ctx` tokens at a time, one of which may be
/// adding a prompt chunk of `chunk` tokens: never more than `n_blocks`.
/// Sequences that are only retained live in what is left
/// ([`crate::sliding_pool_tokens`] picks `seqs` to leave them room).
pub(crate) fn sliding_pool_blocks(
    window: usize,
    block_size: usize,
    n_blocks: usize,
    n_ctx: usize,
    chunk: usize,
    seqs: usize,
) -> usize {
    sliding_seq_blocks(window, block_size)
        .min(n_ctx.div_ceil(block_size))
        .saturating_mul(seqs.max(1))
        .saturating_add(sliding_chunk_blocks(chunk, block_size))
        .min(n_blocks)
}

/// The sliding space of a pool to be made.
pub(crate) struct Slide<'a> {
    pub window: usize,
    pub n_blocks: usize,
    /// Index = layer: whether it keeps its keys and values there.
    pub layers: &'a [bool],
}

/// The pool has no free block left for what was asked.
#[derive(Debug, PartialEq, Eq)]
pub struct PoolFull {
    /// How many more blocks were needed.
    pub needed: usize,
    /// How many were free.
    pub free: usize,
}

impl fmt::Display for PoolFull {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the KV cache is full: {} more blocks needed, {} free",
            self.needed, self.free
        )
    }
}

impl From<PoolFull> for Error {
    fn from(e: PoolFull) -> Error {
        Error::msg(e.to_string())
    }
}

/// One conversation's claim on the pool: which blocks hold its positions, in
/// order, and how many positions are filled.
#[derive(Debug, Default)]
pub struct SeqKv {
    blocks: Vec<BlockId>,
    /// The blocks of the sliding layers, indexed as `blocks` is; `None` where
    /// one was given back.
    sliding: Vec<Option<BlockId>>,
    /// The position whose window [`BlockPool::give_back`] leaves alone.
    pin: Option<usize>,
    len: usize,
    /// Recurrent state; `None` until the sequence first runs on a pool that
    /// has any, and again after it is released.
    pub(crate) state: Option<SeqState>,
    /// Its images, which give the rotation positions of its tokens. Cut
    /// wherever the sequence is.
    pub(crate) images: Images,
}

impl SeqKv {
    pub fn new() -> SeqKv {
        SeqKv::default()
    }

    /// How many positions are filled.
    pub fn len(&self) -> usize {
        self.len
    }

    /// How many snapshots of its recurrent state it holds.
    pub(crate) fn n_snapshots(&self) -> usize {
        self.state.as_ref().map_or(0, SeqState::n_snapshots)
    }

    /// Whether it holds recurrent state now.
    pub(crate) fn has_state(&self) -> bool {
        self.state.is_some()
    }

    /// How many blocks it holds (reserved ones included), those of the
    /// sliding layers not counted.
    pub fn n_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// [`BlockPool::pin`] for a sequence that has no pool yet.
    pub(crate) fn set_pin(&mut self, at: usize) {
        self.pin = Some(at);
    }

    /// How many blocks of the sliding space it holds.
    pub(crate) fn n_sliding_blocks(&self) -> usize {
        self.sliding.iter().flatten().count()
    }
}

/// The keys and values of one layer: `(n_blocks * block_size, n_kv_head,
/// head_dim)`, on the layer's own device. Position `p` of block `b` is row
/// `b * block_size + p`, so the positions of a block are consecutive rows (read as a
/// view), and a position of any sequence can be written with one `scatter_set`.
struct LayerPool {
    k: Tensor,
    v: Tensor,
    /// A second per-position row kept next to the keys and values, `(rows,
    /// width)`, for a layer whose block caches one more thing per token (the
    /// sparse-attention indexer's raw keys). Same rows, same blocks, so it
    /// follows the sequence through reserve, truncate and release for free.
    aux: Option<Tensor>,
    /// Aux-wide rows that summarize runs of positions (the indexer's pooled
    /// keys), and how many pool rows share one ([`pooled_stride`]).
    pooled: Option<(Tensor, usize)>,
    /// Its rows are in the sliding space.
    sliding: bool,
}

/// The type the cache stores keys and values in on `device`: f16 on a GPU,
/// which halves its memory and is what the decode attention kernel reads
/// (llama.cpp keeps its cache in f16 too), and f32 on the CPU, whose
/// activations are f32 and where f16 arithmetic is slow. The attention blocks
/// round to f16 before writing anyway ([`crate::ops::round_f16`]), so storing
/// f16 changes no number.
pub fn storage_dtype(device: &Device) -> DType {
    if device.is_cuda() {
        DType::F16
    } else {
        DType::F32
    }
}

/// The blocks of every layer, and which of them are free.
pub struct BlockPool {
    /// Tells pools apart (the owned decode path records graphs that point
    /// into one pool's memory).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    id: u64,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    n_blocks: usize,
    block_size: usize,
    /// Free block ids. The last one is handed out first, so a block that was
    /// just given back (and is likely still in a cache) is reused first.
    free: Vec<BlockId>,
    /// The sliding space: its window (0 without one), size and free blocks.
    window: usize,
    n_sliding: usize,
    free_sliding: Vec<BlockId>,
    /// Index = layer; `None` for a layer that keeps no keys and values.
    layers: Vec<Option<LayerPool>>,
    /// What recurrent state each layer keeps per sequence (empty for a
    /// model that has none).
    state: StateSlabs,
    /// How many copies of a sequence's whole state are alive: one for each
    /// sequence that has state, one more for each snapshot it has.
    state_copies: u64,
    /// Test hooks: fail the next step after its work, or the next snapshot.
    pub(crate) fail_after_step: bool,
    pub(crate) fail_snapshot: bool,
    /// A failed optional snapshot was logged.
    snapshot_failed: bool,
}

impl BlockPool {
    #[cfg_attr(not(test), allow(dead_code))] // the model builds its pools with `with_layer_shapes`
    /// A pool of `n_blocks` blocks, with one layer on each of `devices`.
    /// Storage is [`storage_dtype`] of the layer's device (f16 on a GPU, f32
    /// on the CPU); what is read back for candle's operations is f32 again.
    /// Memory is allocated here, all of it, so a pool that was made is a pool that fits.
    pub fn new(
        n_blocks: usize,
        block_size: usize,
        n_kv_head: usize,
        head_dim: usize,
        devices: &[&Device],
    ) -> Result<BlockPool> {
        let devices: Vec<Option<&Device>> = devices.iter().map(|d| Some(*d)).collect();
        Self::with_kv_layers(n_blocks, block_size, n_kv_head, head_dim, &devices)
    }

    /// Like [`new`](Self::new), but a layer whose entry is `None` keeps no
    /// keys and values (its block keeps recurrent state, or nothing): it gets
    /// no storage, and must never be written or read.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn with_kv_layers(
        n_blocks: usize,
        block_size: usize,
        n_kv_head: usize,
        head_dim: usize,
        devices: &[Option<&Device>],
    ) -> Result<BlockPool> {
        Self::with_dtype(
            n_blocks,
            block_size,
            n_kv_head,
            head_dim,
            devices,
            storage_dtype,
        )
    }

    /// Like [`with_kv_layers`](Self::with_kv_layers) for layers that differ
    /// in shape: each entry is `(device, n_kv_head, head_dim)`. The layers
    /// `slide` names keep theirs in the sliding space.
    pub(crate) fn with_layer_shapes(
        n_blocks: usize,
        block_size: usize,
        layers: &[Option<(&Device, usize, usize)>],
        slide: Option<Slide>,
    ) -> Result<BlockPool> {
        Self::from_shapes(n_blocks, block_size, layers, slide, storage_dtype)
    }

    /// [`new`](Self::new) with the storage type chosen by `dtype`, per device.
    fn with_dtype(
        n_blocks: usize,
        block_size: usize,
        n_kv_head: usize,
        head_dim: usize,
        devices: &[Option<&Device>],
        dtype: impl Fn(&Device) -> DType,
    ) -> Result<BlockPool> {
        let layers: Vec<_> = devices
            .iter()
            .map(|d| d.map(|d| (d, n_kv_head, head_dim)))
            .collect();
        Self::from_shapes(n_blocks, block_size, &layers, None, dtype)
    }

    fn from_shapes(
        n_blocks: usize,
        block_size: usize,
        layers: &[Option<(&Device, usize, usize)>],
        slide: Option<Slide>,
        dtype: impl Fn(&Device) -> DType,
    ) -> Result<BlockPool> {
        let (window, n_sliding) = slide.as_ref().map_or((0, 0), |s| (s.window, s.n_blocks));
        let layers = layers
            .iter()
            .enumerate()
            .map(|(il, l)| {
                l.map(|(d, n_kv_head, head_dim)| {
                    let sliding = slide.as_ref().is_some_and(|s| s.layers[il]);
                    let blocks = if sliding { n_sliding } else { n_blocks };
                    let shape = (blocks * block_size, n_kv_head, head_dim);
                    Ok(LayerPool {
                        k: Tensor::zeros(shape, dtype(d), d)?,
                        v: Tensor::zeros(shape, dtype(d), d)?,
                        aux: None,
                        pooled: None,
                        sliding,
                    })
                })
                .transpose()
            })
            .collect::<Result<_>>()?;
        static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Ok(BlockPool {
            id: NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            n_blocks,
            block_size,
            // reversed, so that block 0 is handed out first
            free: (0..n_blocks as BlockId).rev().collect(),
            window,
            n_sliding,
            free_sliding: (0..n_sliding as BlockId).rev().collect(),
            layers,
            state: StateSlabs::default(),
            state_copies: 0,
            fail_after_step: false,
            fail_snapshot: false,
            snapshot_failed: false,
        })
    }

    /// The same pool, which also keeps the recurrent state of `layout` for
    /// up to `seqs` sequences. The memory for all of them is allocated now
    /// (snapshots come on top, when taken).
    pub(crate) fn with_state(mut self, layout: StateLayout, seqs: usize) -> Result<BlockPool> {
        self.state = StateSlabs::new(layout, seqs)?;
        Ok(self)
    }

    /// How many more sequences can take recurrent state.
    pub(crate) fn free_state_slots(&self) -> usize {
        self.state.free_slots()
    }

    /// Whether any layer keeps recurrent state.
    pub(crate) fn has_state(&self) -> bool {
        !self.state.layout.is_empty()
    }

    /// Bytes of recurrent state alive now (states and snapshots of all
    /// sequences, on all devices together).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn state_bytes_in_use(&self) -> u64 {
        self.state_copies * self.state.layout.seq_bytes()
    }

    /// A number no other pool of this process has.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// The storage of `layer`'s keys and values. Asking for a layer that
    /// keeps none is a bug of the caller (a block that did not declare a KV
    /// need).
    fn kv(&self, layer: usize) -> &LayerPool {
        self.layers[layer]
            .as_ref()
            .unwrap_or_else(|| panic!("layer {layer} keeps no keys and values"))
    }

    /// How many positions the pool holds in all (rows of each layer).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn capacity(&self) -> usize {
        self.n_blocks * self.block_size
    }

    /// How many blocks hold `n` positions.
    pub fn blocks_for(&self, n: usize) -> usize {
        n.div_ceil(self.block_size)
    }

    /// How many blocks are free.
    pub fn n_free(&self) -> usize {
        self.free.len()
    }

    /// The size of the sliding space and its free blocks, if there is one.
    pub(crate) fn sliding_blocks(&self) -> Option<(usize, usize)> {
        (self.window > 0).then_some((self.n_sliding, self.free_sliding.len()))
    }

    /// The window of the sliding space, if there is one.
    pub(crate) fn window(&self) -> Option<usize> {
        (self.window > 0).then_some(self.window)
    }

    /// Make sure `seq` has blocks for positions up to `new_len`, taking free
    /// ones as needed: in the sliding space for those past its length (what
    /// is before is there, or was given back). All or nothing: if there are
    /// not enough, nothing is taken. Does not change the length;
    /// [`write`](Self::write) does that.
    pub fn reserve(
        &mut self,
        seq: &mut SeqKv,
        new_len: usize,
    ) -> std::result::Result<(), PoolFull> {
        let want = self.blocks_for(new_len);
        let from = seq.len / self.block_size;
        let missing = if self.window > 0 {
            (from..want)
                .filter(|&j| seq.sliding.get(j).is_none_or(Option::is_none))
                .count()
        } else {
            0
        };
        if missing > self.free_sliding.len() {
            return Err(PoolFull {
                needed: missing,
                free: self.free_sliding.len(),
            });
        }
        self.reserve_full(seq, new_len)?;
        if missing > 0 {
            if seq.sliding.len() < want {
                seq.sliding.resize(want, None);
            }
            for slot in &mut seq.sliding[from..want] {
                if slot.is_none() {
                    *slot = self.free_sliding.pop();
                }
            }
        }
        Ok(())
    }

    /// [`reserve`](Self::reserve) without the sliding space, whose blocks come
    /// and go as the sequence runs: for taking the room of a whole request
    /// ahead of time.
    pub(crate) fn reserve_full(
        &mut self,
        seq: &mut SeqKv,
        new_len: usize,
    ) -> std::result::Result<(), PoolFull> {
        let needed = self.blocks_for(new_len).saturating_sub(seq.blocks.len());
        if needed > self.free.len() {
            return Err(PoolFull {
                needed,
                free: self.free.len(),
            });
        }
        for _ in 0..needed {
            let b = self.free.pop().expect("checked above");
            seq.blocks.push(b);
        }
        Ok(())
    }

    /// Keep the window of position `at` of `seq` from now on, instead of what
    /// was pinned before (see the module docs), and give back what that
    /// frees. `at` may be ahead of the length: nothing of its window is given
    /// back as it is written.
    pub(crate) fn pin(&mut self, seq: &mut SeqKv, at: usize) {
        seq.pin = Some(at);
        self.give_back(seq);
    }

    /// Free the blocks of the sliding space that no position from the length
    /// of `seq` on can see, except those of the pinned window. Only after a
    /// step that succeeded: one rolled back needs the window it started with.
    pub(crate) fn give_back(&mut self, seq: &mut SeqKv) {
        if self.window == 0 {
            return;
        }
        let b = self.block_size;
        // blocks before this one are wholly out of the next position's window
        let dead = seq.len.saturating_sub(self.window - 1) / b;
        let pinned = match seq.pin {
            Some(p) => p.saturating_sub(PIN_TAIL + self.window - 1) / b..p.div_ceil(b),
            None => 0..0,
        };
        for (j, slot) in seq.sliding.iter_mut().enumerate().take(dead) {
            if !pinned.contains(&j)
                && let Some(block) = slot.take()
            {
                self.free_sliding.push(block);
            }
        }
    }

    /// The longest length not past `n` whose window the sliding layers of
    /// `seq` still have (0 if none).
    fn windowed_len(&self, seq: &SeqKv, mut n: usize) -> usize {
        if self.window == 0 {
            return n;
        }
        let b = self.block_size;
        while n > 0 {
            let first = n.saturating_sub(self.window - 1) / b;
            let hole = (first..n.div_ceil(b))
                .rev()
                .find(|&j| seq.sliding.get(j).is_none_or(Option::is_none));
            match hole {
                Some(j) => n = j * b,
                None => break,
            }
        }
        n
    }

    /// How many positions of `seq` [`truncate`](Self::truncate) would keep
    /// if asked for `n`: `n` (or the length, if shorter), except that a
    /// sequence with recurrent state can only go back to a snapshot (see
    /// [`crate::recurrent`]). That is the longest one not past `n`, and 0
    /// (start over) if there is none. And one of a model with sliding layers
    /// only to a length whose window it still has (see the module docs).
    pub fn reusable_len(&self, seq: &SeqKv, n: usize) -> usize {
        let n = n.min(seq.len);
        let n = match &seq.state {
            Some(st) if n < st.len => st.snapshot_lens().rev().find(|&l| l <= n).unwrap_or(0),
            _ => n,
        };
        self.windowed_len(seq, n)
    }

    /// Keep the first `n` positions of `seq` (rolling it back), and give
    /// back the blocks past them (also blocks that were reserved but not
    /// written). Does nothing if `seq` has no more than `n` positions and blocks.
    ///
    /// Returns how many positions are kept, which is
    /// [`reusable_len`](Self::reusable_len): less than `n` for a sequence
    /// with recurrent state and no snapshot at `n`, or with sliding layers
    /// that no longer have its window. The caller must feed the tokens after
    /// the returned length again.
    pub fn truncate(&mut self, seq: &mut SeqKv, n: usize) -> usize {
        let kept = self.reusable_len(seq, n);
        let kept = self.roll_back_state(seq, kept);
        // the state forced a shorter cut than asked: cut there
        let cut = if kept < n.min(seq.len) { kept } else { n };
        seq.len = seq.len.min(kept);
        seq.images.cut(seq.len);
        self.free_past(seq, cut);
        seq.len
    }

    /// Roll `seq` back after a step that failed part way, `len` being its
    /// length before that step. Returns how many positions are kept.
    ///
    /// The live recurrent state can't be trusted then, whatever length it
    /// says it is at (so [`truncate`](Self::truncate) won't do): it is
    /// restored from the longest snapshot at or before `len`, if there is one
    /// (by [`ensure_state`](Self::ensure_state), at the next step), and
    /// dropped (length 0) otherwise. The snapshot is kept. Keys and values
    /// before `len` were not touched by the step.
    pub(crate) fn roll_back_dirty(&mut self, seq: &mut SeqKv, len: usize) -> usize {
        if !self.has_state() {
            return self.truncate(seq, len);
        }
        let restored = seq.state.as_mut().and_then(|st| {
            let before = st.n_snapshots();
            let at = st.go_back_later(len)?;
            self.state_copies -= (before - st.n_snapshots()) as u64;
            Some(at)
        });
        match restored {
            Some(at) => {
                seq.len = at;
                seq.images.cut(at);
                self.free_past(seq, at);
                at
            }
            None => {
                // `release` without trusting the state
                self.drop_state(seq);
                seq.len = 0;
                seq.images.cut(0);
                self.free_past(seq, 0);
                0
            }
        }
    }

    /// Free the blocks of `seq` that hold no position before `n`.
    fn free_past(&mut self, seq: &mut SeqKv, n: usize) {
        let want = self.blocks_for(n);
        let keep = want.min(seq.blocks.len());
        // pushed in reverse, so the lowest of them comes out first again
        self.free.extend(seq.blocks.drain(keep..).rev());
        let keep = want.min(seq.sliding.len());
        self.free_sliding
            .extend(seq.sliding.drain(keep..).rev().flatten());
    }

    /// Give back all of `seq`'s blocks and its recurrent state, and forget
    /// its images.
    pub fn release(&mut self, seq: &mut SeqKv) {
        self.truncate(seq, 0);
        self.drop_state(seq);
        seq.images = Images::default();
        seq.pin = None;
    }

    /// Put the state of `seq` back at `kept` positions, which
    /// [`reusable_len`](Self::reusable_len) chose: a snapshot's length
    /// (the snapshot is copied into the sequence's slot and stays), or 0
    /// (state dropped, to be made again, zeroed, by the next step). Returns
    /// where the sequence ends up: 0 if the copy back failed.
    fn roll_back_state(&mut self, seq: &mut SeqKv, kept: usize) -> usize {
        let Some(st) = seq.state.as_mut() else {
            return kept;
        };
        if kept >= st.len {
            return kept;
        }
        let before = st.n_snapshots();
        let restored = st.restore(kept).is_ok();
        // the longer snapshots are gone, also if the copy failed
        self.state_copies -= (before - st.n_snapshots()) as u64;
        if restored {
            return kept;
        }
        self.drop_state(seq);
        0
    }

    /// Free the recurrent state of `seq`, snapshots included.
    fn drop_state(&mut self, seq: &mut SeqKv) {
        if let Some(st) = seq.state.take() {
            self.state_copies -= 1 + st.n_snapshots() as u64;
        }
    }

    /// Make sure `seq` has its recurrent state (zeros, for a sequence that
    /// starts), ready for a step. Nothing to do for a model without any.
    /// Fails if the state is not at the length of the sequence, which would
    /// mean a step was cut short.
    pub(crate) fn ensure_state(&mut self, seq: &mut SeqKv) -> Result<()> {
        if !self.has_state() {
            return Ok(());
        }
        match &seq.state {
            Some(st) if st.len != seq.len => Err(Error::msg(format!(
                "recurrent state holds {} positions, the sequence {}",
                st.len, seq.len
            ))),
            Some(st) if st.dirty => {
                let len = st.len;
                seq.state.as_mut().expect("just seen").restore(len)
            }
            Some(_) => Ok(()),
            None if seq.len != 0 => Err(Error::msg(format!(
                "a sequence of {} positions has no recurrent state",
                seq.len
            ))),
            None => {
                seq.state = Some(self.state.take()?);
                self.state_copies += 1;
                Ok(())
            }
        }
    }

    /// Keep a copy of the recurrent state of `seq` as it is now, for
    /// [`truncate`](Self::truncate) to go back to. Replaces one at the same
    /// length; a sequence holds at most [`MAX_SNAPSHOTS`], the shortest goes
    /// first. Does nothing for a model without recurrent state, or a
    /// sequence that has not run.
    ///
    /// [`MAX_SNAPSHOTS`]: crate::recurrent::MAX_SNAPSHOTS
    pub fn snapshot(&mut self, seq: &mut SeqKv) -> Result<()> {
        self.snapshot_instead(seq, None)
    }

    /// [`snapshot`](Self::snapshot), which takes the place of the one at
    /// length `instead_of`.
    fn snapshot_instead(&mut self, seq: &mut SeqKv, instead_of: Option<usize>) -> Result<()> {
        let Some(st) = seq.state.as_mut() else {
            return Ok(());
        };
        if std::mem::take(&mut self.fail_snapshot) {
            return Err(Error::msg("injected snapshot failure"));
        }
        let before = st.n_snapshots();
        st.snapshot(instead_of)?;
        self.state_copies = self.state_copies + st.n_snapshots() as u64 - before as u64;
        Ok(())
    }

    /// [`snapshot`](Self::snapshot) where a later request can do without it:
    /// nothing if there is one at this length, and a failure is only logged
    /// (once per pool). It takes the place of the one at length `instead_of`.
    /// Whether one was taken.
    pub(crate) fn try_snapshot(&mut self, seq: &mut SeqKv, instead_of: Option<usize>) -> bool {
        let len = seq.len;
        if seq.state.is_none() || self.snapshot_lens(seq).contains(&len) {
            return false;
        }
        let taken = self.snapshot_instead(seq, instead_of);
        if let Err(e) = &taken
            && !self.snapshot_failed
        {
            self.snapshot_failed = true;
            eprintln!("aie-candle: no snapshot of the recurrent state at {len} tokens: {e}");
        }
        taken.is_ok()
    }

    /// The lengths at which `seq` has snapshots, shortest first.
    pub fn snapshot_lens(&self, seq: &SeqKv) -> Vec<usize> {
        seq.state
            .as_ref()
            .map_or_else(Vec::new, |st| st.snapshot_lens().collect())
    }

    /// A copy of the buffer `name` of `layer`'s state of `seq`, flat
    /// `(elems,)`, on the layer's device. The state must exist
    /// ([`ensure_state`](Self::ensure_state)).
    pub(crate) fn state_get(&self, seq: &SeqKv, layer: usize, name: &str) -> Result<Tensor> {
        // (`copy` of a view would copy the whole slab)
        self.state_tensor(seq, layer, name)?.force_contiguous()
    }

    /// Overwrite the buffer `name` of `layer`'s state of `seq` with `value`
    /// (any shape with the right number of elements, any device).
    pub(crate) fn state_set(
        &self,
        seq: &SeqKv,
        layer: usize,
        name: &str,
        value: &Tensor,
    ) -> Result<()> {
        let buf = self.state_tensor(seq, layer, name)?;
        if value.elem_count() != buf.elem_count() {
            return Err(Error::msg(format!(
                "state buffer {name:?} has {} elements, got {}",
                buf.elem_count(),
                value.elem_count()
            )));
        }
        let flat = value
            .flatten_all()?
            .to_dtype(buf.dtype())?
            .to_device(buf.device())?;
        buf.slice_set(&flat, 0, 0)
    }

    /// The host buffer `name` of `layer`'s state of `seq`.
    pub(crate) fn state_ids<'a>(
        &self,
        seq: &'a SeqKv,
        layer: usize,
        name: &str,
    ) -> Result<&'a [u32]> {
        let at = self.state_at(layer, name)?;
        match &Self::state_of(seq)?.bufs[layer][at] {
            Buf::Host(ids) => Ok(ids),
            Buf::Device(_) => Err(Error::msg(format!(
                "state buffer {name:?} is not on the host"
            ))),
        }
    }

    /// Overwrite the host buffer `name` of `layer`'s state of `seq`.
    pub(crate) fn set_state_ids(
        &self,
        seq: &mut SeqKv,
        layer: usize,
        name: &str,
        value: &[u32],
    ) -> Result<()> {
        let at = self.state_at(layer, name)?;
        let st = seq
            .state
            .as_mut()
            .ok_or_else(|| Error::msg("the sequence has no recurrent state"))?;
        match &mut st.bufs[layer][at] {
            Buf::Host(ids) if ids.len() == value.len() => {
                ids.copy_from_slice(value);
                Ok(())
            }
            _ => Err(Error::msg(format!(
                "state buffer {name:?} is not {} ids on the host",
                value.len()
            ))),
        }
    }

    fn state_of(seq: &SeqKv) -> Result<&SeqState> {
        seq.state
            .as_ref()
            .ok_or_else(|| Error::msg("the sequence has no recurrent state"))
    }

    /// Where the buffer `name` is among `layer`'s.
    fn state_at(&self, layer: usize, name: &str) -> Result<usize> {
        self.state
            .layout
            .buffers
            .get(layer)
            .and_then(|b| b.iter().position(|b| b.name == name))
            .ok_or_else(|| Error::msg(format!("layer {layer} has no state buffer {name:?}")))
    }

    /// The view of `seq`'s slot that holds the device buffer `name`.
    pub(crate) fn state_tensor<'a>(
        &self,
        seq: &'a SeqKv,
        layer: usize,
        name: &str,
    ) -> Result<&'a Tensor> {
        let at = self.state_at(layer, name)?;
        match &Self::state_of(seq)?.bufs[layer][at] {
            Buf::Device(t) => Ok(t),
            Buf::Host(_) => Err(Error::msg(format!("state buffer {name:?} is on the host"))),
        }
    }

    /// Say that a step took `seq` to `end` positions: its length and its
    /// recurrent state, which has absorbed the same tokens.
    pub(crate) fn finish_step(&self, seq: &mut SeqKv, end: usize) {
        seq.len = seq.len.max(end);
        if let Some(st) = seq.state.as_mut() {
            st.len = seq.len;
        }
    }

    /// Store `k` and `v`, both `(1, n_kv_head, n, head_dim)`, as the
    /// positions `start..start + n` of `seq` in `layer`. The blocks must be
    /// reserved already. The length of `seq` grows to cover the new
    /// positions, so it is set by the first layer written; the others write
    /// the same positions again and find it already there.
    ///
    /// The run is cut at block borders: each piece is copied into the rows of
    /// the block it belongs to.
    pub fn write(
        &mut self,
        layer: usize,
        seq: &mut SeqKv,
        start: usize,
        k: &Tensor,
        v: &Tensor,
    ) -> Result<()> {
        let n = k.dim(2)?;
        let pool = self.kv(layer);
        let reserved = if pool.sliding {
            (start / self.block_size..self.blocks_for(start + n))
                .all(|j| seq.sliding.get(j).is_some_and(Option::is_some))
        } else {
            seq.blocks.len() * self.block_size >= start + n
        };
        if !reserved {
            return Err(Error::msg("write past the reserved blocks"));
        }
        // (1, heads, n, d) -> (n, heads, d)
        // (the cast to the storage type happens once here, on the new rows)
        let rows = |t: &Tensor| {
            t.squeeze(0)?
                .transpose(0, 1)?
                .to_dtype(pool.k.dtype())?
                .contiguous()
        };
        let (k, v) = (rows(k)?, rows(v)?);
        let mut done = 0;
        while done < n {
            let pos = start + done;
            let offset = pos % self.block_size;
            let piece = (self.block_size - offset).min(n - done);
            let first = self.slot_in(pool.sliding, seq, pos) as usize;
            for (dst, src) in [(&pool.k, &k), (&pool.v, &v)] {
                // rows of one block are consecutive, so a piece is one
                // contiguous run of the destination
                dst.narrow(0, first, piece)?
                    .slice_set(&src.narrow(0, done, piece)?, 0, 0)?;
            }
            done += piece;
        }
        seq.len = seq.len.max(start + n);
        Ok(())
    }

    /// Give each layer whose entry in `widths` is non-zero an aux row of
    /// that many values per position (see [`LayerPool`]). Call once, right
    /// after building the pool; the layer must keep keys and values.
    pub(crate) fn with_aux(mut self, widths: &[usize]) -> Result<BlockPool> {
        let rows = self.n_blocks * self.block_size;
        for (layer, &w) in self.layers.iter_mut().zip(widths) {
            if w == 0 {
                continue;
            }
            let Some(l) = layer.as_mut().filter(|l| !l.sliding) else {
                return Err(Error::msg(
                    "an aux row needs a layer that keeps all its keys",
                ));
            };
            l.aux = Some(Tensor::zeros((rows, w), l.k.dtype(), l.k.device())?);
        }
        Ok(self)
    }

    /// Give each layer whose entry in `ratios` is non-zero a cache of pooled
    /// rows, as wide as its aux rows: one for every `ratios[layer]` positions
    /// of a sequence that are complete (see [`write_pooled`](Self::write_pooled)).
    /// Call after [`with_aux`](Self::with_aux).
    pub(crate) fn with_pooled(mut self, ratios: &[usize]) -> Result<BlockPool> {
        let rows = self.n_blocks * self.block_size;
        for (layer, &ratio) in self.layers.iter_mut().zip(ratios) {
            if ratio == 0 {
                continue;
            }
            let Some((l, aux)) = layer.as_mut().and_then(|l| {
                let aux = l.aux.clone()?;
                Some((l, aux))
            }) else {
                return Err(Error::msg("pooled rows need a layer with aux rows"));
            };
            let stride = pooled_stride(self.block_size, ratio);
            let t = Tensor::zeros(
                (rows.div_ceil(stride), aux.dim(1)?),
                aux.dtype(),
                aux.device(),
            )?;
            l.pooled = Some((t, stride));
        }
        Ok(self)
    }

    /// Store `row`, `(1, width)`, as the pooled row of the run of positions
    /// of `seq` that ends at `last` (its block must be reserved). It lives as
    /// long as that position does: whoever writes the position again writes
    /// the pooled row again.
    pub(crate) fn write_pooled(
        &self,
        layer: usize,
        seq: &SeqKv,
        last: usize,
        row: &Tensor,
    ) -> Result<()> {
        let (pooled, stride) = self.pooled(layer);
        let at = self.slot(seq, last) as usize / stride;
        pooled
            .narrow(0, at, 1)?
            .slice_set(&row.to_dtype(pooled.dtype())?.contiguous()?, 0, 0)
    }

    /// The pooled rows of runs `from..to` of `ratio` positions of `seq`,
    /// `(to - from, width)` in f32.
    pub(crate) fn gather_pooled(
        &self,
        layer: usize,
        seq: &SeqKv,
        ratio: usize,
        from: usize,
        to: usize,
    ) -> Result<Tensor> {
        let (pooled, stride) = self.pooled(layer);
        let n = to - from;
        let index: Vec<u32> = (from + 1..=to)
            .map(|b| self.slot(seq, b * ratio - 1) / *stride as u32)
            .collect();
        let index = Tensor::from_vec(index, n, pooled.device())?;
        pooled.index_select(&index, 0)?.to_dtype(DType::F32)
    }

    fn pooled(&self, layer: usize) -> &(Tensor, usize) {
        self.kv(layer)
            .pooled
            .as_ref()
            .unwrap_or_else(|| panic!("layer {layer} keeps no pooled rows"))
    }

    /// The whole aux tensor of `layer`, `(rows, width)`, if it keeps one:
    /// for kernels that write rows of it in place.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn aux_tensor(&self, layer: usize) -> Option<&Tensor> {
        self.layers.get(layer)?.as_ref()?.aux.as_ref()
    }

    /// The whole pooled tensor of `layer` and its stride
    /// ([`pooled_stride`]), if it keeps one.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn pooled_tensor(&self, layer: usize) -> Option<(&Tensor, usize)> {
        let (t, stride) = self.layers.get(layer)?.as_ref()?.pooled.as_ref()?;
        Some((t, *stride))
    }

    /// Views of the rows of the pool that a decode step at position `pos` of
    /// `seq` writes: every layer's new key, value and aux row, and the pooled
    /// row of a block it completes (`ratios[layer]` positions; 0 for none).
    /// The block of `pos` must be reserved.
    pub(crate) fn written_rows(
        &self,
        seq: &SeqKv,
        pos: usize,
        ratios: &[usize],
    ) -> Result<Vec<(String, Tensor)>> {
        let mut rows = Vec::new();
        for (il, layer) in self.layers.iter().enumerate() {
            let Some(l) = layer else { continue };
            let slot = self.slot_in(l.sliding, seq, pos) as usize;
            rows.push((format!("blk.{il} kv key"), l.k.narrow(0, slot, 1)?));
            rows.push((format!("blk.{il} kv value"), l.v.narrow(0, slot, 1)?));
            if let Some(aux) = &l.aux {
                rows.push((format!("blk.{il} qsa raw key"), aux.narrow(0, slot, 1)?));
            }
            let ratio = ratios.get(il).copied().unwrap_or(0);
            if let Some((pooled, stride)) = &l.pooled
                && ratio > 0
                && (pos + 1).is_multiple_of(ratio)
            {
                let row = pooled.narrow(0, slot / stride, 1)?;
                rows.push((format!("blk.{il} qsa pooled key"), row));
            }
        }
        Ok(rows)
    }

    /// The names and values of `seq`'s recurrent state, `(name, is_host)`.
    pub(crate) fn state_values(&self, seq: &SeqKv) -> Result<Vec<(String, Vec<u32>)>> {
        let mut out = Vec::new();
        if seq.state.is_none() {
            return Ok(out);
        }
        for (il, buffers) in self.state.layout.buffers.iter().enumerate() {
            for b in buffers {
                let name = format!("blk.{il} state {}", b.name);
                let values = match b.dtype {
                    crate::recurrent::StateDType::HostU32 => {
                        self.state_ids(seq, il, b.name)?.to_vec()
                    }
                    crate::recurrent::StateDType::F32 => self
                        .state_get(seq, il, b.name)?
                        .flatten_all()?
                        .to_vec1::<f32>()?
                        .iter()
                        .map(|x| x.to_bits())
                        .collect(),
                };
                out.push((name, values));
            }
        }
        Ok(out)
    }

    /// The slot of the state slabs `seq` holds, if it has state.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn state_slot(&self, seq: &SeqKv) -> Option<usize> {
        seq.state.as_ref().map(crate::recurrent::SeqState::slot)
    }

    /// The aux rows of positions `from..to` of `seq`, `(to - from, width)` in
    /// f32.
    pub(crate) fn gather_aux_range(
        &self,
        layer: usize,
        seq: &SeqKv,
        from: usize,
        to: usize,
    ) -> Result<Tensor> {
        let aux = self.aux(layer);
        let index: Vec<u32> = (from..to).map(|p| self.slot(seq, p)).collect();
        let index = Tensor::from_vec(index, to - from, aux.device())?;
        aux.index_select(&index, 0)?.to_dtype(DType::F32)
    }

    /// Store `rows`, `(n, width)`, as the aux rows of positions `start..start
    /// + n` of `seq` in `layer` (blocks reserved; the length of `seq` is not
    ///   changed, [`write`](Self::write) of the keys does that).
    pub(crate) fn write_aux(
        &self,
        layer: usize,
        seq: &SeqKv,
        start: usize,
        rows: &Tensor,
    ) -> Result<()> {
        let aux = self.aux(layer);
        let rows = rows.to_dtype(aux.dtype())?.contiguous()?;
        let n = rows.dim(0)?;
        let mut done = 0;
        while done < n {
            let pos = start + done;
            let piece = (self.block_size - pos % self.block_size).min(n - done);
            let first = self.slot(seq, pos) as usize;
            aux.narrow(0, first, piece)?
                .slice_set(&rows.narrow(0, done, piece)?, 0, 0)?;
            done += piece;
        }
        Ok(())
    }

    fn aux(&self, layer: usize) -> &Tensor {
        self.kv(layer)
            .aux
            .as_ref()
            .unwrap_or_else(|| panic!("layer {layer} keeps no aux rows"))
    }

    /// The pool row of position `pos` of `seq` (its block must be reserved).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn slot_of(&self, seq: &SeqKv, pos: usize) -> u32 {
        self.slot(seq, pos)
    }

    /// The pool rows of the first `len` positions of `seq`, followed by
    /// zeros up to `padded` entries: [`gather_index`](Self::gather_index) for
    /// one sequence, as a host vector.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn gather_slots(&self, seq: &SeqKv, len: usize, padded: usize) -> Vec<u32> {
        let mut data: Vec<u32> = (0..len).map(|p| self.slot(seq, p)).collect();
        data.resize(padded.max(len), 0);
        data
    }

    /// The pool row of position `pos` of `seq`.
    fn slot(&self, seq: &SeqKv, pos: usize) -> u32 {
        self.slot_in(false, seq, pos)
    }

    /// [`slot`](Self::slot) in the sliding space or the other one.
    fn slot_in(&self, sliding: bool, seq: &SeqKv, pos: usize) -> u32 {
        let j = pos / self.block_size;
        let block = if sliding {
            seq.sliding[j].expect("the block of a position in the window")
        } else {
            seq.blocks[j]
        };
        block * self.block_size as u32 + (pos % self.block_size) as u32
    }

    /// The pool rows of the first `len` positions of `seq`, as runs
    /// `(first row, rows)` of consecutive rows, for [`gather`](Self::gather).
    /// Blocks that follow each other in the pool make one run, so a sequence
    /// that took its blocks from a fresh pool is a single run. Host-side
    /// only: nothing is uploaded, and every layer can use the same runs.
    pub fn runs(&self, seq: &SeqKv, len: usize) -> Vec<(usize, usize)> {
        self.runs_of(seq.blocks.iter().copied(), len)
    }

    /// [`runs`](Self::runs) of positions `from..to` in the sliding space;
    /// `from` is the first position of a block, and all of them must be there.
    pub(crate) fn sliding_runs(&self, seq: &SeqKv, from: usize, to: usize) -> Vec<(usize, usize)> {
        let blocks = seq.sliding[from / self.block_size..self.blocks_for(to)]
            .iter()
            .map(|b| b.expect("the blocks of the window"));
        self.runs_of(blocks, to - from)
    }

    fn runs_of(&self, blocks: impl Iterator<Item = BlockId>, len: usize) -> Vec<(usize, usize)> {
        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut left = len;
        for b in blocks {
            if left == 0 {
                break;
            }
            let n = left.min(self.block_size);
            let first = b as usize * self.block_size;
            match runs.last_mut() {
                Some((f, m)) if *f + *m == first => *m += n,
                _ => runs.push((first, n)),
            }
            left -= n;
        }
        runs
    }

    /// The positions that `runs` ([`runs`](Self::runs)) name, in `layer`, as
    /// `(keys, values)`, each `(1, n_kv_head, len, head_dim)` and contiguous.
    ///
    /// The rows of a run are read in place (a view of the pool, no index
    /// tensor, no gather kernel), and the one copy that is made puts the
    /// heads first (and, on a GPU, widens f16 to f32). This copies the sequence's positions for every layer at
    /// every step; a kernel that reads blocks in place would avoid that.
    pub fn gather(&self, layer: usize, runs: &[(usize, usize)]) -> Result<(Tensor, Tensor)> {
        let pool = self.kv(layer);
        let one = |t: &Tensor| -> Result<Tensor> {
            // (rows, heads, d) -> (heads, rows, d)
            let views = runs
                .iter()
                .map(|&(first, n)| t.narrow(0, first, n)?.transpose(0, 1))
                .collect::<Result<Vec<_>>>()?;
            let all = match views.as_slice() {
                [one] => one.contiguous()?,
                _ => Tensor::cat(&views, 1)?,
            };
            all.unsqueeze(0)?.to_dtype(DType::F32)
        };
        Ok((one(&pool.k)?, one(&pool.v)?))
    }

    /// The pool rows that one new position of each of `seqs` goes to (its
    /// position `lens[i]`), as the index of [`write_rows`](Self::write_rows):
    /// `(seqs, n_kv_head, head_dim)`, every `head_dim` entry alike.
    #[cfg(test)]
    pub(crate) fn row_index(
        &self,
        seqs: &[&SeqKv],
        n_kv_head: usize,
        head_dim: usize,
        device: &Device,
    ) -> Result<Tensor> {
        self.row_index_in(false, seqs, n_kv_head, head_dim, device)
    }

    /// [`row_index`](Self::row_index) for the layers of one of the two spaces.
    pub(crate) fn row_index_in(
        &self,
        sliding: bool,
        seqs: &[&SeqKv],
        n_kv_head: usize,
        head_dim: usize,
        device: &Device,
    ) -> Result<Tensor> {
        // candle's `scatter_set` wants the index in the shape of its source
        let mut data = Vec::with_capacity(seqs.len() * n_kv_head * head_dim);
        for s in seqs {
            let slot = self.slot_in(sliding, s, s.len);
            data.extend(std::iter::repeat_n(slot, n_kv_head * head_dim));
        }
        Tensor::from_vec(data, (seqs.len(), n_kv_head, head_dim), device)
    }

    /// The pool rows of the first `lens[i]` positions of each of `seqs`,
    /// each padded with row 0 to `max_len`, flattened: the index of
    /// [`gather_rows`](Self::gather_rows). The padding must be masked.
    pub fn gather_index(
        &self,
        seqs: &[(&SeqKv, usize)],
        max_len: usize,
        device: &Device,
    ) -> Result<Tensor> {
        let mut data = Vec::with_capacity(seqs.len() * max_len);
        for (s, len) in seqs {
            data.extend((0..*len).map(|p| self.slot(s, p)));
            data.resize(data.len() + (max_len - len), 0);
        }
        Tensor::from_vec(data, seqs.len() * max_len, device)
    }

    /// [`gather_index`](Self::gather_index) of the positions `from..to` of
    /// each of `seqs` in the sliding space.
    pub(crate) fn sliding_gather_index(
        &self,
        seqs: &[(&SeqKv, usize, usize)],
        max_len: usize,
        device: &Device,
    ) -> Result<Tensor> {
        let mut data = Vec::with_capacity(seqs.len() * max_len);
        for &(s, from, to) in seqs {
            data.extend((from..to).map(|p| self.slot_in(true, s, p)));
            data.resize(data.len() + (max_len - (to - from)), 0);
        }
        Tensor::from_vec(data, seqs.len() * max_len, device)
    }

    /// Store one new position for each of several sequences in `layer`, in
    /// one operation: `k` and `v` are `(seqs, n_kv_head, head_dim)`, and
    /// `index` is [`row_index`](Self::row_index). The lengths of the sequences
    /// are not changed; see [`mark_written`](Self::mark_written).
    pub fn write_rows(&self, layer: usize, index: &Tensor, k: &Tensor, v: &Tensor) -> Result<()> {
        let pool = self.kv(layer);
        pool.k.scatter_set(index, &k.to_dtype(pool.k.dtype())?, 0)?;
        pool.v.scatter_set(index, &v.to_dtype(pool.v.dtype())?, 0)
    }

    /// Say that the positions up to `end` of `seq` were written (by
    /// [`write_rows`](Self::write_rows)).
    pub fn mark_written(&self, seq: &mut SeqKv, end: usize) {
        seq.len = seq.len.max(end);
    }

    /// One layer's keys and values as stored: `(slots, n_kv_head,
    /// head_dim)` each, in [`storage_dtype`] (not necessarily f32), for
    /// kernels that read the pool in place.
    pub fn layer(&self, layer: usize) -> (&Tensor, &Tensor) {
        let pool = self.kv(layer);
        (&pool.k, &pool.v)
    }

    /// The positions that `index` ([`gather_index`](Self::gather_index))
    /// names, as `(keys, values)`, each `(seqs, n_kv_head, max_len,
    /// head_dim)` and contiguous.
    pub fn gather_rows(
        &self,
        layer: usize,
        index: &Tensor,
        seqs: usize,
    ) -> Result<(Tensor, Tensor)> {
        let pool = self.kv(layer);
        let one = |t: &Tensor| -> Result<Tensor> {
            let (_, heads, dim) = t.dims3()?;
            let max_len = index.dim(0)? / seqs;
            t.index_select(index, 0)?
                .reshape((seqs, max_len, heads, dim))?
                .transpose(1, 2)?
                .to_dtype(DType::F32)?
                .contiguous()
        };
        Ok((one(&pool.k)?, one(&pool.v)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEADS: usize = 2;
    const DIM: usize = 3;
    /// A small block, so that tests cross block borders with few values.
    const B: usize = 4;

    fn pool(n_blocks: usize) -> BlockPool {
        BlockPool::new(n_blocks, B, HEADS, DIM, &[&Device::Cpu, &Device::Cpu]).unwrap()
    }

    /// `(1, HEADS, n, DIM)` whose value at position `p` (counted from
    /// `first`) of head `h`, dim `d` is easy to tell from any other.
    fn values(first: usize, n: usize) -> Tensor {
        let mut data = Vec::new();
        for h in 0..HEADS {
            for p in first..first + n {
                for d in 0..DIM {
                    data.push((1000 * h + 10 * p + d) as f32);
                }
            }
        }
        Tensor::from_vec(data, (1, HEADS, n, DIM), &Device::Cpu).unwrap()
    }

    /// A pool that stores f16, as on a GPU, made on the CPU.
    fn pool_f16(n_blocks: usize) -> BlockPool {
        BlockPool::with_dtype(n_blocks, B, HEADS, DIM, &[Some(&Device::Cpu)], |_| {
            DType::F16
        })
        .unwrap()
    }

    #[test]
    fn a_layer_that_keeps_no_kv_has_no_storage() {
        let cpu = Device::Cpu;
        let mut p =
            BlockPool::with_kv_layers(3, B, HEADS, DIM, &[Some(&cpu), None, Some(&cpu)]).unwrap();
        assert!(p.layers[1].is_none());
        let mut s = SeqKv::new();
        p.reserve(&mut s, 5).unwrap();
        // the layers that have a cache work, whatever is between them
        for il in [0, 2] {
            p.write(il, &mut s, 0, &values(il, 5), &values(il, 5))
                .unwrap();
            let (k, _) = p.gather(il, &p.runs(&s, 5)).unwrap();
            assert_eq!(k.dims(), &[1, HEADS, 5, DIM]);
        }
        assert_eq!(p.layer(2).0.dims(), &[3 * B, HEADS, DIM]);
    }

    #[test]
    #[should_panic(expected = "keeps no keys and values")]
    fn reading_the_kv_of_a_layer_without_one_is_a_bug() {
        let cpu = Device::Cpu;
        let p = BlockPool::with_kv_layers(1, B, HEADS, DIM, &[None, Some(&cpu)]).unwrap();
        p.layer(0);
    }

    #[test]
    fn an_f16_pool_stores_f16_and_reads_back_f32() {
        let mut p = pool_f16(3);
        assert_eq!(p.layer(0).0.dtype(), DType::F16);
        assert_eq!(p.layer(0).1.dtype(), DType::F16);
        let mut s = SeqKv::new();
        p.reserve(&mut s, 7).unwrap();
        // 6 positions through `write` (across a block border), one more
        // through `write_rows`; all values are exact in f16
        p.write(0, &mut s, 0, &values(0, 6), &values(0, 6)).unwrap();
        let (k, v) = p.gather(0, &p.runs(&s, 6)).unwrap();
        assert_eq!((k.dtype(), v.dtype()), (DType::F32, DType::F32));
        let flat = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(flat(&k), flat(&values(0, 6)));
        assert_eq!(flat(&v), flat(&values(0, 6)));

        let one = |t: Tensor| {
            t.squeeze(0)
                .unwrap()
                .transpose(0, 1)
                .unwrap()
                .contiguous()
                .unwrap()
        };
        let index = p.row_index(&[&s], HEADS, DIM, &Device::Cpu).unwrap();
        assert_eq!(s.len(), 6);
        p.write_rows(0, &index, &one(values(6, 1)), &one(values(6, 1)))
            .unwrap();
        p.mark_written(&mut s, 7);
        let gi = p.gather_index(&[(&s, 7)], 8, &Device::Cpu).unwrap();
        let (k, _) = p.gather_rows(0, &gi, 1).unwrap();
        assert_eq!(k.dtype(), DType::F32);
        assert_eq!(k.dims(), &[1, HEADS, 8, DIM]);
        let want = flat(&values(0, 7));
        let got = flat(&k.narrow(2, 0, 7).unwrap());
        assert_eq!(got, want);
    }

    #[test]
    fn blocks_are_taken_and_given_back() {
        let mut p = pool(4);
        let mut s = SeqKv::new();
        p.reserve(&mut s, 5).unwrap(); // two blocks
        assert_eq!((s.blocks.len(), p.n_free()), (2, 2));
        p.reserve(&mut s, 8).unwrap(); // still two
        assert_eq!(p.n_free(), 2);
        let mut t = SeqKv::new();
        p.reserve(&mut t, 1).unwrap();
        assert_eq!(p.n_free(), 1);
        p.release(&mut s);
        p.release(&mut t);
        assert_eq!(p.n_free(), 4);
        assert!(s.blocks.is_empty() && t.blocks.is_empty());
    }

    #[test]
    fn a_full_pool_refuses_and_takes_nothing() {
        let mut p = pool(3);
        let mut s = SeqKv::new();
        p.reserve(&mut s, 2 * B).unwrap();
        let mut t = SeqKv::new();
        let e = p.reserve(&mut t, 3 * B).unwrap_err();
        assert_eq!(e, PoolFull { needed: 3, free: 1 });
        assert_eq!(p.n_free(), 1);
        assert!(t.blocks.is_empty());
        // what is free can still be had
        p.reserve(&mut t, B).unwrap();
        assert_eq!(p.n_free(), 0);
    }

    #[test]
    fn truncate_keeps_the_blocks_that_hold_kept_positions() {
        for (n, kept_blocks) in [(0, 0), (1, 1), (B - 1, 1), (B, 1), (B + 1, 2), (3 * B, 3)] {
            let mut p = pool(3);
            let mut s = SeqKv::new();
            p.reserve(&mut s, 3 * B).unwrap();
            let k = values(0, 3 * B);
            p.write(0, &mut s, 0, &k, &k).unwrap();
            assert_eq!(s.len(), 3 * B);
            p.truncate(&mut s, n);
            assert_eq!(s.len(), n, "n = {n}");
            assert_eq!(s.blocks.len(), kept_blocks, "n = {n}");
            assert_eq!(p.n_free(), 3 - kept_blocks, "n = {n}");
        }
        // longer than the sequence: nothing happens
        let mut p = pool(2);
        let mut s = SeqKv::new();
        p.reserve(&mut s, B).unwrap();
        p.truncate(&mut s, 10 * B);
        assert_eq!(s.blocks.len(), 1);
    }

    #[test]
    fn gather_equals_a_contiguous_reference_across_block_borders() {
        let mut p = pool(8);
        let mut s = SeqKv::new();
        // runs of 3, 6 and 1 positions: they start and end inside blocks
        let mut at = 0;
        for n in [3, 6, 1] {
            p.reserve(&mut s, at + n).unwrap();
            let (k, v) = (values(at, n), values(at, n).affine(1.0, 0.5).unwrap());
            for layer in 0..2 {
                p.write(layer, &mut s, at, &k, &v).unwrap();
            }
            at += n;
        }
        let runs = p.runs(&s, at);
        for layer in 0..2 {
            let (k, v) = p.gather(layer, &runs).unwrap();
            let want = values(0, at);
            assert_eq!(k.dims(), [1, HEADS, at, DIM]);
            assert_eq!(
                k.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                want.flatten_all().unwrap().to_vec1::<f32>().unwrap()
            );
            assert_eq!(
                v.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                want.affine(1.0, 0.5)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
            );
        }
    }

    #[test]
    fn gather_reads_blocks_that_are_not_next_to_each_other() {
        let mut p = pool(6);
        let (mut a, mut b) = (SeqKv::new(), SeqKv::new());
        // a and b take blocks alternately, so neither has adjacent blocks
        let mut at = 0;
        for _ in 0..3 {
            for s in [&mut a, &mut b] {
                p.reserve(s, at + B).unwrap();
            }
            let (k, w) = (values(at, B), values(at + 100, B));
            p.write(0, &mut a, at, &k, &k).unwrap();
            p.write(0, &mut b, at, &w, &w).unwrap();
            at += B;
        }
        for (s, first) in [(&a, 0), (&b, 100)] {
            let runs = p.runs(s, at - 1); // ends inside the last block
            assert_eq!(runs.len(), 3);
            let (k, _) = p.gather(0, &runs).unwrap();
            assert_eq!(k.dims(), [1, HEADS, at - 1, DIM]);
            let got = k.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let full = values(first, at).narrow(2, 0, at - 1).unwrap();
            assert_eq!(got, full.flatten_all().unwrap().to_vec1::<f32>().unwrap());
        }
    }

    #[test]
    fn rewriting_after_a_rollback_replaces_the_stale_positions() {
        let mut p = pool(4);
        let mut s = SeqKv::new();
        p.reserve(&mut s, 7).unwrap();
        p.write(0, &mut s, 0, &values(0, 7), &values(0, 7)).unwrap();
        p.truncate(&mut s, 5);
        // new tokens at positions 5 and 6, with other values
        p.reserve(&mut s, 7).unwrap();
        let new = values(50, 2);
        p.write(0, &mut s, 5, &new, &new).unwrap();
        let runs = p.runs(&s, 7);
        let (k, _) = p.gather(0, &runs).unwrap();
        let tail = k.narrow(2, 5, 2).unwrap();
        assert_eq!(
            tail.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            new.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );
    }

    /// Pooled rows stay with their sequence, whether or not the runs of
    /// positions they stand for divide the block.
    #[test]
    fn pooled_rows_are_per_sequence_for_any_ratio() {
        for ratio in [2, 3, B, B + 1] {
            let cpu = Device::Cpu;
            let mut p = BlockPool::new(16, B, HEADS, DIM, &[&cpu])
                .unwrap()
                .with_aux(&[2])
                .unwrap()
                .with_pooled(&[ratio])
                .unwrap();
            let (mut a, mut b) = (SeqKv::new(), SeqKv::new());
            // alternate reservations, so the blocks of each are not adjacent
            for len in [B, 2 * B, 3 * B, 4 * B] {
                p.reserve(&mut a, len).unwrap();
                p.reserve(&mut b, len).unwrap();
            }
            let n = 4 * B / ratio;
            for (s, base) in [(&a, 0.0f32), (&b, 100.0)] {
                for i in 0..n {
                    let row = Tensor::full(base + i as f32, (1, 2), &cpu).unwrap();
                    p.write_pooled(0, s, (i + 1) * ratio - 1, &row).unwrap();
                }
            }
            for (s, base) in [(&a, 0.0f32), (&b, 100.0)] {
                let got: Vec<Vec<f32>> = p
                    .gather_pooled(0, s, ratio, 0, n)
                    .unwrap()
                    .to_vec2()
                    .unwrap();
                let want: Vec<Vec<f32>> = (0..n).map(|i| vec![base + i as f32; 2]).collect();
                assert_eq!(got, want, "ratio {ratio}");
            }
        }
    }

    #[test]
    fn writing_past_the_reserved_blocks_is_an_error() {
        let mut p = pool(2);
        let mut s = SeqKv::new();
        p.reserve(&mut s, B).unwrap();
        assert!(
            p.write(0, &mut s, 0, &values(0, B + 1), &values(0, B + 1))
                .is_err()
        );
    }

    /// A pool with one full layer (0) and one sliding one (1) of `window`.
    fn sliding_pool(n_blocks: usize, n_sliding: usize, window: usize) -> BlockPool {
        let cpu = Device::Cpu;
        let layer = Some((&cpu, HEADS, DIM));
        let slide = Slide {
            window,
            n_blocks: n_sliding,
            layers: &[false, true],
        };
        BlockPool::with_layer_shapes(n_blocks, B, &[layer, layer], Some(slide)).unwrap()
    }

    /// Write positions up to `to`, `chunk` at a time, as steps do.
    fn feed(p: &mut BlockPool, s: &mut SeqKv, to: usize, chunk: usize) {
        while s.len() < to {
            let (at, n) = (s.len(), chunk.min(to - s.len()));
            p.reserve(s, at + n).unwrap();
            for il in 0..2 {
                p.write(il, s, at, &values(at, n), &values(at, n)).unwrap();
            }
            p.give_back(s);
        }
    }

    /// The keys of the sliding layer that the token after `len` reads.
    fn check_window(p: &BlockPool, s: &SeqKv, len: usize, window: usize) {
        let from = (len + 1).saturating_sub(window) / B * B;
        let (k, _) = p.gather(1, &p.sliding_runs(s, from, len)).unwrap();
        let want = values(from, len - from);
        assert_eq!(
            k.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            want.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            "window of {len}"
        );
    }

    #[test]
    fn blocks_that_left_the_window_are_given_back() {
        let (window, mut p) = (6, sliding_pool(64, 4, 6));
        // only the sliding layer is the smaller one
        assert_eq!(p.layer(0).0.dim(0).unwrap(), 64 * B);
        assert_eq!(p.layer(1).0.dim(0).unwrap(), 4 * B);
        let mut s = SeqKv::new();
        for len in 1..=200 {
            feed(&mut p, &mut s, len, 1);
            check_window(&p, &s, len, window);
            assert!(s.n_sliding_blocks() <= window.div_ceil(B) + 1, "at {len}");
        }
        assert_eq!(s.n_blocks(), 50);
        assert_eq!(p.sliding_blocks(), Some((4, 4 - s.n_sliding_blocks())));
        p.release(&mut s);
        assert_eq!(p.sliding_blocks(), Some((4, 4)));
        assert_eq!(p.n_free(), 64);
    }

    #[test]
    fn a_pinned_window_stays_and_can_be_gone_back_to() {
        let (window, mut p) = (6, sliding_pool(128, 64, 6));
        let mut s = SeqKv::new();
        // a prompt of 101 tokens, pinned before it is read, and a long reply
        p.pin(&mut s, 100);
        feed(&mut p, &mut s, 101, 13);
        feed(&mut p, &mut s, 300, 1);
        // its blocks: the pinned window and the last one
        let pinned = (100 - PIN_TAIL - window + 1) / B..100_usize.div_ceil(B);
        let held = pinned.len() + s.sliding.len() - (300 - window + 1) / B;
        assert_eq!(s.n_sliding_blocks(), held);
        // anywhere the last window reaches, or the pinned blocks do
        assert_eq!(p.reusable_len(&s, 300), 300);
        for n in 100 - PIN_TAIL..=100 {
            assert_eq!(p.reusable_len(&s, n), n, "{n}");
        }
        // past the pinned blocks, short of the last window: back to their end
        let end = pinned.end * B;
        assert_eq!(p.reusable_len(&s, 250), end);
        // before them: nothing is left
        assert_eq!(p.reusable_len(&s, pinned.start * B), 0);
        assert_eq!(p.truncate(&mut s, 98), 98);
        assert_eq!(s.n_blocks(), p.blocks_for(98));
        check_window(&p, &s, 98, window);
        // and it goes on from there
        feed(&mut p, &mut s, 140, 1);
        check_window(&p, &s, 140, window);
        // another pin lets the old one go
        p.pin(&mut s, 139);
        feed(&mut p, &mut s, 400, 7);
        assert_eq!(p.reusable_len(&s, 60), 0);
        assert_eq!(p.reusable_len(&s, 139), 139);
        assert_eq!(p.truncate(&mut s, 30), 0);
        assert_eq!((s.len(), s.n_sliding_blocks(), s.n_blocks()), (0, 0, 0));
        assert_eq!(p.sliding_blocks(), Some((64, 64)));
    }

    #[test]
    fn a_short_sequence_can_be_cut_anywhere() {
        let mut p = sliding_pool(16, 16, 40);
        let mut s = SeqKv::new();
        feed(&mut p, &mut s, 40, 1);
        for n in 0..=40 {
            assert_eq!(p.reusable_len(&s, n), n);
        }
    }

    #[test]
    fn a_full_sliding_space_refuses_and_takes_nothing() {
        let mut p = sliding_pool(16, 4, 6);
        let (mut a, mut b) = (SeqKv::new(), SeqKv::new());
        feed(&mut p, &mut a, 3 * B, 1);
        p.reserve(&mut b, 2 * B).unwrap();
        let free = p.n_free();
        let held = a.n_sliding_blocks();
        let e = p.reserve(&mut a, 3 * B + 2 * B).unwrap_err();
        assert_eq!(e, PoolFull { needed: 2, free: 0 });
        assert_eq!((p.n_free(), a.n_sliding_blocks()), (free, held));
        // the room of a whole request is taken without any of it
        p.reserve_full(&mut a, 8 * B).unwrap();
        assert_eq!(a.n_sliding_blocks(), held);
        p.release(&mut b);
        p.reserve(&mut a, 3 * B + 2 * B).unwrap();
    }

    #[test]
    fn one_sequence_stays_within_its_share() {
        for (window, chunk) in [(6, 1), (6, 30), (100, 9), (64, 64)] {
            let size = sliding_pool_blocks(window, B, 1000, 100_000, chunk, 1);
            let mut p = sliding_pool(1000, size, window);
            let mut s = SeqKv::new();
            for turn in 1..20 {
                let prompt = turn * 97;
                p.pin(&mut s, prompt - 1);
                feed(&mut p, &mut s, prompt, chunk);
                feed(&mut p, &mut s, prompt + 3 * window, 1);
                assert!(s.n_sliding_blocks() <= sliding_seq_blocks(window, B));
            }
        }
        // never more than the pool, or than the context for each
        assert_eq!(sliding_pool_blocks(1024, 16, 100, 100_000, 1024, 4), 100);
        assert_eq!(
            sliding_pool_blocks(1024, 16, 5000, 512, 512, 4),
            4 * 32 + 33
        );
        assert_eq!(sliding_pool_blocks(1024, 16, 5000, 8192, 1024, 1), 199);
    }
}
