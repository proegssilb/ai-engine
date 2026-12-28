//! Recurrent state: what a layer keeps per sequence when that is not a list
//! of keys and values.
//!
//! A gated DeltaNet layer, for example, keeps one fixed-size matrix per
//! sequence that every new token updates. The KV cache grows by one position
//! per token and can be cut back to any length; this state cannot. It has
//! the size of one position at all times, and it holds the sum of everything
//! the sequence has seen, so there is no way to take one token back out.
//!
//! # What is kept
//!
//! - The [`StateLayout`] says which layers have state and what buffers they
//!   have (their [`StateBuf`]s). It is fixed when the pool is made.
//! - The pool holds one **slab** per buffer, `(slots, elems)` on the layer's
//!   device, allocated when the pool is made and never moved ([`StateSlabs`]).
//!   Host buffers (token ids) are kept per sequence in host memory.
//! - Each sequence ([`SeqKv`](crate::kv::SeqKv)) owns a [`SeqState`]: one
//!   slot, the same in every slab, and views of its rows. The slot is taken
//!   (and zeroed) when the sequence first runs, and freed when the state is
//!   dropped.
//! - A sequence may also hold a few **snapshots** (at most [`MAX_SNAPSHOTS`]):
//!   copies of all its state at some lengths, in host memory (the GPU has
//!   none to spare). They are the only way back.
//!
//! # Rolling back
//!
//! `BlockPool::truncate` keeps "the first `n` positions" for a model with
//! KV only. With recurrent state it can only go back to a length at which a
//! snapshot was taken, so it keeps the longest snapshot that is not past
//! `n`, and otherwise starts the sequence over (length 0). It returns the
//! length that was really kept, and the caller must run the tokens after
//! that length again. Going back does not use a snapshot up; it drops the
//! longer ones, which hold tokens that are gone.
//!
//! Not supported (yet): sharing a snapshot between sequences (prefix sharing
//! for state).

use candle_core::{DType, Device, Error, Result, Tensor};
use std::sync::{Arc, Mutex, PoisonError};

/// The most snapshots one sequence holds. One more drops the shortest.
pub(crate) const MAX_SNAPSHOTS: usize = 4;

/// The device gate, shared (see `weights::GATE`), for the GPU work done here
/// between forward passes: an owned step of another sequence may be capturing
/// a graph, which would record it and replay it at every token. Callers of
/// [`StateSlabs::take`], [`SeqState::snapshot`] and [`SeqState::restore`]
/// must not hold the gate already.
fn gate() -> std::sync::RwLockReadGuard<'static, ()> {
    crate::weights::GATE
        .read()
        .unwrap_or_else(PoisonError::into_inner)
}

/// What a state buffer holds, and where.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StateDType {
    /// `f32` on the layer's device.
    F32,
    /// `u32` (token ids) in host memory: code on the host reads them at every
    /// step, which from a GPU would mean waiting for it.
    HostU32,
}

impl StateDType {
    pub(crate) fn bytes(self) -> u64 {
        match self {
            StateDType::F32 | StateDType::HostU32 => 4,
        }
    }
}

/// One named buffer of a layer's recurrent state, per sequence: `elems`
/// numbers of type `dtype`. A block reshapes it as it likes (a matrix of
/// `32 * 128 * 128` numbers, say).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StateBuf {
    /// How the block asks for it.
    pub(crate) name: &'static str,
    pub(crate) elems: usize,
    pub(crate) dtype: StateDType,
}

impl StateBuf {
    /// A buffer of `elems` f32 numbers.
    pub(crate) fn f32(name: &'static str, elems: usize) -> StateBuf {
        StateBuf {
            name,
            elems,
            dtype: StateDType::F32,
        }
    }

    /// A buffer of `elems` token ids, kept on the host.
    pub(crate) fn host_u32(name: &'static str, elems: usize) -> StateBuf {
        StateBuf {
            name,
            elems,
            dtype: StateDType::HostU32,
        }
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.elems as u64 * self.dtype.bytes()
    }
}

/// Which layers have recurrent state, with what buffers, and the device of
/// each layer (index = layer).
#[derive(Default)]
pub(crate) struct StateLayout {
    pub(crate) buffers: Vec<Vec<StateBuf>>,
    pub(crate) devices: Vec<Device>,
}

impl StateLayout {
    /// No layer has state.
    pub(crate) fn is_empty(&self) -> bool {
        self.buffers.iter().all(|b| b.is_empty())
    }

    /// Bytes of one copy of the state of one sequence (all layers).
    pub(crate) fn seq_bytes(&self) -> u64 {
        self.buffers.iter().flatten().map(StateBuf::bytes).sum()
    }
}

/// The pool's storage for the state of up to a fixed number of sequences.
#[derive(Default)]
pub(crate) struct StateSlabs {
    pub(crate) layout: StateLayout,
    /// `[layer][buffer]`: `(slots, elems)` f32; `None` for a host buffer.
    slabs: Vec<Vec<Option<Tensor>>>,
    /// Slots no sequence holds.
    free: Arc<Mutex<Vec<usize>>>,
}

impl StateSlabs {
    /// Allocate the slabs of `layout` for `slots` sequences.
    pub(crate) fn new(layout: StateLayout, slots: usize) -> Result<StateSlabs> {
        let slots = if layout.is_empty() { 0 } else { slots };
        let slabs = layout
            .buffers
            .iter()
            .zip(&layout.devices)
            .map(|(bufs, device)| {
                bufs.iter()
                    .map(|b| match b.dtype {
                        StateDType::F32 if slots > 0 => {
                            Tensor::zeros((slots, b.elems), DType::F32, device).map(Some)
                        }
                        _ => Ok(None),
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<_>>()?;
        Ok(StateSlabs {
            layout,
            slabs,
            // reversed, so that slot 0 is handed out first
            free: Arc::new(Mutex::new((0..slots).rev().collect())),
        })
    }

    /// How many more sequences can hold state.
    pub(crate) fn free_slots(&self) -> usize {
        self.free
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    /// Take a slot and zero it: the state of a sequence of length 0.
    pub(crate) fn take(&self) -> Result<SeqState> {
        let _gate = gate();
        let slot = self
            .free
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop()
            .ok_or_else(|| Error::msg("no free slot for recurrent state"))?;
        // from here on, an error gives the slot back
        let slot = Slot {
            index: slot,
            free: self.free.clone(),
        };
        let bufs = self
            .layout
            .buffers
            .iter()
            .zip(&self.slabs)
            .map(|(bufs, slabs)| {
                bufs.iter()
                    .zip(slabs)
                    .map(|(b, slab)| match slab {
                        Some(slab) => {
                            let view = slab.narrow(0, slot.index, 1)?.reshape(b.elems)?;
                            view.slice_set(&view.zeros_like()?, 0, 0)?;
                            Ok(Buf::Device(view))
                        }
                        None => Ok(Buf::Host(vec![0; b.elems])),
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<_>>()?;
        Ok(SeqState {
            len: 0,
            bufs,
            snapshots: Vec::new(),
            dirty: false,
            _slot: slot,
        })
    }
}

/// A sequence's claim on one slot of the slabs; dropping it frees the slot.
#[derive(Debug)]
struct Slot {
    index: usize,
    free: Arc<Mutex<Vec<usize>>>,
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.free
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(self.index);
    }
}

/// One buffer of one sequence.
#[derive(Debug)]
pub(crate) enum Buf {
    /// Flat `(elems,)`: in a [`SeqState`], a view of the sequence's slot; in
    /// a [`Snapshot`], a copy of its own in host memory.
    Device(Tensor),
    Host(Vec<u32>),
}

/// A copy of a sequence's state when it had `len` positions.
#[derive(Debug)]
pub(crate) struct Snapshot {
    pub(crate) len: usize,
    bufs: Vec<Vec<Buf>>,
}

/// One sequence's recurrent state.
#[derive(Debug)]
pub(crate) struct SeqState {
    /// How many positions the state has absorbed. Always the sequence's
    /// length, between steps.
    pub(crate) len: usize,
    /// `[layer][buffer]`, as in the [`StateLayout`].
    pub(crate) bufs: Vec<Vec<Buf>>,
    /// The ways back, shortest first, no two of one length, none longer than
    /// `len`.
    snapshots: Vec<Snapshot>,
    /// A failed step left the slot in no particular state: it has to be
    /// restored from the snapshot at `len` before it is used.
    pub(crate) dirty: bool,
    _slot: Slot,
}

impl SeqState {
    /// The row of the slabs this sequence's state is in.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn slot(&self) -> usize {
        self._slot.index
    }

    /// A deep copy of the state as it is now, in host memory.
    fn copy(&self) -> Result<Snapshot> {
        let _gate = gate();
        let copy = |b: &Buf| -> Result<Buf> {
            Ok(match b {
                // `force_contiguous` always makes new storage, so the copy
                // shares nothing with the slot on any device. (Moving the
                // view itself to the host would copy the whole slab.)
                Buf::Device(t) => Buf::Device(t.force_contiguous()?.to_device(&Device::Cpu)?),
                Buf::Host(ids) => Buf::Host(ids.clone()),
            })
        };
        let bufs = self
            .bufs
            .iter()
            .map(|layer| layer.iter().map(copy).collect::<Result<Vec<_>>>())
            .collect::<Result<_>>()?;
        Ok(Snapshot {
            len: self.len,
            bufs,
        })
    }

    /// Keep a snapshot of the state as it is now. It replaces one of the same
    /// length, and the one at `instead_of`; past [`MAX_SNAPSHOTS`] the
    /// shortest goes. Nothing changes if the copy fails.
    pub(crate) fn snapshot(&mut self, instead_of: Option<usize>) -> Result<()> {
        if self.dirty {
            return Ok(()); // there is one at this length: it is to be restored
        }
        let snap = self.copy()?;
        self.snapshots.retain(|s| Some(s.len) != instead_of);
        match self.snapshots.binary_search_by_key(&snap.len, |s| s.len) {
            Ok(at) => self.snapshots[at] = snap,
            Err(at) => {
                self.snapshots.insert(at, snap);
                if self.snapshots.len() > MAX_SNAPSHOTS {
                    self.snapshots.remove(0);
                }
            }
        }
        Ok(())
    }

    /// How many snapshots are held.
    pub(crate) fn n_snapshots(&self) -> usize {
        self.snapshots.len()
    }

    /// The lengths of the snapshots, shortest first.
    pub(crate) fn snapshot_lens(&self) -> impl DoubleEndedIterator<Item = usize> + '_ {
        self.snapshots.iter().map(|s| s.len)
    }

    /// Write the snapshot at `len` back into the sequence's slot, and drop
    /// the longer ones. The snapshot itself stays. After an error the slot
    /// holds no particular state.
    pub(crate) fn restore(&mut self, len: usize) -> Result<()> {
        let _gate = gate();
        let at = self
            .snapshots
            .binary_search_by_key(&len, |s| s.len)
            .map_err(|_| Error::msg(format!("no snapshot at {len} positions")))?;
        self.snapshots.truncate(at + 1);
        for (layer, saved) in self.bufs.iter_mut().zip(&self.snapshots[at].bufs) {
            for (buf, saved) in layer.iter_mut().zip(saved) {
                match (buf, saved) {
                    // `slice_set` copies into the view's own storage
                    (Buf::Device(view), Buf::Device(t)) => {
                        view.slice_set(&t.to_device(view.device())?, 0, 0)?
                    }
                    (Buf::Host(ids), Buf::Host(saved)) => ids.clone_from(saved),
                    _ => return Err(Error::msg("a snapshot of another layout")),
                }
            }
        }
        self.len = len;
        self.dirty = false;
        Ok(())
    }

    /// After a failed step: go back to the longest snapshot at or before
    /// `len`, and say where that is. The copy into the slot is left for the
    /// next step ([`dirty`](Self::dirty)), as there may be no memory for it
    /// before more has been freed.
    pub(crate) fn go_back_later(&mut self, len: usize) -> Option<usize> {
        let at = self.snapshot_lens().rev().find(|&l| l <= len)?;
        self.snapshots.retain(|s| s.len <= at);
        self.len = at;
        self.dirty = true;
        Some(at)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::StateNeed;
    use crate::kv::{BLOCK_SIZE, BlockPool, SeqKv};

    const ELEMS: usize = 3;

    /// What a toy recurrent block declares: a running sum and a counter.
    fn toy_need() -> StateNeed {
        StateNeed::Recurrent {
            buffers: vec![StateBuf::f32("sum", ELEMS), StateBuf::f32("count", 1)],
        }
    }

    /// A pool whose layer 1 (of 2) holds the toy block's state.
    fn pool() -> BlockPool {
        let StateNeed::Recurrent { buffers } = toy_need() else {
            unreachable!()
        };
        let cpu = Device::Cpu;
        let layout = StateLayout {
            buffers: vec![Vec::new(), buffers],
            devices: vec![cpu.clone(), cpu.clone()],
        };
        BlockPool::new(8, BLOCK_SIZE, 1, 1, &[&cpu, &cpu])
            .unwrap()
            .with_state(layout, 4)
            .unwrap()
    }

    /// The toy block, as `StepCx::state_get` and `state_set` would drive it:
    /// every new token adds its value to each element of the sum and 1 to
    /// the counter; the output of a token is the sum after it (the first
    /// element). `steps` is one `(sequence, token values)` per batch entry.
    fn toy_step(pool: &mut BlockPool, steps: &mut [(&mut SeqKv, Vec<f32>)]) -> Vec<Vec<f32>> {
        for (seq, _) in steps.iter_mut() {
            pool.ensure_state(seq).unwrap();
        }
        let mut outs = Vec::new();
        for (seq, tokens) in steps.iter_mut() {
            let mut sum = pool
                .state_get(seq, 1, "sum")
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let mut count = pool
                .state_get(seq, 1, "count")
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let mut out = Vec::new();
            for t in tokens.iter() {
                sum.iter_mut().for_each(|s| *s += t);
                count[0] += 1.0;
                out.push(sum[0]);
            }
            let cpu = Device::Cpu;
            pool.state_set(
                seq,
                1,
                "sum",
                &Tensor::from_vec(sum, (1, ELEMS), &cpu).unwrap(),
            )
            .unwrap();
            pool.state_set(seq, 1, "count", &Tensor::from_vec(count, 1, &cpu).unwrap())
                .unwrap();
            let end = seq.len() + tokens.len();
            pool.finish_step(seq, end);
            outs.push(out);
        }
        outs
    }

    fn sum_of(pool: &BlockPool, seq: &SeqKv) -> f32 {
        pool.state_get(seq, 1, "sum")
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()[0]
    }

    #[test]
    fn state_starts_at_zero_and_persists_across_steps() {
        let mut pool = pool();
        let mut a = SeqKv::new();
        assert_eq!(
            toy_step(&mut pool, &mut [(&mut a, vec![1.0, 2.0])]),
            [[1.0, 3.0]]
        );
        assert_eq!(toy_step(&mut pool, &mut [(&mut a, vec![4.0])]), [[7.0]]);
        assert_eq!(a.len(), 3);
        assert_eq!(sum_of(&pool, &a), 7.0);
    }

    #[test]
    fn sequences_in_one_batch_keep_their_own_state_and_match_running_alone() {
        let mut together = pool();
        let (mut a, mut b) = (SeqKv::new(), SeqKv::new());
        let out = toy_step(
            &mut together,
            &mut [(&mut a, vec![1.0, 1.0]), (&mut b, vec![10.0])],
        );
        assert_eq!(out, [vec![1.0, 2.0], vec![10.0]]);
        let out = toy_step(
            &mut together,
            &mut [(&mut a, vec![1.0]), (&mut b, vec![5.0])],
        );
        assert_eq!(out, [vec![3.0], vec![15.0]]);

        let mut alone = pool();
        let mut a2 = SeqKv::new();
        toy_step(&mut alone, &mut [(&mut a2, vec![1.0, 1.0])]);
        assert_eq!(toy_step(&mut alone, &mut [(&mut a2, vec![1.0])]), [[3.0]]);
        assert_eq!(sum_of(&alone, &a2), sum_of(&together, &a));
    }

    #[test]
    fn truncate_without_a_snapshot_starts_over() {
        let mut pool = pool();
        let mut a = SeqKv::new();
        toy_step(&mut pool, &mut [(&mut a, vec![1.0, 2.0, 3.0])]);
        assert_eq!(pool.reusable_len(&a, 2), 0);
        // asked for 2 positions, got 0: the caller feeds all of them again
        assert_eq!(pool.truncate(&mut a, 2), 0);
        assert_eq!(a.len(), 0);
        let out = toy_step(&mut pool, &mut [(&mut a, vec![1.0, 2.0])]);
        assert_eq!(out, [[1.0, 3.0]]);
        // cutting at the length (or past it) changes nothing
        assert_eq!(pool.truncate(&mut a, 5), 2);
        assert_eq!(sum_of(&pool, &a), 3.0);
    }

    #[test]
    fn snapshot_and_restore_round_trip() {
        let mut pool = pool();
        let mut a = SeqKv::new();
        toy_step(&mut pool, &mut [(&mut a, vec![1.0, 2.0])]);
        pool.snapshot(&mut a).unwrap();
        assert_eq!(pool.snapshot_lens(&a), [2]);
        toy_step(&mut pool, &mut [(&mut a, vec![10.0, 10.0])]);
        assert_eq!(sum_of(&pool, &a), 23.0);

        // the snapshot is not at 3, and none is at or before it but this one
        assert_eq!(pool.reusable_len(&a, 3), 2);
        assert_eq!(pool.truncate(&mut a, 3), 2);
        assert_eq!(a.len(), 2);
        assert_eq!(sum_of(&pool, &a), 3.0);
        // and the sequence goes on from there as if the rest never happened
        assert_eq!(toy_step(&mut pool, &mut [(&mut a, vec![4.0])]), [[7.0]]);
        // the snapshot is not used up: it is there to go back to again
        assert_eq!(pool.snapshot_lens(&a), [2]);
        assert_eq!(pool.truncate(&mut a, 2), 2);
        assert_eq!(sum_of(&pool, &a), 3.0);
    }

    #[test]
    fn snapshots_are_ordered_capped_and_dropped_past_the_cut() {
        let mut pool = pool();
        let one = (ELEMS as u64 + 1) * 4;
        let mut a = SeqKv::new();
        for i in 1..=6 {
            toy_step(&mut pool, &mut [(&mut a, vec![i as f32])]);
            pool.snapshot(&mut a).unwrap();
        }
        // the shortest went first
        assert_eq!(pool.snapshot_lens(&a), [3, 4, 5, 6]);
        assert_eq!(pool.state_bytes_in_use(), 5 * one);
        assert_eq!(pool.reusable_len(&a, 100), 6);
        assert_eq!(pool.reusable_len(&a, 5), 5);
        assert_eq!(pool.reusable_len(&a, 2), 0);
        // back to 4: the longer ones are gone, 3 and 4 stay
        assert_eq!(pool.truncate(&mut a, 4), 4);
        assert_eq!(pool.snapshot_lens(&a), [3, 4]);
        assert_eq!(pool.state_bytes_in_use(), 3 * one);
        assert_eq!(sum_of(&pool, &a), 10.0);
        // other tokens from there, and back twice more
        for _ in 0..2 {
            toy_step(&mut pool, &mut [(&mut a, vec![100.0])]);
            assert_eq!(pool.truncate(&mut a, 3), 3);
            assert_eq!(sum_of(&pool, &a), 6.0);
            assert_eq!(pool.snapshot_lens(&a), [3]);
        }
        pool.release(&mut a);
        assert_eq!(pool.state_bytes_in_use(), 0);
    }

    #[test]
    fn neither_a_snapshot_nor_what_was_restored_from_it_is_shared() {
        let mut pool = pool();
        let mut a = SeqKv::new();
        toy_step(&mut pool, &mut [(&mut a, vec![1.0])]);
        pool.snapshot(&mut a).unwrap();
        // the slot is written in place after the snapshot, and after each
        // restore from it
        for _ in 0..3 {
            let slot = pool.state_tensor(&a, 1, "sum").unwrap().clone();
            slot.slice_set(&slot.ones_like().unwrap(), 0, 0).unwrap();
            pool.finish_step(&mut a, 2);
            assert_eq!(pool.truncate(&mut a, 1), 1);
            assert_eq!(sum_of(&pool, &a), 1.0);
        }
    }

    #[test]
    fn a_snapshot_past_the_cut_is_of_no_use() {
        let mut pool = pool();
        let mut a = SeqKv::new();
        toy_step(&mut pool, &mut [(&mut a, vec![1.0, 2.0, 3.0])]);
        pool.snapshot(&mut a).unwrap();
        assert_eq!(pool.truncate(&mut a, 1), 0);
        assert!(pool.snapshot_lens(&a).is_empty());
        assert_eq!(pool.state_bytes_in_use(), 0);
    }

    #[test]
    fn releasing_a_sequence_frees_its_state_and_the_bytes_are_counted() {
        let mut pool = pool();
        let one = (ELEMS as u64 + 1) * 4;
        assert_eq!(pool.state_bytes_in_use(), 0);
        let (mut a, mut b) = (SeqKv::new(), SeqKv::new());
        toy_step(&mut pool, &mut [(&mut a, vec![1.0]), (&mut b, vec![1.0])]);
        assert_eq!(pool.state_bytes_in_use(), 2 * one);
        pool.snapshot(&mut a).unwrap();
        pool.snapshot(&mut a).unwrap(); // replaces, not adds
        assert_eq!(pool.state_bytes_in_use(), 3 * one);
        pool.release(&mut a);
        assert_eq!(pool.state_bytes_in_use(), one);
        pool.release(&mut b);
        assert_eq!(pool.state_bytes_in_use(), 0);
        // a released sequence starts again from zero
        assert_eq!(toy_step(&mut pool, &mut [(&mut a, vec![2.0])]), [[2.0]]);
    }

    #[test]
    fn slots_are_bounded_reused_zeroed_and_not_shared() {
        let mut pool = pool(); // 4 slots
        let mut seqs: Vec<SeqKv> = (0..4).map(|_| SeqKv::new()).collect();
        for (i, s) in seqs.iter_mut().enumerate() {
            toy_step(&mut pool, &mut [(s, vec![(i + 1) as f32])]);
        }
        assert_eq!(pool.free_state_slots(), 0);
        let mut extra = SeqKv::new();
        assert!(pool.ensure_state(&mut extra).is_err());

        // a snapshot needs no slot, and going back to it touches only its own
        pool.snapshot(&mut seqs[1]).unwrap();
        toy_step(&mut pool, &mut [(&mut seqs[1], vec![100.0])]);
        assert_eq!(pool.truncate(&mut seqs[1], 1), 1);
        let sums: Vec<f32> = seqs.iter().map(|s| sum_of(&pool, s)).collect();
        assert_eq!(sums, [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(pool.free_state_slots(), 0);

        // a released slot comes back zeroed, for the next sequence
        pool.release(&mut seqs[2]);
        assert_eq!(toy_step(&mut pool, &mut [(&mut extra, vec![7.0])]), [[7.0]]);
        // and so does the slot of a sequence dropped without a release
        drop(seqs.pop());
        assert_eq!(pool.free_state_slots(), 1);
    }

    #[test]
    fn host_ids_follow_snapshot_and_restore() {
        let cpu = Device::Cpu;
        let layout = StateLayout {
            buffers: vec![vec![StateBuf::host_u32("ids", 2)]],
            devices: vec![cpu.clone()],
        };
        let mut pool = BlockPool::new(2, BLOCK_SIZE, 1, 1, &[&cpu])
            .unwrap()
            .with_state(layout, 1)
            .unwrap();
        let mut a = SeqKv::new();
        pool.ensure_state(&mut a).unwrap();
        pool.set_state_ids(&mut a, 0, "ids", &[1, 2]).unwrap();
        pool.finish_step(&mut a, 2);
        pool.snapshot(&mut a).unwrap();
        pool.set_state_ids(&mut a, 0, "ids", &[3, 4]).unwrap();
        pool.finish_step(&mut a, 4);
        assert_eq!(pool.truncate(&mut a, 3), 2);
        assert_eq!(pool.state_ids(&a, 0, "ids").unwrap(), [1, 2]);
        assert!(pool.state_get(&a, 0, "ids").is_err());
        assert!(pool.set_state_ids(&mut a, 0, "ids", &[1]).is_err());
        pool.release(&mut a);
        pool.ensure_state(&mut a).unwrap();
        assert_eq!(pool.state_ids(&a, 0, "ids").unwrap(), [0, 0]);
    }

    #[test]
    fn a_step_cut_short_is_noticed() {
        let mut pool = pool();
        let mut a = SeqKv::new();
        toy_step(&mut pool, &mut [(&mut a, vec![1.0])]);
        // the sequence's length moved without the state (what a KV write does)
        pool.mark_written(&mut a, 5);
        assert!(pool.ensure_state(&mut a).is_err());
    }

    #[test]
    fn a_model_without_state_is_unchanged() {
        let cpu = Device::Cpu;
        let mut pool = BlockPool::new(8, BLOCK_SIZE, 1, 1, &[&cpu]).unwrap();
        assert!(!pool.has_state());
        let mut a = SeqKv::new();
        pool.ensure_state(&mut a).unwrap();
        pool.reserve(&mut a, 20).unwrap();
        pool.finish_step(&mut a, 20);
        assert_eq!(pool.reusable_len(&a, 7), 7);
        assert_eq!(pool.truncate(&mut a, 7), 7);
        assert_eq!(a.n_blocks(), 1);
        assert_eq!(pool.truncate(&mut a, 100), 7);
    }

    /// What a failed step may leave: state values changed, the length not.
    fn dirty(pool: &mut BlockPool, seq: &SeqKv) {
        let junk = Tensor::from_vec(vec![99.0f32; ELEMS], (1, ELEMS), &Device::Cpu).unwrap();
        pool.state_set(seq, 1, "sum", &junk).unwrap();
    }

    #[test]
    fn a_dirty_state_goes_back_to_the_snapshot_at_the_old_length() {
        let mut pool = pool();
        let mut a = SeqKv::new();
        toy_step(&mut pool, &mut [(&mut a, vec![1.0, 2.0])]);
        pool.snapshot(&mut a).unwrap();
        pool.reserve(&mut a, 2 * BLOCK_SIZE).unwrap();
        dirty(&mut pool, &a);
        // `truncate` would believe the length and keep the junk
        assert_eq!(pool.reusable_len(&a, 2), 2);
        assert_eq!(pool.roll_back_dirty(&mut a, 2), 2);
        assert_eq!((a.len(), a.n_blocks()), (2, 1));
        pool.ensure_state(&mut a).unwrap(); // the next step does this
        assert_eq!(sum_of(&pool, &a), 3.0);
        // the snapshot is kept: a second failed step goes back to it too
        assert_eq!(pool.snapshot_lens(&a), [2]);
        toy_step(&mut pool, &mut [(&mut a, vec![5.0])]);
        assert_eq!(pool.roll_back_dirty(&mut a, 3), 2);
        assert_eq!(toy_step(&mut pool, &mut [(&mut a, vec![4.0])]), [[7.0]]);
    }

    #[test]
    fn a_dirty_state_that_cannot_be_copied_back_yet_is_tried_again() {
        let mut pool = pool();
        let mut a = SeqKv::new();
        toy_step(&mut pool, &mut [(&mut a, vec![1.0, 2.0])]);
        pool.snapshot(&mut a).unwrap();
        dirty(&mut pool, &a);
        assert_eq!(pool.roll_back_dirty(&mut a, 2), 2);
        // no copy into the slot works (as when the GPU has no room for it)
        let bufs = std::mem::take(&mut a.state.as_mut().unwrap().snapshots[0].bufs);
        let bad = Tensor::zeros((1, ELEMS + 1), DType::F32, &Device::Cpu).unwrap();
        a.state.as_mut().unwrap().snapshots[0].bufs = bufs
            .iter()
            .map(|l| l.iter().map(|_| Buf::Device(bad.clone())).collect())
            .collect();
        for _ in 0..2 {
            assert!(pool.ensure_state(&mut a).is_err());
            // a snapshot now would keep the junk
            pool.snapshot(&mut a).unwrap();
            assert_eq!(pool.roll_back_dirty(&mut a, 2), 2);
            assert_eq!(pool.snapshot_lens(&a), [2]);
        }
        a.state.as_mut().unwrap().snapshots[0].bufs = bufs;
        assert_eq!(toy_step(&mut pool, &mut [(&mut a, vec![4.0])]), [[7.0]]);
    }

    #[test]
    fn a_snapshot_for_recovery_takes_the_place_of_the_last_one() {
        let mut pool = pool();
        let mut a = SeqKv::new();
        for _ in 0..2 {
            toy_step(&mut pool, &mut [(&mut a, vec![1.0])]);
            pool.snapshot(&mut a).unwrap();
        }
        let mut last = None;
        for _ in 0..5 {
            toy_step(&mut pool, &mut [(&mut a, vec![1.0])]);
            assert!(pool.try_snapshot(&mut a, last));
            last = Some(a.len());
        }
        assert_eq!(pool.snapshot_lens(&a), [1, 2, 7]);
        // nothing to do, so not one of its own
        assert!(!pool.try_snapshot(&mut a, last));
        pool.release(&mut a);
        assert_eq!(pool.state_bytes_in_use(), 0);
    }

    #[test]
    fn a_dirty_state_without_a_usable_snapshot_is_dropped() {
        let mut pool = pool();
        let mut a = SeqKv::new();
        toy_step(&mut pool, &mut [(&mut a, vec![1.0, 2.0])]);
        dirty(&mut pool, &a);
        assert_eq!(pool.roll_back_dirty(&mut a, 2), 0);
        assert_eq!((a.len(), a.n_blocks()), (0, 0));
        assert_eq!(pool.state_bytes_in_use(), 0);
        assert_eq!(toy_step(&mut pool, &mut [(&mut a, vec![4.0])]), [[4.0]]);
        // a snapshot past the old length is of no use
        pool.snapshot(&mut a).unwrap();
        assert_eq!(pool.roll_back_dirty(&mut a, 0), 0);
        assert_eq!(pool.state_bytes_in_use(), 0);
    }

    #[test]
    fn a_sequence_cut_back_forgets_the_images_past_the_cut() {
        let mut pool = pool();
        let mut a = SeqKv::new();
        a.images.set_input(vec![aie_backend::EmbedSpan {
            start: 3,
            kind: aie_backend::SpanKind::Image { rows: 2, cols: 2 },
            id: [1; 32],
            embeddings: vec![0.0; 4].into(),
        }]);
        // whether it still holds the image: the position of a later token
        let held = |a: &SeqKv| a.images.position(8) == [6; 3];
        let feed = |pool: &mut BlockPool, a: &mut SeqKv, n: usize| {
            a.images.advance(a.len() + n);
            toy_step(pool, &mut [(a, vec![1.0; n])]);
        };
        feed(&mut pool, &mut a, 2);
        pool.snapshot(&mut a).unwrap();
        feed(&mut pool, &mut a, 3);
        pool.snapshot(&mut a).unwrap();
        feed(&mut pool, &mut a, 3);
        assert!(held(&a));
        // back to a snapshot inside it, after a failed step and by truncating
        assert_eq!(pool.roll_back_dirty(&mut a, 7), 5);
        assert!(held(&a));
        assert_eq!(pool.truncate(&mut a, 4), 2);
        assert!(!held(&a));
        feed(&mut pool, &mut a, 3);
        assert!(held(&a));
        // a failed step with no snapshot to go back to empties the sequence
        assert_eq!(pool.truncate(&mut a, 1), 0);
        assert!(!held(&a));
        feed(&mut pool, &mut a, 5);
        assert_eq!(pool.roll_back_dirty(&mut a, 4), 0);
        assert!(!held(&a));
        feed(&mut pool, &mut a, 5);
        pool.release(&mut a);
        assert!(!held(&a));
    }

    #[test]
    fn without_state_rolling_back_is_truncating() {
        let cpu = Device::Cpu;
        let mut pool = BlockPool::new(8, BLOCK_SIZE, 1, 1, &[&cpu]).unwrap();
        let mut a = SeqKv::new();
        pool.reserve(&mut a, 40).unwrap();
        pool.finish_step(&mut a, 20);
        assert_eq!(pool.roll_back_dirty(&mut a, 17), 17);
        assert_eq!((a.len(), a.n_blocks()), (17, 2));
    }

    #[test]
    fn layout_sizes_add_up() {
        let StateNeed::Recurrent { buffers } = toy_need() else {
            unreachable!()
        };
        let layout = StateLayout {
            buffers: vec![buffers],
            devices: vec![Device::Cpu],
        };
        assert_eq!(layout.seq_bytes(), 16);
        assert!(!layout.is_empty());
        assert!(StateLayout::default().is_empty());
    }
}
