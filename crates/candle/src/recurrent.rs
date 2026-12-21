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
//! - Each sequence ([`SeqKv`](crate::kv::SeqKv)) owns a [`SeqState`]: for
//!   each layer, one zero-filled tensor per buffer, on that layer's device.
//!   It is made when the sequence first runs and dropped when the sequence is
//!   released.
//! - A sequence may also hold one **snapshot**: a copy of all its state at
//!   some length. It is the only way back.
//!
//! # Rolling back
//!
//! `BlockPool::truncate` keeps "the first `n` positions" for a model with
//! KV only. With recurrent state it can only go back to a length at which a
//! snapshot was taken, so it keeps the snapshot's length if that is not past
//! `n`, and otherwise starts the sequence over (length 0). It returns the
//! length that was really kept, and the caller must run the tokens after
//! that length again. A snapshot is used up by going back to it.
//!
//! Not supported (yet): several snapshots per sequence, and sharing one
//! snapshot between sequences (prefix sharing for state).

// No block keeps recurrent state yet; the first one will use all of this.
#![cfg_attr(not(test), allow(dead_code))]

use candle_core::{DType, Device, Result, Tensor};

/// The number type of a state buffer. Only `f32` for now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StateDType {
    F32,
}

impl StateDType {
    pub(crate) fn bytes(self) -> u64 {
        match self {
            StateDType::F32 => 4,
        }
    }

    fn candle(self) -> DType {
        match self {
            StateDType::F32 => DType::F32,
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

    /// Zero-filled tensors for one sequence: `[layer][buffer]`, each of
    /// shape `(elems,)` on the layer's device.
    pub(crate) fn zeros(&self) -> Result<Vec<Vec<Tensor>>> {
        self.buffers
            .iter()
            .zip(&self.devices)
            .map(|(bufs, device)| {
                bufs.iter()
                    .map(|b| Tensor::zeros(b.elems, b.dtype.candle(), device))
                    .collect()
            })
            .collect()
    }
}

/// A copy of a sequence's state when it had `len` positions.
#[derive(Debug)]
pub(crate) struct Snapshot {
    pub(crate) len: usize,
    pub(crate) bufs: Vec<Vec<Tensor>>,
}

/// One sequence's recurrent state.
#[derive(Debug)]
pub(crate) struct SeqState {
    /// How many positions the state has absorbed. Always the sequence's
    /// length, between steps.
    pub(crate) len: usize,
    /// `[layer][buffer]`, as in [`StateLayout::zeros`].
    pub(crate) bufs: Vec<Vec<Tensor>>,
    /// The way back; never longer than `len`.
    pub(crate) snapshot: Option<Snapshot>,
}

/// A deep copy of `bufs` (candle's `clone` would share the memory).
pub(crate) fn copy_bufs(bufs: &[Vec<Tensor>]) -> Result<Vec<Vec<Tensor>>> {
    bufs.iter()
        .map(|layer| layer.iter().map(Tensor::copy).collect())
        .collect()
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
            .with_state(layout)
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
        assert_eq!(pool.snapshot_len(&a), Some(2));
        toy_step(&mut pool, &mut [(&mut a, vec![10.0, 10.0])]);
        assert_eq!(sum_of(&pool, &a), 23.0);

        // the snapshot is not at 3, and none is at or before it but this one
        assert_eq!(pool.reusable_len(&a, 3), 2);
        assert_eq!(pool.truncate(&mut a, 3), 2);
        assert_eq!(a.len(), 2);
        assert_eq!(sum_of(&pool, &a), 3.0);
        // and the sequence goes on from there as if the rest never happened
        assert_eq!(toy_step(&mut pool, &mut [(&mut a, vec![4.0])]), [[7.0]]);
        // the snapshot was used up
        assert_eq!(pool.snapshot_len(&a), None);
        assert_eq!(pool.reusable_len(&a, 2), 0);
    }

    #[test]
    fn a_snapshot_past_the_cut_is_of_no_use() {
        let mut pool = pool();
        let mut a = SeqKv::new();
        toy_step(&mut pool, &mut [(&mut a, vec![1.0, 2.0, 3.0])]);
        pool.snapshot(&mut a).unwrap();
        assert_eq!(pool.truncate(&mut a, 1), 0);
        assert_eq!(pool.snapshot_len(&a), None);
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
