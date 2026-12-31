//! What a block sees of one forward step: the batch's sequences, the rotation
//! tables and masks built for it, the KV pool, and the clock.

use crate::kv::BlockPool;
use crate::weights::{SeqWork, Weights};
use candle_core::{Device, Result, Tensor};

/// Everything a block may use during one step, for one layer.
///
/// Built by `Weights::forward_batch` once per layer (the layer-specific
/// parts are `il` and `home`), then handed to each sublayer's block. A block
/// takes what it needs and ignores the rest: attention uses the pool, the
/// work and the tables; a feed-forward block only the config. (`'w` is the
/// lifetime of the sequences' caches inside `work`.)
pub(crate) struct StepCx<'a, 'w> {
    /// The model, for its config and for moving tensors between places.
    pub(crate) weights: &'a Weights,
    /// Index of the layer being run.
    pub(crate) il: usize,
    /// Where the layer's hidden state lives.
    pub(crate) home: crate::placement::Place,
    /// The paged KV cache of all layers.
    pub(crate) pool: &'a mut BlockPool,
    /// One entry per sequence of the batch.
    pub(crate) work: &'a mut [SeqWork<'w>],
    /// Where each sequence's new rows are in the batch.
    pub(crate) spans: &'a [Span],
    /// Every sequence adds one token.
    pub(crate) decode: bool,
    /// Rotation tables and masks, for the place the layer runs on.
    pub(crate) tables: &'a Tables,
    /// The per-layer embedding slices projected at the trunk's start
    /// (Gemma 4 E-series), `(rows, n_layer, n_embd_per_layer)` f32 on the
    /// host, or `None` when the model has no per-layer embeddings.
    pub(crate) per_layer: Option<&'a Tensor>,
    /// The step's clock (the `AIE_CANDLE_STEP_TIMING` log).
    pub(crate) timing: &'a mut StepTiming,
}

impl StepCx<'_, '_> {
    /// Whether this step's ops on `x` go to the kernels, see
    /// [`ops::on_kernels`](crate::ops::on_kernels).
    pub(crate) fn kernels(&self, x: &Tensor) -> bool {
        crate::ops::on_kernels(self.decode, x)
    }

    /// A copy of this layer's state buffer `name` for sequence `seq` of the
    /// batch (its index in `work`), flat `(elems,)`, on the layer's home. A
    /// block that declared `StateNeed::Recurrent` reads it, works out the
    /// new state from the sequence's rows (`spans[seq]`), and stores it
    /// with [`state_set`](Self::state_set). It is the state before this
    /// step's tokens (zeros for a new sequence).
    pub(crate) fn state_get(&self, seq: usize, name: &str) -> Result<Tensor> {
        self.pool.state_get(&*self.work[seq].kv, self.il, name)
    }

    /// Replace this layer's state buffer `name` for sequence `seq` with
    /// `value` (same number of elements; any shape or place).
    pub(crate) fn state_set(&self, seq: usize, name: &str, value: &Tensor) -> Result<()> {
        self.pool
            .state_set(&*self.work[seq].kv, self.il, name, value)
    }

    /// Like [`state_get`](Self::state_get) for a buffer kept on the host.
    pub(crate) fn state_ids(&self, seq: usize, name: &str) -> Result<&[u32]> {
        self.pool.state_ids(&*self.work[seq].kv, self.il, name)
    }

    pub(crate) fn set_state_ids(&mut self, seq: usize, name: &str, ids: &[u32]) -> Result<()> {
        self.pool
            .set_state_ids(&mut *self.work[seq].kv, self.il, name, ids)
    }
}

/// What one sequence of a batch needs on one place: its mask, and its
/// positions in the pool as runs of rows. A sequence that
/// is in the batch's [`DecodeTables`] has none of it.
pub(crate) struct SeqTables {
    pub(crate) mask_full: Option<Tensor>,
    pub(crate) mask_swa: Option<Tensor>,
    pub(crate) blocks: Option<Vec<(usize, usize)>>,
    /// The same for the sliding layers, from where their window starts
    /// (`mask_swa` covers these keys).
    pub(crate) blocks_swa: Option<Vec<(usize, usize)>>,
}

/// What a group of decoding sequences of similar length needs on one place,
/// so that their attention runs as one batched operation per layer: one write
/// of all their new keys and values, one gather of all their caches (padded
/// to the longest of the group), one matrix product.
pub(crate) struct DecodeGroup {
    /// Which spans these are, in order.
    pub(crate) spans: Vec<usize>,
    /// The batch rows of these spans; `None` when they are all the rows, in
    /// order.
    pub(crate) rows: Option<Tensor>,
    /// Pool rows to write (see `BlockPool::row_index`), one index for each
    /// kind of layer, keyed by (sliding, KV heads, head width).
    pub(crate) write: Vec<((bool, usize, usize), Tensor)>,
    /// What the full layers read, and the sliding ones if the model has any.
    pub(crate) full: DecodeKeys,
    pub(crate) swa: Option<DecodeKeys>,
}

/// The keys a [`DecodeGroup`] reads in one of the two spaces of the pool.
pub(crate) struct DecodeKeys {
    /// Pool rows to read, padded (see `BlockPool::gather_index`).
    pub(crate) gather: Tensor,
    /// How many keys each sequence has there, the new position included
    /// (U32), and the most: what `aie_kernels::decode_attention` reads
    /// `gather` with.
    pub(crate) lens: Tensor,
    pub(crate) max_len: usize,
    pub(crate) mask: Option<Tensor>,
}

/// The sequences that add one token each (decoding), in groups whose longest
/// cache is at most twice the shortest, so that padding to the longest costs
/// less than twice the real work. Built once per step.
pub(crate) struct DecodeTables {
    pub(crate) groups: Vec<DecodeGroup>,
    /// The spans of all groups, in the order of the outputs.
    pub(crate) spans: Vec<usize>,
    /// Puts the outputs, decode ones last, back in row order; `None` when
    /// they already are.
    pub(crate) unpermute: Option<Tensor>,
}

/// Rotation tables and masks for one place, built once per forward pass.
/// They are tensors, so each device that runs layers needs its own.
pub(crate) struct Tables {
    /// One row per token of the whole batch, each at its own position.
    pub(crate) rope_full: (Tensor, Tensor),
    pub(crate) rope_swa: Option<(Tensor, Tensor)>,
    /// One entry per sequence of the batch, in order.
    pub(crate) seqs: Vec<SeqTables>,
    /// The decoding sequences, when there are enough to batch.
    pub(crate) decode: Option<DecodeTables>,
}

/// What a step spends its time on, for the `AIE_CANDLE_STEP_TIMING` log.
#[derive(Clone, Copy)]
pub(crate) enum Phase {
    Attention,
    Ffn,
    Logits,
    Other,
}

/// Per-step timing, printed to stderr when `AIE_CANDLE_STEP_TIMING` is set.
/// The device is synchronized at every lap, so the times are the work's own
/// and not the queueing of asynchronous GPU calls; leave it off for speed.
pub(crate) struct StepTiming {
    on: bool,
    t0: std::time::Instant,
    last: std::time::Instant,
    spent: [std::time::Duration; 4],
}

impl StepTiming {
    pub(crate) fn new() -> Self {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| std::env::var_os("AIE_CANDLE_STEP_TIMING").is_some());
        let now = std::time::Instant::now();
        StepTiming {
            on,
            t0: now,
            last: now,
            spent: Default::default(),
        }
    }

    /// Charge the time since the last lap to `phase`.
    pub(crate) fn lap(&mut self, phase: Phase, device: &Device) {
        if !self.on {
            return;
        }
        let _ = device.synchronize();
        let now = std::time::Instant::now();
        self.spent[phase as usize] += now - self.last;
        self.last = now;
    }

    pub(crate) fn report(&self, seqs: usize, rows: usize) {
        if self.on {
            let ms = |p: Phase| self.spent[p as usize].as_secs_f64() * 1e3;
            eprintln!(
                "candle step: {seqs} seqs {rows} rows, total {:.1} ms: attention (kv write+gather) {:.1}, ffn/moe {:.1}, logits+host copy {:.1}, other {:.1}",
                self.t0.elapsed().as_secs_f64() * 1e3,
                ms(Phase::Attention),
                ms(Phase::Ffn),
                ms(Phase::Logits),
                ms(Phase::Other),
            );
        }
    }
}

/// One sequence's share of a batch: where it starts in the sequence, and
/// which rows of the batch's matrices are its tokens.
pub(crate) struct Span {
    /// The first position of the new tokens in the sequence.
    pub(crate) start: usize,
    /// The first row of the sequence in the batch.
    pub(crate) row: usize,
    /// How many new tokens.
    pub(crate) n: usize,
}

impl Phase {
    /// The phase a block of this kind is charged to.
    pub(crate) fn of(kind: &str) -> Phase {
        if kind == "attention" {
            Phase::Attention
        } else {
            Phase::Ffn
        }
    }
}
