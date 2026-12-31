//! The building blocks of a layer.
//!
//! A layer is a list of [`Sublayer`]s (usually attention, then a
//! feed-forward block). Each sublayer wraps one [`Block`] with its norms and
//! the place it runs on, and the [`Residual`] decides how the block's output
//! joins the hidden state. A new kind of block (a recurrent layer, a mixture
//! of experts with shared experts) is a new file here that implements
//! [`Block`]; the loader decides, from the model's file, which blocks each
//! layer gets, and `Weights::forward_batch` does not change.

pub(crate) mod attention;
pub(crate) mod delta_net;
pub(crate) mod dense_ffn;
pub(crate) mod gemma4_moe;
pub(crate) mod hyper;
pub(crate) mod moe;
pub(crate) mod moe_shared;
pub(crate) mod per_layer_embd;
pub(crate) mod ple;
pub(crate) mod probe;
pub(crate) mod qsa;
pub(crate) mod step;

use crate::ops;
use crate::placement::Place;
use crate::recurrent::StateBuf;
use candle_core::{Result, Tensor};
use hyper::HyperMix;
use std::any::Any;
use step::{Phase, StepCx};

/// What a block keeps from one step to the next.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum StateNeed {
    /// Nothing: the output depends on this step's rows only.
    None,
    /// Keys and values of every past token, `n_kv_head` heads of `head_dim`,
    /// and `aux_width` more values per token in the layer's aux row (the
    /// sparse-attention indexer's raw keys and its share of the pooled keys;
    /// 0 for none), stored like the keys.
    Kv {
        n_kv_head: usize,
        head_dim: usize,
        aux_width: usize,
    },
    /// A fixed amount of state per sequence that every token updates (a
    /// linear-attention layer's matrix, a short convolution history, the
    /// last few token ids). It does not grow with the sequence and cannot be
    /// cut back to a shorter one: only restored from a snapshot (see
    /// [`crate::recurrent`]). Each buffer is zero at the start of a sequence.
    /// The block reads and writes them with `StepCx::state_get` and
    /// `StepCx::state_set`.
    #[cfg_attr(not(test), allow(dead_code))] // only the test probe uses it yet
    Recurrent { buffers: Vec<StateBuf> },
}

/// One computation of a layer: attention, a feed-forward network, ...
///
/// A block sees only its own input. The norm before it, the norm after it,
/// the move to another place and the addition to the hidden state are the
/// [`Sublayer`]'s and the [`Residual`]'s business.
pub(crate) trait Block: Send + Sync {
    /// A short name for logs and timing ("attention", "moe", ...).
    fn kind(&self) -> &'static str;

    /// What this block must keep between steps.
    fn state(&self) -> StateNeed;

    /// `x` is the block's input rows, `(rows, n_embd)`, already normalized
    /// and on the block's place. Returns what gets added to the hidden state
    /// (after the post-norm, if there is one), same shape and place as `x`.
    fn forward(&self, x: &Tensor, cx: &mut StepCx<'_, '_>) -> Result<Tensor>;

    /// For code that handles one kind of block specially (it downcasts to
    /// the concrete struct and reads its fields).
    fn as_any(&self) -> &dyn Any;
}

/// An RMS norm with its weight.
pub(crate) struct RmsNorm {
    pub(crate) weight: Tensor,
}

impl RmsNorm {
    pub(crate) fn forward(&self, x: &Tensor, eps: f32) -> Result<Tensor> {
        ops::rms_norm(x, &self.weight, eps)
    }
}

/// One block with the things around it.
pub(crate) struct Sublayer {
    /// Applied to the hidden state to make the block's input.
    pub(crate) pre_norm: Option<RmsNorm>,
    pub(crate) block: Box<dyn Block>,
    /// Applied to the block's output before it is added back (Gemma 3).
    pub(crate) post_norm: Option<RmsNorm>,
    /// The hyper-connection around the block (`qwen4exp`): its norm and
    /// gates make the block's input from the residual streams and say how
    /// the output is spread back over them. Then `pre_norm` and `post_norm`
    /// are `None`, and [`Residual::Hyper`] does the work. `None` in a
    /// hyper model means a full-residual block (PLE): see [`Residual::Hyper`].
    pub(crate) hyper: Option<HyperMix>,
    /// Where the block runs. Not the layer's home for a hybrid layer
    /// (experts in RAM, attention on a GPU): the normalized hidden state is
    /// sent there and the result sent back.
    pub(crate) place: Place,
}

/// One layer: its sublayers, run in order.
pub(crate) struct Layer {
    pub(crate) sublayers: Vec<Sublayer>,
    /// One value the hidden state is multiplied by after the sublayers
    /// (Gemma 4), on the layer's home.
    pub(crate) out_scale: Option<Tensor>,
}

impl Layer {
    /// The first block of type `B` in this layer, if there is one. Code
    /// that runs a layer its own way (the CUDA-only decode path) uses it to
    /// reach the concrete block and its fields.
    #[allow(dead_code)]
    pub(crate) fn find<B: 'static>(&self) -> Option<&B> {
        self.sublayers
            .iter()
            .find_map(|s| s.block.as_any().downcast_ref::<B>())
    }
}

/// How a sublayer's output joins the hidden state.
///
/// This is the seam for residual schemes other than the plain one.
/// `Weights::forward_batch` only calls [`check`](Self::check),
/// [`start`](Self::start) and [`apply`](Self::apply).
pub(crate) enum Residual {
    /// `h = h + post_norm(block(pre_norm(h)))`
    Plain,
    /// `qwen4exp`: `streams` residual streams, `(rows, streams * n_embd)`,
    /// stream-major (the embedding repeated `streams` times at the start).
    ///
    /// A sublayer with a [`HyperMix`] (the token mixer and the experts) is a
    /// *single-input block*: the mix makes its input `(rows, n_embd)` from
    /// the streams, the block runs, and its output `y` is added to every
    /// stream `s` scaled by `2 * sigmoid(inject)[s]`.
    ///
    /// A sublayer with `hyper: None` (PLE) is a *full-residual block*: its
    /// `forward` gets the streams as they are, `x` = `(rows, streams *
    /// n_embd)` (no norm, no mix), and returns `(rows, streams * n_embd)`,
    /// which is ADDED to the streams directly (no inject weights). The
    /// layer's first sublayer is the PLE one, so the following mixers read
    /// the streams with PLE added. A block's shape rule is thus: `hyper`
    /// is `Some` -> `n_embd` in and out; `None` -> `streams * n_embd` in
    /// and out.
    Hyper { streams: usize },
}

impl Residual {
    /// Fails if this residual scheme can't run. Called before a step takes
    /// any resource, so the error leaves nothing to undo. (Every scheme
    /// runs now; a block that isn't written fails in its own `forward`.)
    pub(crate) fn check(&self) -> Result<()> {
        Ok(())
    }

    /// The hidden state a layer stack starts from, made from the embeddings
    /// `h`, `(rows, n_embd)`.
    pub(crate) fn start(&self, h: Tensor) -> Result<Tensor> {
        match self {
            Residual::Plain => Ok(h),
            // every stream starts as the embedding
            Residual::Hyper { streams } => h.repeat((1, *streams)),
        }
    }

    /// Runs `sub` on the hidden state `h` (at the layer's home) and returns
    /// the new hidden state, at the home too.
    pub(crate) fn apply(
        &self,
        h: Tensor,
        sub: &Sublayer,
        cx: &mut StepCx<'_, '_>,
    ) -> Result<Tensor> {
        let w = cx.weights;
        let eps = w.cfg.rms_eps;
        let home = cx.home;
        match self {
            Residual::Plain => {
                let x = match &sub.pre_norm {
                    Some(n) => n.forward(&h, eps)?,
                    None => h.clone(),
                };
                cx.timing.lap(Phase::Other, w.device(home));
                let x = w.nudged_input(x, cx.il, sub.block.kind(), cx.spans[0].start)?;
                // a hybrid layer's block is elsewhere: send the input there
                let x = w.move_to(x, home, sub.place)?;
                let y = sub.block.forward(&x, cx)?;
                cx.timing
                    .lap(Phase::of(sub.block.kind()), w.device(sub.place));
                // ... and bring the result back to the layer's home
                let mut y = w.move_to(y, sub.place, home)?;
                if let Some(n) = &sub.post_norm {
                    // Muse-Glimmer's post-norms run at their own epsilon
                    y = n.forward(&y, w.cfg.post_norm_eps.unwrap_or(eps))?;
                }
                h + y
            }
            Residual::Hyper { .. } => {
                // the mix (and its inject weights) is computed at the home
                let (x, inject_w) = match &sub.hyper {
                    Some(hc) => {
                        let kernels = cx.kernels(&h);
                        let (mixed, inject_w) = hc.pre(&h, eps, kernels)?;
                        (mixed, Some(inject_w))
                    }
                    // a full-residual block reads the streams as they are
                    None => (h.clone(), None),
                };
                cx.timing.lap(Phase::Other, w.device(home));
                let x = w.nudged_input(x, cx.il, sub.block.kind(), cx.spans[0].start)?;
                let x = w.move_to(x, home, sub.place)?;
                let y = sub.block.forward(&x, cx)?;
                cx.timing
                    .lap(Phase::of(sub.block.kind()), w.device(sub.place));
                let y = w.move_to(y, sub.place, home)?;
                match (&sub.hyper, inject_w) {
                    (Some(hc), Some(inject_w)) => hc.inject(&h, &y, &inject_w),
                    _ => h + y,
                }
            }
        }
    }
}
