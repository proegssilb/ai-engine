//! A continuous-batching scheduler: many requests, one model, one thread.
//!
//! [`Model::batcher`] starts a [`Batcher`], an [`aie_backend::Engine`]. Callers
//! [`submit`](aie_backend::Engine::submit) requests from any thread; one OS
//! thread of our own runs them all through [`Model::forward_batch_logits`], so
//! each weight matrix is read from memory once per step for every sequence
//! that takes part, instead of once per sequence.
//!
//! # The loop
//!
//! The thread sleeps while there is nothing to do. Each turn of its loop:
//!
//! 1. **Take submissions** into `waiting`, a FIFO queue.
//! 2. **Cancel**: a request whose `cancel` flag is set ends with
//!    [`Stop::Caller`], whether it waits, prefills or decodes.
//! 3. **Admit** requests from the front of `waiting` while fewer than
//!    `max_batch` run *and* the pool has room for the request's worst case.
//!    The room is taken up front ("reserved"), so a running request can never
//!    run out of blocks halfway: there is no preemption in this version. The
//!    queue is strictly first come first served: a big request at the front
//!    holds back the small ones behind it.
//! 4. **Step**: one call of the model for all running requests. Every
//!    request that is decoding adds its one new token; the oldest request
//!    that is still prefilling adds a chunk of its prompt, as many tokens as
//!    fit in `step_tokens` after the decoding ones. While others decode, the
//!    prompt's pieces are at most `shared_chunk` tokens, and after each one
//!    come steps without it, for [`BatchOptions::reply_share`] of the time.
//!    So a long prompt slows the replies down, but does not stall them.
//! 5. **Sample** for each request that got logits, with its own
//!    [`Sampler`], and apply the same rules as `Session::generate`: an
//!    end-of-generation token ends the request and is not passed to
//!    `on_token`; `on_token` returning false ends it ([`Stop::Caller`]);
//!    `max_tokens` ([`Stop::Length`]); a full context
//!    ([`Stop::ContextFull`]).
//!
//! # The prefix cache
//!
//! When a request ends, its blocks are not freed: they are *retained* under
//! its `cache_key`, with the tokens they hold. There is one retained
//! sequence per key (`None`, for requests without a conversation, is a key
//! like any other). A new request with that key takes the sequence over, keeps
//! the longest start its prompt shares with it (never the last prompt token,
//! which is run again for its logits) and prefills the rest. When a request
//! needs blocks, the retained sequences are given up oldest first.
//!
//! # Sliding windows
//!
//! The layers with a sliding window have a smaller space in the pool (see
//! [`crate::kv`]), whose blocks come and go as a sequence runs, so none are
//! taken ahead. Admission counts instead what the running requests and the
//! new one can hold there at most, and gives up retained sequences until
//! that and what they hold fit. A request's prompt is pinned when it is
//! admitted: a later request with its key can go back to near its end.
//!
//! # Images
//!
//! A request's [`EmbedSpan`](aie_backend::EmbedSpan)s go with its sequence:
//! their tokens take the image's embeddings, and positions follow the grids
//! (see the `images` module). The placeholder tokens are the same for every
//! picture, so a retained sequence remembers which pictures it holds, and a
//! new request reuses nothing from the first one that differs. The embeddings
//! are dropped when the request ends.
//!
//! # Recurrent state
//!
//! A model with recurrent layers (see [`crate::recurrent`]) also keeps state
//! for each sequence, in slots allocated with the pool, and a few snapshots of
//! it in host memory (allocated when taken). KV blocks are bounded by the pool;
//! the state is bounded by a count: at most [`max_state_seqs`] sequences are alive, which
//! is `max_batch` running ones plus `max_batch` retained ones
//! ([`max_retained`]). Admission needs no extra check, because a request that
//! runs takes the place of a running slot, and retaining a sequence past the
//! cap gives up the oldest retained ones first. The worker's memory report
//! counts exactly that many sequences (`Allocated::recurrent_pool_bytes`), so
//! the GPU cannot run out of state memory halfway through a step. A model
//! without recurrent state has no cap on retained sequences, as before.
//!
//! One snapshot is taken one token before the end of the prompt, which is the
//! longest start a later prompt can reuse; so the last prompt token is a step
//! of its own. A later prompt can also differ a few tokens before that (a
//! cancelled reply followed by another message: the chat template's opening of
//! the assistant's turn gives way to a user's turn). So another snapshot is
//! taken where the last chunk of the prompt before that point starts, and that
//! chunk is at least `MIN_TAIL` tokens where the step has room for it.
//!
//! # Timing
//!
//! Requests share steps, so what one request cost cannot be told apart. A
//! request's `prefill` and `decode` times are the wall time of the steps it
//! took part in (a step shared with ten others counts in full for each).
//! A request waiting in the queue, or waiting for its turn to prefill, is not
//! counted.
//!
//! # Running out of GPU memory
//!
//! A step that runs out of GPU memory does not end anything. The model has
//! rolled its sequences back (a KV cache to its length before the step,
//! recurrent state to a snapshot or to empty). The engine gives up the
//! retained sequences and the owned decode path's graphs, and then
//! *recovers*: each request of the step prefills again, from the length its
//! sequence now holds, its prompt and the tokens it has already generated
//! (those are not passed to `on_token` again, and sampler and constraint
//! stay where they are). The prompt chunk is halved (again for each further
//! failure, not below 64), and only the oldest running request takes part in
//! a step. After [`RECOVERY_TOKENS`] generated tokens without a failure the
//! others take part again, and each time that many more pass, the chunk
//! doubles until it is whole. Each further failure doubles that number (up to
//! [`MAX_RECOVERY_TOKENS`]), so that requests which do not fit together don't
//! fail again and again. All of it is forgotten when nothing is running.
//!
//! The engine dies after all if [`MAX_OOM_WITHOUT_TOKEN`] steps run out of
//! memory with no token generated in between, or if a request alone in the
//! smallest steps can't get past the same place ([`MAX_OOM_STUCK`]). A new
//! process gets the memory back. So that a long
//! prefill does get further each time, it keeps a snapshot of recurrent state
//! every [`RECOVERY_SNAPSHOT`] tokens while steps are held small.
//!
//! A snapshot that cannot be taken is only logged: without one, more tokens
//! are fed again later.
//!
//! # When something goes wrong
//!
//! Any other failing step (or a panic anywhere in the loop, callbacks
//! included) leaves the state of the KV pool unknown. The engine then fails *every* request,
//! running and queued, with an error, drops all retained caches and refuses
//! further submissions: it is dead and a new one must be made.
//!
//! Every accepted request gets exactly one `done`, also when a `done` itself
//! panics: the requests still waiting for theirs are failed one by one, each
//! call guarded.
//!
//! A panic in a callback (`on_token`, `done`) kills the engine but leaves
//! candle intact, so a new engine works. A panic inside a candle kernel job
//! does not: candle's barrier thread pool is a process-wide static, and it
//! re-raises the job's panic while holding its call lock, which poisons the
//! lock for good. Every later kernel call in the process then panics, so a
//! new engine (or session) dies at its first step, with "the scheduler
//! panicked"; only restarting the process helps.

use crate::kv::{BLOCK_SIZE, sliding_chunk_blocks, sliding_seq_blocks};
use crate::{BatchPool, BatchSeq, Model, Sampler, scratch};
use aie_backend::{Engine, EngineStats, Error, Generation, Request, Result, SpanKind, Stop, Token};
use std::collections::{HashMap, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Out-of-memory steps with no token generated between that kill the engine.
const MAX_OOM_WITHOUT_TOKEN: u32 = 16;
/// Failures of the smallest step, with one request, that came no further than
/// an earlier one: this many kill the engine.
const MAX_OOM_STUCK: u32 = 3;
/// While steps are held small, a prefill keeps a snapshot of recurrent state
/// every so many tokens, so that another failure doesn't send it to its start.
const RECOVERY_SNAPSHOT: usize = 512;
/// Tokens generated after a first out-of-memory step before the next step
/// back towards whole batches and chunks, and the most after more of them.
const RECOVERY_TOKENS: usize = 16;
const MAX_RECOVERY_TOKENS: usize = 1024;
/// Halving the prompt chunk stops here.
const MIN_RECOVERY_CHUNK: usize = crate::MIN_PREFILL_CHUNK;

/// [`BatchOptions::shared_chunk`] and [`BatchOptions::reply_share`] unless
/// set otherwise.
pub const DEFAULT_SHARED_CHUNK: usize = 512;
pub const DEFAULT_REPLY_SHARE: f32 = 1.0 / 3.0;

/// The largest [`BatchOptions::reply_share`]: a prompt must get somewhere.
pub const MAX_REPLY_SHARE: f32 = 0.9;

/// `share` if it can be a [`BatchOptions::reply_share`], else why not.
pub fn check_reply_share(share: f32) -> std::result::Result<f32, String> {
    if (0.0..=MAX_REPLY_SHARE).contains(&share) {
        Ok(share)
    } else {
        Err(format!(
            "a reply share of {share} is outside 0 to {MAX_REPLY_SHARE}"
        ))
    }
}

/// How to run a [`Batcher`].
#[derive(Clone, Debug)]
pub struct BatchOptions {
    /// Requests that run at the same time (at least 1).
    pub max_batch: usize,
    /// Token positions of KV cache for all requests together; rounded up to
    /// whole blocks. Memory for all of them is allocated at once.
    pub kv_tokens: usize,
    /// Tokens (rows) in one step: the decoding requests' one each, and the
    /// prompt chunk fills up what is left (at least one token). A longer
    /// step needs more scratch memory and holds up the decoding requests
    /// for longer.
    pub step_tokens: usize,
    /// The most prompt tokens in one step while other requests decode: how
    /// long they pause for a piece of a prompt. (Never more than
    /// `step_tokens`.)
    pub shared_chunk: usize,
    /// The part of the time (0 to [`MAX_REPLY_SHARE`]) that goes to steps
    /// of the decoding requests alone while a prompt is being read. 0: they
    /// get one token per piece of the prompt.
    pub reply_share: f32,
    /// The context size: prompt plus generated text of one request.
    pub n_ctx: u32,
}

impl Default for BatchOptions {
    fn default() -> Self {
        BatchOptions {
            max_batch: 8,
            kv_tokens: 8192,
            step_tokens: crate::DEFAULT_PREFILL_CHUNK,
            shared_chunk: DEFAULT_SHARED_CHUNK,
            reply_share: DEFAULT_REPLY_SHARE,
            n_ctx: 4096,
        }
    }
}

/// A request's cache key and the logits one of its tokens was chosen from.
type KeyLogits = (Option<u64>, Vec<f32>);

/// What the callers and the thread share.
struct Shared {
    inbox: Mutex<Inbox>,
    /// Wakes the thread: a submission came, or the batcher was dropped.
    wake: Condvar,
    // Numbers for `stats`, written by the thread.
    active: AtomicUsize,
    waiting: AtomicUsize,
    free_blocks: AtomicUsize,
    retained: AtomicUsize,
    snapshots: AtomicUsize,
    total_blocks: usize,
    free_sliding: AtomicUsize,
    total_sliding: usize,
    /// The width of an image embedding, for a model that takes images.
    image_width: Option<usize>,
    /// The same for a recording's.
    audio_width: Option<usize>,
    /// Test hook, see [`Batcher::inject_fault`]: 0 none, 1 error, 2 panic.
    fault: AtomicU8,
    /// Test hooks: how many of the next steps run out of memory, and whether
    /// the next snapshot fails.
    oom_faults: AtomicU32,
    /// Pieces of a prompt wait for their turn at the GPU's scratch memory
    /// (see the `scratch` module). On when the model is on a GPU.
    scratch_turns: AtomicBool,
    /// Test hook: `oom_faults` count only for steps that take a sequence past
    /// this length.
    oom_past: AtomicUsize,
    snapshot_fault: AtomicBool,
    /// Test hook: the logits tokens were chosen from, when recorded.
    logits: Mutex<Option<Vec<KeyLogits>>>,
    opts: BatchOptions,
    n_vocab: usize,
}

#[derive(Default)]
struct Inbox {
    queue: VecDeque<Request>,
    /// The batcher was dropped: finish what is there, then exit.
    closed: bool,
    /// Why the engine died, once it has. Kept under the same lock as the
    /// queue, so that no submission can slip in after the thread's last look.
    dead: Option<String>,
}

impl Shared {
    fn inbox(&self) -> MutexGuard<'_, Inbox> {
        self.inbox.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn recorded(&self) -> MutexGuard<'_, Option<Vec<KeyLogits>>> {
        self.logits.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// How many finished sequences a batcher with recurrent state retains:
/// `max_batch` of them.
pub fn max_retained(max_batch: usize) -> usize {
    max_batch
}

/// The most sequences that hold recurrent state (and snapshots of it) at
/// once in a batcher of `max_batch`: the running ones and the retained ones.
/// The memory report counts this many (`Allocated::recurrent_pool_bytes`).
pub fn max_state_seqs(max_batch: usize) -> usize {
    max_batch.saturating_add(max_retained(max_batch))
}

/// How far before the end of a prompt the last chunk of its prefill should
/// start, for the snapshot taken there (see the module docs).
const MIN_TAIL: usize = 64;

/// Where the prefill chunk that starts at `next` ends, with room for `room`
/// tokens, on the way to the snapshot point `stop`: a chunk that would leave
/// only a few tokens (fewer than [`MIN_TAIL`]) is cut to leave that many.
pub(crate) fn chunk_end(next: usize, stop: usize, room: usize) -> usize {
    let end = next.saturating_add(room).min(stop);
    let cut = stop.saturating_sub(MIN_TAIL);
    if end < stop && end > cut && cut > next {
        cut
    } else {
        end
    }
}

/// Whether a snapshot is wanted before the chunk from `next` to `end`, in a
/// prefill that began at `from`, for a prompt that differs a little before the
/// snapshot point `stop`: where the last chunk starts, if that is far enough
/// from `stop` or the prefill began there, and else where [`chunk_end`] cut.
fn wants_early_snapshot(from: usize, next: usize, end: usize, stop: usize) -> bool {
    let cut = stop.saturating_sub(MIN_TAIL);
    next > 0 && (next == cut || end >= stop && (next < cut || next == from))
}

/// Where the last of the chunks from `from` to `stop` starts.
pub(crate) fn last_chunk_start(from: usize, stop: usize, room: usize) -> usize {
    let mut at = from;
    loop {
        let end = chunk_end(at, stop, room);
        if end >= stop {
            return at;
        }
        at = end;
    }
}

fn blocks_for(tokens: usize) -> usize {
    tokens.div_ceil(BLOCK_SIZE)
}

/// The engine: a handle to the scheduler thread. Dropping it lets the thread
/// finish the requests it has and exit.
pub struct Batcher {
    shared: Arc<Shared>,
}

impl Model {
    fn on_gpu(&self) -> bool {
        matches!(&self.engine, crate::Engine::Own(w) if w.first_gpu().is_some_and(|(_, d)| d.is_cuda()))
    }

    /// Start a continuous-batching engine on this model. Only our own model
    /// code can batch; upstream models give an error.
    pub fn batcher(self: &Arc<Self>, opts: BatchOptions) -> Result<Arc<Batcher>> {
        check_reply_share(opts.reply_share).map_err(Error)?;
        if opts.shared_chunk == 0 {
            return Err(Error("shared_chunk must be above 0".into()));
        }
        if opts.max_batch == 0 || opts.step_tokens == 0 || opts.kv_tokens == 0 || opts.n_ctx < 2 {
            return Err(Error(
                "max_batch, kv_tokens, step_tokens must be above 0 and n_ctx above 1".into(),
            ));
        }
        let sliding = crate::sliding_pool_tokens(
            self.config(),
            opts.kv_tokens as u64,
            u64::from(opts.n_ctx),
            opts.step_tokens,
            opts.max_batch,
        );
        let pool = self.new_batch_pool_with(
            opts.kv_tokens,
            sliding as usize,
            max_state_seqs(opts.max_batch),
        )?;
        let total_blocks = blocks_for(opts.kv_tokens);
        let total_sliding = pool.sliding_blocks().map_or(0, |(total, _)| total);
        let shared = Arc::new(Shared {
            inbox: Mutex::new(Inbox::default()),
            wake: Condvar::new(),
            active: AtomicUsize::new(0),
            waiting: AtomicUsize::new(0),
            free_blocks: AtomicUsize::new(total_blocks),
            retained: AtomicUsize::new(0),
            snapshots: AtomicUsize::new(0),
            total_blocks,
            free_sliding: AtomicUsize::new(total_sliding),
            total_sliding,
            image_width: self.image_width(),
            audio_width: self.audio_width(),
            fault: AtomicU8::new(0),
            oom_faults: AtomicU32::new(0),
            scratch_turns: AtomicBool::new(self.on_gpu()),
            oom_past: AtomicUsize::new(0),
            snapshot_fault: AtomicBool::new(false),
            logits: Mutex::new(None),
            n_vocab: self.tokenizer().n_vocab(),
            opts,
        });
        let mut sched = Scheduler {
            model: self.clone(),
            shared: shared.clone(),
            has_state: pool.has_state(),
            pool,
            waiting: VecDeque::new(),
            running: Vec::new(),
            retained: HashMap::new(),
            ending: Vec::new(),
            tick: 0,
            recovery: None,
            turns: Turns::default(),
            scratch: None,
            oom_without_token: 0,
            oom_reach: 0,
            oom_stuck: 0,
        };
        std::thread::Builder::new()
            .name("aie-candle-batcher".into())
            .spawn(move || sched.main())
            .map_err(|e| Error(format!("cannot start the scheduler thread: {e}")))?;
        Ok(Arc::new(Batcher { shared }))
    }
}

impl Batcher {
    /// For tests: make the next step fail, with an error (`panic` false) or a
    /// panic, as a real failure would.
    #[doc(hidden)]
    pub fn inject_fault(&self, panic: bool) {
        let v = if panic { 2 } else { 1 };
        self.shared.fault.store(v, Ordering::SeqCst);
    }

    /// For tests: make the next `n` steps run out of GPU memory, each after
    /// the model has done the step's work.
    #[doc(hidden)]
    pub fn inject_oom(&self, n: u32) {
        self.shared.oom_faults.store(n, Ordering::SeqCst);
    }

    /// For tests: like [`inject_oom`](Self::inject_oom), for the next `n`
    /// steps that take a sequence past `len` tokens.
    #[doc(hidden)]
    pub fn inject_oom_past(&self, len: usize, n: u32) {
        self.shared.oom_past.store(len, Ordering::SeqCst);
        self.inject_oom(n);
    }

    /// For tests: how many of the injected out-of-memory steps are left.
    #[doc(hidden)]
    pub fn oom_left(&self) -> u32 {
        self.shared.oom_faults.load(Ordering::SeqCst)
    }

    /// For tests: take turns at scratch memory as on a GPU.
    #[doc(hidden)]
    pub fn take_scratch_turns(&self) {
        self.shared.scratch_turns.store(true, Ordering::SeqCst);
    }

    /// For tests: from now on keep the logits each token is chosen from, for
    /// [`take_logits`](Self::take_logits).
    #[doc(hidden)]
    pub fn record_logits(&self) {
        *self.shared.recorded() = Some(Vec::new());
    }

    /// For tests: the logits kept since the last call, in order, each with
    /// its request's cache key.
    #[doc(hidden)]
    pub fn take_logits(&self) -> Vec<(Option<u64>, Vec<f32>)> {
        self.shared
            .recorded()
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    }

    /// For tests: make the next snapshot fail.
    #[doc(hidden)]
    pub fn inject_snapshot_fault(&self) {
        self.shared.snapshot_fault.store(true, Ordering::SeqCst);
    }
}

impl Drop for Batcher {
    fn drop(&mut self) {
        self.shared.inbox().closed = true;
        self.shared.wake.notify_all();
    }
}

impl Engine for Batcher {
    fn max_batch(&self) -> usize {
        self.shared.opts.max_batch
    }

    fn n_ctx(&self) -> u32 {
        self.shared.opts.n_ctx
    }

    fn submit(&self, r: Request) -> Result<()> {
        let sh = &self.shared;
        let n_ctx = sh.opts.n_ctx as usize;
        if r.prompt.is_empty() {
            return Err(Error("empty prompt".into()));
        }
        if r.prompt.len() >= n_ctx {
            return Err(Error(format!(
                "prompt is {} tokens, context is {n_ctx}",
                r.prompt.len()
            )));
        }
        if let Some(t) = r
            .prompt
            .iter()
            .find(|&&t| usize::try_from(t).map_or(true, |t| t >= sh.n_vocab))
        {
            return Err(Error(format!("token {t} is outside the vocabulary")));
        }
        check_spans(&r, sh.image_width, sh.audio_width)?;
        // a request that could not run even in an empty pool would wait forever
        let worst = blocks_for(worst_len(&r, n_ctx));
        if worst > sh.total_blocks {
            return Err(Error::kv_exhausted(worst, sh.total_blocks));
        }
        let mut inbox = sh.inbox();
        if let Some(why) = &inbox.dead {
            return Err(Error(format!("the engine has stopped: {why}")));
        }
        inbox.queue.push_back(r);
        drop(inbox);
        sh.wake.notify_one();
        Ok(())
    }

    fn failed(&self) -> Option<String> {
        self.shared.inbox().dead.clone()
    }

    fn stats(&self) -> EngineStats {
        let sh = &self.shared;
        let in_inbox = sh.inbox().queue.len();
        EngineStats {
            active: sh.active.load(Ordering::SeqCst),
            queued: in_inbox + sh.waiting.load(Ordering::SeqCst),
            kv_blocks_total: sh.total_blocks,
            kv_blocks_free: sh.free_blocks.load(Ordering::SeqCst),
            sliding_blocks_total: sh.total_sliding,
            sliding_blocks_free: sh.free_sliding.load(Ordering::SeqCst),
            retained: sh.retained.load(Ordering::SeqCst),
            snapshots: sh.snapshots.load(Ordering::SeqCst),
        }
    }
}

/// Whether the model takes `r`'s pictures and recordings and they fit its
/// prompt: in order, apart, inside it but not on its last token (whose logits
/// are wanted), and with one embedding for each token. `image` and `audio`
/// are the embedding widths, where the model takes them. What a client sends
/// ends up here, so nothing is assumed.
fn check_spans(r: &Request, image: Option<usize>, audio: Option<usize>) -> Result<()> {
    // where the previous span ends
    let mut free = 0;
    for (i, span) in r.spans.iter().enumerate() {
        let (what, width) = match span.kind {
            SpanKind::Image { .. } => ("image", image),
            SpanKind::Audio { .. } => ("recording", audio),
        };
        let Some(width) = width else {
            return Err(Error(format!("this model takes no {what}s")));
        };
        let bad = |why: &str| Error(format!("{what} {i}: {why}"));
        let tokens = span
            .kind
            .tokens()
            .filter(|&n| n > 0)
            .ok_or_else(|| bad("its grid is empty or too large"))?;
        if span.start < free {
            return Err(bad("it overlaps the one before, or is out of order"));
        }
        free = span
            .start
            .checked_add(tokens)
            .filter(|&end| end < r.prompt.len())
            .ok_or_else(|| bad("it reaches the end of the prompt, or past it"))?;
        if tokens.checked_mul(width) != Some(span.embeddings.len()) {
            return Err(bad("the embeddings don't match its size"));
        }
    }
    Ok(())
}

/// The most positions a request can fill: its prompt and every token it may
/// generate, but no more than the context.
fn worst_len(r: &Request, n_ctx: usize) -> usize {
    r.prompt.len().saturating_add(r.max_tokens).min(n_ctx)
}

/// How many leading tokens `a` and `b` have in common.
fn common_prefix(a: &[Token], b: &[Token]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// A finished request's cache, kept for the next one with the same key.
struct Retained {
    /// The tokens whose keys and values `seq` holds, from position 0.
    tokens: Vec<Token>,
    seq: BatchSeq,
    /// When it was retained (a counter): the smallest is evicted first.
    last_used: u64,
}

/// Where a running request is.
enum Phase {
    /// Tokens before `next` of `prompt ++ out` are in the cache; the last of
    /// those gives the logits for the next token. (`out` is empty, except
    /// after running out of memory, see the module docs.)
    Prefill { next: usize },
    /// The next step feeds `input`, the token just chosen.
    Decode { input: Token },
}

/// A request that has a place in the batch.
struct Active {
    prompt: Vec<Token>,
    max_tokens: usize,
    key: Option<u64>,
    retain: bool,
    sampler: Sampler,
    constraint: Option<Box<dyn aie_backend::Constraint>>,
    cancel: Arc<std::sync::atomic::AtomicBool>,
    on_token: Box<dyn FnMut(Token) -> bool + Send>,
    done: Box<dyn FnOnce(Result<Generation>) + Send>,
    seq: BatchSeq,
    phase: Phase,
    /// Tokens generated so far.
    out: Vec<Token>,
    reused: usize,
    /// Where the snapshot kept for recovery is (see [`RECOVERY_SNAPSHOT`]).
    recovery_snapshot: Option<usize>,
    prefill: Duration,
    decode: Duration,
}

/// How steps are held small after running out of memory (see the module docs).
#[derive(Debug, PartialEq)]
struct Recovery {
    /// The most rows in a step now.
    step_tokens: usize,
    /// Only the oldest request takes part.
    alone: bool,
    /// Tokens to generate before the next step back to normal, and how many
    /// have been since the last failure or step back.
    hold: usize,
    tokens: usize,
}

impl Recovery {
    /// After a failure; `last` is where things stood, `full` the most rows
    /// the failed step could have had without it.
    fn after_failure(last: Option<&Recovery>, full: usize) -> Recovery {
        let (step, hold) = last.map_or((full, RECOVERY_TOKENS), |r| {
            let step = r.step_tokens.min(full);
            (step, (r.hold * 2).min(MAX_RECOVERY_TOKENS))
        });
        Recovery {
            // (a step configured below the floor stays as it is)
            step_tokens: (step / 2).max(MIN_RECOVERY_CHUNK.min(step)),
            alone: true,
            hold,
            tokens: 0,
        }
    }

    /// `n` tokens were generated without a failure. `None`: back to normal.
    fn after_tokens(mut self, n: usize, full: usize) -> Option<Recovery> {
        self.tokens += n;
        if self.tokens >= self.hold {
            self.tokens = 0;
            if self.alone {
                self.alone = false;
            } else {
                self.step_tokens = self.step_tokens.saturating_mul(2);
            }
        }
        (self.alone || self.step_tokens < full).then_some(self)
    }
}

/// Whose turn it is while some requests decode and another's prompt is read:
/// the time that steps of the decoding ones alone still have coming.
#[derive(Debug, Default)]
struct Turns {
    owed: Duration,
}

impl Turns {
    /// Whether the prompt sits this step out.
    fn replies_only(&self) -> bool {
        !self.owed.is_zero()
    }

    /// A step took `took`, with `decoding` requests in it or not, and a piece
    /// of a prompt (`prefilling`) or not.
    fn after_step(&mut self, decoding: bool, prefilling: bool, took: Duration, share: f32) {
        self.owed = match (decoding, prefilling) {
            (true, true) => took.mul_f32(share / (1.0 - share)),
            (true, false) => self.owed.saturating_sub(took),
            (false, _) => Duration::ZERO,
        };
    }
}

/// The tokens one running request adds to a step.
struct Feed {
    tokens: Vec<Token>,
    want_logits: bool,
}

/// Keep a snapshot of `seq`'s recurrent state. It only saves work later, so a
/// failure (the copy needs memory) is logged and no more.
fn snapshot(pool: &mut BatchPool, shared: &Shared, seq: &mut BatchSeq) {
    if shared.snapshot_fault.swap(false, Ordering::SeqCst) {
        pool.fail_next_snapshot();
    }
    if let Err(e) = pool.snapshot(seq) {
        eprintln!("aie-candle: no snapshot of the recurrent state: {e}");
    }
}

/// The state of the scheduler thread.
struct Scheduler {
    model: Arc<Model>,
    shared: Arc<Shared>,
    pool: BatchPool,
    /// The model keeps recurrent state (see the module docs).
    has_state: bool,
    waiting: VecDeque<Request>,
    /// In the order of admission, so the first prefilling one is the oldest.
    running: Vec<Active>,
    retained: HashMap<Option<u64>, Retained>,
    /// Requests taken out of `running` that wait for their `done`; kept in
    /// the struct, so that if a `done` panics, [`die`](Self::die) still finds
    /// the others and every request gets its one call.
    ending: Vec<(Active, Stop)>,
    tick: u64,
    recovery: Option<Recovery>,
    turns: Turns,
    /// The place in the queue for scratch memory of the next piece of a
    /// prompt.
    scratch: Option<scratch::Turn>,
    /// Out-of-memory steps since the last generated token.
    oom_without_token: u32,
    /// How far the oldest request had come at the furthest failure of the
    /// smallest step, and the failures since that came no further.
    oom_reach: usize,
    oom_stuck: u32,
}

impl Scheduler {
    /// The thread: run the loop; if it fails or panics, fail everything.
    fn main(&mut self) {
        // the steps run on the model's own threads, but what this one owns
        // (the KV pool, maybe the last handle to the model) is freed here
        self.model.use_gpus_here();
        match catch_unwind(AssertUnwindSafe(|| self.run())) {
            Ok(Ok(())) => {}
            Ok(Err(e)) => self.die(&e.0),
            // (its message may quote a prompt, and this goes to every client
            // and the daemon's log; the panic hook has put it on stderr)
            Err(_) => self.die("the scheduler panicked, see the worker's log"),
        }
    }

    /// The loop; returns when the batcher is dropped and the work is done.
    fn run(&mut self) -> Result<()> {
        while self.take_submissions() {
            self.cancel_waiting();
            self.cancel_running();
            self.admit()?;
            self.publish();
            let mut phases = self.running.iter().map(|a| &a.phase);
            if !phases.any(|p| matches!(p, Phase::Prefill { .. })) {
                // the prompt it was for is gone: don't keep others waiting
                self.scratch = None;
            }
            if self.running.is_empty() {
                if !self.waiting.is_empty() {
                    // cannot happen: with nothing running, everything is free
                    return Err(Error("a request fits no pool but was accepted".into()));
                }
                continue;
            }
            self.step()?;
            self.publish();
        }
        Ok(())
    }

    /// Move the inbox into `waiting`, sleeping first if there is nothing to
    /// do at all. False when it is time to exit.
    fn take_submissions(&mut self) -> bool {
        let sh = self.shared.clone();
        let mut inbox = sh.inbox();
        if self.running.is_empty() && self.waiting.is_empty() {
            while inbox.queue.is_empty() && !inbox.closed {
                inbox = sh.wake.wait(inbox).unwrap_or_else(|e| e.into_inner());
            }
        }
        self.waiting.append(&mut inbox.queue);
        !(inbox.closed && self.running.is_empty() && self.waiting.is_empty())
    }

    /// Publish the numbers for `stats`.
    fn publish(&self) {
        let sh = &self.shared;
        sh.active.store(self.running.len(), Ordering::SeqCst);
        sh.waiting.store(self.waiting.len(), Ordering::SeqCst);
        sh.free_blocks
            .store(self.pool.free_blocks(), Ordering::SeqCst);
        let sliding = self.pool.sliding_blocks().map_or(0, |(_, free)| free);
        sh.free_sliding.store(sliding, Ordering::SeqCst);
        sh.retained.store(self.retained.len(), Ordering::SeqCst);
        let seqs = self.running.iter().map(|a| &a.seq);
        let seqs = seqs.chain(self.retained.values().map(|e| &e.seq));
        sh.snapshots
            .store(seqs.map(|s| s.n_snapshots()).sum(), Ordering::SeqCst);
    }

    /// End the queued requests that were cancelled; they never ran.
    fn cancel_waiting(&mut self) {
        // one at a time, each taken out of `waiting` just before its `done`:
        // if that panics, the others are still in `waiting` for `die`
        while let Some(i) = self
            .waiting
            .iter()
            .position(|r| r.cancel.load(Ordering::SeqCst))
        {
            let r = self.waiting.remove(i).expect("just found");
            (r.done)(Ok(Generation {
                prompt_tokens: r.prompt.len(),
                reused_tokens: 0,
                tokens: Vec::new(),
                stop: Stop::Caller,
                prefill: Duration::ZERO,
                decode: Duration::ZERO,
            }));
        }
    }

    /// End the running requests that were cancelled.
    fn cancel_running(&mut self) {
        self.end_where(|a, _| a.cancel.load(Ordering::SeqCst).then_some(Stop::Caller));
    }

    /// Take the running requests for which `decide` gives a reason to stop
    /// (given the request and its index) out of the batch and finish them.
    fn end_where(&mut self, mut decide: impl FnMut(&Active, usize) -> Option<Stop>) {
        let mut keep = Vec::with_capacity(self.running.len());
        for (i, a) in std::mem::take(&mut self.running).into_iter().enumerate() {
            match decide(&a, i) {
                Some(stop) => self.ending.push((a, stop)),
                None => keep.push(a),
            }
        }
        self.running = keep;
        if !self.ending.is_empty() {
            // another request may be the oldest now
            self.oom_reach = 0;
            self.oom_stuck = 0;
        }
        if self.running.is_empty() {
            // whatever ran short of memory is gone
            self.recovery = None;
            self.oom_without_token = 0;
        }
        while !self.ending.is_empty() {
            let (a, stop) = self.ending.remove(0);
            self.finish(a, stop);
        }
    }

    /// Admit requests from the front of the queue, in order, while there is
    /// a place and room in the pool.
    fn admit(&mut self) -> Result<()> {
        let n_ctx = self.shared.opts.n_ctx as usize;
        while self.running.len() < self.shared.opts.max_batch {
            let Some(r) = self.waiting.front() else { break };
            let need_total = blocks_for(worst_len(r, n_ctx));
            // What the request's own key would give it: the shared start is
            // kept, the retained blocks past it are freed.
            let (lcp, own_tail) = match self.retained.get(&r.cache_key) {
                Some(e) => {
                    let lcp = common_prefix(&e.tokens, &r.prompt)
                        .min(r.prompt.len() - 1)
                        // other pictures have the same tokens
                        .min(self.pool.image_reusable(&e.seq, &r.spans));
                    // a sequence with recurrent state goes back to a snapshot
                    let lcp = self.pool.reusable_len(&e.seq, lcp);
                    (lcp, e.seq.n_blocks().saturating_sub(blocks_for(lcp)))
                }
                None => (0, 0),
            };
            let need = need_total.saturating_sub(blocks_for(lcp));
            let others: usize = self
                .retained
                .iter()
                .filter(|(k, _)| **k != r.cache_key)
                .map(|(_, e)| e.seq.n_blocks())
                .sum();
            let worst = worst_len(r, n_ctx);
            if need > self.pool.free_blocks() + own_tail + others
                || self.sliding_need(worst) > self.sliding_total()
            {
                break; // first come, first served: the rest waits too
            }
            let mut r = self.waiting.pop_front().expect("peeked above");
            let mut seq = BatchSeq::new();
            if let Some(e) = self.retained.remove(&r.cache_key) {
                seq = e.seq;
            }
            // (shorter than asked if restoring the snapshot failed)
            let lcp = self.pool.truncate(&mut seq, lcp);
            seq.set_images(std::mem::take(&mut r.spans));
            self.pool.pin(&mut seq, r.prompt.len() - 1);
            while self.pool.free_blocks() < need_total.saturating_sub(seq.n_blocks())
                || self.sliding_need(worst) + self.sliding_retained() > self.sliding_total()
            {
                let oldest = self
                    .retained
                    .iter()
                    .min_by_key(|(_, e)| e.last_used)
                    .map(|(k, _)| *k)
                    .ok_or_else(|| Error("no block left to evict".into()))?;
                let mut e = self.retained.remove(&oldest).expect("just found");
                self.pool.release(&mut e.seq);
            }
            self.pool.reserve(&mut seq, worst_len(&r, n_ctx))?;
            if lcp + 1 == r.prompt.len() {
                // only the last prompt token is left: the state is already
                // where a snapshot is wanted (the last step cannot take it)
                snapshot(&mut self.pool, &self.shared, &mut seq);
            }
            self.running.push(Active {
                sampler: Sampler::new(&r.sampling, &r.prompt, &self.model.unpenalised)
                    .suppressing(&self.model.suppressed)
                    .temperature_first(self.model.temperature_first),
                constraint: r.constraint,
                max_tokens: r.max_tokens,
                key: r.cache_key,
                retain: r.retain,
                cancel: r.cancel,
                on_token: r.on_token,
                done: r.done,
                phase: Phase::Prefill { next: lcp },
                prompt: r.prompt,
                seq,
                out: Vec::new(),
                reused: lcp,
                recovery_snapshot: None,
                prefill: Duration::ZERO,
                decode: Duration::ZERO,
            });
        }
        Ok(())
    }

    /// The blocks of the sliding space (0 for a model without one).
    fn sliding_total(&self) -> usize {
        self.pool.sliding_blocks().map_or(0, |(total, _)| total)
    }

    /// The blocks of the sliding space that the running requests and one of
    /// `worst` tokens at most can hold: each its window and the pinned one,
    /// and one prompt piece beside them. None can hold more than it is long.
    fn sliding_need(&self, worst: usize) -> usize {
        let Some(window) = self.pool.window() else {
            return 0;
        };
        let each = sliding_seq_blocks(window, BLOCK_SIZE);
        let n_ctx = self.shared.opts.n_ctx as usize;
        let lens = self.running.iter().map(|a| a.worst_len(n_ctx));
        let (mut capped, mut long) = (0, 0);
        for blocks in lens.chain([worst]).map(blocks_for) {
            capped += blocks.min(each);
            long += blocks;
        }
        long.min(capped + sliding_chunk_blocks(self.shared.opts.step_tokens, BLOCK_SIZE))
    }

    /// The blocks of the sliding space that retained sequences hold.
    fn sliding_retained(&self) -> usize {
        let held = self.retained.values().map(|e| e.seq.n_sliding_blocks());
        held.sum()
    }

    /// [`plan`](Self::plan) a step. A piece of a prompt needs its turn at the
    /// scratch memory: until that comes the replies go on without it, and
    /// with no reply to write this waits.
    fn plan_in_turn(&mut self) -> Vec<Option<Feed>> {
        let feeds = self.plan(true);
        let has_piece = feeds.iter().flatten().any(|f| f.tokens.len() > 1);
        if !has_piece {
            // a place asked for by a prompt that is gone would keep others
            // waiting, for ever if this scheduler goes to sleep with it
            self.scratch = None;
            return feeds;
        }
        if !self.shared.scratch_turns.load(Ordering::SeqCst) {
            return feeds;
        }
        let turn = self.scratch.get_or_insert_with(scratch::Turn::ask);
        if turn.has_come() {
            return feeds;
        }
        let replies = self.plan(false);
        if replies.iter().any(Option::is_some) {
            return replies;
        }
        if let Some(turn) = &self.scratch {
            turn.wait();
        }
        feeds
    }

    /// What each running request adds to this step (`None`: it sits it out),
    /// with a piece of a prompt only if `prompts`.
    fn plan(&self, prompts: bool) -> Vec<Option<Feed>> {
        // held small after a lack of memory: a smaller chunk, and at first
        // the oldest request alone
        let (seqs, step_tokens) = match &self.recovery {
            Some(r) => (if r.alone { 1 } else { usize::MAX }, r.step_tokens),
            None => (usize::MAX, self.shared.opts.step_tokens),
        };
        let n_decoding = self
            .running
            .iter()
            .take(seqs)
            .filter(|a| matches!(a.phase, Phase::Decode { .. }))
            .count();
        let mut room = step_tokens.saturating_sub(n_decoding).max(1);
        let sharing = n_decoding > 0;
        if sharing {
            room = room.min(self.shared.opts.shared_chunk);
        }
        let mut prefill_taken = !prompts || (sharing && self.turns.replies_only());
        let has_state = self.has_state;
        self.running
            .iter()
            .enumerate()
            .map(|(i, a)| match a.phase {
                _ if i >= seqs => None,
                Phase::Decode { input } => Some(Feed {
                    tokens: vec![input],
                    want_logits: true,
                }),
                // only the oldest prefilling request gets a chunk
                Phase::Prefill { next } if !prefill_taken => {
                    prefill_taken = true;
                    let total = a.prompt.len() + a.out.len();
                    // a model with recurrent state stops one token short of
                    // the prompt's end, for a snapshot (see `step`)
                    let end = if has_state && next + 1 < a.prompt.len() {
                        chunk_end(next, a.prompt.len() - 1, room)
                    } else {
                        (next + room).min(total)
                    };
                    let tokens = a.prompt.iter().chain(&a.out);
                    Some(Feed {
                        tokens: tokens.skip(next).take(end - next).copied().collect(),
                        want_logits: end == total,
                    })
                }
                Phase::Prefill { .. } => None,
            })
            .collect()
    }

    /// One model step for the running requests, and what follows from it.
    fn step(&mut self) -> Result<()> {
        let t0 = Instant::now();
        let feeds = self.plan_in_turn();
        match self.shared.fault.swap(0, Ordering::SeqCst) {
            1 => return Err(Error("injected fault".into())),
            2 => panic!("injected fault"),
            _ => {}
        }
        let oom = &self.shared.oom_faults;
        let past = self.shared.oom_past.load(Ordering::SeqCst);
        let longest = self
            .running
            .iter()
            .zip(&feeds)
            .filter_map(|(a, f)| Some(a.seq.len() + f.as_ref()?.tokens.len()));
        if longest.max() > Some(past)
            && oom
                .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
                .is_ok()
        {
            self.pool.fail_next_step();
        }
        // a little before the snapshot point: a later prompt that differs
        // before that point goes back to here
        if self.has_state {
            for (a, f) in self.running.iter_mut().zip(&feeds) {
                if let (Phase::Prefill { next }, Some(f)) = (&a.phase, f)
                    && let stop = a.prompt.len() - 1
                    && wants_early_snapshot(a.reused, *next, next + f.tokens.len(), stop)
                    && *next < stop
                {
                    self.pool.try_snapshot(&mut a.seq, None);
                    // one there for recovery only is now to stay
                    a.recovery_snapshot.take_if(|at| *at == *next);
                }
            }
        }
        let mut work: Vec<_> = self
            .running
            .iter_mut()
            .zip(&feeds)
            .filter_map(|(a, f)| {
                f.as_ref()
                    .map(|f| (&mut a.seq, f.tokens.as_slice(), f.want_logits))
            })
            .collect();
        let result = self.model.forward_batch_logits(&mut self.pool, &mut work);
        drop(work);
        if feeds.iter().flatten().any(|f| f.tokens.len() > 1) {
            self.scratch = None; // the next in the queue may go
        }
        let mut logits = match result {
            Ok(logits) => logits.into_iter(),
            Err(e) if e.is_out_of_memory() => return self.recover(e, &feeds),
            Err(e) => return Err(e),
        };
        let took = t0.elapsed();
        let in_step = |decoding: bool| {
            let mut with = self.running.iter().zip(&feeds);
            with.any(|(a, f)| f.is_some() && matches!(a.phase, Phase::Decode { .. }) == decoding)
        };
        let (decoding, prefilling) = (in_step(true), in_step(false));
        self.turns
            .after_step(decoding, prefilling, took, self.shared.opts.reply_share);
        if !prefilling
            && let Some(a) = self
                .running
                .iter_mut()
                .find(|a| matches!(a.phase, Phase::Prefill { .. }))
        {
            // the prompt whose turn it was not: its caller waited too
            a.prefill += took;
        }

        // Sample for each request that took part; collect the ones that end.
        let n_ctx = self.shared.opts.n_ctx as usize;
        let mut stops: Vec<Option<Stop>> = vec![None; self.running.len()];
        let mut generated = 0;
        for (i, f) in feeds.iter().enumerate() {
            let Some(f) = f else { continue };
            // one token before the end of the prompt: the longest start a
            // later prompt can go back to, as it never reuses the last token
            // (a model with recurrent state; else nothing)
            let a = &self.running[i];
            if self.has_state
                && let Phase::Prefill { next } = a.phase
                && next + f.tokens.len() + 1 == a.prompt.len()
            {
                let a = &mut self.running[i];
                snapshot(&mut self.pool, &self.shared, &mut a.seq);
                let len = a.seq.len();
                a.recovery_snapshot.take_if(|at| *at == len);
            }
            // held small: keep what a long prefill has done
            if self.has_state && self.recovery.is_some() && f.tokens.len() > 1 {
                let a = &mut self.running[i];
                let last = self.pool.last_snapshot(&a.seq);
                // (one at a time, so that those a later prompt needs stay)
                if a.seq.len() >= last + RECOVERY_SNAPSHOT
                    && self.pool.try_snapshot(&mut a.seq, a.recovery_snapshot)
                {
                    a.recovery_snapshot = Some(a.seq.len());
                }
            }
            let l = logits.next().expect("one result per sequence");
            let a = &mut self.running[i];
            if let (Some(l), Some(kept)) = (&l, self.shared.recorded().as_mut()) {
                kept.push((a.key, l.clone()));
            }
            let before = a.out.len();
            stops[i] = a.advance(&self.model, f.tokens.len(), l, took, n_ctx)?;
            generated += a.out.len() - before;
        }
        if generated > 0 {
            self.oom_without_token = 0;
            self.oom_reach = 0;
            self.oom_stuck = 0;
            let full = self.shared.opts.step_tokens;
            self.recovery = self
                .recovery
                .take()
                .and_then(|r| r.after_tokens(generated, full));
        }
        self.end_where(|_, i| stops[i]);
        Ok(())
    }

    /// The step of `feeds` ran out of memory: free what can be freed, and set
    /// its requests to feed again what their sequences no longer hold. `Err`
    /// (with `e`) if that has happened too often.
    fn recover(&mut self, e: Error, feeds: &[Option<Feed>]) -> Result<()> {
        self.oom_without_token += 1;
        // a piece of a prompt beside replies was a small one already
        let opts = &self.shared.opts;
        let mut took_part = self.running.iter().zip(feeds).filter(|(_, f)| f.is_some());
        let shared = took_part.any(|(a, _)| matches!(a.phase, Phase::Decode { .. }))
            && feeds.iter().flatten().any(|f| f.tokens.len() > 1);
        let full = if shared {
            opts.step_tokens.min(opts.shared_chunk)
        } else {
            opts.step_tokens
        };
        let floor = MIN_RECOVERY_CHUNK.min(self.shared.opts.step_tokens);
        if let Some(r) = &self.recovery
            && r.alone
            && r.step_tokens <= floor
            && let Some(Active {
                phase: Phase::Prefill { next },
                ..
            }) = self.running.first()
        {
            if *next > self.oom_reach {
                self.oom_reach = *next;
                self.oom_stuck = 0;
            } else {
                self.oom_stuck += 1;
            }
        }
        if self.oom_without_token >= MAX_OOM_WITHOUT_TOKEN || self.oom_stuck >= MAX_OOM_STUCK {
            return Err(e);
        }
        for (_, mut r) in self.retained.drain() {
            self.pool.release(&mut r.seq);
        }
        self.model.free_for_retry();
        let next = Recovery::after_failure(self.recovery.as_ref(), full);
        let step_tokens = next.step_tokens;
        self.recovery = Some(next);
        let n_ctx = self.shared.opts.n_ctx as usize;
        let mut affected = 0;
        for (a, f) in self.running.iter_mut().zip(feeds) {
            if f.is_some() {
                affected += 1;
                a.phase = Phase::Prefill { next: a.seq.len() };
            }
            // rolling back gave reserved blocks away: take them again, before
            // anyone else can (there is room, as they were this request's)
            let worst = a.worst_len(n_ctx);
            self.pool.reserve(&mut a.seq, worst)?;
        }
        eprintln!(
            "{} aie-candle: a step ran out of GPU memory (for the {}. time without a new token); \
             {affected} requests feed again, one per step, {step_tokens} tokens a step: {e}",
            aie_sys::rfc3339(std::time::SystemTime::now()),
            self.oom_without_token,
        );
        Ok(())
    }

    /// End a request: hand its cache to the retained ones and tell the caller.
    fn finish(&mut self, a: Active, stop: Stop) {
        let Active {
            prompt,
            key,
            retain,
            mut seq,
            out,
            reused,
            prefill,
            decode,
            done,
            ..
        } = a;
        // The last token chosen was never fed, and blocks reserved but not
        // written are of no use to anyone: keep what the cache really holds.
        let held = seq.len();
        self.pool.truncate(&mut seq, held);
        seq.clear_images();
        if held == 0 || !retain {
            self.pool.release(&mut seq);
        } else {
            let tokens: Vec<Token> = prompt.iter().chain(&out).copied().take(held).collect();
            self.tick += 1;
            let entry = Retained {
                tokens,
                seq,
                last_used: self.tick,
            };
            if let Some(mut old) = self.retained.insert(key, entry) {
                self.pool.release(&mut old.seq);
            }
            // each retained sequence holds state and snapshots: keep few
            while self.has_state && self.retained.len() > max_retained(self.shared.opts.max_batch) {
                let oldest = self
                    .retained
                    .iter()
                    .min_by_key(|(_, e)| e.last_used)
                    .map(|(k, _)| *k)
                    .expect("not empty");
                let mut e = self.retained.remove(&oldest).expect("just found");
                self.pool.release(&mut e.seq);
            }
        }
        // before the caller hears of it, so that `stats` then includes the end
        self.publish();
        done(Ok(Generation {
            prompt_tokens: prompt.len(),
            reused_tokens: reused,
            tokens: out,
            stop,
            prefill,
            decode,
        }));
    }

    /// The engine is dead: refuse new requests, fail all the ones it has,
    /// and give every block back.
    fn die(&mut self, why: &str) {
        let mut queued = {
            let mut inbox = self.shared.inbox();
            inbox.dead = Some(why.to_string());
            std::mem::take(&mut inbox.queue)
        };
        let fail = |done: Box<dyn FnOnce(Result<Generation>) + Send>| {
            done(Err(Error(format!("the engine failed: {why}"))))
        };
        let mut callbacks = Vec::new();
        let ending = self.ending.drain(..).map(|(a, _)| a);
        for mut a in ending.chain(self.running.drain(..)) {
            self.pool.release(&mut a.seq);
            callbacks.push(a.done);
        }
        for (_, mut e) in self.retained.drain() {
            self.pool.release(&mut e.seq);
        }
        callbacks.extend(self.waiting.drain(..).map(|r| r.done));
        callbacks.extend(queued.drain(..).map(|r| r.done));
        self.publish();
        // a callback that panics must not cost the others their call
        for done in callbacks {
            let _ = catch_unwind(AssertUnwindSafe(|| fail(done)));
        }
    }
}

impl Active {
    /// As [`worst_len`] of its request.
    fn worst_len(&self, n_ctx: usize) -> usize {
        let all = self.prompt.len().saturating_add(self.max_tokens);
        all.min(n_ctx)
    }

    /// Account for a step this request took part in, which fed `fed` tokens
    /// and gave `logits` if it asked. Returns why the request ends, if it does.
    fn advance(
        &mut self,
        model: &Model,
        fed: usize,
        logits: Option<Vec<f32>>,
        took: Duration,
        n_ctx: usize,
    ) -> Result<Option<Stop>> {
        match self.phase {
            Phase::Prefill { next } => {
                self.prefill += took;
                self.phase = Phase::Prefill { next: next + fed };
                if next + fed < self.prompt.len() + self.out.len() {
                    return Ok(None); // more chunks to come
                }
            }
            Phase::Decode { .. } => self.decode += took,
        }
        let logits = logits.ok_or_else(|| Error("the model gave no logits".into()))?;
        Ok(self.choose(model, &logits, n_ctx))
    }

    /// Choose the next token from `logits`, with the same rules as
    /// `Session::generate`.
    fn choose(&mut self, model: &Model, logits: &[f32], n_ctx: usize) -> Option<Stop> {
        if self.out.len() >= self.max_tokens {
            return Some(Stop::Length); // max_tokens was 0
        }
        let constraint = self.constraint.as_deref_mut();
        let Some(t) = self.sampler.next(logits, constraint) else {
            return Some(Stop::Length);
        };
        if model.is_eog(t) {
            return Some(Stop::EndOfText);
        }
        self.out.push(t);
        if !(self.on_token)(t) {
            return Some(Stop::Caller);
        }
        if self.constraint.as_ref().is_some_and(|c| c.finished()) {
            return Some(Stop::EndOfText);
        }
        if self.out.len() == self.max_tokens {
            return Some(Stop::Length);
        }
        if self.seq.len() + 1 >= n_ctx {
            return Some(Stop::ContextFull);
        }
        self.phase = Phase::Decode { input: t };
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_grow_back_slower_after_each_failure() {
        let full = 256;
        let first = Recovery::after_failure(None, full);
        assert_eq!(
            (first.step_tokens, first.alone, first.hold),
            (128, true, 16)
        );
        let r = first.after_tokens(15, full).unwrap();
        assert!(r.alone);
        // the others are back, with the smaller chunk; and they don't fit
        let r = r.after_tokens(1, full).unwrap();
        assert_eq!((r.step_tokens, r.alone), (128, false));
        let r = Recovery::after_failure(Some(&r), full);
        assert_eq!((r.step_tokens, r.alone, r.hold), (64, true, 32));
        // the chunk has a floor, the wait a ceiling
        let mut worst = Recovery::after_failure(Some(&r), full);
        for _ in 0..10 {
            worst = Recovery::after_failure(Some(&worst), full);
        }
        assert_eq!((worst.step_tokens, worst.hold), (64, MAX_RECOVERY_TOKENS));
        // all the way back: the others, 128, 256
        let r = r.after_tokens(32, full).unwrap();
        let r = r.after_tokens(32, full).unwrap();
        assert_eq!((r.step_tokens, r.alone), (128, false));
        assert_eq!(r.after_tokens(32, full), None);
        // held at 512, but the step that failed was a piece of 256
        let held = Recovery::after_failure(None, 1024);
        assert_eq!(Recovery::after_failure(Some(&held), 256).step_tokens, 128);
        // a step below the floor stays as it is
        assert_eq!(Recovery::after_failure(None, 8).step_tokens, 8);
    }

    #[test]
    fn replies_get_their_share_of_the_time_beside_a_prompt() {
        let ms = Duration::from_millis;
        let mut t = Turns::default();
        assert!(!t.replies_only());
        // a third of the time: half of what the prompt's piece took
        t.after_step(true, true, ms(300), 1.0 / 3.0);
        let mut steps = 0;
        while t.replies_only() {
            t.after_step(true, false, ms(20), 1.0 / 3.0);
            steps += 1;
        }
        assert!((8..=9).contains(&steps), "{steps} steps of 20 ms in 150 ms");
        // nobody to give time to, or no share: the prompt goes on
        t.after_step(false, true, ms(300), 0.5);
        assert!(!t.replies_only());
        t.after_step(true, true, ms(300), 0.0);
        assert!(!t.replies_only());
        for share in [0.0, 0.5, MAX_REPLY_SHARE] {
            assert_eq!(check_reply_share(share), Ok(share));
        }
        for share in [-0.1, 0.91, 1.0, f32::NAN, f32::INFINITY] {
            assert!(check_reply_share(share).is_err(), "{share}");
        }
    }

    #[test]
    fn a_chunk_that_would_leave_a_short_tail_is_cut() {
        // far from the stop point, and reaching it
        assert_eq!(chunk_end(0, 5000, 1024), 1024);
        assert_eq!(chunk_end(4000, 5000, 1024), 5000);
        // would leave 1 to 63 tokens
        assert_eq!(chunk_end(0, 1025, 1024), 961);
        assert_eq!(chunk_end(0, 1087, 1024), 1023);
        // would leave 64
        assert_eq!(chunk_end(0, 1088, 1024), 1024);
        // cutting would leave nothing of the chunk
        assert_eq!(chunk_end(961, 1025, 8), 969);
        assert_eq!(chunk_end(0, 60, 8), 8);
        assert_eq!(last_chunk_start(0, 1025, 1024), 961);
        assert_eq!(last_chunk_start(7, 40, 1024), 7);
    }

    #[test]
    fn one_early_snapshot_far_enough_from_the_end_whatever_the_room() {
        for (from, stop, room, want) in [
            (0, 5000, 1024, vec![4096]),
            (0, 1025, 1024, vec![961]),
            // a decoding request leaves less room than the tail
            (0, 999, 63, vec![935]),
            (0, 999, 10, vec![935]),
            // continues a finished reply near the end
            (980, 999, 1024, vec![980]),
            (0, 30, 1024, vec![]),
        ] {
            let (mut next, mut taken) = (from, Vec::new());
            while next < stop {
                let end = chunk_end(next, stop, room);
                if wants_early_snapshot(from, next, end, stop) {
                    taken.push(next);
                }
                next = end;
            }
            assert_eq!(taken, want, "from {from} to {stop}, room {room}");
        }
    }
}
