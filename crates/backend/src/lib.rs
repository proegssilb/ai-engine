//! The seam between the worker and the engine that runs a model.
//!
//! The worker serves requests through these traits only, so a second engine
//! can sit beside llama.cpp without the serving code knowing which one it
//! talks to. This is phase 0 of `docs/backend-replacement.md`: llama.cpp
//! implements these in `aie-llama`; a candle-based engine will implement
//! them in its own crate.
//!
//! Loading, placement and the placement check stay engine-specific for now:
//! they differ too much between engines to share a shape yet.

#![forbid(unsafe_code)]

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

/// A token id in the model's vocabulary.
pub type Token = i32;

/// What went wrong in an engine, as text for the person reading the log or
/// the API error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl Error {
    const KV_EXHAUSTED: &'static str = "the request needs ";

    /// A request that needs more KV cache blocks than the whole pool has.
    pub fn kv_exhausted(needed: usize, total: usize) -> Error {
        Error(format!(
            "{}{needed} KV blocks but the pool has {total}",
            Self::KV_EXHAUSTED
        ))
    }

    /// Whether this is the error of [`Error::kv_exhausted`].
    pub fn is_kv_exhausted(&self) -> bool {
        self.0.starts_with(Self::KV_EXHAUSTED) && self.0.contains(" KV blocks ")
    }

    const OUT_OF_MEMORY: &'static str = "GPU out of memory: ";

    /// The GPU had no memory left; `what` is the driver's message.
    pub fn out_of_memory(what: &str) -> Error {
        Error(format!("{}{what}", Self::OUT_OF_MEMORY))
    }

    /// Whether this is the error of [`Error::out_of_memory`], also with
    /// context put in front of it.
    pub fn is_out_of_memory(&self) -> bool {
        self.0.contains(Self::OUT_OF_MEMORY)
    }
}

impl From<String> for Error {
    fn from(s: String) -> Self {
        Error(s)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// A loaded model's vocabulary: text to tokens and back.
///
/// Shared between requests, so it takes `&self` and must be `Send + Sync`.
pub trait Model: Send + Sync {
    /// Text to tokens. `special` adds the tokens the model wants at the start
    /// (BOS, if it has one) and reads special tokens written in the text, such
    /// as the `<|im_start|>` a chat template writes. Without it, that text is
    /// tokenized as ordinary characters.
    fn tokenize(&self, text: &str, special: bool) -> Result<Vec<Token>>;

    /// One token's bytes. They may be part of a UTF-8 character: see
    /// [`Utf8Stream`]. Control tokens (`<|im_end|>`) give nothing unless
    /// `special`, which renders them as their text (a chat format's
    /// `<think>`, say). An id outside the vocabulary gives nothing.
    fn piece(&self, token: Token, special: bool) -> Vec<u8>;
}

/// Limits which tokens may come next, for one generation (structured
/// output). Built above the backend (`aie-constrain`); an engine asks it
/// while sampling.
pub trait Constraint: Send {
    /// False while every token is free (the model is still reasoning): then
    /// the engine samples as usual.
    fn active(&self) -> bool;
    /// Whether the output is complete and generation must stop.
    fn finished(&self) -> bool;
    /// Whether `token` may come next.
    fn allows(&mut self, token: Token) -> bool;
    /// Every token that may come next, lowest id first.
    fn allowed(&mut self) -> Vec<Token>;
    /// `token` was chosen.
    fn accept(&mut self, token: Token);
}

/// A running context: one conversation's cache and its generation.
///
/// One request uses it at a time; the worker holds it behind a lock.
pub trait Session: Send {
    /// The context size in tokens: prompt plus generated text must fit.
    fn n_ctx(&self) -> u32;

    /// Forget the cache, so the next request shares nothing with the last.
    fn clear(&mut self);

    /// Generate for `prompt`, reusing the longest start it shares with what
    /// is cached. `on_token` gets each new token and returns false to stop.
    fn generate(
        &mut self,
        prompt: &[Token],
        max_tokens: usize,
        sampling: &Sampling,
        on_token: &mut dyn FnMut(Token) -> bool,
    ) -> Result<Generation>;

    /// [`Session::generate`], keeping the output within `constraint`. An
    /// engine that can't do that refuses.
    fn generate_constrained(
        &mut self,
        prompt: &[Token],
        max_tokens: usize,
        sampling: &Sampling,
        constraint: Option<Box<dyn Constraint>>,
        on_token: &mut dyn FnMut(Token) -> bool,
    ) -> Result<Generation> {
        match constraint {
            None => self.generate(prompt, max_tokens, sampling, on_token),
            Some(_) => Err(Error(
                "structured output is not supported on this backend".into(),
            )),
        }
    }
}

/// Part of a prompt that is already embeddings (a picture through the vision
/// tower, a recording through the audio embedder). It stands at a run of
/// [`tokens`](Self::tokens) placeholder tokens of [`Request::prompt`], which
/// the engine replaces with `embeddings`.
#[derive(Clone)]
pub struct EmbedSpan {
    /// Index in the prompt of the first placeholder token.
    pub start: usize,
    pub kind: SpanKind,
    /// Names the content: two spans with the same `id` and kind have the same
    /// embeddings, whatever the tokens (which are the same for every picture
    /// or recording). The prompt cache compares it.
    pub id: [u8; 32],
    /// [`tokens`](Self::tokens) rows of the model's embedding width.
    pub embeddings: Arc<[f32]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpanKind {
    /// A grid of tokens (row by row), which the model's position ids follow.
    Image { rows: usize, cols: usize },
    /// A row of tokens at ordinary positions.
    Audio { tokens: usize },
}

impl SpanKind {
    /// How many prompt tokens it stands for; `None` if that overflows.
    pub fn tokens(self) -> Option<usize> {
        match self {
            SpanKind::Image { rows, cols } => rows.checked_mul(cols),
            SpanKind::Audio { tokens } => Some(tokens),
        }
    }
}

impl EmbedSpan {
    /// How many prompt tokens it stands for.
    pub fn tokens(&self) -> usize {
        self.kind.tokens().unwrap_or(usize::MAX)
    }
}

/// One generation, handed to an [`Engine`] that serves many at once.
///
/// Unlike [`Session::generate`], which blocks the caller until the text is
/// done, a request is *submitted* and the engine calls back: `on_token` for
/// each new token, and `done` once, at the end.
///
/// The callbacks run on the engine's own thread, so they must be quick (hand
/// the token to a channel, don't wait for a client) and must not panic.
pub struct Request {
    /// The prompt, in tokens. Must not be empty, and must be shorter than
    /// [`Engine::n_ctx`].
    pub prompt: Vec<Token>,
    /// The pictures and recordings in the prompt, in order, not overlapping.
    /// Usually none. An engine that can't take them refuses the request.
    pub spans: Vec<EmbedSpan>,
    pub max_tokens: usize,
    pub sampling: Sampling,
    /// Keeps the output within a structure; `None` leaves it free.
    pub constraint: Option<Box<dyn Constraint>>,
    /// Which conversation this is. The engine keeps the cache of the last
    /// request that finished under a key, and a new request with the same key
    /// reuses the longest start it shares with it. `None` is one shared
    /// key for everyone who has no conversation of their own.
    pub cache_key: Option<u64>,
    /// Keep the cache when the request ends, for a later one with the same
    /// key. False frees it at once.
    pub retain: bool,
    /// Set it to true to cancel: the engine stops the request as soon as it
    /// notices (between steps) and calls `done` with [`Stop::Caller`].
    pub cancel: Arc<AtomicBool>,
    /// Called with each new token; returns false to stop (like the callback
    /// of [`Session::generate`]).
    pub on_token: Box<dyn FnMut(Token) -> bool + Send>,
    /// Called exactly once when the request is over: its result, or why it
    /// failed. Not called if [`Engine::submit`] itself returned an error.
    pub done: Box<dyn FnOnce(Result<Generation>) + Send>,
}

/// An engine that runs many requests at once (continuous batching).
pub trait Engine: Send + Sync {
    /// How many requests run at the same time; more wait in a queue.
    fn max_batch(&self) -> usize;

    /// The context size in tokens: prompt plus generated text must fit.
    fn n_ctx(&self) -> u32;

    /// Queue `request`. Never blocks. An error (a prompt that can never fit,
    /// an engine that has stopped) means the request was not queued, and
    /// none of its callbacks will be called.
    fn submit(&self, request: Request) -> Result<()>;

    /// Why the engine has stopped for good, if it has: it refuses every
    /// request and a new one must be made. `None` while it works.
    fn failed(&self) -> Option<String> {
        None
    }

    /// A snapshot of the load, for status pages.
    fn stats(&self) -> EngineStats;
}

/// How busy an [`Engine`] is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EngineStats {
    /// Requests being worked on.
    pub active: usize,
    /// Requests waiting for a place.
    pub queued: usize,
    /// KV cache blocks in all, and how many of them are free right now
    /// (blocks that keep a finished conversation's cache are not free, but
    /// the engine hands them out when it needs them).
    pub kv_blocks_total: usize,
    pub kv_blocks_free: usize,
    /// The same for the smaller space of the layers with a sliding window,
    /// whose blocks are not among those above; 0 for a model without any.
    pub sliding_blocks_total: usize,
    pub sliding_blocks_free: usize,
    /// Finished sequences whose cache is kept (the prompt cache's entries).
    pub retained: usize,
    /// Snapshots of recurrent state held, by running and retained sequences.
    pub snapshots: usize,
}

/// How to pick the next token.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Sampling {
    /// 0 = greedy.
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u32,
    /// Taken off the logit of a token `count_scope` holds, once. 0 = off.
    pub presence_penalty: f32,
    /// Taken off for each time `count_scope` holds the token. 0 = off.
    pub frequency_penalty: f32,
    pub count_scope: PenaltyScope,
    /// Divides the positive logit (multiplies the negative one) of a token
    /// `repetition_scope` holds. 1 = off.
    pub repetition_penalty: f32,
    pub repetition_scope: PenaltyScope,
    /// Tokens this reply never takes. Set by the server, not by clients; the
    /// llama.cpp backend ignores it.
    #[serde(skip)]
    pub banned: Vec<Token>,
}

/// Which tokens a penalty counts. The engine never penalises the tokens
/// that end generation or the model's special tokens (`<think>`, say).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PenaltyScope {
    /// The reply's tokens so far, thinking and tool calls included.
    Output,
    /// The whole prompt and the reply.
    All,
    /// The last `n` tokens of prompt and reply; `Last(0)` counts none.
    Last(u32),
}

impl Sampling {
    pub fn greedy() -> Sampling {
        Sampling {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 0,
            ..Sampling::default()
        }
    }

    /// Whether any penalty changes anything.
    pub fn penalised(&self) -> bool {
        self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
            || self.repetition_penalty != 1.0
    }
}

impl Default for Sampling {
    /// llama.cpp's CLI defaults: no penalties.
    fn default() -> Self {
        Sampling {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            seed: 0xFFFF_FFFF,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            count_scope: PenaltyScope::Output,
            repetition_penalty: 1.0,
            repetition_scope: PenaltyScope::All,
            banned: Vec::new(),
        }
    }
}

/// Why generation stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// The model produced an end-of-generation token.
    EndOfText,
    /// `max_tokens` reached.
    Length,
    /// The token callback asked to stop (e.g. a stop string, a cancelled request).
    Caller,
    /// The context is full.
    ContextFull,
}

/// What one generation did.
#[derive(Clone, Debug, PartialEq)]
pub struct Generation {
    pub prompt_tokens: usize,
    /// Prompt tokens already in the cache from the previous request (#18).
    pub reused_tokens: usize,
    pub tokens: Vec<Token>,
    pub stop: Stop,
    pub prefill: Duration,
    pub decode: Duration,
}

impl Generation {
    pub fn prefill_tps(&self) -> f64 {
        (self.prompt_tokens - self.reused_tokens) as f64 / self.prefill.as_secs_f64().max(1e-9)
    }
    pub fn decode_tps(&self) -> f64 {
        self.tokens.len().saturating_sub(1) as f64 / self.decode.as_secs_f64().max(1e-9)
    }
}

/// Turns token bytes into text without splitting UTF-8 characters: bytes of
/// an incomplete character wait for the next token.
#[derive(Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    /// Add bytes; returns whatever is complete text so far.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let s = s.to_string();
                self.pending.clear();
                s
            }
            Err(e) => {
                let good = e.valid_up_to();
                // An invalid (not just incomplete) sequence: emit it lossily.
                let cut = if e.error_len().is_some() {
                    self.pending.len()
                } else {
                    good
                };
                let s = String::from_utf8_lossy(&self.pending[..cut]).into_owned();
                self.pending.drain(..cut);
                s
            }
        }
    }

    /// Whatever's left at the end (lossily).
    pub fn finish(&mut self) -> String {
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_stream_holds_partial_characters() {
        let mut u = Utf8Stream::default();
        let euro = "€".as_bytes(); // 3 bytes
        assert_eq!(u.push(b"a"), "a");
        assert_eq!(u.push(&euro[..2]), "");
        assert_eq!(u.push(&euro[2..]), "€");
        assert_eq!(u.push(&[0xff, b'b']), "\u{fffd}b");
        assert_eq!(u.push(&euro[..1]), "");
        assert_eq!(u.finish(), "\u{fffd}");
    }
}

#[cfg(test)]
mod error_tests {
    use super::Error;

    #[test]
    fn out_of_memory_is_recognised_behind_context() {
        let e = Error::out_of_memory("DriverError(CUDA_ERROR_OUT_OF_MEMORY)");
        assert!(e.is_out_of_memory());
        assert!(Error(format!("model.gguf: {e}")).is_out_of_memory());
        assert!(!Error("empty prompt".into()).is_out_of_memory());
    }

    #[test]
    fn kv_exhausted_is_recognised() {
        assert!(Error::kv_exhausted(9, 4).is_kv_exhausted());
        assert!(!Error("empty prompt".into()).is_kv_exhausted());
    }
}
