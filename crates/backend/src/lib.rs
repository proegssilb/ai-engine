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
}

impl Sampling {
    pub fn greedy() -> Sampling {
        Sampling {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 0,
        }
    }
}

impl Default for Sampling {
    /// llama.cpp's CLI defaults.
    fn default() -> Self {
        Sampling {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            seed: 0xFFFF_FFFF,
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
