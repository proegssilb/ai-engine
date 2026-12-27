//! Speech: text to speech in [`phonon`](Speaker), and speech to text.
//!
//! Speech to text: Whisper from a Hugging Face model directory
//! (`config.json`, `generation_config.json`, `tokenizer.json`, safetensors),
//! on candle. The behaviour follows openai-whisper's `transcribe`: 30-second
//! windows, language detection, timestamp rules, temperature fallback and
//! word times. Decoding at temperature 0 is greedy; there is no beam search.
//!
//! Where it differs from openai-whisper on purpose:
//! - A window that no temperature of the fallback gives an acceptable result
//!   for is dropped (see [`Transcript::dropped_windows`]) and the previous
//!   text is no longer the prompt; openai-whisper keeps the last attempt,
//!   which is often made-up text. A temperature asked for alone is kept.
//! - A window that is digital silence or near it (every half second of it has
//!   an RMS below -70 dBFS) is
//!   skipped without running the model. The language is detected from the
//!   first window that is not, and is `en` if there is none; a window shorter
//!   than 30 seconds is heard there as it is decoded, padded with zeros
//!   rather than silence, which saves encoding a short clip twice.
//! - No time is later than the audio's end.
//! - Segments without text (or without length) are left out.

#![forbid(unsafe_code)]

mod config;
mod decode;
mod engine;
mod error;
mod languages;
mod mel;
mod model;
mod parakeet;
mod phonon;
mod timing;
mod tokenizer;
mod transcribe;
mod weights;

#[cfg(test)]
mod tests;

/// Where a model runs, as [`Transcriber::load`] takes it.
pub use candle_core::Device;
pub use engine::{Memory, Transcriber};
pub use error::{Error, Result};
pub use languages::{LANGUAGES, language_code, language_name};
pub use phonon::{
    DEFAULT_VOICE, MAX_AUDIO_SECONDS, MAX_INPUT_CHARS, SpeakOptions, SpeakTimings, Speaker, Spoken,
    find_voice, unknown_voice, voice_names,
};
pub use weights::{Info, info};

/// What to do with the speech.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Task {
    #[default]
    Transcribe,
    /// Into English.
    Translate,
}

#[derive(Debug, Clone, Default)]
pub struct Options {
    pub task: Task,
    /// A code or English name; detected from the first window when `None`.
    pub language: Option<String>,
    /// Text that precedes the audio (spelling, vocabulary).
    pub prompt: Option<String>,
    /// Above 0, this temperature alone; `None` or 0 starts greedy and raises
    /// it while a window's result is poor.
    pub temperature: Option<f32>,
    pub word_times: bool,
    /// Seeds sampling; the same request and seed give the same result.
    pub seed: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    /// With its leading space, where the language has them.
    pub word: String,
    pub start: f64,
    pub end: f64,
    pub probability: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    pub id: usize,
    /// The window's first mel frame (100 a second).
    pub seek: usize,
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub tokens: Vec<u32>,
    pub temperature: f32,
    pub avg_logprob: f32,
    pub compression_ratio: f32,
    pub no_speech_prob: f32,
    pub words: Vec<Word>,
}

/// Where a transcription's time went.
#[derive(Debug, Clone, Copy, Default)]
pub struct Timings {
    pub mel: std::time::Duration,
    /// The encoder, over every window.
    pub encode: std::time::Duration,
    /// Language detection and every decoding, fallbacks included.
    pub decode: std::time::Duration,
    /// Word times.
    pub align: std::time::Duration,
}

#[derive(Debug, Clone)]
pub struct Transcript {
    /// The language code, given or detected.
    pub language: &'static str,
    /// Seconds of audio.
    pub duration: f64,
    pub text: String,
    pub segments: Vec<Segment>,
    pub timings: Timings,
    /// Windows left out as having no usable speech.
    pub dropped_windows: Vec<DroppedWindow>,
}

/// A window every temperature was rejected for.
#[derive(Debug, Clone, PartialEq)]
pub struct DroppedWindow {
    /// Seconds.
    pub start: f64,
    pub end: f64,
    pub attempts: Vec<RejectedAttempt>,
}

/// One rejected decoding, and why: an `avg_logprob` below -1 or a
/// `compression_ratio` above 2.4.
#[derive(Debug, Clone, PartialEq)]
pub struct RejectedAttempt {
    pub temperature: f32,
    pub avg_logprob: f32,
    pub compression_ratio: f32,
    pub no_speech_prob: f32,
    pub text: String,
}
