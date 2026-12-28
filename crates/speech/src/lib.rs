//! Speech: speech to text behind [`SpeechToText`] and text to speech behind
//! [`TextToSpeech`], one module for each family of models ([`Listener`],
//! [`Talker`]).

#![forbid(unsafe_code)]

mod error;
mod languages;
mod listen;
mod orpheus;
mod parakeet;
mod phonon;
mod rng;
mod slaney;
mod talk;
mod weights;
mod whisper;

/// Where a model runs, as [`Listener::load`] takes it.
pub use candle_core::Device;
pub use error::{Error, Result};
pub use languages::{LANGUAGES, language_code, language_name};
pub use listen::{Listener, SAMPLE_RATE, SpeechToText};
pub use phonon::Speaker;
pub use talk::{
    Files, MAX_AUDIO_SECONDS, MAX_INPUT_CHARS, SpeakOptions, SpeakTimings, Spoken, Talker,
    TextToSpeech, Voices, find_voice, unknown_voice,
};
pub use weights::{Info, Memory, info};
pub use whisper::Transcriber;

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
    /// A code or English name; the model finds it out when `None`.
    pub language: Option<String>,
    /// Text that precedes the audio (spelling, vocabulary).
    pub prompt: Option<String>,
    /// Above 0, this temperature alone; `None` or 0 starts greedy (and
    /// Whisper raises it while a window's result is poor).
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
    /// The window's start, in 10 ms.
    pub seek: usize,
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub tokens: Vec<u32>,
    pub temperature: f32,
    pub avg_logprob: f32,
    pub compression_ratio: f32,
    /// `None` from a model that has no such estimate.
    pub no_speech_prob: Option<f32>,
    pub words: Vec<Word>,
}

/// Where a transcription's time went.
#[derive(Debug, Clone, Copy, Default)]
pub struct Timings {
    /// What the encoder is given, made from the samples.
    pub features: std::time::Duration,
    /// The encoder, over every window.
    pub encode: std::time::Duration,
    /// Language detection and every decoding, fallbacks included.
    pub decode: std::time::Duration,
    /// Word times.
    pub align: std::time::Duration,
}

#[derive(Debug, Clone)]
pub struct Transcript {
    /// The language code, given or detected; `None` from a model that
    /// doesn't say which it heard.
    pub language: Option<&'static str>,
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
