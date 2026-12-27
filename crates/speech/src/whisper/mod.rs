//! Whisper from a Hugging Face model directory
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
//!
//! [`Transcript::dropped_windows`]: crate::Transcript::dropped_windows

mod config;
mod decode;
mod engine;
mod mel;
mod model;
mod timing;
mod tokenizer;
mod transcribe;

#[cfg(test)]
mod tests;

pub use engine::Transcriber;
