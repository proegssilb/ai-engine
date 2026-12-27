//! Text to speech, whatever the model: text in, mono samples out.
//!
//! [`fold_name`] is as Ollama's `mlxrunner/model/phonon` compares voices (MIT,
//! Copyright (c) Ollama; the notice is in `phonon/text/mod.rs`).

use crate::error::Result;
use crate::phonon::{self, Speaker};
use crate::weights::Memory;
use candle_core::Device;
use icu_normalizer::DecomposingNormalizerBorrowed;
use icu_properties::CodePointMapData;
use icu_properties::props::GeneralCategory;
use std::path::Path;
use std::time::Duration;

/// The longest text taken, in characters.
pub const MAX_INPUT_CHARS: usize = 16_384;
/// The most audio one request may take, which every family holds to: it
/// bounds what a request's audio costs (86 MB as samples at 24 kHz).
pub const MAX_AUDIO_SECONDS: usize = 15 * 60;

/// How to speak a text.
#[derive(Debug, Clone, Default)]
pub struct SpeakOptions {
    /// One of the model's [`Voices`], in any case, with or without accents;
    /// the model's default when `None` or empty.
    pub voice: Option<String>,
    /// Seeds the sampling; the same request and seed give the same audio.
    pub seed: u64,
}

/// Where a request's time went.
#[derive(Debug, Clone, Copy, Default)]
pub struct SpeakTimings {
    /// Making the voice ready, where that takes work of its own.
    pub voice: Duration,
    /// The text through the model, before the first output.
    pub prompt: Duration,
    /// Generating the model's output.
    pub generate: Duration,
    /// The output to samples.
    pub decode: Duration,
}

/// What a request made.
#[derive(Debug, Clone, Copy, Default)]
pub struct Spoken {
    /// Samples handed to `on_audio`.
    pub samples: usize,
    /// Text tokens, over every part.
    pub input_tokens: usize,
    /// What the model generated for the audio, in its own units (frames,
    /// audio tokens).
    pub output_tokens: usize,
    /// The parts the text was spoken in, each generated on its own.
    pub parts: usize,
    /// Parts stopped by a length cap before the model signalled their end:
    /// their audio may be cut off, or run on.
    pub capped: usize,
    pub timings: SpeakTimings,
}

/// A loaded text-to-speech model.
pub trait TextToSpeech: Send + Sync {
    /// Samples a second of the audio [`TextToSpeech::speak`] makes.
    fn sample_rate(&self) -> u32;

    /// The [`Error::Request`](crate::Error::Request)s
    /// [`TextToSpeech::speak`] would give, without running the model.
    fn check(&self, text: &str, options: &SpeakOptions) -> Result<()>;

    /// Speaks `text`, handing out mono samples as they are made. `cancelled`
    /// is polled often.
    fn speak(
        &self,
        text: &str,
        options: &SpeakOptions,
        cancelled: &dyn Fn() -> bool,
        on_audio: &mut dyn FnMut(&[f32]),
    ) -> Result<Spoken>;
}

/// The voices a model takes, by name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Voices {
    pub names: Vec<String>,
    /// The one a request that names none gets.
    pub default: String,
}

/// The families of text-to-speech models, by `config.json`'s `model_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Talker {
    Phonon,
}

impl Talker {
    pub fn from_model_type(model_type: &str) -> Option<Talker> {
        match model_type {
            "gradium_phonon_tts" => Some(Talker::Phonon),
            _ => None,
        }
    }

    pub fn model_type(self) -> &'static str {
        match self {
            Talker::Phonon => "gradium_phonon_tts",
        }
    }

    /// What `dir`'s model takes in RAM or, with `on_gpu`, on a GPU. Fails as
    /// [`Talker::load`] would on a missing or misshapen tensor or voice.
    pub fn memory(self, dir: &Path, on_gpu: bool) -> Result<Memory> {
        match self {
            Talker::Phonon => Speaker::memory(dir, on_gpu),
        }
    }

    /// Whether its weights are F16 on a GPU; else F32, as they are in RAM.
    pub fn f16_on_gpu(self) -> bool {
        match self {
            Talker::Phonon => false,
        }
    }

    pub fn load(self, dir: &Path, device: &Device) -> Result<Box<dyn TextToSpeech>> {
        Ok(match self {
            Talker::Phonon => Box::new(Speaker::load(dir, device)?),
        })
    }

    /// The voices of the model in `dir`, from its files alone: the model
    /// isn't loaded.
    pub fn voices(self, dir: &Path) -> Result<Voices> {
        match self {
            Talker::Phonon => phonon::voices(dir),
        }
    }

    /// The most CPU threads a model of the family takes by default; `None`:
    /// as many as there are.
    pub fn cpu_threads(self) -> Option<usize> {
        match self {
            // Phonon is small and computes a frame at a time, so more threads
            // cost more than they give: measured on a Ryzen 5800X (8 cores)
            // with the real model, the real-time factor was 0.136 with 4
            // threads, 0.174 with 8 and 0.177 with 1.
            Talker::Phonon => Some(4),
        }
    }
}

/// A voice's name as it is compared: in any case, with or without accents.
fn fold_name(name: &str) -> String {
    let category = CodePointMapData::<GeneralCategory>::new();
    DecomposingNormalizerBorrowed::new_nfd()
        .normalize(name)
        .chars()
        .filter(|&c| category.get(c) != GeneralCategory::NonspacingMark)
        .flat_map(char::to_lowercase)
        .collect()
}

/// Which of `names` a request's voice means: the same name, else the first
/// that is the same but for case and accents.
pub fn find_voice<'a>(names: impl Iterator<Item = &'a str> + Clone, name: &str) -> Option<&'a str> {
    let folded = fold_name(name);
    names
        .clone()
        .find(|v| *v == name)
        .or_else(|| names.clone().find(|v| fold_name(v) == folded))
}

/// The refusal of a voice that isn't among `names`.
pub fn unknown_voice<'a>(names: impl Iterator<Item = &'a str>, name: &str) -> String {
    let shown: String = name.chars().take(80).collect();
    format!(
        "voice {shown:?} not found; available voices: {}",
        names.collect::<Vec<_>>().join(", ")
    )
}
