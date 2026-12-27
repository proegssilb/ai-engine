//! Text to speech: Gradium Phonon (`gradium_phonon_tts`) from its Hugging Face
//! model directory (`config.json`, `generation_config.json`, `tokenizer.json`,
//! `model.safetensors`, `default-voice.safetensors` and `voices/`), on candle,
//! in F32.
//!
//! The behaviour follows Ollama's `mlxrunner/model/phonon` (MIT, Copyright (c)
//! Ollama; the notice is in `text/mod.rs`) and transformers'
//! `GradiumPhononTTSForConditionalGeneration`: the text is normalised and cut
//! into groups of sentences; each group is generated on its own, one latent
//! frame at a time, from the voice's prompt and the group's tokens, until
//! [`Config::eos_threshold`](config) is passed and a short tail after it, or a
//! frame budget by the text's length runs out. Audio is handed out after the
//! first frame, then every eight.
//!
//! As the publisher's runtime (`ptts`) does, and Ollama does not, the first
//! 20 ms of each group's audio are faded in, over the click a decoder that
//! starts from nothing makes there.

mod config;
mod flow;
mod layers;
mod mimi;
mod text;

#[cfg(test)]
mod tests;

use crate::decode::Rng;
use crate::engine::Memory;
use crate::error::{Error, Result, model_err};
use crate::weights::Weights;
use candle_core::{DType, Device, Tensor};
use config::Config;
use flow::Flow;
use layers::{Source, Transformer, check};
use mimi::Mimi;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};
use text::{Unigram, fold_name, prepare};

/// The voice in `default-voice.safetensors`.
pub const DEFAULT_VOICE: &str = "default";
/// The longest voice prompt taken (two minutes at 12.5 frames a second).
const MAX_VOICE_FRAMES: usize = 1500;
const MAX_VOICES: usize = 4096;
/// The longest text taken, in characters.
pub const MAX_INPUT_CHARS: usize = 16_384;
const FADE_IN_SECONDS: f64 = 0.02;
/// The most audio one request may ask for, by the length caps of its groups
/// of sentences. Reading digits and symbols out makes a short text long; this
/// bounds what one request's audio takes (86 MB as samples at 24 kHz).
pub const MAX_AUDIO_SECONDS: usize = 15 * 60;

/// How to speak a text.
#[derive(Debug, Clone, Default)]
pub struct SpeakOptions {
    /// One of [`Speaker::voices`], in any case, with or without accents;
    /// `"default"` when `None` or empty.
    pub voice: Option<String>,
    /// Seeds the sampling; the same request and seed give the same audio.
    pub seed: u64,
}

/// Where a request's time went.
#[derive(Debug, Clone, Copy, Default)]
pub struct SpeakTimings {
    /// Running the voice's prompt through the model: its first use only.
    pub voice: Duration,
    /// The text's tokens through the model.
    pub prompt: Duration,
    /// Every frame's latent.
    pub generate: Duration,
    /// Latents to samples.
    pub decode: Duration,
}

/// What a request made.
#[derive(Debug, Clone, Copy, Default)]
pub struct Spoken {
    /// Samples handed to `on_audio`.
    pub samples: usize,
    /// Text tokens, over every group of sentences.
    pub input_tokens: usize,
    /// Latent frames that were decoded.
    pub frames: usize,
    /// The groups of sentences the text was cut into.
    pub chunks: usize,
    /// Groups stopped by their frame budget before the model signalled their
    /// end: their audio may be cut off, or run on.
    pub capped: usize,
    pub timings: SpeakTimings,
}

/// Each layer's keys and values.
type Snapshot = Vec<(Tensor, Tensor)>;

struct Voice {
    name: String,
    path: PathBuf,
    frames: usize,
    /// The flow model's keys and values for the prompt, made at first use.
    prefill: Mutex<Option<Arc<Snapshot>>>,
}

/// A loaded Phonon model. A request keeps its state to itself, so one
/// `Speaker` can be shared between threads.
pub struct Speaker {
    cfg: Config,
    device: Device,
    tokenizer: Unigram,
    flow: Flow,
    mimi: Mimi,
    /// Sorted by name.
    voices: Vec<Voice>,
    speaker_dim: usize,
}

/// The files of a model directory's voices, sorted by name, with the frames
/// each holds. Checks their headers only.
fn voice_files(dir: &Path, speaker_dim: usize) -> Result<Vec<Voice>> {
    let mut files = vec![(
        DEFAULT_VOICE.to_string(),
        dir.join("default-voice.safetensors"),
    )];
    match std::fs::read_dir(dir.join("voices")) {
        Ok(entries) => {
            for entry in entries {
                let entry = entry.map_err(|e| Error::Model(format!("voices: {e}")))?;
                let file = entry.file_name();
                let Some(name) = file.to_str().and_then(|f| f.strip_suffix(".safetensors")) else {
                    continue;
                };
                if name.is_empty() || name.starts_with('.') || entry.path().is_dir() {
                    continue;
                }
                if name == DEFAULT_VOICE {
                    return model_err("voices/default.safetensors: the name is taken");
                }
                files.push((name.to_string(), entry.path()));
                if files.len() > MAX_VOICES {
                    return model_err("too many voices");
                }
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return model_err(format!("voices: {e}")),
    }
    files.sort();
    files
        .into_iter()
        .map(|(name, path)| {
            let bad = |what: &str| Error::Model(format!("voice {name:?}: {what}"));
            let weights = Weights::open_file(&path).map_err(|e| bad(&e.to_string()))?;
            let frames = match weights.shape("speaker_wavs") {
                Some(&[1, width, frames]) if width == speaker_dim && weights.len() == 1 => frames,
                _ => {
                    return Err(bad(&format!(
                        "it must hold only speaker_wavs [1, {speaker_dim}, frames]"
                    )));
                }
            };
            if frames == 0 || frames > MAX_VOICE_FRAMES {
                return Err(bad(&format!("{frames} frames is out of range")));
            }
            Ok(Voice {
                name,
                path,
                frames,
                prefill: Mutex::new(None),
            })
        })
        .collect()
}

/// The names [`Speaker::voices`] of the model in `dir` would have, from the
/// configs and safetensors headers alone.
pub fn voice_names(dir: &Path) -> Result<Vec<String>> {
    let speaker_dim = Flow::speaker_dim(&Weights::open(dir)?)?;
    Ok(voice_files(dir, speaker_dim)?
        .into_iter()
        .map(|v| v.name)
        .collect())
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

fn tokenizer(dir: &Path, cfg: &Config) -> Result<Unigram> {
    let Some(json) = crate::config::read_json(&dir.join("tokenizer.json"))? else {
        return model_err("tokenizer.json is missing");
    };
    let tokenizer =
        Unigram::parse(&json).map_err(|e| Error::Model(format!("tokenizer.json: {e}")))?;
    if tokenizer.len() > cfg.text_rows {
        return model_err("tokenizer.json has more tokens than the model embeds");
    }
    Ok(tokenizer)
}

/// Both networks, and the bytes their weights take.
fn networks(
    cfg: &Config,
    weights: &Weights,
    device: &Device,
    plan: bool,
) -> Result<(Flow, Mimi, u64)> {
    let mut source = Source {
        weights,
        device,
        plan,
        bytes: 0,
    };
    let flow = Flow::load(&mut source, cfg)?;
    let mimi = Mimi::load(&mut source, cfg)?;
    Ok((flow, mimi, source.bytes))
}

/// The frames a group of `tokens` may take.
fn frame_budget(tokens: usize, frame_rate: f64) -> usize {
    ((tokens as f64 / 3.0 + 2.0) * frame_rate).ceil() as usize
}

/// Standard normal values (Box-Muller).
fn normal(rng: &mut Rng, n: usize, std: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(n + 1);
    while out.len() < n {
        let radius = (-2.0 * (1.0 - rng.uniform()).ln()).sqrt();
        let (sin, cos) = (std::f64::consts::TAU * rng.uniform()).sin_cos();
        out.push((radius * cos) as f32 * std);
        out.push((radius * sin) as f32 * std);
    }
    out.truncate(n);
    out
}

impl Speaker {
    /// What `dir`'s model takes in RAM or on a GPU (F32 either way). The
    /// weights include every voice's prefilled prompt, which is kept once
    /// made. Fails as [`Speaker::load`] would on a missing or misshapen
    /// tensor or voice.
    pub fn memory(dir: &Path, on_gpu: bool) -> Result<Memory> {
        let _ = on_gpu;
        let cfg = Config::load(dir)?;
        let weights = Weights::open(dir)?;
        let speaker_dim = Flow::speaker_dim(&weights)?;
        let voices = voice_files(dir, speaker_dim)?;
        let (_, _, bytes) = networks(&cfg, &weights, &Device::Cpu, true)?;
        let prefills: u64 = voices
            .iter()
            .map(|v| Transformer::cache_bytes(&cfg.flow, v.frames))
            .sum();

        let longest = voices.iter().map(|v| v.frames).max().unwrap_or(0);
        let tokens = text::MAX_TOKENS;
        let capacity = longest + tokens + frame_budget(tokens, cfg.frame_rate);
        let m = &cfg.mimi;
        let group = mimi::MAX_FRAMES * m.upsample;
        let samples =
            (mimi::MAX_FRAMES as f64 * f64::from(cfg.sample_rate) / cfg.frame_rate) as u64;
        // the two caches; the voice prompt's attention scores; and the
        // decoder's activations, all F32
        let caches = Transformer::cache_bytes(&cfg.flow, capacity)
            + Transformer::cache_bytes(&m.transformer, Mimi::capacity(m.context, m.upsample));
        let longest = longest.max(tokens) as u64;
        let prompt = 4 * cfg.flow.heads as u64 * longest * longest
            + 4 * longest * (8 * cfg.flow.d_model + 2 * cfg.flow.ffn) as u64;
        let decoder = 4 * m.transformer.heads as u64 * group as u64 * (m.context + group) as u64
            + 4 * group as u64 * (8 * m.transformer.d_model + 2 * m.transformer.ffn) as u64
            + 4 * 16 * samples * m.n_filters as u64;
        Ok(Memory {
            weights_bytes: bytes + prefills,
            working_bytes: caches + prompt.max(decoder),
        })
    }

    pub fn load(dir: &Path, device: &Device) -> Result<Speaker> {
        let cfg = Config::load(dir)?;
        let tokenizer = tokenizer(dir, &cfg)?;
        let weights = Weights::open(dir)?;
        let speaker_dim = Flow::speaker_dim(&weights)?;
        let voices = voice_files(dir, speaker_dim)?;
        let (flow, mimi, _) = networks(&cfg, &weights, device, false)?;
        let speaker = Speaker {
            cfg,
            device: device.clone(),
            tokenizer,
            flow,
            mimi,
            voices,
            speaker_dim,
        };
        // the voice most requests use, and a check that prefilling works
        speaker.prefill(speaker.voice(None)?, &|| false)?;
        Ok(speaker)
    }

    pub fn sample_rate(&self) -> u32 {
        self.cfg.sample_rate
    }

    /// The voices' names, sorted.
    pub fn voices(&self) -> Vec<&str> {
        self.voices.iter().map(|v| v.name.as_str()).collect()
    }

    pub fn default_voice(&self) -> &str {
        DEFAULT_VOICE
    }

    fn voice(&self, name: Option<&str>) -> Result<&Voice> {
        let name = name.filter(|n| !n.is_empty()).unwrap_or(DEFAULT_VOICE);
        let names = self.voices.iter().map(|v| v.name.as_str());
        let found = find_voice(names.clone(), name);
        found
            .and_then(|found| self.voices.iter().find(|v| v.name == found))
            .ok_or_else(|| Error::Request(unknown_voice(names, name)))
    }

    /// The voice and the groups of sentences of a request.
    fn request(&self, text: &str, options: &SpeakOptions) -> Result<(&Voice, Vec<String>)> {
        let voice = self.voice(options.voice.as_deref())?;
        if text.chars().nth(MAX_INPUT_CHARS).is_some() {
            return Err(Error::Request(format!(
                "the text is longer than {MAX_INPUT_CHARS} characters"
            )));
        }
        let chunks = self
            .tokenizer
            .chunks(text)
            .ok_or_else(|| Error::Request("the input has no text to speak".into()))?;
        let rate = self.cfg.frame_rate;
        let frames = chunks
            .iter()
            .filter_map(|chunk| prepare(chunk))
            .map(|(prepared, _)| frame_budget(self.tokenizer.encode(&prepared).len(), rate))
            .fold(0usize, usize::saturating_add);
        if frames as f64 > MAX_AUDIO_SECONDS as f64 * rate {
            return Err(Error::Request(format!(
                "the text, as it is read out, could take more than {} minutes of audio: \
                 send it in parts",
                MAX_AUDIO_SECONDS / 60
            )));
        }
        Ok((voice, chunks))
    }

    /// The [`Error::Request`]s [`Speaker::speak`] would give, without running
    /// the model.
    pub fn check(&self, text: &str, options: &SpeakOptions) -> Result<()> {
        self.request(text, options).map(|_| ())
    }

    fn prefill(&self, voice: &Voice, cancelled: &dyn Fn() -> bool) -> Result<Arc<Snapshot>> {
        // held while it is made, so that it is made once
        let mut slot = voice.prefill.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(made) = &*slot {
            return Ok(made.clone());
        }
        let weights = Weights::open_file(&voice.path)?;
        let wavs = weights.load(
            "speaker_wavs",
            &[1, self.speaker_dim, voice.frames],
            DType::F32,
            &self.device,
        )?;
        let prompt = self.flow.voice_prompt(&wavs)?;
        let transformer = &self.flow.transformer;
        let mut cache = transformer.cache(voice.frames, &self.device)?;
        transformer.forward(&prompt, &mut cache, cancelled)?;
        let made = Arc::new(cache.snapshot()?);
        *slot = Some(made.clone());
        Ok(made)
    }

    /// Speaks `text`, handing out mono samples at [`Speaker::sample_rate`] as
    /// they are made. `cancelled` is asked between layers and frames.
    pub fn speak(
        &self,
        text: &str,
        options: &SpeakOptions,
        cancelled: &dyn Fn() -> bool,
        on_audio: &mut dyn FnMut(&[f32]),
    ) -> Result<Spoken> {
        check(cancelled)?;
        let (voice, chunks) = self.request(text, options)?;
        let mut out = Spoken::default();
        let started = Instant::now();
        let prefill = self.prefill(voice, cancelled)?;
        out.timings.voice = started.elapsed();

        let latent = self.cfg.latent;
        let std = self.cfg.temperature.sqrt();
        let mut rng = Rng::new(options.seed);
        let fade = (FADE_IN_SECONDS * f64::from(self.cfg.sample_rate)) as usize;
        let transformer = &self.flow.transformer;
        for chunk in chunks {
            let Some((prepared, tail)) = prepare(&chunk) else {
                continue;
            };
            let tokens = self.tokenizer.encode(&prepared);
            if tokens.is_empty() {
                continue;
            }
            out.chunks += 1;
            out.input_tokens += tokens.len();
            let budget = frame_budget(tokens.len(), self.cfg.frame_rate);

            let started = Instant::now();
            let capacity = voice.frames + tokens.len() + budget;
            let mut cache = transformer.cache_from(&prefill, capacity, &self.device)?;
            let ids = Tensor::from_slice(&tokens, tokens.len(), &self.device)?;
            let embedded = self.flow.text.index_select(&ids, 0)?;
            transformer.forward(&embedded, &mut cache, cancelled)?;
            debug_assert_eq!(cache.pos(), voice.frames + tokens.len());
            self.device.synchronize()?;
            out.timings.prompt += started.elapsed();

            let mut decoder = self.mimi.state(&self.device)?;
            let mut previous = self.flow.bos.clone();
            let (mut stop, mut made, mut ended) = (budget, 0, false);
            let mut faded = 0;
            let mut group = 1;
            while made < stop {
                let started = Instant::now();
                let mut latents = Vec::with_capacity(group);
                while latents.len() < group && made < stop {
                    check(cancelled)?;
                    let x = self.flow.audio_input(&previous)?;
                    let state = transformer.forward(&x, &mut cache, cancelled)?;
                    let noise = normal(&mut rng, latent, std);
                    let noise = Tensor::from_vec(noise, (1, latent), &self.device)?;
                    let (eos, next) = self.flow.output(&state, &noise)?;
                    latents.push(next.clone());
                    previous = next;
                    made += 1;
                    if !ended && eos > self.cfg.eos_threshold {
                        ended = true;
                        stop = stop.min(made + tail);
                    }
                }
                out.timings.generate += started.elapsed();

                let started = Instant::now();
                let latents = Tensor::cat(&latents, 0)?;
                let frames = latents.dim(0)?;
                let latents = latents
                    .broadcast_mul(&self.flow.std)?
                    .broadcast_add(&self.flow.mean)?;
                let mut samples = self.mimi.decode(&latents, &mut decoder, cancelled)?;
                out.timings.decode += started.elapsed();
                if samples.iter().any(|s| !s.is_finite()) {
                    return model_err("the model produced samples that are not numbers");
                }
                for s in samples.iter_mut().take(fade - faded) {
                    let t = faded as f32 / fade as f32;
                    *s *= 0.5 - 0.5 * (std::f32::consts::PI * t).cos();
                    faded += 1;
                }
                out.frames += frames;
                out.samples += samples.len();
                check(cancelled)?;
                on_audio(&samples);
                group = mimi::MAX_FRAMES;
            }
            out.capped += usize::from(!ended);
        }
        Ok(out)
    }
}
