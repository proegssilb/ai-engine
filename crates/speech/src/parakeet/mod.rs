//! Parakeet TDT from a Hugging Face model directory (`config.json`,
//! `tokenizer.json`, safetensors), as transformers computes it.
//!
//! Up to two minutes of audio go through the encoder at once. Longer audio goes
//! in windows of 100 s with 10 s of context on each side: the encoder sees the
//! context, the decoder reads only the middle, and its state and frame pointer
//! carry over, so there is nothing to merge and no word is cut.

// JOIN: remove once the family table calls this.
#![allow(dead_code)]

mod config;
mod decoder;
mod encoder;
mod features;
mod text;

#[cfg(test)]
mod tests;

use config::Config;
use decoder::{Decoder, State, Token};
use encoder::{Encoder, Source};
use features::{HOP, SAMPLE_RATE};
use text::Assembler;

// JOIN: these are the Whisper engine's, config's and model's today.
use crate::config::read_json;
use crate::engine::Memory;
use crate::error::{Error, Result, model_err};
use crate::languages::language_code;
use crate::weights::Weights;
use crate::{Options, Segment, Task, Timings, Transcript};
use candle_core::{DType, Device};
use std::path::Path;
use std::time::Instant;
use tokenizers::Tokenizer;

/// The languages parakeet-tdt-0.6b-v3 was trained on.
const LANGUAGES: [&str; 25] = [
    "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it", "lv", "lt", "mt",
    "pl", "pt", "ro", "sk", "sl", "es", "sv", "ru", "uk",
];
/// Mel frames whose subsampling is run at once.
const SLICE: usize = 1024;
/// The largest `tokenizer.json` read.
const MAX_TOKENIZER: u64 = 64 << 20;
/// As Whisper's: the mean square of a block at -70 dBFS RMS, and the block.
const SILENCE_MEAN_SQUARE: f64 = 1e-7;
const SILENCE_BLOCK: usize = SAMPLE_RATE / 2;

/// How long audio is cut up, in samples; each a whole number of encoder frames.
#[derive(Debug, Clone, Copy)]
struct Windows {
    /// Audio up to this long is one window.
    single: usize,
    /// What the decoder reads of each window of longer audio,
    core: usize,
    /// and what the encoder sees on each side of it.
    context: usize,
}

const WINDOWS: Windows = Windows {
    single: 120 * SAMPLE_RATE,
    core: 100 * SAMPLE_RATE,
    context: 10 * SAMPLE_RATE,
};

/// One run of the encoder: samples `start..end`, of whose encoder frames
/// (counted from the start of the recording) the decoder reads `from..to`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Window {
    start: usize,
    end: usize,
    from: usize,
    to: usize,
}

/// The windows of `samples` samples, at `frame` samples an encoder frame. The
/// frames they read follow on from each other and cover every one.
fn windows(samples: usize, frame: usize, w: Windows) -> Vec<Window> {
    // mel frames, then each of the encoder's halvings, rounding up
    let total = features::frames(samples).div_ceil(frame / HOP);
    if samples <= w.single {
        return vec![Window {
            start: 0,
            end: samples,
            from: 0,
            to: total,
        }];
    }
    let mut out = Vec::new();
    let mut at = 0;
    while at < samples {
        let next = at + w.core;
        out.push(Window {
            start: at.saturating_sub(w.context),
            end: samples.min(next + w.context),
            from: at / frame,
            to: total.min(next / frame),
        });
        at = next;
    }
    out
}

/// Whether there is nothing to hear: every half second at or below -70 dBFS.
// JOIN: the same check as Whisper's `is_silent`; to be shared.
fn is_silent(samples: &[f32]) -> bool {
    samples.chunks(SILENCE_BLOCK).all(|block| {
        let energy: f64 = block.iter().map(|&s| f64::from(s).powi(2)).sum();
        energy <= SILENCE_MEAN_SQUARE * block.len() as f64
    })
}

fn check(cancelled: &dyn Fn() -> bool) -> Result<()> {
    if cancelled() {
        Err(Error::Cancelled)
    } else {
        Ok(())
    }
}

fn configs(dir: &Path) -> Result<Config> {
    let Some(json) = read_json(&dir.join("config.json"))? else {
        return model_err("config.json is missing");
    };
    let config = Config::parse(&json)?;
    if let Some(processor) = read_json(&dir.join("processor_config.json"))? {
        config.check_processor(&processor)?;
    }
    Ok(config)
}

/// F32 on the CPU, F16 on a GPU.
fn compute_dtype(on_gpu: bool) -> DType {
    if on_gpu { DType::F16 } else { DType::F32 }
}

struct Model {
    encoder: Encoder,
    decoder: Decoder,
}

impl Model {
    fn build(s: &mut Source, config: &Config) -> Result<Model> {
        Ok(Model {
            encoder: Encoder::load(s, config)?,
            decoder: Decoder::load(s, config)?,
        })
    }
}

/// The bytes of the loaded weights, from the headers; fails on any missing or
/// misshapen tensor.
fn weights_bytes(config: &Config, weights: &Weights, dtype: DType) -> Result<u64> {
    let mut plan = Source::new(weights, &Device::Cpu, dtype, true);
    Model::build(&mut plan, config)?;
    Ok(plan.bytes)
}

/// An upper bound on the temporary and cached memory of one transcription,
/// from the sizes of the buffers that are live together.
fn working_bytes(c: &Config, dtype: DType) -> u64 {
    let size = dtype.size_in_bytes() as u64;
    let [d, inner, ffn, heads, channels, bins, factor] = [
        c.hidden,
        c.heads * c.head_dim,
        c.ffn,
        c.heads,
        c.channels,
        c.mel_bins,
        c.factor,
    ]
    .map(|v| v as u64);
    let samples = WINDOWS.single.max(WINDOWS.core + 2 * WINDOWS.context);
    let mel = features::frames(samples) as u64;
    let t = mel.div_ceil(factor);
    let positions = 2 * t - 1;

    // one slice through the subsampling: the first stage is the largest, held
    // as its input, padded, split into phases, and the nine-tap sum; the
    // gemm packs a copy of the first convolution's columns
    let slice = (SLICE as u64 + 2 * factor).min(mel);
    let stage = channels * (slice / 2 + 2) * (bins / 2 + 2);
    let subsampling = size * (6 * stage + 9 * (slice / 2) * (bins / 2)) + 2 * size * t * d;

    // attention: the positions' scores (before and after the shift), the
    // content's, both in F32, their sum, the softmax, and the weights
    let per_score = 6 * size + 4 * 4;
    let attention = per_score * heads * t * t + size * (positions * (d + inner) + 5 * t * inner);
    // the convolution module's and feed-forward's activations, and the layer
    // norms' F32 copies
    let states = size * t * (2 * ffn + 10 * d) + 4 * 3 * t * d;
    let layer = attention + states;

    // the features (the logs in F64, then on host and device); the positions;
    // the projected frames
    let caches = (8 + 4 + size) * mel * bins
        + (4 + size) * positions * d
        + 4 * t * (d + c.decoder_hidden as u64);
    let step = 4 * 8 * (c.vocab as u64 + 8 * c.decoder_hidden as u64);
    // as Whisper's: a GPU's pooled allocator keeps freed blocks, and the next
    // may not fit the holes
    let slack = if size < 4 {
        4 * heads * t * positions
    } else {
        0
    };
    subsampling.max(layer) + caches + step + slack
}

fn load_tokenizer(dir: &Path, config: &Config) -> Result<Tokenizer> {
    let path = dir.join("tokenizer.json");
    let fail = |e: &dyn std::fmt::Display| Error::Model(format!("tokenizer.json: {e}"));
    let len = std::fs::metadata(&path).map_err(|e| fail(&e))?.len();
    if len > MAX_TOKENIZER {
        return model_err("tokenizer.json is too large");
    }
    let tokenizer = Tokenizer::from_file(&path).map_err(|e| fail(&e))?;
    if tokenizer.get_vocab_size(true) > config.vocab {
        return model_err("tokenizer.json has more tokens than the model");
    }
    Ok(tokenizer)
}

/// A loaded Parakeet model. A transcription keeps its state to itself, so one
/// `Parakeet` can be shared between threads.
pub(crate) struct Parakeet {
    config: Config,
    model: Model,
    tokenizer: Tokenizer,
    /// Ids that are no text: the blank, padding and special tokens.
    skip: Vec<u32>,
    windows: Windows,
}

impl Parakeet {
    /// What `dir`'s model takes in RAM (F32) or, with `on_gpu`, on a GPU (an
    /// F16 encoder and an F32 decoder).
    pub fn memory(dir: &Path, on_gpu: bool) -> Result<Memory> {
        let config = configs(dir)?;
        let dtype = compute_dtype(on_gpu);
        Ok(Memory {
            weights_bytes: weights_bytes(&config, &Weights::open(dir)?, dtype)?,
            working_bytes: working_bytes(&config, dtype),
        })
    }

    pub fn load(dir: &Path, device: &Device) -> Result<Parakeet> {
        let config = configs(dir)?;
        let tokenizer = load_tokenizer(dir, &config)?;
        let weights = Weights::open(dir)?;
        let dtype = compute_dtype(!device.is_cpu());
        // fail on any missing or misshapen tensor before reading the first
        weights_bytes(&config, &weights, dtype)?;
        let model = Model::build(&mut Source::new(&weights, device, dtype, false), &config)?;
        let mut skip: Vec<u32> = tokenizer
            .get_added_tokens_decoder()
            .iter()
            .filter(|(_, token)| token.special)
            .map(|(&id, _)| id)
            .collect();
        skip.push(config.blank);
        skip.extend(config.pad);
        Ok(Parakeet {
            config,
            model,
            tokenizer,
            skip,
            windows: WINDOWS,
        })
    }

    /// The language asked for, as its code.
    fn language(options: &Options) -> Result<Option<&'static str>> {
        let Some(name) = &options.language else {
            return Ok(None);
        };
        language_code(name)
            .filter(|code| LANGUAGES.contains(code))
            .map(Some)
            .ok_or_else(|| Error::Request(format!("this model doesn't know language {name:?}")))
    }

    /// Whether this model can do what `options` ask, without any audio.
    pub fn check(&self, options: &Options) -> Result<()> {
        if options.task == Task::Translate {
            return Err(Error::Request("this model can't translate".into()));
        }
        if options.prompt.as_ref().is_some_and(|p| !p.is_empty()) {
            return Err(Error::Request("this model takes no prompt".into()));
        }
        if options.temperature.is_some_and(|t| t != 0.0) {
            return Err(Error::Request(
                "this model only decodes greedily: temperature must be 0".into(),
            ));
        }
        Self::language(options)?;
        Ok(())
    }

    /// Transcribes 16 kHz mono audio. `on_segment` sees each segment as soon
    /// as it is final; `cancelled` is asked between encoder layers and decoder
    /// steps.
    pub fn transcribe(
        &self,
        samples: &[f32],
        options: &Options,
        cancelled: &dyn Fn() -> bool,
        on_segment: &mut dyn FnMut(&Segment),
    ) -> Result<Transcript> {
        check(cancelled)?;
        if samples.iter().any(|s| !s.is_finite()) {
            return Err(Error::Request(
                "the audio has samples that are not numbers".into(),
            ));
        }
        self.check(options)?;
        let language = Self::language(options)?;
        let duration = samples.len() as f64 / SAMPLE_RATE as f64;
        let frame = self.config.factor * HOP;
        let mut timings = Timings::default();
        let mut text = Assembler::new(
            &self.tokenizer,
            &self.skip,
            frame as f64 / SAMPLE_RATE as f64,
            duration,
            options.word_times,
            on_segment,
        );
        let mut state: Option<State> = None;
        // one frame has no deviation to normalise by
        let windows = if features::frames(samples.len()) < 2 {
            Vec::new()
        } else {
            windows(samples.len(), frame, self.windows)
        };
        for window in windows {
            check(cancelled)?;
            let audio = &samples[window.start..window.end];
            let done = state.as_ref().is_some_and(|s| s.frame >= window.to);
            if done || features::frames(audio.len()) < 2 || is_silent(audio) {
                if let Some(s) = &mut state {
                    s.skip_to(window.to);
                }
                continue;
            }
            let state = match &mut state {
                Some(s) => s,
                None => state.insert(self.model.decoder.start()?),
            };
            // after silent windows the state is behind
            state.skip_to(window.from);

            let started = Instant::now();
            let mel = features::features(audio, self.config.mel_bins, cancelled)?;
            // JOIN: `Timings::features`.
            timings.mel += started.elapsed();

            let started = Instant::now();
            let projected = self.encode(&mel, cancelled)?;
            timings.encode += started.elapsed();

            let started = Instant::now();
            let seek = window.start / HOP;
            self.model.decoder.decode(
                &projected,
                (window.start / frame, window.to),
                state,
                cancelled,
                &mut |token: Token| {
                    text.push(token, seek);
                    Ok(())
                },
                &mut |_| {},
            )?;
            timings.decode += started.elapsed();
        }
        text.finish();
        let segments = std::mem::take(&mut text.segments);
        Ok(Transcript {
            // JOIN: `None` once it is an Option.
            language: language.unwrap_or("unknown"),
            duration,
            text: segments.iter().map(|s| s.text.as_str()).collect(),
            segments,
            timings,
            dropped_windows: Vec::new(),
        })
    }

    /// The projected encoder frames of one window's features.
    fn encode(&self, mel: &[f32], cancelled: &dyn Fn() -> bool) -> Result<candle_core::Tensor> {
        #[cfg(test)]
        tests::ENCODES.with(|n| n.set(n.get() + 1));
        let encoder = &self.model.encoder;
        let x = encoder.subsample(mel, self.config.mel_bins, SLICE, cancelled)?;
        let x = encoder.layers(x, cancelled, &mut |_| Ok(()))?;
        check(cancelled)?;
        self.model.decoder.project(&x)
    }
}
