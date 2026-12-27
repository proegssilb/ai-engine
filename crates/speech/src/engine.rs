//! The public [`Transcriber`], and the window loop's view of the network.

use crate::config::{Config, Generation, read_json};
use crate::decode::{Rng, Rules, sample};
use crate::error::{Error, Result, model_err};
use crate::languages::{language_code, language_name};
use crate::mel::{HOP, Mel, SAMPLE_RATE};
use crate::model::{KeyValue, Model, SelfCache, check, weights_bytes};
use crate::timing::{self, Timing};
use crate::tokenizer::Tokenizer;
use crate::transcribe::{self, Decoded, FALLBACK, Plan, Window};
use crate::weights::Weights;
use crate::{Options, Segment, Task, Timings, Transcript};
use candle_core::{DType, Device, Tensor};
use std::path::Path;
use std::time::Instant;

/// Seconds the first segment may start after the window does.
const MAX_INITIAL_TIMESTAMP: f64 = 1.0;
/// Seconds between two timestamp tokens.
const TIMESTAMP_STEP: f64 = 0.02;
/// The mean square of a window at -70 dBFS RMS: below it there is nothing to
/// hear.
const SILENCE_MEAN_SQUARE: f64 = 1e-7;
/// The samples judged at a time: half a second. The model is not run on a
/// window only if every such block of it is silent, as one mean over 30 s
/// would lose a short quiet word.
const SILENCE_BLOCK: usize = SAMPLE_RATE / 2;

/// Whether `window` of `samples` is digital silence or near it.
fn is_silent(samples: &[f32], window: Window) -> bool {
    let from = (window.seek * HOP).min(samples.len());
    let to = ((window.seek + window.size) * HOP).min(samples.len());
    samples[from..to].chunks(SILENCE_BLOCK).all(|block| {
        let energy: f64 = block.iter().map(|&s| f64::from(s).powi(2)).sum();
        energy <= SILENCE_MEAN_SQUARE * block.len() as f64
    })
}

/// What a model needs, for placement. Read from the configs and safetensors
/// headers alone.
#[derive(Debug, Clone, Copy)]
pub struct Memory {
    /// The loaded weights.
    pub weights_bytes: u64,
    /// The most one request adds while it runs, not counting a GPU's driver
    /// context, or for a transcription the spectrogram (400 bytes a second of
    /// audio for each mel bin).
    pub working_bytes: u64,
}

/// A loaded Whisper model. A transcription keeps its state to itself, so one
/// `Transcriber` can be shared between threads.
pub struct Transcriber {
    pub(crate) model: Model,
    tokenizer: Tokenizer,
    rules: RuleSet,
    alignment_heads: Vec<(usize, usize)>,
}

/// The model's suppressed tokens (a request adds nothing to these).
struct RuleSet {
    suppress: Vec<u32>,
    begin_suppress: Vec<u32>,
}

fn configs(dir: &Path) -> Result<(Config, Generation)> {
    let Some(config) = read_json(&dir.join("config.json"))? else {
        return model_err("config.json is missing");
    };
    let generation = read_json(&dir.join("generation_config.json"))?;
    let cfg = Config::parse(&config)?;
    let generation = Generation::parse(&config, generation.as_ref(), &cfg)?;
    Ok((cfg, generation))
}

/// The temperatures to decode at, in turn.
fn temperatures(asked: Option<f32>) -> Result<Vec<f32>> {
    match asked {
        Some(t) if t > 0.0 && t.is_finite() => Ok(vec![t]),
        Some(t) if t != 0.0 => Err(Error::Request("temperature must be 0 or more".into())),
        _ => Ok(FALLBACK.to_vec()),
    }
}

/// An upper bound on the temporary and cached memory of one transcription,
/// from the sizes of the buffers that are live together.
pub(crate) fn working_bytes(c: &Config, dtype: DType) -> u64 {
    let size = dtype.size_in_bytes() as u64;
    let [d, audio, text, vocab] = [c.d_model, c.audio_ctx, c.text_ctx, c.vocab].map(|v| v as u64);
    // per attention score: the F32 scores and their softmax, and in a
    // narrower type the weights cast from it while both are still held
    let score = if size < 4 { 2 * 4 + size } else { 2 * 4 };
    // the encoder's widest step: a layer's attention beside its queries,
    // keys, values and feed-forward
    let scores = c.encoder_heads as u64 * audio * audio;
    let states = size * audio * (8 * d + 2 * c.encoder_ffn as u64);
    let convolutions = size * 3 * d * 2 * audio * 2;
    let encoder = (score * scores + states).max(convolutions);
    // what stays while decoding: features and each layer's caches
    let caches = size * (audio * d + 2 * c.decoder_layers as u64 * d * (audio + text));
    // the prompt's pass, and a full forward with every layer's scores for
    // word times
    let prompt = score * c.decoder_heads as u64 * text * text.max(audio)
        + size * text * (8 * d + 2 * c.decoder_ffn as u64);
    let alignment = 4 * c.decoder_layers as u64 * c.decoder_heads as u64 * text * audio;
    // on a GPU the product and its transposed copy, then F32; on the CPU the
    // copy is F32 already
    let logits = 8 * vocab * text;
    // A GPU's pooled allocator (every type narrower than F32 is on one) keeps
    // freed blocks, and the next buffer may not fit the holes: allow one more
    // of the largest buffer, the encoder's F32 scores. The CUDA context is
    // not part of this; whoever places the model accounts for it.
    let slack = if size < 4 { 4 * scores } else { 0 };
    encoder.max(prompt + alignment + logits) + caches + slack
}

impl Transcriber {
    /// What `dir`'s model takes in RAM (F32) or, with `on_gpu`, on a GPU
    /// (F16). Fails as [`Transcriber::load`] would on a missing or misshapen
    /// tensor.
    pub fn memory(dir: &Path, on_gpu: bool) -> Result<Memory> {
        let (cfg, _) = configs(dir)?;
        let dtype = if on_gpu { DType::F16 } else { DType::F32 };
        let weights = Weights::open(dir)?;
        Ok(Memory {
            weights_bytes: weights_bytes(&cfg, &weights, dtype)?,
            working_bytes: working_bytes(&cfg, dtype),
        })
    }

    pub fn load(dir: &Path, device: &Device) -> Result<Transcriber> {
        let (cfg, generation) = configs(dir)?;
        let tokenizer = Tokenizer::load(dir, &cfg, &generation)?;
        let weights = Weights::open(dir)?;

        let ids = |list: &[i64]| -> Vec<u32> {
            list.iter()
                .filter_map(|&id| u32::try_from(id).ok())
                .filter(|&id| (id as usize) < cfg.vocab)
                .collect()
        };
        let mut suppress = match &generation.suppress_tokens {
            Some(list) => ids(list),
            None => tokenizer.non_speech_tokens()?,
        };
        let t = &tokenizer;
        let never = [
            t.transcribe,
            t.translate,
            Some(t.sot),
            t.sot_prev,
            t.sot_lm,
            t.no_speech,
        ];
        suppress.extend(never.into_iter().flatten());
        suppress.sort_unstable();
        suppress.dedup();
        // never a blank first
        let mut begin_suppress = tokenizer.encode(" ")?;
        begin_suppress.push(tokenizer.eot);
        if let Some(list) = &generation.begin_suppress_tokens {
            begin_suppress.extend(ids(list));
        }

        // by openai-whisper's default, every head of the decoder's last half
        let alignment_heads = generation.alignment_heads.unwrap_or_else(|| {
            (cfg.decoder_layers / 2..cfg.decoder_layers)
                .flat_map(|l| (0..cfg.decoder_heads).map(move |h| (l, h)))
                .collect()
        });
        Ok(Transcriber {
            model: Model::load(cfg, &weights, device)?,
            tokenizer,
            rules: RuleSet {
                suppress,
                begin_suppress,
            },
            alignment_heads,
        })
    }

    pub fn is_multilingual(&self) -> bool {
        !self.tokenizer.languages.is_empty()
    }

    /// `(code, English name)` of every language the model takes.
    pub fn languages(&self) -> Vec<(&'static str, &'static str)> {
        if !self.is_multilingual() {
            return vec![("en", "english")];
        }
        self.tokenizer
            .languages
            .iter()
            .filter_map(|&(code, _)| language_name(code).map(|name| (code, name)))
            .collect()
    }

    /// Every model aligns words: by the heads its generation config names,
    /// or those of the last half of the decoder.
    pub fn supports_word_times(&self) -> bool {
        true
    }

    /// The requested language, checked against the model; `None` to detect.
    fn language(&self, options: &Options) -> Result<Option<&'static str>> {
        let wanted = options
            .language
            .as_deref()
            .map(|name| {
                language_code(name)
                    .ok_or_else(|| Error::Request(format!("unknown language {name:?}")))
            })
            .transpose()?;
        if !self.is_multilingual() {
            if options.task == Task::Translate {
                return Err(Error::Request(
                    "this model is English-only and can't translate".into(),
                ));
            }
            return match wanted {
                None | Some("en") => Ok(Some("en")),
                Some(other) => Err(Error::Request(format!(
                    "this model is English-only and can't transcribe {other:?}"
                ))),
            };
        }
        if let Some(code) = wanted
            && !self.tokenizer.languages.iter().any(|(c, _)| *c == code)
        {
            return Err(Error::Request(format!(
                "this model has no token for language {code:?}"
            )));
        }
        Ok(wanted)
    }

    /// Whether this model can do what `options` ask, without any audio: the
    /// [`Error::Request`]s of [`Transcriber::transcribe`] that don't depend
    /// on the recording.
    pub fn check(&self, options: &Options) -> Result<()> {
        temperatures(options.temperature)?;
        self.language(options)?;
        self.prompt(options)?;
        Ok(())
    }

    /// The prompt's tokens.
    fn prompt(&self, options: &Options) -> Result<Vec<u32>> {
        let Some(p) = &options.prompt else {
            return Ok(Vec::new());
        };
        if self.tokenizer.sot_prev.is_none() {
            return Err(Error::Request("this model takes no prompt".into()));
        }
        let ids = self.tokenizer.encode(&format!(" {}", timing::strip(p)))?;
        if ids.iter().any(|&id| id >= self.tokenizer.eot) {
            return Err(Error::Request("the prompt holds a special token".into()));
        }
        Ok(ids)
    }

    /// The most likely language of the audio features.
    pub(crate) fn detect(
        &self,
        audio: &Tensor,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<&'static str> {
        let model = &self.model;
        let cross = model.cross(audio)?;
        let hidden = model.decode(
            &[self.tokenizer.sot],
            &mut SelfCache::default(),
            &cross,
            None,
            cancelled,
        )?;
        let logits = model.logits_at(&hidden, 0)?;
        let mut best = ("en", f32::NEG_INFINITY);
        for &(code, id) in &self.tokenizer.languages {
            if let Some(&v) = logits.get(id as usize)
                && v > best.1
            {
                best = (code, v);
            }
        }
        Ok(best.0)
    }

    /// Transcribes 16 kHz mono audio. `on_segment` sees each segment as its
    /// window is done; `cancelled` is asked between decoder steps and encoder
    /// layers.
    pub fn transcribe(
        &self,
        samples_16k: &[f32],
        opts: &Options,
        cancelled: &dyn Fn() -> bool,
        on_segment: &mut dyn FnMut(&Segment),
    ) -> Result<Transcript> {
        let temperatures = temperatures(opts.temperature)?;
        self.transcribe_at(samples_16k, opts, &temperatures, cancelled, on_segment)
    }

    pub(crate) fn transcribe_at(
        &self,
        samples: &[f32],
        opts: &Options,
        temperatures: &[f32],
        cancelled: &dyn Fn() -> bool,
        on_segment: &mut dyn FnMut(&Segment),
    ) -> Result<Transcript> {
        check(cancelled)?;
        if samples.iter().any(|s| !s.is_finite()) {
            return Err(Error::Request(
                "the audio has samples that are not numbers".into(),
            ));
        }
        let requested = self.language(opts)?;
        let initial_prompt = self.prompt(opts)?;
        let cfg = &self.model.cfg;
        let window_frames = 2 * cfg.audio_ctx;
        // a window of silence after the audio, to slice from
        let started = Instant::now();
        let mel = Mel::new(samples, window_frames * HOP, cfg.mel_bins, cancelled)?;
        let timings = Timings {
            mel: started.elapsed(),
            ..Timings::default()
        };
        let content_frames = mel.frames - window_frames;

        let mut run = Run {
            transcriber: self,
            samples,
            mel,
            window_frames,
            language: "en",
            task: opts.task,
            rng: Rng::new(opts.seed),
            encoded: None,
            timings,
            cancelled,
        };
        run.language = match requested {
            Some(code) => code,
            None => run.detect_language(content_frames)?,
        };
        let language = run.language;
        let duration = samples.len() as f64 / SAMPLE_RATE as f64;
        let plan = Plan {
            tokenizer: &self.tokenizer,
            content_frames,
            window_frames,
            temperatures,
            initial_prompt,
            word_times: opts.word_times,
            duration,
        };
        let out = transcribe::run(&plan, &mut run, cancelled, on_segment)?;
        Ok(Transcript {
            language,
            duration,
            text: out.text,
            segments: out.segments,
            timings: run.timings,
            dropped_windows: out.dropped_windows,
        })
    }

    /// The tokens that open a window: the start token and, for a
    /// multilingual model, the language and task.
    fn start_tokens(&self, language: &str, task: Task) -> Vec<u32> {
        let t = &self.tokenizer;
        let mut out = vec![t.sot];
        if self.is_multilingual() {
            out.extend(
                t.languages
                    .iter()
                    .find(|(c, _)| *c == language)
                    .map(|l| l.1),
            );
            out.extend(match task {
                Task::Transcribe => t.transcribe,
                Task::Translate => t.translate,
            });
        }
        out
    }
}

/// One transcription.
struct Run<'a> {
    transcriber: &'a Transcriber,
    samples: &'a [f32],
    mel: Mel,
    window_frames: usize,
    language: &'static str,
    task: Task,
    rng: Rng,
    /// The last window encoded: fallback and word times use it again.
    encoded: Option<(Window, Tensor)>,
    timings: Timings,
    cancelled: &'a dyn Fn() -> bool,
}

impl Run<'_> {
    fn encode(&mut self, window: Window) -> Result<Tensor> {
        let started = Instant::now();
        let mel = self
            .mel
            .window(window.seek, window.size, self.window_frames);
        let audio = self.transcriber.model.encode(mel, self.cancelled)?;
        self.transcriber.model.device.synchronize()?;
        self.timings.encode += started.elapsed();
        Ok(audio)
    }

    /// The language of the first window that is not silent; `"en"`, without
    /// running the model, when there is none.
    fn detect_language(&mut self, content_frames: usize) -> Result<&'static str> {
        let size = self.window_frames;
        let Some(seek) = (0..content_frames).step_by(size).find(|&seek| {
            let size = size.min(content_frames - seek);
            !is_silent(self.samples, Window { seek, size })
        }) else {
            return Ok("en");
        };
        // the same encoding the window is then decoded from, so a short clip is
        // encoded once. (openai-whisper pads a shorter window with silence
        // here and with zeros to decode it, and so encodes it twice.)
        let size = size.min(content_frames - seek);
        let audio = self.audio(Window { seek, size })?;
        let started = Instant::now();
        let language = self.transcriber.detect(&audio, self.cancelled)?;
        self.timings.decode += started.elapsed();
        Ok(language)
    }

    fn audio(&mut self, window: Window) -> Result<Tensor> {
        if let Some((w, audio)) = &self.encoded
            && *w == window
        {
            return Ok(audio.clone());
        }
        self.encoded = None;
        let audio = self.encode(window)?;
        self.encoded = Some((window, audio.clone()));
        Ok(audio)
    }
}

impl transcribe::Engine for Run<'_> {
    fn silent(&self, window: Window) -> bool {
        is_silent(self.samples, window)
    }

    fn decode(&mut self, window: Window, temperature: f32, prompt: &[u32]) -> Result<Decoded> {
        let audio = self.audio(window)?;
        let started = Instant::now();
        let t = self.transcriber;
        let (model, tokenizer) = (&t.model, &t.tokenizer);
        let cross: Vec<KeyValue> = model.cross(&audio)?;
        let n_ctx = model.cfg.text_ctx;

        let mut initial = Vec::new();
        if let Some(sot_prev) = tokenizer.sot_prev
            && !prompt.is_empty()
        {
            initial.push(sot_prev);
            initial.extend_from_slice(&prompt[prompt.len().saturating_sub(n_ctx / 2 - 1)..]);
        }
        let sot_index = initial.len();
        initial.extend(t.start_tokens(self.language, self.task));
        if initial.len() >= n_ctx {
            return model_err("the decoder's context is too small for the prompt");
        }

        let rules = Rules {
            eot: tokenizer.eot,
            no_timestamps: tokenizer.no_timestamps,
            timestamp_begin: tokenizer.timestamp_begin,
            suppress: t.rules.suppress.clone(),
            begin_suppress: t.rules.begin_suppress.clone(),
            max_initial_timestamp: Some((MAX_INITIAL_TIMESTAMP / TIMESTAMP_STEP).round() as u32),
        };
        let mut cache = SelfCache::default();
        let mut no_speech_prob = f32::NAN;
        let cancelled = self.cancelled;
        // the context takes `n_ctx - initial` sampled tokens
        let sampled = sample(
            &rules,
            temperature,
            &mut self.rng,
            n_ctx / 2,
            n_ctx - initial.len(),
            |previous| {
                check(cancelled)?;
                let hidden = match previous {
                    Some(token) => model.decode(&[token], &mut cache, &cross, None, cancelled)?,
                    None => model.decode(&initial, &mut cache, &cross, None, cancelled)?,
                };
                if previous.is_none()
                    && let Some(id) = tokenizer.no_speech
                {
                    let at_sot = model.logits_at(&hidden, sot_index)?;
                    no_speech_prob = crate::decode::log_softmax(&at_sot)
                        .get(id as usize)
                        .map_or(f32::NAN, |v| v.exp());
                }
                let last = if previous.is_none() {
                    initial.len() - 1
                } else {
                    0
                };
                debug_assert!(cache.len() <= n_ctx);
                model.logits_at(&hidden, last)
            },
        )?;
        self.timings.decode += started.elapsed();
        Ok(Decoded {
            tokens: sampled.tokens,
            avg_logprob: sampled.avg_logprob,
            no_speech_prob,
        })
    }

    fn align(&mut self, window: Window, text_tokens: &[u32]) -> Result<Vec<Timing>> {
        let audio = self.audio(window)?;
        let started = Instant::now();
        let t = self.transcriber;
        let (model, tokenizer) = (&t.model, &t.tokenizer);
        let mut tokens = t.start_tokens(self.language, self.task);
        let start = tokens.len();
        tokens.push(tokenizer.no_timestamps);
        tokens.extend_from_slice(text_tokens);
        tokens.push(tokenizer.eot);
        let frames = window.size / 2;
        if frames == 0 || tokens.len() > model.cfg.text_ctx {
            return Ok(Vec::new());
        }

        let cross = model.cross(&audio)?;
        let mut scores = Vec::new();
        let hidden = model.decode(
            &tokens,
            &mut SelfCache::default(),
            &cross,
            Some(&mut scores),
            self.cancelled,
        )?;

        check(self.cancelled)?;
        let rows = text_tokens.len() + 1;
        let logits = model
            .logits(&hidden.narrow(0, start, text_tokens.len())?)?
            .to_vec2::<f32>()?;
        let probabilities: Vec<f32> = logits
            .iter()
            .zip(text_tokens)
            .map(|(row, &token)| {
                let text = &row[..(tokenizer.eot as usize).min(row.len())];
                crate::decode::log_softmax(text)
                    .get(token as usize)
                    .map_or(0.0, |v| v.exp())
            })
            .collect();

        let all_rows = tokens.len();
        // copied to the host one at a time: all of them together can be
        // hundreds of megabytes
        let heads = t.alignment_heads.iter().map(|&(layer, head)| {
            let Some(s) = scores.get(layer) else {
                return model_err("alignment head outside the decoder");
            };
            Ok(s.get(0)?.get(head)?.flatten_all()?.to_vec1::<f32>()?)
        });
        // normalised over every token; DTW then takes the rows from
        // <|notimestamps|> to the last text token
        let matrix = timing::attention_matrix(heads, all_rows, model.cfg.audio_ctx, frames)?;
        let matrix = &matrix[start * frames..(start + rows) * frames];
        let words = timing::align_words(
            tokenizer,
            self.language,
            text_tokens,
            matrix,
            frames,
            &probabilities,
        );
        self.timings.align += started.elapsed();
        Ok(words)
    }
}

#[cfg(test)]
impl Transcriber {
    pub(crate) fn parts(&self) -> (&Model, &Tokenizer) {
        (&self.model, &self.tokenizer)
    }
}

#[cfg(test)]
mod silence_tests {
    use super::*;

    #[test]
    fn a_short_quiet_word_is_not_silence() {
        let window = Window {
            seek: 0,
            size: 3000,
        };
        let mut samples = vec![0.0f32; 30 * SAMPLE_RATE];
        assert!(is_silent(&samples, window));
        // half a second at -55 dBFS: under -70 dBFS as a mean over 30 s
        samples[SAMPLE_RATE..][..SILENCE_BLOCK].fill(0.00178);
        assert!(!is_silent(&samples, window));
        // and across two blocks
        samples.fill(0.0);
        samples[SAMPLE_RATE + SILENCE_BLOCK / 2..][..SILENCE_BLOCK].fill(0.00178);
        assert!(!is_silent(&samples, window));
    }
}
