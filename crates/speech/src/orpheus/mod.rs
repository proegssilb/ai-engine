//! Text to speech: Orpheus, a Llama model (GGUF) that writes audio tokens,
//! which the SNAC 24 kHz codec ([`codec`]) turns into samples.
//!
//! The GGUF runs on the chat engine (`aie-candle`'s batcher). The prompt, the
//! sampling and the token-to-code rule are those of the publisher's package
//! (PyPI `orpheus-speech`). Unlike it, the first and last frames are handed
//! out too, and every window holds all the frames its samples depend on, so
//! the stream is what decoding everything at once gives. SNAC's noise is
//! seeded by the request and fixed to its position in the stream.

mod codec;
mod frames;
mod pickle;
mod text;

#[cfg(test)]
mod tests;

use crate::error::{Error, Result, check, model_err};
use crate::talk::{
    Files, MAX_AUDIO_SECONDS, MAX_INPUT_CHARS, SpeakOptions, Spoken, TextToSpeech, Voices,
    find_voice, unknown_voice,
};
use crate::weights::Memory;
use aie_backend::{Engine, Generation, PenaltyScope, Request, Sampling, Stop, Token};
use aie_candle::{Allocated, BatchOptions, LoadOptions, Place, Placement};
use candle_core::Device;
use codec::{Codec, SAMPLE_RATE, derive_seed};
use frames::{CUSTOM, Frames, GROUP, SLOTS, window};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

/// The English model's voices; the first is the default.
const VOICES: [&str; 8] = ["tara", "leah", "jess", "leo", "dan", "mia", "zac", "zoe"];

const BOS: Token = 128_000;
/// `<custom_token_3>`, before the text.
const PROMPT_START: Token = CUSTOM as Token + 3;
/// `<|eot_id|>`, `<custom_token_4>`, `<custom_token_5>`, `<custom_token_1>`.
const PROMPT_END: [Token; 4] = [128_009, 128_260, 128_261, 128_257];
/// `<custom_token_2>` ends the speech; 49158 is the package's stop token.
const END_OF_SPEECH: [Token; 2] = [CUSTOM as Token + 2, 49_158];

const CONTEXT: u32 = 4096;
/// How many requests run at once. One: on a V100, two at once each took 1.27 s
/// of computing for a second of audio (one alone 0.78), so both listeners
/// would hear gaps.
const BATCH: usize = 1;
/// KV cache for all requests: each may take a whole context.
const KV_TOKENS: usize = BATCH * CONTEXT as usize;
/// Prompts are short: a step of this size needs less scratch memory.
const STEP_TOKENS: usize = 256;
/// The most tokens a part may take (about 25 s).
const PART_TOKENS: usize = 2048;

fn sampling(seed: u64) -> Sampling {
    Sampling {
        temperature: 0.6,
        top_k: 0,
        top_p: 0.8,
        min_p: 0.0,
        seed: seed as u32,
        repetition_penalty: 1.3,
        repetition_scope: PenaltyScope::All,
        ..Sampling::default()
    }
}

/// The token cap of a part that weighs `chars` ([`text::spoken`]): speech runs
/// at about 15 a second, so this is half as long again, and 5 s.
fn token_cap(chars: usize) -> usize {
    let seconds = chars as f64 / 10.0 + 5.0;
    let frames = (seconds * f64::from(SAMPLE_RATE) / 2048.0).ceil() as usize;
    (frames * SLOTS).min(PART_TOKENS)
}

/// Text as tokens, none of them special.
type Tokenize = Box<dyn Fn(&str) -> Result<Vec<Token>> + Send + Sync>;

struct Part {
    prompt: Vec<Token>,
    text_tokens: usize,
    max_tokens: usize,
}

enum Message {
    Token(Token),
    End,
    Done(aie_backend::Result<Generation>),
}

/// The engine's request, which doesn't outlive this.
struct Running {
    cancel: Arc<AtomicBool>,
    messages: Receiver<Message>,
    done: bool,
}

impl Drop for Running {
    /// Stops the request and waits until the engine has let go of it.
    fn drop(&mut self) {
        if self.done {
            return;
        }
        self.cancel.store(true, Ordering::SeqCst);
        while let Ok(message) = self.messages.recv() {
            if matches!(message, Message::Done(_)) {
                break;
            }
        }
    }
}

fn engine_error(e: aie_backend::Error) -> Error {
    Error::Backend(candle_core::Error::Msg(e.0))
}

pub(crate) struct Orpheus {
    engine: Arc<dyn Engine>,
    tokenize: Tokenize,
    codec: Codec,
    held: Option<Memory>,
}

fn codec_dir<'a>(files: Files<'a>) -> Result<&'a Path> {
    files.codec.map_or_else(
        || {
            model_err(
                "this model has no SNAC codec: add one with \
                 `ai-engine pull MODEL --codec REPO`",
            )
        },
        Ok,
    )
}

/// The voices of the family.
pub(crate) fn voices() -> Voices {
    Voices {
        names: VOICES.iter().map(|v| v.to_string()).collect(),
        default: VOICES[0].to_string(),
    }
}

/// The GGUF's header, checked to have Orpheus's tokens.
fn header(model: &Path) -> Result<(Vec<aie_gguf::Shard>, aie_candle::Config, u32)> {
    let shards =
        aie_gguf::open_shards(model, true).or_else(|e| model_err(format!("the GGUF: {e}")))?;
    let Some(header) = shards.first().map(|s| &s.gguf) else {
        return model_err("the GGUF has no files");
    };
    aie_gguf::orpheus_layout(header)
        .or_else(|why| model_err(format!("not an Orpheus model: {why}")))?;
    let config = aie_candle::Config::from_gguf(header).or_else(model_err)?;
    let context = header
        .arch_u64("context_length")
        .filter(|&n| n > 0)
        .map_or(CONTEXT, |n| {
            CONTEXT.min(u32::try_from(n).unwrap_or(CONTEXT))
        });
    Ok((shards, config, context))
}

/// What the placed weights, the KV pool and the codec hold.
fn held(allocated: &Allocated, on_gpu: bool, codec: u64, working: u64) -> Memory {
    let ram = match on_gpu {
        true => allocated.weights.get(&Place::Cpu).copied().unwrap_or(0),
        false => 0,
    };
    Memory {
        weights_bytes: allocated.total_weights() - ram + codec,
        context_bytes: allocated.kv_pool_bytes(KV_TOKENS as u64).values().sum(),
        ram_bytes: ram,
        working_bytes: working,
    }
}

/// The most a full batch adds while it runs.
fn working_bytes(
    config: &aie_candle::Config,
    shards: &[aie_gguf::Shard],
    context: u32,
    window: u64,
) -> u64 {
    let context = u64::from(context);
    let scratch = aie_candle::scratch_bytes(config, context, STEP_TOKENS, false).max(
        aie_candle::decode_scratch_bytes(config, context, KV_TOKENS as u64, BATCH as u64, false),
    );
    let vocab = shards
        .iter()
        .find_map(|s| s.gguf.tensor("token_embd.weight"))
        .and_then(|t| t.dims.get(1).copied())
        .unwrap_or(0);
    let logits = BATCH as u64 * vocab * 4;
    scratch + logits + BATCH as u64 * window
}

impl Orpheus {
    /// The weights as the engine places them and its KV pool, the codec's
    /// weights; and what both requests of a full batch add while they run.
    pub fn memory(files: Files, on_gpu: bool) -> Result<Memory> {
        let dir = codec_dir(files)?;
        let (shards, config, context) = header(files.model)?;
        let place = if on_gpu { Place::Cuda(0) } else { Place::Cpu };
        let mut placement = Placement::single(place);
        if on_gpu {
            placement
                .by_tensor
                .insert("token_embd.weight".into(), Place::Cpu);
        }
        let allocated = aie_candle::predict(&config, &shards, &placement);
        let (codec, window) = Codec::plan(dir, GROUP)?;
        let working = working_bytes(&config, &shards, context, window);
        Ok(held(&allocated, on_gpu, codec, working))
    }

    pub fn load(files: Files, device: &Device) -> Result<Orpheus> {
        let dir = codec_dir(files)?;
        let (shards, config, context) = header(files.model)?;
        // first: it is small, and fails fast
        let (codec, codec_bytes) = Codec::load(dir, device)?;
        let (_, window) = Codec::plan(dir, GROUP)?;
        let working = working_bytes(&config, &shards, context, window);
        let options = LoadOptions {
            device: device.clone(),
            sample_as_vllm: true,
            ..LoadOptions::default()
        };
        let model = aie_candle::Model::load(files.model, &options).map_err(engine_error)?;
        let held = held(model.allocated(), !device.is_cpu(), codec_bytes, working);
        let engine = model
            .batcher(BatchOptions {
                max_batch: BATCH,
                kv_tokens: KV_TOKENS,
                step_tokens: STEP_TOKENS,
                n_ctx: context,
                ..BatchOptions::default()
            })
            .map_err(engine_error)?;
        let tokenize = move |text: &str| {
            // a break at every byte: nothing is read as a special token
            let breaks: Vec<usize> = (1..=text.len()).collect();
            let mut tokens = model
                .tokenizer()
                .tokenize_guarded(text, &breaks)
                .map_err(engine_error)?;
            // the BOS the tokenizer may add
            tokens.retain(|&t| t < BOS);
            Ok(tokens)
        };
        Ok(Orpheus {
            engine,
            tokenize: Box::new(tokenize),
            codec,
            held: Some(held),
        })
    }

    /// The voice and the parts of a request.
    fn request(&self, text: &str, options: &SpeakOptions) -> Result<Vec<Part>> {
        let name = options.voice.as_deref().filter(|n| !n.is_empty());
        let voice = match name {
            None => VOICES[0],
            Some(name) => find_voice(VOICES.into_iter(), name)
                .ok_or_else(|| Error::Request(unknown_voice(VOICES.into_iter(), name)))?,
        };
        if text.chars().nth(MAX_INPUT_CHARS).is_some() {
            return Err(Error::Request(format!(
                "the text is longer than {MAX_INPUT_CHARS} characters"
            )));
        }
        let texts = text::parts(text);
        if texts.is_empty() {
            return Err(Error::Request("the input has no text to speak".into()));
        }
        let frames: usize = texts
            .iter()
            .map(|t| token_cap(text::spoken(t)) / SLOTS)
            .sum();
        if frames * self.codec.frame_samples() > MAX_AUDIO_SECONDS * SAMPLE_RATE as usize {
            return Err(Error::Request(format!(
                "the text could take more than {} minutes of audio: send it in parts",
                MAX_AUDIO_SECONDS / 60
            )));
        }
        let context = self.engine.n_ctx() as usize;
        texts
            .iter()
            .map(|t| {
                let text = (self.tokenize)(&format!("{voice}: {t}"))?;
                let mut prompt = vec![PROMPT_START, BOS];
                prompt.extend(&text);
                prompt.extend(PROMPT_END);
                let room = context.saturating_sub(prompt.len() + 1);
                if room < SLOTS {
                    return Err(Error::Request(
                        "a part of the text has too many tokens for the model".into(),
                    ));
                }
                Ok(Part {
                    text_tokens: text.len(),
                    max_tokens: token_cap(text::spoken(t)).min(room),
                    prompt,
                })
            })
            .collect()
    }

    fn submit(&self, part: Part, seed: u64) -> Result<Running> {
        let (send, messages) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let tokens = send.clone();
        self.engine
            .submit(Request {
                prompt: part.prompt,
                images: Vec::new(),
                max_tokens: part.max_tokens,
                sampling: sampling(seed),
                constraint: None,
                cache_key: None,
                retain: false,
                cancel: cancel.clone(),
                // an unbounded channel: the engine's thread never waits
                on_token: Box::new(move |t| {
                    if END_OF_SPEECH.contains(&t) {
                        let _ = tokens.send(Message::End);
                        false
                    } else {
                        tokens.send(Message::Token(t)).is_ok()
                    }
                }),
                done: Box::new(move |result| {
                    let _ = send.send(Message::Done(result));
                }),
            })
            .map_err(engine_error)?;
        Ok(Running {
            cancel,
            messages,
            done: false,
        })
    }

    /// Generates and decodes one part.
    fn part(
        &self,
        part: Part,
        (sampling_seed, noise_seed): (u64, u64),
        out: &mut Spoken,
        cancelled: &dyn Fn() -> bool,
        on_audio: &mut dyn FnMut(&[f32]),
    ) -> Result<()> {
        let started = Instant::now();
        let mut running = self.submit(part, sampling_seed)?;
        let context = self.codec.context();
        let samples = self.codec.frame_samples();
        let mut frames = Frames::default();
        let (mut emitted, mut first, mut ended) = (0, None, false);
        let mut decoding = Duration::ZERO;
        loop {
            check(cancelled)?;
            if !running.done {
                match running.messages.recv_timeout(Duration::from_millis(10)) {
                    Ok(Message::Token(t)) => {
                        first.get_or_insert_with(|| started.elapsed());
                        out.output_tokens += 1;
                        frames.push(t);
                    }
                    Ok(Message::End) => ended = true,
                    Ok(Message::Done(result)) => {
                        running.done = true;
                        let generation = result.map_err(engine_error)?;
                        ended |= generation.stop == Stop::EndOfText;
                        let prompt = first.unwrap_or_else(|| started.elapsed());
                        out.timings.prompt += prompt;
                        out.timings.generate += started.elapsed().saturating_sub(prompt + decoding);
                        out.capped += usize::from(!ended);
                    }
                    Err(RecvTimeoutError::Timeout) => continue,
                    Err(RecvTimeoutError::Disconnected) => {
                        running.done = true;
                        return Err(engine_error(
                            "the engine dropped the request".to_string().into(),
                        ));
                    }
                }
            }
            while let Some(w) = window(emitted, frames.len(), context, running.done) {
                let decode = Instant::now();
                let audio =
                    self.codec
                        .decode(frames.codes(w.from, w.to), w.from, noise_seed, cancelled)?;
                decoding += decode.elapsed();
                let audio =
                    &audio[(w.emit_from - w.from) * samples..(w.emit_to - w.from) * samples];
                out.samples += audio.len();
                check(cancelled)?;
                on_audio(audio);
                emitted = w.emit_to;
            }
            if running.done {
                out.timings.decode += decoding;
                return Ok(());
            }
        }
    }
}

impl TextToSpeech for Orpheus {
    fn sample_rate(&self) -> u32 {
        SAMPLE_RATE
    }

    fn parallel(&self) -> usize {
        self.engine.max_batch()
    }

    fn held(&self) -> Option<Memory> {
        self.held
    }

    fn failed(&self) -> Option<String> {
        self.engine.failed()
    }

    fn check(&self, text: &str, options: &SpeakOptions) -> Result<()> {
        self.request(text, options).map(|_| ())
    }

    fn speak(
        &self,
        text: &str,
        options: &SpeakOptions,
        cancelled: &dyn Fn() -> bool,
        on_audio: &mut dyn FnMut(&[f32]),
    ) -> Result<Spoken> {
        check(cancelled)?;
        let parts = self.request(text, options)?;
        let mut out = Spoken::default();
        for (n, part) in parts.into_iter().enumerate() {
            out.parts += 1;
            out.input_tokens += part.text_tokens;
            let seeds = (
                derive_seed(options.seed, 2 * n as u64),
                derive_seed(options.seed, 2 * n as u64 + 1),
            );
            self.part(part, seeds, &mut out, cancelled, on_audio)?;
        }
        if out.samples == 0 {
            return model_err("the model produced no audio");
        }
        Ok(out)
    }
}
