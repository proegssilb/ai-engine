//! openai-whisper's `transcribe.py`: 30-second windows that move on by the
//! timestamps the model produced, temperature fallback, and the text of
//! earlier windows as the prompt of the next.

use crate::Segment;
use crate::decode::compression_ratio;
use crate::error::Result;
use crate::mel::{HOP, SAMPLE_RATE};
use crate::model::check;
use crate::timing::{self, Timing};
use crate::tokenizer::Tokenizer;

const COMPRESSION_RATIO_THRESHOLD: f32 = 2.4;
const LOGPROB_THRESHOLD: f32 = -1.0;
const NO_SPEECH_THRESHOLD: f32 = 0.6;
/// Above this temperature the text is not fed back as a prompt.
const PROMPT_RESET_TEMPERATURE: f32 = 0.5;
pub(crate) const FALLBACK: [f32; 6] = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0];
/// Mel frames per encoder position (the second convolution's stride).
const INPUT_STRIDE: usize = 2;
const FRAMES_PER_SECOND: f64 = (SAMPLE_RATE / HOP) as f64;

/// The stretch of the spectrogram being decoded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Window {
    pub seek: usize,
    /// Frames of real audio in it; the rest of the window is zeros.
    pub size: usize,
}

/// One decoding of a window.
#[derive(Debug, Clone)]
pub(crate) struct Decoded {
    pub tokens: Vec<u32>,
    pub avg_logprob: f32,
    pub no_speech_prob: f32,
}

/// The model, as the window loop sees it.
pub(crate) trait Engine {
    fn decode(&mut self, window: Window, temperature: f32, prompt: &[u32]) -> Result<Decoded>;
    fn align(&mut self, window: Window, text_tokens: &[u32]) -> Result<Vec<Timing>>;
}

pub(crate) struct Plan<'a> {
    pub tokenizer: &'a Tokenizer,
    /// Frames of audio.
    pub content_frames: usize,
    /// Frames in a window.
    pub window_frames: usize,
    pub temperatures: &'a [f32],
    pub initial_prompt: Vec<u32>,
    pub word_times: bool,
}

pub(crate) struct Output {
    pub text: String,
    pub segments: Vec<Segment>,
}

struct Attempt {
    decoded: Decoded,
    temperature: f32,
    compression_ratio: f32,
}

/// Decodes a window, moving to a higher temperature while the result is
/// repetitive or unlikely (and not simply silence).
fn with_fallback(
    plan: &Plan,
    engine: &mut dyn Engine,
    window: Window,
    prompt: &[u32],
) -> Result<Attempt> {
    let mut temperatures = plan.temperatures.iter().copied().peekable();
    loop {
        let temperature = temperatures.next().unwrap_or(0.0);
        let decoded = engine.decode(window, temperature, prompt)?;
        let text = plan.tokenizer.decode(&decoded.tokens);
        let ratio = compression_ratio(timing::strip(&text));
        let unlikely = decoded.avg_logprob < LOGPROB_THRESHOLD;
        let silence = decoded.no_speech_prob > NO_SPEECH_THRESHOLD && unlikely;
        let again = (ratio > COMPRESSION_RATIO_THRESHOLD || unlikely) && !silence;
        if !again || temperatures.peek().is_none() {
            return Ok(Attempt {
                decoded,
                temperature,
                compression_ratio: ratio,
            });
        }
    }
}

fn last_end(segments: &[Segment]) -> Option<f64> {
    segments
        .iter()
        .rev()
        .find_map(|s| s.words.last().map(|w| w.end))
        .or_else(|| segments.last().map(|s| s.end))
}

pub(crate) fn run(
    plan: &Plan,
    engine: &mut dyn Engine,
    cancelled: &dyn Fn() -> bool,
    on_segment: &mut dyn FnMut(&Segment),
) -> Result<Output> {
    let tokenizer = plan.tokenizer;
    let ts = i64::from(tokenizer.timestamp_begin);
    let precision = (INPUT_STRIDE * HOP) as f64 / SAMPLE_RATE as f64;
    let mut all_tokens = plan.initial_prompt.clone();
    let mut segments: Vec<Segment> = Vec::new();
    let mut prompt_from = 0;
    let mut last_speech = 0.0;
    let mut seek = 0;

    while seek < plan.content_frames {
        check(cancelled)?;
        let time_offset = (seek * HOP) as f64 / SAMPLE_RATE as f64;
        let size = plan.window_frames.min(plan.content_frames - seek);
        let window = Window { seek, size };
        let attempt = with_fallback(plan, engine, window, &all_tokens[prompt_from..])?;
        let decoded = &attempt.decoded;

        // no voice activity
        if decoded.no_speech_prob > NO_SPEECH_THRESHOLD && decoded.avg_logprob <= LOGPROB_THRESHOLD
        {
            seek += size;
            continue;
        }

        let previous_seek = seek;
        let tokens = &decoded.tokens;
        let is_time: Vec<bool> = tokens.iter().map(|&t| i64::from(t) >= ts).collect();
        let single_ending = is_time.len() >= 2 && is_time[is_time.len() - 2..] == [false, true];
        let position = |t: u32| i64::from(t) - ts;
        let segment = |start: f64, end: f64, tokens: &[u32]| {
            let text: Vec<u32> = tokens
                .iter()
                .copied()
                .filter(|&t| t < tokenizer.eot)
                .collect();
            Segment {
                id: 0,
                seek: previous_seek,
                start,
                end,
                text: tokenizer.decode(&text),
                tokens: tokens.to_vec(),
                temperature: attempt.temperature,
                avg_logprob: decoded.avg_logprob,
                compression_ratio: attempt.compression_ratio,
                no_speech_prob: decoded.no_speech_prob,
                words: Vec::new(),
            }
        };

        let mut current = Vec::new();
        // two timestamps in a row end one segment and start the next
        let mut slices: Vec<usize> = (1..tokens.len())
            .filter(|&i| is_time[i - 1] && is_time[i])
            .collect();
        if !slices.is_empty() {
            if single_ending {
                slices.push(tokens.len());
            }
            let mut from = 0;
            for to in slices {
                let part = &tokens[from..to];
                let (Some(&first), Some(&last)) = (part.first(), part.last()) else {
                    continue;
                };
                current.push(segment(
                    time_offset + position(first) as f64 * precision,
                    time_offset + position(last) as f64 * precision,
                    part,
                ));
                from = to;
            }
            if single_ending {
                // nothing is said after the last timestamp
                seek += size;
            } else {
                // drop the unfinished segment and start again where it did
                let last = from.checked_sub(1).map_or(0, |i| position(tokens[i]));
                seek += usize::try_from(last).unwrap_or(0) * INPUT_STRIDE;
            }
        } else {
            let mut duration = (size * HOP) as f64 / SAMPLE_RATE as f64;
            if let Some(&last) = tokens.iter().rev().find(|&&t| i64::from(t) >= ts)
                && position(last) != 0
            {
                duration = position(last) as f64 * precision;
            }
            current.push(segment(time_offset, time_offset + duration, tokens));
            seek += size;
        }

        if plan.word_times {
            let text: Vec<u32> = current
                .iter()
                .flat_map(|s| s.tokens.iter().copied())
                .filter(|&t| t < tokenizer.eot)
                .collect();
            let alignment = if text.is_empty() {
                Vec::new()
            } else {
                engine.align(window, &text)?
            };
            timing::add_words(
                &mut current,
                tokenizer.eot,
                alignment,
                time_offset,
                last_speech,
            );
            if let Some(end) = last_end(&current) {
                if !single_ending && end > time_offset {
                    seek = (end * FRAMES_PER_SECOND).round_ties_even() as usize;
                }
                last_speech = end;
            }
        }
        // a broken model must not hold the loop in place
        if seek <= previous_seek {
            seek = previous_seek + size;
        }

        for mut s in current {
            if s.start == s.end || timing::strip(&s.text).is_empty() {
                s.text.clear();
                s.tokens.clear();
                s.words.clear();
            }
            s.id = segments.len();
            all_tokens.extend_from_slice(&s.tokens);
            on_segment(&s);
            segments.push(s);
        }
        if attempt.temperature > PROMPT_RESET_TEMPERATURE {
            prompt_from = all_tokens.len();
        }
    }
    Ok(Output {
        text: tokenizer.decode(&all_tokens[plan.initial_prompt.len()..]),
        segments,
    })
}
