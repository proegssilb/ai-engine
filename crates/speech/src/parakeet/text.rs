//! Tokens to text with times, as transformers'
//! `ParakeetProcessor.decode(..., durations=...)` gives them, then words and
//! segments.

use super::decoder::Token;
use crate::listen::compression_ratio;
use crate::{Segment, Word};
use tokenizers::tokenizer::DecodeStream;
use tokenizers::{
    DecoderWrapper, ModelWrapper, NormalizerWrapper, PostProcessorWrapper, PreTokenizerWrapper,
    Tokenizer,
};

/// Seconds of silence between two words that end a segment.
const PAUSE: f64 = 2.0;
/// Seconds a segment is kept under.
const MAX_SEGMENT: f64 = 30.0;
const SENTENCE_ENDS: [char; 7] = ['.', '?', '!', '。', '？', '！', '…'];
/// The pieces transformers gives the time of the end of what came before.
const PUNCTUATION: [&str; 11] = ["?", "'", "¡", "¿", "-", ":", ",", "%", "/", ".", "!"];

type Stream<'a> = DecodeStream<
    'a,
    ModelWrapper,
    NormalizerWrapper,
    PreTokenizerWrapper,
    PostProcessorWrapper,
    DecoderWrapper,
>;

/// A stretch of text one token completed: more than one token's where a
/// character is split over byte tokens.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Piece {
    pub text: String,
    /// Encoder frames.
    pub start: usize,
    pub end: usize,
}

struct Open {
    text: String,
    start: usize,
    end: usize,
    tokens: Vec<u32>,
    logprobs: Vec<f32>,
    seek: usize,
}

pub(super) struct Assembler<'a, 'b> {
    tokenizer: &'a Tokenizer,
    stream: Stream<'a>,
    /// Ids that are no text.
    skip: &'a [u32],
    /// Seconds in an encoder frame, and of the recording.
    frame: f64,
    duration: f64,
    word_times: bool,
    /// Tokens whose text isn't complete yet, and the first one's frame.
    pending: Vec<(u32, f32)>,
    pending_from: usize,
    /// The end of the last piece.
    last_end: Option<usize>,
    word: Option<Open>,
    segment: Vec<Open>,
    pub segments: Vec<Segment>,
    pub pieces: Vec<Piece>,
    on_segment: &'b mut dyn FnMut(&Segment),
}

impl<'a, 'b> Assembler<'a, 'b> {
    pub fn new(
        tokenizer: &'a Tokenizer,
        skip: &'a [u32],
        frame: f64,
        duration: f64,
        word_times: bool,
        on_segment: &'b mut dyn FnMut(&Segment),
    ) -> Self {
        Assembler {
            tokenizer,
            stream: tokenizer.decode_stream(true),
            skip,
            frame,
            duration,
            word_times,
            pending: Vec::new(),
            pending_from: 0,
            last_end: None,
            word: None,
            segment: Vec::new(),
            segments: Vec::new(),
            pieces: Vec::new(),
            on_segment,
        }
    }

    /// `seek` is the start of the token's window, in hundredths of a second.
    pub fn push(&mut self, token: Token, seek: usize) {
        if self.skip.contains(&token.id) {
            return;
        }
        if self.pending.is_empty() {
            self.pending_from = token.frame;
        }
        self.pending.push((token.id, token.logprob));
        let text = match self.stream.step(token.id) {
            Ok(Some(text)) => text,
            Ok(None) => return,
            // bytes that make no character came before: drop them, and start
            // again at this token
            Err(_) => {
                self.stream = self.tokenizer.decode_stream(true);
                self.pending = vec![(token.id, token.logprob)];
                self.pending_from = token.frame;
                match self.stream.step(token.id) {
                    // a stream's first token loses its space
                    Ok(Some(text)) if self.starts_word(token.id) && !text.starts_with(' ') => {
                        format!(" {text}")
                    }
                    Ok(Some(text)) => text,
                    Ok(None) => return,
                    Err(_) => {
                        self.stream = self.tokenizer.decode_stream(true);
                        self.pending.clear();
                        return;
                    }
                }
            }
        };
        let mut piece = Piece {
            text,
            start: token.frame,
            end: token.frame + token.duration,
        };
        // where the word begins, if this piece starts one
        let mut from = self.pending_from;
        if let Some(end) = self.last_end
            && PUNCTUATION.contains(&piece.text.as_str())
        {
            (piece.start, piece.end, from) = (end, end, end);
        }
        self.last_end = Some(piece.end);

        // a word starts at a space; a lone word-start mark waits for its word
        let new = piece.text.starts_with(' ')
            && self.word.as_ref().is_none_or(|w| !w.text.trim().is_empty());
        if new {
            self.finish_word();
        }
        let word = self.word.get_or_insert_with(|| Open {
            text: String::new(),
            start: from,
            end: from,
            tokens: Vec::new(),
            logprobs: Vec::new(),
            seek,
        });
        word.text.push_str(&piece.text);
        word.end = piece.end;
        for (id, logprob) in self.pending.drain(..) {
            word.tokens.push(id);
            word.logprobs.push(logprob);
        }
        self.pieces.push(piece);
    }

    fn starts_word(&self, id: u32) -> bool {
        self.tokenizer
            .id_to_token(id)
            .is_some_and(|t| t.starts_with('▁'))
    }

    fn seconds(&self, frame: usize) -> f64 {
        // whole milliseconds: 41 frames are 3.28 s, not 3.2800000000000002
        let ms = (frame as f64 * self.frame * 1000.0).round();
        (ms / 1000.0).min(self.duration)
    }

    fn finish_word(&mut self) {
        let Some(word) = self.word.take() else {
            return;
        };
        if let (Some(first), Some(last)) = (self.segment.first(), self.segment.last())
            && (self.seconds(word.start) - self.seconds(last.end) >= PAUSE
                || self.seconds(word.end) - self.seconds(first.start) > MAX_SEGMENT)
        {
            self.finish_segment();
        }
        let ends = word.text.trim_end().ends_with(SENTENCE_ENDS);
        self.segment.push(word);
        if ends {
            self.finish_segment();
        }
    }

    fn finish_segment(&mut self) {
        let words = std::mem::take(&mut self.segment);
        let (Some(first), Some(last)) = (words.first(), words.last()) else {
            return;
        };
        let text: String = words.iter().map(|w| w.text.as_str()).collect();
        if text.trim().is_empty() {
            return;
        }
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len().max(1) as f32;
        let logprobs: Vec<f32> = words.iter().flat_map(|w| w.logprobs.clone()).collect();
        let segment = Segment {
            id: self.segments.len(),
            seek: first.seek,
            start: self.seconds(first.start),
            // a token can last no frames, but a subtitle needs some length
            end: self.seconds(last.end.max(first.start + 1)),
            tokens: words.iter().flat_map(|w| w.tokens.clone()).collect(),
            temperature: 0.0,
            avg_logprob: mean(&logprobs),
            compression_ratio: compression_ratio(text.trim()),
            no_speech_prob: None,
            words: if self.word_times {
                words
                    .iter()
                    .map(|w| Word {
                        word: w.text.clone(),
                        start: self.seconds(w.start),
                        end: self.seconds(w.end),
                        probability: mean(&w.logprobs.iter().map(|p| p.exp()).collect::<Vec<_>>()),
                    })
                    .collect()
            } else {
                Vec::new()
            },
            text,
        };
        (self.on_segment)(&segment);
        self.segments.push(segment);
    }

    pub fn finish(&mut self) {
        self.finish_word();
        self.finish_segment();
    }
}
