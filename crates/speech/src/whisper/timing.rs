//! Word times from cross-attention and dynamic time warping, as
//! openai-whisper's `timing.py`.

use super::tokenizer::Tokenizer;
use crate::error::Result;
use crate::{Segment, Word};

/// Encoder positions per second.
const TOKENS_PER_SECOND: f64 = 50.0;
const MEDIAN_WIDTH: usize = 7;
pub(crate) const PREPEND_PUNCTUATION: &str = "\"'“¿([{-";
pub(crate) const APPEND_PUNCTUATION: &str = "\"'.。,，!！?？:：”)]}、";
const SENTENCE_END: &str = ".。!！?？";
const ASCII_PUNCTUATION: &str = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";
/// Languages written without spaces, whose words are split at characters.
const UNSPACED: &[&str] = &["zh", "ja", "th", "lo", "my", "yue"];

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Timing {
    pub word: String,
    pub tokens: Vec<u32>,
    /// Seconds from the window's start.
    pub start: f64,
    pub end: f64,
    pub probability: f32,
}

/// A median filter of width [`MEDIAN_WIDTH`], mirroring at the ends.
pub(crate) fn median_filter(row: &[f32]) -> Vec<f32> {
    let pad = MEDIAN_WIDTH / 2;
    let n = row.len();
    if n <= pad {
        return row.to_vec();
    }
    let mut window = [0f32; MEDIAN_WIDTH];
    (0..n)
        .map(|i| {
            for (k, v) in window.iter_mut().enumerate() {
                let mut j = (i + k) as isize - pad as isize;
                if j < 0 {
                    j = -j;
                } else if j >= n as isize {
                    j = 2 * (n as isize - 1) - j;
                }
                *v = row[j as usize];
            }
            window.sort_by(f32::total_cmp);
            window[pad]
        })
        .collect()
}

/// Dynamic time warping over a `rows * cols` cost matrix: the cheapest
/// monotonic path, as `(row, column)` pairs from the start. As upstream, a
/// path that reaches an edge early goes on along it, at index -1.
pub(crate) fn dtw(x: &[f64], rows: usize, cols: usize) -> Vec<(isize, isize)> {
    let width = cols + 1;
    let mut cost = vec![f32::INFINITY; (rows + 1) * width];
    let mut trace = vec![0u8; (rows + 1) * width];
    cost[0] = 0.0;
    for j in 1..=cols {
        for i in 1..=rows {
            let c0 = cost[(i - 1) * width + j - 1];
            let c1 = cost[(i - 1) * width + j];
            let c2 = cost[i * width + j - 1];
            let (c, t) = if c0 < c1 && c0 < c2 {
                (c0, 0)
            } else if c1 < c0 && c1 < c2 {
                (c1, 1)
            } else {
                (c2, 2)
            };
            cost[i * width + j] = (x[(i - 1) * cols + j - 1] + f64::from(c)) as f32;
            trace[i * width + j] = t;
        }
    }
    trace[..width].fill(2);
    for i in 0..=rows {
        trace[i * width] = 1;
    }
    let (mut i, mut j) = (rows, cols);
    let mut path = Vec::with_capacity(rows + cols);
    while i > 0 || j > 0 {
        path.push((i as isize - 1, j as isize - 1));
        match trace[i * width + j] {
            0 => {
                i = i.saturating_sub(1);
                j = j.saturating_sub(1);
            }
            1 => i = i.saturating_sub(1),
            _ => j = j.saturating_sub(1),
        }
    }
    path.reverse();
    path
}

/// The matrix DTW aligns: from each alignment head's cross-attention scores
/// (`rows` tokens by `stride` positions), a softmax over the first `frames`
/// positions, normalised down each column, median filtered and averaged.
/// `heads` is taken one at a time, and each is dropped before the next.
pub(crate) fn attention_matrix<H: AsRef<[f32]>>(
    heads: impl IntoIterator<Item = Result<H>>,
    rows: usize,
    stride: usize,
    frames: usize,
) -> Result<Vec<f32>> {
    let mut matrix = vec![0f32; rows * frames];
    let mut w = vec![0f32; rows * frames];
    let mut count = 0;
    for head in heads {
        let head = head?;
        count += 1;
        for (out, scores) in w.chunks_mut(frames).zip(head.as_ref().chunks(stride)) {
            let scores = &scores[..frames];
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for (o, s) in out.iter_mut().zip(scores) {
                *o = (s - max).exp();
            }
            let sum: f32 = out.iter().sum();
            out.iter_mut().for_each(|o| *o /= sum);
        }
        for col in 0..frames {
            let column = (0..rows).map(|r| w[r * frames + col]);
            let mean = column.clone().sum::<f32>() / rows as f32;
            let var = column.map(|v| (v - mean) * (v - mean)).sum::<f32>() / rows as f32;
            let std = var.sqrt();
            for r in 0..rows {
                let v = &mut w[r * frames + col];
                // NaN when a column is constant (a window of one position),
                // as upstream, which DTW then takes the same way
                *v = (*v - mean) / std;
            }
        }
        for (out, row) in matrix.chunks_mut(frames).zip(w.chunks(frames)) {
            for (o, v) in out.iter_mut().zip(median_filter(row)) {
                *o += v;
            }
        }
    }
    let n = count.max(1) as f32;
    matrix.iter_mut().for_each(|v| *v /= n);
    Ok(matrix)
}

/// Python's `str.strip()`, which also takes the four ASCII separators.
pub(crate) fn strip(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

fn split_on_unicode(tokenizer: &Tokenizer, tokens: &[u32]) -> Vec<(String, Vec<u32>)> {
    // special tokens keep their text here, unlike in a transcript
    let decode = |ids: &[u32]| tokenizer.decode(ids);
    let full: Vec<char> = decode(tokens).chars().collect();
    let mut words = Vec::new();
    let mut current = Vec::new();
    let mut offset = 0;
    for &token in tokens {
        current.push(token);
        let decoded = decode(&current);
        let whole = match decoded.chars().position(|c| c == '\u{fffd}') {
            None => true,
            Some(i) => full.get(offset + i) == Some(&'\u{fffd}'),
        };
        if whole {
            offset += decoded.chars().count();
            words.push((decoded, std::mem::take(&mut current)));
        }
    }
    words
}

/// The words of `tokens` (which end with the end token), and their tokens.
pub(crate) fn split_words(
    tokenizer: &Tokenizer,
    language: &str,
    tokens: &[u32],
) -> Vec<(String, Vec<u32>)> {
    let parts = split_on_unicode(tokenizer, tokens);
    if UNSPACED.contains(&language) {
        return parts;
    }
    let mut words: Vec<(String, Vec<u32>)> = Vec::new();
    for (part, ids) in parts {
        let special = ids.first().is_some_and(|&t| t >= tokenizer.eot);
        // Python's `in`: a substring test, true for an empty string
        let punctuation = ASCII_PUNCTUATION.contains(strip(&part));
        match words.last_mut() {
            Some(last) if !(special || part.starts_with(' ') || punctuation) => {
                last.0.push_str(&part);
                last.1.extend(ids);
            }
            _ => words.push((part, ids)),
        }
    }
    words
}

/// Word times for `text_tokens`. `matrix` has a row per text token plus one
/// for the end token, `probabilities` one per text token.
pub(crate) fn align_words(
    tokenizer: &Tokenizer,
    language: &str,
    text_tokens: &[u32],
    matrix: &[f32],
    frames: usize,
    probabilities: &[f32],
) -> Vec<Timing> {
    let rows = text_tokens.len() + 1;
    let cost: Vec<f64> = matrix.iter().map(|&v| -f64::from(v)).collect();
    let path = dtw(&cost, rows, frames);
    let mut with_end = text_tokens.to_vec();
    with_end.push(tokenizer.eot);
    let words = split_words(tokenizer, language, &with_end);
    if words.len() <= 1 {
        return Vec::new();
    }
    // the first frame of each token on the path
    let mut jumps = Vec::with_capacity(rows);
    let mut previous = None;
    for (row, col) in path {
        if previous != Some(row) {
            jumps.push(col as f64 / TOKENS_PER_SECOND);
            previous = Some(row);
        }
    }
    let time = |i: usize| jumps.get(i).or(jumps.last()).copied().unwrap_or(0.0);
    let mut at = 0;
    let count = words.len() - 1; // the last is the end token
    words
        .into_iter()
        .take(count)
        .map(|(word, tokens)| {
            let (from, to) = (at, at + tokens.len());
            at = to;
            let p = probabilities
                .get(from..to.min(probabilities.len()))
                .unwrap_or(&[]);
            Timing {
                word,
                start: time(from),
                end: time(to),
                probability: p.iter().sum::<f32>() / p.len().max(1) as f32,
                tokens,
            }
        })
        .collect()
}

/// Joins punctuation onto the word it belongs to; the emptied entries stay.
pub(crate) fn merge_punctuations(a: &mut [Timing]) {
    if a.len() < 2 {
        return;
    }
    // `word.strip() in prepended` is Python's substring test
    let mut j = a.len() - 1;
    for i in (0..a.len() - 1).rev() {
        if a[i].word.starts_with(' ') && PREPEND_PUNCTUATION.contains(strip(&a[i].word)) {
            let word = std::mem::take(&mut a[i].word);
            let mut tokens = std::mem::take(&mut a[i].tokens);
            a[j].word.insert_str(0, &word);
            tokens.append(&mut a[j].tokens);
            a[j].tokens = tokens;
        } else {
            j = i;
        }
    }
    let mut i = 0;
    for j in 1..a.len() {
        if !a[i].word.ends_with(' ') && APPEND_PUNCTUATION.contains(&a[j].word) {
            let word = std::mem::take(&mut a[j].word);
            let mut tokens = std::mem::take(&mut a[j].tokens);
            a[i].word.push_str(&word);
            a[i].tokens.append(&mut tokens);
        } else {
            i = j;
        }
    }
}

/// Python's `round(x, 2)`.
fn round2(x: f64) -> f64 {
    (x * 100.0).round_ties_even() / 100.0
}

/// `add_word_timestamps`, after the alignment: caps over-long words, merges
/// punctuation, hands the words to their segments and tidies the segments'
/// own times.
pub(crate) fn add_words(
    segments: &mut [Segment],
    eot: u32,
    mut alignment: Vec<Timing>,
    time_offset: f64,
    mut last_speech: f64,
) {
    let mut durations: Vec<f64> = alignment
        .iter()
        .map(|t| t.end - t.start)
        .filter(|&d| d != 0.0)
        .collect();
    durations.sort_by(f64::total_cmp);
    let median = match durations.len() {
        0 => 0.0,
        n => (durations[(n - 1) / 2] + durations[n / 2]) / 2.0,
    };
    let median = median.min(0.7);
    let max = median * 2.0;
    if !durations.is_empty() {
        for i in 1..alignment.len() {
            if alignment[i].end - alignment[i].start > max {
                if SENTENCE_END.contains(&alignment[i].word) {
                    alignment[i].end = alignment[i].start + max;
                } else if SENTENCE_END.contains(&alignment[i - 1].word) {
                    alignment[i].start = alignment[i].end - max;
                }
            }
        }
    }
    merge_punctuations(&mut alignment);

    let mut next = alignment.into_iter();
    for segment in segments {
        let wanted = segment.tokens.iter().filter(|&&t| t < eot).count();
        let mut taken = 0;
        let mut words: Vec<Word> = Vec::new();
        while taken < wanted {
            let Some(t) = next.next() else { break };
            taken += t.tokens.len();
            if !t.word.is_empty() {
                words.push(Word {
                    word: t.word,
                    start: round2(time_offset + t.start),
                    end: round2(time_offset + t.end),
                    probability: t.probability,
                });
            }
        }
        if let Some(first) = words.first().cloned() {
            // the first words after a pause are often stretched over it
            if first.end - last_speech > median * 4.0
                && (first.end - first.start > max
                    || (words.len() > 1 && words[1].end - first.start > max * 2.0))
            {
                if words.len() > 1 && words[1].end - words[1].start > max {
                    let boundary = (words[1].end / 2.0).max(words[1].end - max);
                    words[0].end = boundary;
                    words[1].start = boundary;
                }
                words[0].start = (words[0].end - max).max(0.0);
            }
            // prefer the segment's own times when an end word is too long
            if segment.start < words[0].end && segment.start - 0.5 > words[0].start {
                words[0].start = (words[0].end - median).min(segment.start).max(0.0);
            } else {
                segment.start = words[0].start;
            }
            let last = words.len() - 1;
            if segment.end > words[last].start && segment.end + 0.5 < words[last].end {
                words[last].end = (words[last].start + median).max(segment.end);
            } else {
                segment.end = words[last].end;
            }
            last_speech = segment.end;
        }
        segment.words = words;
    }
}

#[cfg(test)]
mod head_tests {
    use super::*;
    use std::cell::Cell;

    /// A head that counts how many of its kind are alive.
    struct Head<'a>(Vec<f32>, &'a Cell<usize>);

    impl AsRef<[f32]> for Head<'_> {
        fn as_ref(&self) -> &[f32] {
            &self.0
        }
    }

    impl Drop for Head<'_> {
        fn drop(&mut self) {
            self.1.set(self.1.get() - 1);
        }
    }

    #[test]
    fn one_head_is_held_at_a_time() {
        let alive = Cell::new(0);
        let scores: Vec<f32> = (0..3 * 10).map(|i| (i % 7) as f32).collect();
        let heads = (0..4).map(|_| {
            assert_eq!(alive.get(), 0);
            alive.set(1);
            Ok(Head(scores.clone(), &alive))
        });
        let four = attention_matrix(heads, 3, 10, 8).unwrap();
        // the mean of equal heads is one of them
        let one = attention_matrix([Ok(&scores)], 3, 10, 8).unwrap();
        assert_eq!(four.len(), 24);
        assert!(four.iter().zip(&one).all(|(a, b)| (a - b).abs() < 1e-6));
    }
}
