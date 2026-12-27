//! The SentencePiece Unigram tokenizer of `tokenizer.json`, with the
//! `Prepend("▁")` normaliser, Metaspace pre-tokenizer and byte fallback the
//! released checkpoints use, and the reference's chunking.

use super::unicode::{is_letter, unmarked};
use super::{normalize, prepare};
use serde_json::Value;
use std::collections::{HashMap, HashSet};

const METASPACE: char = '▁';
/// The tokens a group of sentences is kept within.
const MAX_CHUNK_TOKENS: usize = 50;
/// The most tokens one chunk may hold; longer sentences are split.
pub(crate) const MAX_TOKENS: usize = 200;
/// The longest piece a vocabulary may have, in bytes.
const MAX_PIECE: usize = 256;

pub(crate) struct Unigram {
    pieces: Vec<String>,
    scores: Vec<f64>,
    /// The token for each byte, if it has one.
    byte_ids: [Option<u32>; 256],
    /// The byte each `<0xNN>` piece stands for.
    bytes: Vec<Option<u8>>,
    ids: HashMap<String, u32>,
    /// Characters with a piece of their own.
    chars: HashSet<char>,
    max_len: usize,
    unk: u32,
    unk_score: f64,
    /// Added tokens: their text and id.
    added: Vec<(String, u32)>,
    special: Vec<bool>,
}

fn byte_piece(piece: &str) -> Option<u8> {
    let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
    (hex.len() == 2)
        .then(|| u8::from_str_radix(hex, 16).ok())
        .flatten()
}

impl Unigram {
    pub fn parse(json: &Value) -> Result<Unigram, String> {
        let model = json.get("model").ok_or("no model")?;
        if model.get("type").and_then(Value::as_str) != Some("Unigram") {
            return Err("only a Unigram tokenizer is supported".into());
        }
        let vocab = model
            .get("vocab")
            .and_then(Value::as_array)
            .filter(|v| !v.is_empty() && v.len() <= 1 << 22)
            .ok_or("no vocabulary")?;
        let unk = model
            .get("unk_id")
            .and_then(Value::as_u64)
            .filter(|&u| u < vocab.len() as u64)
            .ok_or("no unknown token")? as u32;
        let mut t = Unigram {
            pieces: Vec::with_capacity(vocab.len()),
            scores: Vec::with_capacity(vocab.len()),
            byte_ids: [None; 256],
            bytes: Vec::with_capacity(vocab.len()),
            ids: HashMap::with_capacity(vocab.len()),
            chars: HashSet::new(),
            max_len: 0,
            unk,
            unk_score: 0.0,
            added: Vec::new(),
            special: vec![false; vocab.len()],
        };
        let mut min_score = f64::INFINITY;
        for (i, entry) in vocab.iter().enumerate() {
            let bad = || format!("bad vocabulary entry {i}");
            let [piece, score] = entry.as_array().map(Vec::as_slice).ok_or_else(bad)? else {
                return Err(bad());
            };
            let piece = piece.as_str().filter(|p| !p.is_empty()).ok_or_else(bad)?;
            let score = score.as_f64().ok_or_else(bad)?;
            if piece.len() > MAX_PIECE {
                return Err(bad());
            }
            let byte = byte_piece(piece);
            if let Some(b) = byte {
                t.byte_ids[usize::from(b)] = Some(i as u32);
            }
            t.pieces.push(piece.to_string());
            t.scores.push(score);
            t.bytes.push(byte);
            t.ids.insert(piece.to_string(), i as u32);
            let mut rest = piece.strip_prefix(METASPACE).unwrap_or(piece).chars();
            if let (Some(c), None) = (rest.next(), rest.next()) {
                t.chars.insert(c);
            }
            t.max_len = t.max_len.max(piece.len());
            min_score = min_score.min(score);
        }
        t.unk_score = min_score - 10.0;
        if let Some(added) = json.get("added_tokens").and_then(Value::as_array) {
            if added.len() > 1024 {
                return Err("too many added tokens".into());
            }
            for token in added {
                let content = token
                    .get("content")
                    .and_then(Value::as_str)
                    .filter(|c| !c.is_empty());
                let id = token
                    .get("id")
                    .and_then(Value::as_u64)
                    .filter(|&id| id < t.pieces.len() as u64);
                let (Some(content), Some(id)) = (content, id) else {
                    return Err("bad added token".into());
                };
                t.added.push((content.to_string(), id as u32));
                t.special[id as usize] =
                    token.get("special").and_then(Value::as_bool) == Some(true);
            }
        }
        Ok(t)
    }

    /// One more than the largest id [`Unigram::encode`] can give.
    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn encode(&self, mut text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        while !text.is_empty() {
            // the first added token in the text; the longest of those at it
            let found = self
                .added
                .iter()
                .filter_map(|(content, id)| Some((text.find(content.as_str())?, content, *id)))
                .min_by_key(|(at, content, _)| (*at, usize::MAX - content.len()));
            let Some((at, content, id)) = found else {
                self.encode_text(text, &mut ids);
                break;
            };
            if at > 0 {
                self.encode_text(&text[..at], &mut ids);
            }
            ids.push(id);
            text = &text[at + content.len()..];
        }
        ids
    }

    fn encode_text(&self, text: &str, ids: &mut Vec<u32>) {
        let text = self.fold(text).replace(' ', "▁");
        let mut word = String::new();
        for part in text.split(METASPACE) {
            word.clear();
            word.push(METASPACE);
            word.push_str(part);
            self.encode_word(&word, ids);
        }
    }

    /// Spells the letters that have no piece with ones that do, so that they
    /// do not fall back to bytes: "École" becomes "école" when only "é" has a
    /// piece, "ÉCOLE" "ECOLE", "ï" "i", and "ß" "ss". Anything else is left to
    /// byte fallback.
    pub(super) fn fold(&self, text: &str) -> String {
        let missing = |c: char| is_letter(c) && !self.chars.contains(&c);
        if !text.chars().any(missing) {
            return text.to_string();
        }
        let mut out = String::with_capacity(text.len());
        let mut chars = text.chars().peekable();
        let mut previous: Option<char> = None;
        while let Some(c) = chars.next() {
            let before = previous.replace(c);
            if !missing(c) {
                out.push(c);
                continue;
            }
            // a capital next to another keeps its case
            let caps = c.is_uppercase()
                && (before.is_some_and(char::is_uppercase)
                    || chars.peek().is_some_and(|c| c.is_uppercase()));
            // the letters that do not decompose into a letter and marks
            let mut spelled = match c {
                'Æ' => "Ae",
                'æ' => "ae",
                'Œ' => "Oe",
                'œ' => "oe",
                'ß' => "ss",
                'ẞ' => "SS",
                'Ø' => "O",
                'ø' => "o",
                'Ł' => "L",
                'ł' => "l",
                'Đ' | 'Ð' => "D",
                'đ' | 'ð' => "d",
                'Þ' => "Th",
                'þ' => "th",
                _ => "",
            }
            .to_string();
            if caps {
                spelled = spelled.to_uppercase();
            }
            let lower = c.to_lowercase().next().unwrap_or(c);
            if !lower.is_ascii() && self.chars.contains(&lower) && !caps {
                spelled = lower.to_string();
            } else if spelled.is_empty() {
                spelled = unmarked(c);
            }
            if spelled.is_empty() || spelled.chars().any(|r| !self.chars.contains(&r)) {
                spelled = c.to_string();
            }
            out.push_str(&spelled);
        }
        out
    }

    /// Appends the Viterbi segmentation of `s`.
    fn encode_word(&self, s: &str, ids: &mut Vec<u32>) {
        let n = s.len();
        // per byte offset: the best score, and where its last piece starts
        let mut best = vec![0.0f64; n + 1];
        let mut from: Vec<Option<(usize, u32)>> = vec![None; n + 1];
        for (i, c) in s.char_indices() {
            let size = c.len_utf8();
            let mut single = false;
            for j in i + 1..=n.min(i + self.max_len) {
                if !s.is_char_boundary(j) {
                    continue;
                }
                let Some(&id) = self.ids.get(&s[i..j]) else {
                    continue;
                };
                let score = best[i] + self.scores[id as usize];
                if from[j].is_none() || score > best[j] {
                    (best[j], from[j]) = (score, Some((i, id)));
                }
                single |= j - i == size;
            }
            if !single {
                let (j, score) = (i + size, best[i] + self.unk_score);
                if from[j].is_none() || score > best[j] {
                    (best[j], from[j]) = (score, Some((i, self.unk)));
                }
            }
        }

        let start = ids.len();
        let mut j = n;
        while let Some((i, id)) = from[j] {
            if id != self.unk {
                ids.push(id);
            } else {
                // backtracking visits pieces and their fallback bytes in reverse
                let mark = ids.len();
                for &b in s.as_bytes()[i..j].iter().rev() {
                    match self.byte_ids[usize::from(b)] {
                        Some(id) => ids.push(id),
                        None => {
                            ids.truncate(mark);
                            ids.push(self.unk);
                            break;
                        }
                    }
                }
            }
            j = i;
        }
        ids[start..].reverse();
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut out = Vec::new();
        let mut first = true;
        for &id in ids {
            let id = id as usize;
            if self.special.get(id) != Some(&false) {
                continue;
            }
            match self.bytes[id] {
                Some(b) => out.push(b),
                None => {
                    let space = if first { "" } else { " " };
                    out.extend(self.pieces[id].replace(METASPACE, space).bytes());
                }
            }
            first = false;
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    /// The tokens of `text` once [`prepare`]d; `None` for no text.
    fn prepared_len(&self, text: &str) -> Option<usize> {
        Some(self.encode(&prepare(text)?.0).len())
    }

    /// Normalises `input` and splits it into sentence groups of at most
    /// [`MAX_CHUNK_TOKENS`] tokens (Phonon's `split_into_best_sentences`),
    /// then fits longer sentences within [`MAX_TOKENS`]. `None` if there is
    /// nothing to say.
    pub fn chunks(&self, input: &str) -> Option<Vec<String>> {
        let (text, _) = prepare(&normalize(input))?;
        let tokens = self.encode(text.trim());
        let boundary: HashSet<u32> = self.encode(".!...?").into_iter().skip(1).collect();

        let mut segments: Vec<(usize, String)> = Vec::new();
        let (mut start, mut after) = (0, false);
        for (i, id) in tokens.iter().enumerate() {
            if boundary.contains(id) {
                after = true;
                continue;
            }
            if after {
                segments.push((i - start, self.decode(&tokens[start..i])));
                start = i;
            }
            after = false;
        }
        segments.push((tokens.len() - start, self.decode(&tokens[start..])));

        let mut chunks = Vec::new();
        let mut current = String::new();
        let mut n = 0;
        for (len, segment) in segments {
            if current.is_empty() {
                (current, n) = (segment, len);
            } else if n + len > MAX_CHUNK_TOKENS {
                chunks.push(current.trim().to_string());
                (current, n) = (segment, len);
            } else {
                current.push(' ');
                current.push_str(&segment);
                n += len;
            }
        }
        if !current.is_empty() {
            chunks.push(current.trim().to_string());
        }
        self.fit(chunks)
    }

    /// The reference's `fit_or_error`: long prompts outlast the model's
    /// training segments and lose words.
    fn fit(&self, mut chunks: Vec<String>) -> Option<Vec<String>> {
        chunks.reverse();
        let mut fitted = Vec::new();
        while let Some(text) = chunks.pop() {
            // a chunk of nothing but skipped tokens has nothing to say
            let Some(len) = self.prepared_len(&text) else {
                continue;
            };
            if len <= MAX_TOKENS {
                fitted.push(text);
                continue;
            }
            let words: Vec<&str> = text.split_whitespace().collect();
            let (left, right) = if words.len() > 1 {
                let cut = self.cut_words(&words, MAX_TOKENS / 4);
                (words[..cut].join(" "), words[cut..].join(" "))
            } else {
                let half = text.chars().count() / 2;
                let (at, _) = text.char_indices().nth(half).filter(|_| half > 0)?;
                (text[..at].to_string(), text[at..].to_string())
            };
            chunks.push(right);
            chunks.push(left);
        }
        (!fitted.is_empty()).then_some(fitted)
    }

    /// Where to cut `words` (at least two): at a sentence end, else a clause
    /// end, else the most balanced split.
    fn cut_words(&self, words: &[&str], min_side: usize) -> usize {
        let mut total = 0;
        let ends: Vec<usize> = words
            .iter()
            .map(|w| {
                total += self.encode(w).len();
                total
            })
            .collect();
        for marks in [".!?", ",;:", ""] {
            let mut best: Option<(usize, usize)> = None;
            for (i, &end) in ends[..ends.len() - 1].iter().enumerate() {
                if !marks.is_empty() {
                    let word = words[i].trim_end_matches(['"', '\'', ')', ']', '”', '’', '»']);
                    if !word.ends_with(|c| marks.contains(c))
                        || end < min_side
                        || total - end < min_side
                    {
                        continue;
                    }
                }
                let distance = end.abs_diff(total - end);
                if best.is_none_or(|(_, d)| distance < d) {
                    best = Some((i + 1, distance));
                }
            }
            if let Some((cut, _)) = best {
                return cut;
            }
        }
        1
    }
}
