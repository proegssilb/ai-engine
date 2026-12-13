//! Tokenize in Rust from a GGUF's own vocabulary, matching llama.cpp.
//!
//! Today llama.cpp tokenizes for the worker. A second engine needs the same
//! token ids for the same text, or the model sees a different prompt. This
//! crate rebuilds llama.cpp's tokenizer from the GGUF metadata
//! (`tokenizer.ggml.*`) on the Hugging Face `tokenizers` crate, and follows
//! llama.cpp's rules where the two differ: which tokens are special, how
//! special tokens are split out of the text, and what a token renders as.
//!
//! Only what the first model families need is supported: byte-level BPE
//! (`tokenizer.ggml.model = "gpt2"`) with Qwen's pre-tokenizer
//! (`tokenizer.ggml.pre = "qwen2"`), which covers Qwen 2, 2.5 and 3. Anything
//! else is refused with a reason when the tokenizer is built, never
//! tokenized differently.
//!
//! The rules followed are those of llama.cpp's `src/llama-vocab.cpp` at the
//! vendored revision; the tests check them against llama.cpp's own
//! tokenizer test files and, with a real model, against llama.cpp itself.

#![forbid(unsafe_code)]

use aie_backend::{Error, Result, Token};
use aie_gguf::{Gguf, Value};
use tokenizers::models::bpe::{BPE, Vocab};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{PreTokenizerWrapper, SplitDelimiterBehavior};

/// Qwen 2's pre-tokenizer, as llama.cpp writes it (`LLAMA_VOCAB_PRE_TYPE_QWEN2`):
/// the regex from Qwen's `tokenizer.json` with the case-insensitive group
/// spelled out.
const QWEN2_SPLIT: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The `tokenizer.ggml.pre` values llama.cpp treats as Qwen 2's pre-tokenizer.
const QWEN2_PRE: &[&str] = &["qwen2", "deepseek-r1-qwen"];

/// Token attributes, as llama.cpp's `llama_token_attr` bits.
#[allow(dead_code)] // UNUSED and BYTE are kept to mirror llama.cpp's table
mod attr {
    pub const UNKNOWN: u32 = 1 << 0;
    pub const UNUSED: u32 = 1 << 1;
    pub const NORMAL: u32 = 1 << 2;
    pub const CONTROL: u32 = 1 << 3;
    pub const USER_DEFINED: u32 = 1 << 4;
    pub const BYTE: u32 = 1 << 5;
}

/// A GGUF token type (`tokenizer.ggml.token_type`) as attribute bits, as
/// llama.cpp maps them.
fn attr_of_type(ty: u64) -> u32 {
    match ty {
        1 => attr::NORMAL,
        2 => attr::UNKNOWN,
        3 => attr::CONTROL,
        4 => attr::USER_DEFINED,
        5 => attr::UNUSED,
        6 => attr::BYTE,
        _ => 0,
    }
}

/// Token texts llama.cpp always treats as control tokens, whatever the file
/// says: end-of-generation markers it finds by their text.
const ALWAYS_CONTROL: &[&str] = &[
    "<|eot_id|>",
    "<|eot|>",
    "<|im_end|>",
    "<|end|>",
    "<|return|>",
    "<|call|>",
    "<|flush|>",
    "<|calls|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "</s>",
    "<|eom_id|>",
    "<EOT>",
    "_<EOT>",
    "[EOT]",
    "[EOS]",
    "<|end_of_text|>",
    "<end_of_utterance>",
    "<eos>",
    "<turn|>",
    "<|tool_response>",
    "<｜end▁of▁sentence｜>",
    "[e~[",
    "<|ifm|im_end|>",
];

/// A tokenizer built from one GGUF's metadata.
pub struct Tokenizer {
    /// Byte-level BPE with the pre-tokenizer, and no special tokens: those
    /// are split out first, by llama.cpp's rules.
    bpe: tokenizers::Tokenizer,
    /// Token texts by id, as the file has them.
    texts: Vec<String>,
    /// Attribute bits by id ([`attr`]).
    attrs: Vec<u32>,
    /// Tokens split out of text before BPE (control, user-defined and
    /// unknown), longest text first, as llama.cpp orders them.
    specials: Vec<Token>,
    bos: Option<Token>,
    eos: Option<Token>,
    add_bos: bool,
    add_eos: bool,
}

fn err(msg: impl Into<String>) -> Error {
    Error(msg.into())
}

fn get_bool(g: &Gguf, key: &str) -> Option<bool> {
    match g.get(key) {
        Some(Value::Bool(b)) => Some(*b),
        _ => None,
    }
}

impl Tokenizer {
    /// Build the tokenizer a GGUF describes. Refuses, with the reason, a
    /// tokenizer it doesn't support rather than tokenizing differently from
    /// llama.cpp.
    pub fn from_gguf(g: &Gguf) -> Result<Tokenizer> {
        let model = g
            .get_str("tokenizer.ggml.model")
            .ok_or_else(|| err("the model has no tokenizer (tokenizer.ggml.model)"))?;
        if model != "gpt2" {
            return Err(err(format!(
                "tokenizer type {model:?} isn't supported yet (only byte-level BPE, \"gpt2\")"
            )));
        }
        let pre = g.get_str("tokenizer.ggml.pre").unwrap_or("default");
        if !QWEN2_PRE.contains(&pre) {
            return Err(err(format!(
                "pre-tokenizer {pre:?} isn't supported yet (only Qwen's, \"qwen2\")"
            )));
        }
        for key in [
            "tokenizer.ggml.normalizer.nfc",
            "tokenizer.ggml.normalizer.lowercase",
            "tokenizer.ggml.normalizer.strip_accents",
        ] {
            if get_bool(g, key) == Some(true) {
                return Err(err(format!("{key} isn't supported yet")));
            }
        }

        let texts: Vec<String> = g
            .get("tokenizer.ggml.tokens")
            .and_then(Value::as_array)
            .ok_or_else(|| err("the model has no token list (tokenizer.ggml.tokens)"))?
            .iter()
            .map(|v| v.as_str().map(str::to_string))
            .collect::<Option<_>>()
            .ok_or_else(|| err("tokenizer.ggml.tokens holds something other than text"))?;
        if texts.is_empty() || Token::try_from(texts.len()).is_err() {
            return Err(err(format!("a vocabulary of {} tokens", texts.len())));
        }
        let mut attrs = match g.get("tokenizer.ggml.token_type").and_then(Value::as_array) {
            None => vec![attr::NORMAL; texts.len()],
            Some(types) if types.len() == texts.len() => types
                .iter()
                .map(|v| v.as_u64().map_or(0, attr_of_type))
                .collect(),
            Some(types) => {
                return Err(err(format!(
                    "{} token types for {} tokens",
                    types.len(),
                    texts.len()
                )));
            }
        };
        for (text, a) in texts.iter().zip(attrs.iter_mut()) {
            if ALWAYS_CONTROL.contains(&text.as_str()) {
                *a |= attr::CONTROL;
            }
        }

        let merges: Vec<(String, String)> = g
            .get("tokenizer.ggml.merges")
            .and_then(Value::as_array)
            .ok_or_else(|| err("the model has no BPE merges (tokenizer.ggml.merges)"))?
            .iter()
            .map(|v| {
                let m = v.as_str()?;
                // "a b": the pair is split at the first space (byte-level
                // tokens hold no raw spaces)
                let (a, b) = m.split_once(' ')?;
                Some((a.to_string(), b.to_string()))
            })
            .collect::<Option<_>>()
            .ok_or_else(|| err("a BPE merge isn't two tokens separated by a space"))?;

        // A text listed twice keeps its first id, as llama.cpp's lookup does.
        let mut vocab = Vocab::default();
        for (id, t) in texts.iter().enumerate() {
            vocab.entry(t.clone()).or_insert(id as u32);
        }
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .build()
            .map_err(|e| err(format!("building the BPE model: {e}")))?;
        let split = Split::new(
            SplitPattern::Regex(QWEN2_SPLIT.into()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(|e| err(format!("the pre-tokenizer regex: {e}")))?;
        let mut tok = tokenizers::Tokenizer::new(bpe);
        tok.with_pre_tokenizer(Some(PreTokenizerWrapper::Sequence(Sequence::new(vec![
            PreTokenizerWrapper::Split(split),
            PreTokenizerWrapper::ByteLevel(ByteLevel::new(false, false, false)),
        ]))));

        let mut specials: Vec<Token> = (0..texts.len())
            .filter(|&i| attrs[i] & (attr::CONTROL | attr::USER_DEFINED | attr::UNKNOWN) != 0)
            .filter(|&i| !texts[i].is_empty())
            .map(|i| i as Token)
            .collect();
        // longest first; equal lengths keep id order (llama.cpp's sort isn't
        // stable, but equal-length special texts can't both match at one place)
        specials.sort_by_key(|&t| std::cmp::Reverse(texts[t as usize].len()));

        let id = |key: &str| -> Result<Option<Token>> {
            match g.get_u64(key) {
                None => Ok(None),
                Some(v) if (v as usize) < texts.len() => Ok(Some(v as Token)),
                Some(v) => Err(err(format!("{key} = {v} is outside the vocabulary"))),
            }
        };
        let bos = id("tokenizer.ggml.bos_token_id")?;
        let eos = id("tokenizer.ggml.eos_token_id")?;
        // llama.cpp's default for these tokenizers is to add neither
        let add_bos = get_bool(g, "tokenizer.ggml.add_bos_token").unwrap_or(false);
        let add_eos = get_bool(g, "tokenizer.ggml.add_eos_token").unwrap_or(false);
        if add_bos && bos.is_none() {
            return Err(err("the model asks for a BOS token but names none"));
        }
        if add_eos && eos.is_none() {
            return Err(err("the model asks for an EOS token but names none"));
        }

        Ok(Tokenizer {
            bpe: tok,
            texts,
            attrs,
            specials,
            bos,
            eos,
            add_bos,
            add_eos,
        })
    }

    /// How many tokens the vocabulary has.
    pub fn n_vocab(&self) -> usize {
        self.texts.len()
    }

    /// Text to tokens, as llama.cpp's `llama_tokenize` with `add_special`
    /// and `parse_special` both set to `special`: with it, BOS/EOS are added
    /// as the model asks and control tokens written in the text are read as
    /// themselves. User-defined tokens (Qwen 3's `<think>`) are always read
    /// as themselves, as in llama.cpp and Hugging Face.
    pub fn tokenize(&self, text: &str, special: bool) -> Result<Vec<Token>> {
        let mut out = Vec::new();
        if special && self.add_bos {
            out.extend(self.bos);
        }
        for frag in self.partition(text, special) {
            match frag {
                Fragment::Token(t) => out.push(t),
                Fragment::Text(s) => {
                    let enc = self
                        .bpe
                        .encode(s, false)
                        .map_err(|e| err(format!("tokenizing: {e}")))?;
                    out.extend(enc.get_ids().iter().map(|&i| i as Token));
                }
            }
        }
        if special && self.add_eos {
            out.extend(self.eos);
        }
        Ok(out)
    }

    /// Split special tokens out of `text`, as llama.cpp's
    /// `tokenizer_st_partition`: each special token in turn, longest first,
    /// is cut out of every stretch of text not yet cut. Control and unknown
    /// tokens only when `parse_special`.
    fn partition<'t>(&self, text: &'t str, parse_special: bool) -> Vec<Fragment<'t>> {
        let mut frags = if text.is_empty() {
            Vec::new()
        } else {
            vec![Fragment::Text(text)]
        };
        for &t in &self.specials {
            let a = self.attrs[t as usize];
            if !parse_special && a & (attr::CONTROL | attr::UNKNOWN) != 0 {
                continue;
            }
            let needle = self.texts[t as usize].as_str();
            if !frags
                .iter()
                .any(|f| matches!(f, Fragment::Text(s) if s.contains(needle)))
            {
                continue;
            }
            let mut next = Vec::with_capacity(frags.len() + 2);
            for f in frags {
                let Fragment::Text(mut rest) = f else {
                    next.push(f);
                    continue;
                };
                while let Some(at) = rest.find(needle) {
                    if at > 0 {
                        next.push(Fragment::Text(&rest[..at]));
                    }
                    next.push(Fragment::Token(t));
                    rest = &rest[at + needle.len()..];
                }
                if !rest.is_empty() {
                    next.push(Fragment::Text(rest));
                }
            }
            frags = next;
        }
        frags
    }

    /// One token's bytes, as llama.cpp's `llama_token_to_piece` with no
    /// stripping: control and unknown tokens give nothing unless `special`;
    /// control, unknown and user-defined tokens render as their text;
    /// ordinary tokens are decoded from byte-level BPE's characters back to
    /// bytes. An id outside the vocabulary gives nothing.
    pub fn piece(&self, t: Token, special: bool) -> Vec<u8> {
        let Some(i) = usize::try_from(t).ok().filter(|&i| i < self.texts.len()) else {
            return Vec::new();
        };
        let a = self.attrs[i];
        let text = &self.texts[i];
        if !special && a & (attr::CONTROL | attr::UNKNOWN) != 0 {
            return Vec::new();
        }
        if a & (attr::CONTROL | attr::UNKNOWN | attr::USER_DEFINED) != 0 {
            return text.as_bytes().to_vec();
        }
        if a & attr::NORMAL != 0 {
            return decode_byte_level(text);
        }
        // byte, unused and undefined tokens: llama.cpp renders nothing for
        // these in a byte-level BPE vocabulary
        Vec::new()
    }
}

/// A stretch of input: text still to be BPE-tokenized, or a special token
/// already cut out.
#[derive(Debug, PartialEq)]
enum Fragment<'t> {
    Text(&'t str),
    Token(Token),
}

/// GPT-2's byte-to-character table, reversed: byte-level BPE writes each
/// byte as a printable character; this gives the byte back.
fn char_to_byte(c: char) -> Option<u8> {
    let c = c as u32;
    let printable = |b: u32| {
        (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b)
    };
    if c <= 0xff && printable(c) {
        return Some(c as u8);
    }
    // the other bytes, in order, map to 256, 257, ...
    let n = c.checked_sub(256)?;
    (0u32..=0xff)
        .filter(|&b| !printable(b))
        .nth(n as usize)
        .map(|b| b as u8)
}

/// A byte-level BPE token's text back to its bytes, as llama.cpp's
/// `llama_decode_text`, including its marker for a character that isn't in
/// the table.
fn decode_byte_level(text: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len());
    for c in text.chars() {
        match char_to_byte(c) {
            Some(b) => out.push(b),
            None => {
                let mut buf = [0u8; 4];
                out.extend_from_slice(b"[UNK_BYTE_0x");
                for b in c.encode_utf8(&mut buf).bytes() {
                    out.extend_from_slice(format!("{b:02x}").as_bytes());
                }
                out.extend_from_slice(text.as_bytes());
                out.push(b']');
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_byte_table_round_trips() {
        // 'Ġ' (U+0120) is the space, 'Ċ' (U+010A) the newline
        assert_eq!(char_to_byte('Ġ'), Some(b' '));
        assert_eq!(char_to_byte('Ċ'), Some(b'\n'));
        assert_eq!(char_to_byte('a'), Some(b'a'));
        assert_eq!(char_to_byte('\u{0}'), None);
        let mut seen = [false; 256];
        for c in (0x21u32..0x200).filter_map(char::from_u32) {
            if let Some(b) = char_to_byte(c) {
                assert!(!seen[b as usize], "byte {b} twice");
                seen[b as usize] = true;
            }
        }
        assert!(seen.iter().all(|&s| s), "every byte has a character");
    }

    #[test]
    fn an_unknown_character_is_marked_as_llama_cpp_does() {
        assert_eq!(
            decode_byte_level("€"),
            b"[UNK_BYTE_0xe282ac\xe2\x82\xac]".to_vec()
        );
    }
}
