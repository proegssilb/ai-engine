//! The model's `tokenizer.json`: BPE encoding through the `tokenizers` crate,
//! byte-level decoding, and Whisper's special tokens, all found by their
//! text.

use super::config::{Config, Generation};
use crate::error::{Error, Result, model_err};
use crate::languages::LANGUAGES;
use crate::weights::read_json;
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

/// openai-whisper's `non_speech_tokens` symbols.
const SYMBOLS: &str = "\"#()*+/:;<=>@[\\]^_`{|}~「」『』";
const SYMBOL_RUNS: &str = "<< >> <<< >>> -- --- -( -[ (' (\" (( )) ((( ))) [[ ]] {{ }} ♪♪ ♪♪♪";
const MUSIC: &str = "♩♪♫♬♭♮♯";

pub(crate) struct Tokenizer {
    inner: tokenizers::Tokenizer,
    /// The bytes each id decodes to.
    bytes: Vec<Vec<u8>>,
    pub eot: u32,
    pub sot: u32,
    pub translate: Option<u32>,
    pub transcribe: Option<u32>,
    pub sot_lm: Option<u32>,
    pub sot_prev: Option<u32>,
    pub no_speech: Option<u32>,
    pub no_timestamps: u32,
    pub timestamp_begin: u32,
    /// `(code, token)` for the languages the model has; empty when it is
    /// English-only.
    pub languages: Vec<(&'static str, u32)>,
}

/// GPT-2's byte-to-character table, inverted.
fn byte_of_char() -> HashMap<char, u8> {
    let printable = |b: u32| matches!(b, 33..=126 | 161..=172 | 174..=255);
    let mut next = 256;
    (0..256u32)
        .filter_map(|b| {
            let c = if printable(b) {
                b
            } else {
                next += 1;
                next - 1
            };
            char::from_u32(c).map(|c| (c, b as u8))
        })
        .collect()
}

impl Tokenizer {
    pub fn load(dir: &Path, cfg: &Config, generation: &Generation) -> Result<Tokenizer> {
        let Some(json) = read_json(&dir.join("tokenizer.json"))? else {
            return model_err("tokenizer.json is missing");
        };
        let inner = tokenizers::Tokenizer::from_bytes(json.to_string().as_bytes())
            .map_err(|e| Error::Model(format!("tokenizer.json: {e}")))?;

        let mut added: HashMap<u32, &str> = HashMap::new();
        for t in json
            .get("added_tokens")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            if let (Some(id), Some(text)) = (
                t.get("id").and_then(Value::as_u64),
                t.get("content").and_then(Value::as_str),
            ) && let Ok(id) = u32::try_from(id)
            {
                added.insert(id, text);
            }
        }

        let find = |text: &str| {
            inner
                .token_to_id(text)
                .filter(|&id| (id as usize) < cfg.vocab)
        };
        let need = |text: &str| {
            find(text).ok_or_else(|| Error::Model(format!("tokenizer.json has no {text}")))
        };
        let eot = need("<|endoftext|>")?;
        let sot = need("<|startoftranscript|>")?;
        let no_timestamps = need("<|notimestamps|>")?;
        // Older files leave the timestamps out; they follow <|notimestamps|>.
        let timestamp_begin = find("<|0.00|>").unwrap_or(no_timestamps + 1);
        if timestamp_begin <= no_timestamps
            || eot >= sot
            || sot >= no_timestamps
            || (timestamp_begin as usize) >= cfg.vocab
        {
            return model_err("tokenizer.json's special tokens are not laid out as Whisper's");
        }
        let translate = find("<|translate|>");
        let transcribe = find("<|transcribe|>");

        let mut languages: Vec<(&'static str, u32)> = LANGUAGES
            .iter()
            .filter_map(|&(code, _)| find(&format!("<|{code}|>")).map(|id| (code, id)))
            .filter(|&(_, id)| id > sot && id < no_timestamps)
            .filter(|&(_, id)| {
                generation
                    .language_ids
                    .as_ref()
                    .is_none_or(|ids| ids.is_empty() || ids.contains(&i64::from(id)))
            })
            .collect();
        languages.sort_by_key(|&(_, id)| id);
        // What says a model is multilingual: its generation config; else an
        // old config's forced tokens, which name a language or task only for
        // a multilingual model; else whether there are language tokens.
        let multilingual = generation.is_multilingual.unwrap_or_else(|| {
            if generation
                .language_ids
                .as_ref()
                .is_some_and(|l| !l.is_empty())
            {
                return true;
            }
            match &generation.forced_ids {
                Some(forced) if !forced.is_empty() => {
                    forced.iter().any(|&id| id != i64::from(no_timestamps))
                }
                _ => !languages.is_empty(),
            }
        });
        if !multilingual {
            languages.clear();
        } else if languages.is_empty() || transcribe.is_none() || translate.is_none() {
            return model_err("a multilingual model without language or task tokens");
        }

        let map = byte_of_char();
        let size = inner.get_vocab_size(true).min(cfg.vocab);
        let bytes = (0..size as u32)
            .map(|id| {
                if let Some(text) = added.get(&id) {
                    return text.as_bytes().to_vec();
                }
                let token = inner.id_to_token(id).unwrap_or_default();
                token
                    .chars()
                    .map(|c| map.get(&c).copied())
                    .collect::<Option<Vec<u8>>>()
                    .unwrap_or_else(|| token.into_bytes())
            })
            .collect();

        Ok(Tokenizer {
            eot,
            sot,
            translate,
            transcribe,
            sot_lm: find("<|startoflm|>"),
            sot_prev: find("<|startofprev|>"),
            no_speech: find("<|nospeech|>").or_else(|| find("<|nocaptions|>")),
            no_timestamps,
            timestamp_begin,
            languages,
            inner,
            bytes,
        })
    }

    /// The text of `ids`; timestamps are left out, and bytes that don't make
    /// a character become U+FFFD.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut out = Vec::new();
        for &id in ids {
            if id < self.timestamp_begin
                && let Some(b) = self.bytes.get(id as usize)
            {
                out.extend_from_slice(b);
            }
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self
            .inner
            .encode(text, false)
            .map_err(|e| Error::Model(format!("tokenizing: {e}")))?;
        Ok(encoding.get_ids().to_vec())
    }

    /// openai-whisper's `non_speech_tokens`, for a model whose configs list
    /// no `suppress_tokens`.
    pub fn non_speech_tokens(&self) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        for text in [" -", " '"] {
            out.extend(self.encode(text)?.first());
        }
        let symbols = SYMBOLS
            .chars()
            .map(|c| c.to_string())
            .chain(SYMBOL_RUNS.split(' ').map(str::to_string))
            .chain(MUSIC.chars().map(|c| c.to_string()));
        for symbol in symbols {
            let music = MUSIC.contains(&symbol) && symbol.chars().count() == 1;
            for text in [symbol.clone(), format!(" {symbol}")] {
                let ids = self.encode(&text)?;
                if ids.len() == 1 || music {
                    out.extend(ids.first());
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        Ok(out)
    }
}
