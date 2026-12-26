//! `config.json` and `generation_config.json`. Every size comes from these;
//! nothing depends on a model's name.

use crate::error::{Result, model_err};
use serde_json::Value;
use std::path::Path;

/// Caps on what a config may claim, so a bad file can't overflow the size
/// arithmetic or ask for absurd allocations.
const MAX_DIM: usize = 1 << 16;
const MAX_LAYERS: usize = 1024;
const MAX_VOCAB: usize = 1 << 22;
const MAX_JSON: u64 = 64 << 20;

#[derive(Debug, Clone)]
pub(crate) struct Config {
    pub d_model: usize,
    pub encoder_layers: usize,
    pub decoder_layers: usize,
    pub encoder_heads: usize,
    pub decoder_heads: usize,
    pub encoder_ffn: usize,
    pub decoder_ffn: usize,
    pub mel_bins: usize,
    /// Encoder positions; a window is twice as many mel frames.
    pub audio_ctx: usize,
    pub text_ctx: usize,
    pub vocab: usize,
}

/// What generation needs beyond the shapes. `generation_config.json` wins
/// over `config.json`, key by key.
#[derive(Debug, Clone, Default)]
pub(crate) struct Generation {
    pub suppress_tokens: Option<Vec<i64>>,
    pub begin_suppress_tokens: Option<Vec<i64>>,
    /// `[layer, head]` pairs for word times.
    pub alignment_heads: Option<Vec<(usize, usize)>>,
    pub is_multilingual: Option<bool>,
    /// Token ids of `lang_to_id`, when the file lists them.
    pub language_ids: Option<Vec<i64>>,
    /// Token ids forced by `forced_decoder_ids`.
    pub forced_ids: Option<Vec<i64>>,
}

/// Reads a JSON file of at most [`MAX_JSON`] bytes; `None` if it isn't there.
pub(crate) fn read_json(path: &Path) -> Result<Option<Value>> {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let len = match std::fs::metadata(path) {
        Ok(m) => m.len(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return model_err(format!("{name}: {e}")),
    };
    if len > MAX_JSON {
        return model_err(format!("{name} is too large ({len} bytes)"));
    }
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => return model_err(format!("{name}: {e}")),
    };
    match serde_json::from_slice(&bytes) {
        Ok(v) => Ok(Some(v)),
        Err(e) => model_err(format!("{name}: {e}")),
    }
}

impl Config {
    pub fn parse(json: &Value) -> Result<Config> {
        if let Some(t) = json.get("model_type")
            && t.as_str() != Some("whisper")
        {
            return model_err(format!(
                "model_type {t} is not supported (only \"whisper\")"
            ));
        }
        if let Some(a) = json.get("activation_function")
            && a.as_str() != Some("gelu")
        {
            return model_err(format!("activation_function {a} is not supported"));
        }
        if json.get("scale_embedding").and_then(Value::as_bool) == Some(true) {
            return model_err("scale_embedding is not supported");
        }
        let get = |key: &str, max: usize| -> Result<usize> {
            match json.get(key).and_then(Value::as_u64) {
                Some(v) if v >= 1 && v <= max as u64 => Ok(v as usize),
                Some(v) => model_err(format!("config.json: {key} = {v} is out of range")),
                None => model_err(format!("config.json: {key} is missing or not a number")),
            }
        };
        let c = Config {
            d_model: get("d_model", MAX_DIM)?,
            encoder_layers: get("encoder_layers", MAX_LAYERS)?,
            decoder_layers: get("decoder_layers", MAX_LAYERS)?,
            encoder_heads: get("encoder_attention_heads", MAX_DIM)?,
            decoder_heads: get("decoder_attention_heads", MAX_DIM)?,
            encoder_ffn: get("encoder_ffn_dim", MAX_DIM * 8)?,
            decoder_ffn: get("decoder_ffn_dim", MAX_DIM * 8)?,
            mel_bins: get("num_mel_bins", 1024)?,
            audio_ctx: get("max_source_positions", MAX_DIM)?,
            text_ctx: get("max_target_positions", MAX_DIM)?,
            vocab: get("vocab_size", MAX_VOCAB)?,
        };
        if !c.d_model.is_multiple_of(c.encoder_heads) || !c.d_model.is_multiple_of(c.decoder_heads)
        {
            return model_err("config.json: d_model is not a multiple of the attention heads");
        }
        if c.text_ctx < 8 {
            return model_err("config.json: max_target_positions is too small");
        }
        Ok(c)
    }
}

impl Generation {
    pub fn parse(config: &Value, generation: Option<&Value>, c: &Config) -> Result<Generation> {
        let get = |key: &str| {
            generation
                .and_then(|g| g.get(key))
                .filter(|v| !v.is_null())
                .or_else(|| config.get(key).filter(|v| !v.is_null()))
        };
        let ids = |key: &str| -> Result<Option<Vec<i64>>> {
            let Some(v) = get(key) else { return Ok(None) };
            v.as_array()
                .and_then(|a| a.iter().map(Value::as_i64).collect())
                .map(Some)
                .ok_or_else(|| crate::Error::Model(format!("{key} is not a list of token ids")))
        };
        let alignment_heads = match get("alignment_heads") {
            None => None,
            Some(v) => {
                let pair = |p: &Value| -> Option<(usize, usize)> {
                    let p = p.as_array().filter(|p| p.len() == 2)?;
                    let layer = usize::try_from(p[0].as_u64()?).ok()?;
                    let head = usize::try_from(p[1].as_u64()?).ok()?;
                    (layer < c.decoder_layers && head < c.decoder_heads).then_some((layer, head))
                };
                match v.as_array().and_then(|a| a.iter().map(pair).collect()) {
                    Some(heads) => Some(heads),
                    None => return model_err("alignment_heads does not fit the decoder"),
                }
            }
        };
        let forced_ids = get("forced_decoder_ids")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|p| p.get(1).and_then(Value::as_i64))
                    .collect()
            });
        Ok(Generation {
            suppress_tokens: ids("suppress_tokens")?,
            begin_suppress_tokens: ids("begin_suppress_tokens")?,
            alignment_heads: alignment_heads.filter(|h: &Vec<_>| !h.is_empty()),
            is_multilingual: get("is_multilingual").and_then(Value::as_bool),
            language_ids: get("lang_to_id")
                .and_then(Value::as_object)
                .map(|m| m.values().filter_map(Value::as_i64).collect()),
            forced_ids,
        })
    }
}
