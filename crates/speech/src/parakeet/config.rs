//! `config.json` (and `processor_config.json`) of a `parakeet_tdt` model.
//! transformers leaves out of them what is at its default, so absent keys take
//! `ParakeetEncoderConfig`'s and `ParakeetTDTConfig`'s.

use super::features;
use crate::error::{Result, model_err};
use serde_json::Value;

const MAX_DIM: usize = 1 << 16;
const MAX_LAYERS: usize = 1024;
const MAX_VOCAB: usize = 1 << 20;

#[derive(Debug, Clone)]
pub(super) struct Config {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub attention_bias: bool,
    pub convolution_bias: bool,
    pub conv_kernel: usize,
    /// Mel frames per encoder frame.
    pub factor: usize,
    pub channels: usize,
    pub mel_bins: usize,
    pub scale_input: bool,
    pub vocab: usize,
    pub decoder_hidden: usize,
    pub decoder_layers: usize,
    pub max_symbols: usize,
    /// The durations are `0..durations`.
    pub durations: usize,
    pub blank: u32,
    pub pad: Option<u32>,
}

impl Config {
    pub fn parse(json: &Value) -> Result<Config> {
        if json.get("model_type").and_then(Value::as_str) != Some("parakeet_tdt") {
            return model_err("model_type is not \"parakeet_tdt\"");
        }
        let empty = Value::Object(Default::default());
        let encoder = json.get("encoder_config").unwrap_or(&empty);
        let size = |of: &Value, key: &str, default: usize, max: usize| -> Result<usize> {
            match of.get(key) {
                None | Some(Value::Null) => Ok(default),
                Some(v) => match v.as_u64() {
                    Some(v) if v >= 1 && v <= max as u64 => Ok(v as usize),
                    _ => model_err(format!("config.json: {key} = {v} is out of range")),
                },
            }
        };
        let flag = |key: &str, default: bool| -> Result<bool> {
            match encoder.get(key) {
                None | Some(Value::Null) => Ok(default),
                Some(Value::Bool(b)) => Ok(*b),
                Some(v) => model_err(format!("config.json: {key} = {v} is not a boolean")),
            }
        };
        let only = |of: &Value, key: &str, wanted: &str| -> Result<()> {
            match of.get(key) {
                Some(v) if v.as_str() != Some(wanted) => {
                    model_err(format!("config.json: {key} {v} is not supported"))
                }
                _ => Ok(()),
            }
        };
        only(encoder, "hidden_act", "silu")?;
        only(encoder, "subsampler_hidden_act", "relu")?;
        only(json, "hidden_act", "relu")?;

        let hidden = size(encoder, "hidden_size", 1024, MAX_DIM)?;
        let heads = size(encoder, "num_attention_heads", 8, MAX_DIM)?;
        if size(encoder, "num_key_value_heads", heads, MAX_DIM)? != heads {
            return model_err("config.json: grouped attention is not supported");
        }
        let head_dim = size(encoder, "head_dim", hidden / heads, MAX_DIM)?;
        if head_dim == 0 || (encoder.get("head_dim").is_none() && !hidden.is_multiple_of(heads)) {
            return model_err("config.json: hidden_size is not a multiple of the attention heads");
        }
        // the relative positions are sine and cosine pairs
        if !hidden.is_multiple_of(2) {
            return model_err("config.json: hidden_size is odd");
        }
        let conv_kernel = size(encoder, "conv_kernel_size", 9, 1024)?;
        if conv_kernel.is_multiple_of(2) {
            return model_err("config.json: conv_kernel_size is even");
        }
        if size(encoder, "subsampling_conv_kernel_size", 3, 64)? != 3
            || size(encoder, "subsampling_conv_stride", 2, 64)? != 2
        {
            return model_err("config.json: only a subsampling kernel of 3 and stride of 2 work");
        }
        let factor = size(encoder, "subsampling_factor", 8, 16)?;
        if factor < 2 || !factor.is_power_of_two() {
            return model_err("config.json: subsampling_factor is not 2, 4, 8 or 16");
        }
        let mel_bins = size(encoder, "num_mel_bins", 80, 1024)?;
        if !mel_bins.is_multiple_of(factor) {
            return model_err("config.json: num_mel_bins is not a multiple of subsampling_factor");
        }

        let vocab = size(json, "vocab_size", 8193, MAX_VOCAB)?;
        let token = |key: &str, default: u64| -> Result<u32> {
            let v = match json.get(key) {
                None => default,
                Some(v) => v.as_u64().unwrap_or(u64::MAX),
            };
            if v >= vocab as u64 {
                return model_err(format!("config.json: {key} is not in the vocabulary"));
            }
            Ok(v as u32)
        };
        let durations = match json.get("durations") {
            None => 5,
            Some(v) => {
                let list = v.as_array().filter(|a| !a.is_empty() && a.len() <= 64);
                // as transformers, which takes the head's index for the duration
                match list {
                    Some(a)
                        if a.iter()
                            .enumerate()
                            .all(|(i, d)| d.as_u64() == Some(i as u64)) =>
                    {
                        a.len()
                    }
                    _ => return model_err(format!("config.json: durations {v} are not supported")),
                }
            }
        };

        Ok(Config {
            hidden,
            layers: size(encoder, "num_hidden_layers", 24, MAX_LAYERS)?,
            heads,
            head_dim,
            ffn: size(encoder, "intermediate_size", 4096, MAX_DIM * 8)?,
            attention_bias: flag("attention_bias", true)?,
            convolution_bias: flag("convolution_bias", true)?,
            conv_kernel,
            factor,
            channels: size(encoder, "subsampling_conv_channels", 256, MAX_DIM)?,
            mel_bins,
            scale_input: flag("scale_input", true)?,
            vocab,
            decoder_hidden: size(json, "decoder_hidden_size", 640, MAX_DIM)?,
            decoder_layers: size(json, "num_decoder_layers", 2, 64)?,
            max_symbols: size(json, "max_symbols_per_step", 10, 1000)?,
            durations,
            blank: token("blank_token_id", 8192)?,
            pad: match json.get("pad_token_id") {
                Some(Value::Null) => None,
                _ => Some(token("pad_token_id", 2)?),
            },
        })
    }

    /// What `processor_config.json` says of the features must be what
    /// [`features`] computes.
    pub fn check_processor(&self, json: &Value) -> Result<()> {
        let fail = |key: &str, v: &Value| {
            model_err(format!(
                "processor_config.json: {key} = {v} is not supported"
            ))
        };
        if let Some(v) = json.get("decoder_type")
            && !v.is_null()
            && v.as_str() != Some("tdt")
        {
            return fail("decoder_type", v);
        }
        let extractor = json.get("feature_extractor").unwrap_or(json);
        let wanted = [
            ("feature_size", self.mel_bins as f64),
            ("sampling_rate", features::SAMPLE_RATE as f64),
            ("hop_length", features::HOP as f64),
            ("n_fft", features::N_FFT as f64),
            ("win_length", features::WIN as f64),
            ("preemphasis", features::PREEMPHASIS),
            ("padding_value", 0.0),
        ];
        for (key, value) in wanted {
            if let Some(v) = extractor.get(key)
                && v.as_f64() != Some(value)
            {
                return fail(key, v);
            }
        }
        Ok(())
    }
}
