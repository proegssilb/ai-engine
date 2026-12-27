//! `config.json` in the publisher's layout (`flow_lm`, `mimi`, `conditioners`,
//! `fuser`), and `generation_config.json`. Sizes come from here; a layout this
//! code does not compute is refused by name.

use crate::error::{Result, model_err};
use crate::weights::read_json;
use serde_json::Value;
use std::path::Path;

/// Caps on what a config may claim.
const MAX_DIM: usize = 1 << 14;
const MAX_LAYERS: usize = 64;
/// The most samples one latent frame may decode to.
const MAX_FRAME_SAMPLES: usize = 1 << 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Gelu {
    Erf,
    Tanh,
}

/// A causal transformer: the flow LM's backbone, or the codec's.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Stack {
    pub d_model: usize,
    pub heads: usize,
    pub layers: usize,
    pub ffn: usize,
    pub max_period: f32,
    pub gelu: Gelu,
}

#[derive(Debug, Clone)]
pub(crate) struct Mimi {
    pub dimension: usize,
    pub quantizer_dimension: usize,
    pub n_filters: usize,
    pub n_residual_layers: usize,
    pub ratios: Vec<usize>,
    pub kernel_size: usize,
    pub last_kernel_size: usize,
    pub residual_kernel_size: usize,
    pub dilation_base: usize,
    pub compress: usize,
    pub transformer: Stack,
    /// Steps a query sees, itself included.
    pub context: usize,
    /// Transformer steps one latent frame becomes.
    pub upsample: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct Config {
    pub flow: Stack,
    pub flow_dim: usize,
    pub flow_depth: usize,
    pub latent: usize,
    /// Rows of the text embedding.
    pub text_rows: usize,
    pub mimi: Mimi,
    pub sample_rate: u32,
    pub frame_rate: f64,
    pub temperature: f32,
    pub eos_threshold: f32,
    /// Rows and width of the speaker-count table, and the row always used.
    pub speakers_rows: usize,
    pub speakers_dim: usize,
    pub speakers_value: usize,
    pub duration_dim: usize,
}

fn count(json: &Value, at: &str, key: &str, max: usize) -> Result<usize> {
    match json.get(key).and_then(Value::as_u64) {
        Some(n) if n >= 1 && n <= max as u64 => Ok(n as usize),
        Some(n) => model_err(format!("config.json: {at}{key} = {n} is out of range")),
        None => model_err(format!("config.json: {at}{key} is missing or not a number")),
    }
}

fn positive(json: &Value, at: &str, key: &str) -> Result<f64> {
    match json.get(key).and_then(Value::as_f64) {
        Some(n) if n > 0.0 && n <= 1e9 => Ok(n),
        _ => model_err(format!("config.json: {at}{key} is missing or not positive")),
    }
}

fn object<'a>(json: &'a Value, key: &str) -> Result<&'a Value> {
    match json.get(key) {
        Some(v) if v.is_object() => Ok(v),
        _ => model_err(format!("config.json: {key} is missing")),
    }
}

fn gelu(json: &Value, at: &str) -> Result<Gelu> {
    match json.get("gelu").and_then(Value::as_str) {
        Some("erf") => Ok(Gelu::Erf),
        Some("tanh") => Ok(Gelu::Tanh),
        _ => model_err(format!("config.json: {at}gelu must be \"erf\" or \"tanh\"")),
    }
}

/// Values of the optional keys that change the network when they are not the
/// default.
fn only(json: &Value, at: &str, key: &str, allowed: &[Value]) -> Result<()> {
    match json.get(key) {
        None | Some(Value::Null) => Ok(()),
        Some(v) if allowed.contains(v) => Ok(()),
        Some(v) => model_err(format!("config.json: {at}{key} = {v} is not supported")),
    }
}

fn stack(s: Stack, at: &str) -> Result<Stack> {
    if !s.d_model.is_multiple_of(s.heads) || !(s.d_model / s.heads).is_multiple_of(2) {
        return model_err(format!(
            "config.json: {at}: the width must split into heads of an even size"
        ));
    }
    Ok(s)
}

impl Config {
    pub fn load(dir: &Path) -> Result<Config> {
        let Some(json) = read_json(&dir.join("config.json"))? else {
            return model_err("config.json is missing");
        };
        let generation = read_json(&dir.join("generation_config.json"))?;
        Config::parse(&json, generation.as_ref())
    }

    pub fn parse(json: &Value, generation: Option<&Value>) -> Result<Config> {
        if let Some(t) = json.get("model_type")
            && t.as_str() != Some("gradium_phonon_tts")
        {
            return model_err(format!(
                "model_type {t} is not supported (only \"gradium_phonon_tts\")"
            ));
        }
        let f = object(json, "flow_lm")?;
        let at = "flow_lm.";
        let latent = count(f, at, "ldim", MAX_DIM)?;
        let flow = stack(
            Stack {
                d_model: count(f, at, "d_model", MAX_DIM)?,
                heads: count(f, at, "num_heads", MAX_DIM)?,
                layers: count(f, at, "num_layers", MAX_LAYERS)?,
                ffn: count(f, at, "dim_feedforward", MAX_DIM)?,
                max_period: positive(f, at, "max_period")? as f32,
                gelu: gelu(f, at)?,
            },
            "flow_lm",
        )?;
        only(f, at, "time_rms_norm", &["rms".into()])?;
        if f.get("time_rms_norm").is_none() {
            return model_err("config.json: flow_lm.time_rms_norm must be \"rms\"");
        }
        only(f, at, "flow_type", &["lsd".into()])?;
        only(f, at, "z_dim", &[])?;
        only(f, at, "attn_dim", &[flow.d_model.into()])?;
        only(f, at, "num_kv_heads", &[flow.heads.into()])?;
        only(f, at, "insert_bos_before_voice", &[false.into()])?;

        let m = object(json, "mimi")?;
        let at = "mimi.";
        only(m, at, "channels", &[1.into()])?;
        only(
            m,
            at,
            "downsample_channel_wise",
            &[false.into(), true.into()],
        )?;
        only(m, at, "inner_dim", &[latent.into()])?;
        let dimension = count(m, at, "dimension", MAX_DIM)?;
        only(m, at, "decoder_dimension", &[dimension.into()])?;
        only(m, at, "quantizer_output_dimension", &[dimension.into()])?;
        let ratios: Option<Vec<usize>> = m.get("ratios").and_then(Value::as_array).and_then(|a| {
            a.iter()
                .map(|r| {
                    r.as_u64()
                        .filter(|r| (2..=64).contains(r))
                        .map(|r| r as usize)
                })
                .collect()
        });
        let Some(ratios) = ratios.filter(|r| !r.is_empty() && r.len() <= 8) else {
            return model_err("config.json: mimi.ratios is missing or out of range");
        };
        let n_filters = count(m, at, "n_filters", MAX_DIM)?;
        let compress = count(m, at, "compress", MAX_DIM)?;
        let widest = n_filters.saturating_mul(1 << ratios.len());
        if widest > MAX_DIM || n_filters < compress || !n_filters.is_multiple_of(compress) {
            return model_err("config.json: mimi.n_filters and compress do not fit the ratios");
        }
        let sample_rate = count(m, at, "sample_rate", 192_000)?;
        let frame_rate = positive(m, at, "frame_rate")?;
        let samples = sample_rate as f64 / frame_rate;
        let hop = ratios.iter().try_fold(1usize, |p, &r| p.checked_mul(r));
        let upsample = hop.filter(|&hop| {
            samples.fract() == 0.0
                && samples <= MAX_FRAME_SAMPLES as f64
                && (samples as usize).is_multiple_of(hop)
        });
        let Some(hop) = upsample else {
            return model_err("config.json: mimi.sample_rate, frame_rate and ratios do not agree");
        };
        let upsample = samples as usize / hop;
        let transformer = stack(
            Stack {
                d_model: count(m, at, "transformer_d_model", MAX_DIM)?,
                heads: count(m, at, "transformer_num_heads", MAX_DIM)?,
                layers: count(m, at, "transformer_num_layers", MAX_LAYERS)?,
                ffn: count(m, at, "transformer_dim_feedforward", MAX_DIM)?,
                max_period: positive(m, at, "transformer_max_period")? as f32,
                gelu: gelu(m, at)?,
            },
            "mimi transformer",
        )?;
        if transformer.d_model != dimension || upsample < 2 {
            return model_err("config.json: this mimi layout is not supported");
        }
        let residual_kernel_size = count(m, at, "residual_kernel_size", 63)?;
        let n_residual_layers = count(m, at, "n_residual_layers", 8)?;
        let dilation_base = count(m, at, "dilation_base", 8)?;
        let mimi = Mimi {
            dimension,
            quantizer_dimension: count(m, at, "quantizer_dimension", MAX_DIM)?,
            n_filters,
            n_residual_layers,
            ratios,
            kernel_size: count(m, at, "kernel_size", 63)?,
            last_kernel_size: count(m, at, "last_kernel_size", 63)?,
            residual_kernel_size,
            dilation_base,
            compress,
            transformer,
            context: count(m, at, "transformer_context", 1 << 13)?,
            upsample,
        };
        if mimi.quantizer_dimension != latent {
            return model_err("config.json: mimi.quantizer_dimension differs from flow_lm.ldim");
        }

        if json.get("lsd_decode_steps").and_then(Value::as_u64) != Some(1) {
            return model_err("config.json: lsd_decode_steps must be 1");
        }
        let finite = |v: Option<&Value>| v.and_then(Value::as_f64).filter(|x| x.is_finite());
        let Some(eos_threshold) = finite(json.get("eos_threshold")) else {
            return model_err("config.json: eos_threshold is missing");
        };
        let mut temperature = json.get("temp").map_or(Some(0.3), |v| finite(Some(v)));
        if let Some(t) = generation.and_then(|g| g.get("temperature"))
            && !t.is_null()
        {
            temperature = finite(Some(t));
        }
        let Some(temperature) = temperature.filter(|t| (0.0..=100.0).contains(t)) else {
            return model_err("the sampling temperature is not a number of 0 or more");
        };

        // the two conditions summed into every audio frame, and the two that
        // go in front of them
        let unsupported = || model_err("config.json: unsupported conditioning layout");
        let names = |key: &str| -> Vec<&str> {
            json.get("fuser")
                .and_then(|f| f.get(key))
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_str).collect())
                .unwrap_or_default()
        };
        if names("sum") != ["num_speakers", "duration_delta"]
            || names("prepend") != ["transcript_in_segment", "speaker_wavs"]
        {
            return unsupported();
        }
        let Some([speakers, duration]) = json
            .get("conditioners")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
        else {
            return unsupported();
        };
        let kind = |c: &Value, t: &str, name: &str| {
            c.get("type").and_then(Value::as_str) == Some(t)
                && c.get("name").and_then(Value::as_str) == Some(name)
        };
        if !kind(speakers, "lut", "num_speakers") || !kind(duration, "continuous", "duration_delta")
        {
            return unsupported();
        }
        let lut = object(speakers, "lut")?;
        let at = "conditioners.lut.";
        // without a value given, training and both runtimes use one speaker
        let speakers_value = lut
            .get("possible_values")
            .and_then(Value::as_array)
            .and_then(|a| a.iter().position(|v| v.as_str() == Some("1")));
        let Some(speakers_value) = speakers_value else {
            return unsupported();
        };
        let speakers_rows = count(lut, at, "n_bins", MAX_DIM)? + 1;
        let speakers_dim = count(lut, at, "dim", MAX_DIM)?;
        if speakers_value >= speakers_rows {
            return unsupported();
        }
        let continuous = object(duration, "continuous")?;
        let duration_dim = count(continuous, "conditioners.continuous.", "dim", MAX_DIM)?;
        if duration_dim < 4 || !duration_dim.is_multiple_of(2) {
            return unsupported();
        }

        Ok(Config {
            flow,
            flow_dim: count(f, "flow_lm.", "flow_dim", MAX_DIM)?,
            flow_depth: count(f, "flow_lm.", "flow_depth", MAX_LAYERS)?,
            latent,
            text_rows: count(f, "flow_lm.", "n_bins", 1 << 22)? + 1,
            mimi,
            sample_rate: sample_rate as u32,
            frame_rate,
            temperature: temperature as f32,
            eos_threshold: eos_threshold as f32,
            speakers_rows,
            speakers_dim,
            speakers_value,
            duration_dim,
        })
    }
}
