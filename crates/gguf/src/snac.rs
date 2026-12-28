//! The `config.json` of the SNAC codec an Orpheus model's audio tokens are
//! for. The store checks it when a codec is installed and the decoder when it
//! is loaded, so what installs loads.

use serde_json::{Value, json};

/// What the decoder reads of a codec's `config.json`.
#[derive(Debug, PartialEq, Eq)]
pub struct SnacConfig {
    pub decoder_dim: usize,
    pub rates: Vec<usize>,
    pub latent: usize,
    pub codebook_dim: usize,
    pub noise: bool,
}

/// The config, if the decoder can load it: 24 kHz, three codebooks of 4096
/// at strides 4, 2 and 1, depthwise, without attention. If not, the reason.
pub fn snac_config(data: &Value) -> Result<SnacConfig, String> {
    let number = |v: &Value, max: usize| {
        v.as_u64()
            .filter(|&n| n >= 1 && n <= max as u64)
            .map(|n| n as usize)
    };
    let field = |key: &str, max: usize| {
        data.get(key)
            .and_then(|v| number(v, max))
            .ok_or_else(|| format!("bad {key}"))
    };
    let list = |key: &str| {
        data.get(key)
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty() && a.len() <= 6)
            .and_then(|a| a.iter().map(|v| number(v, 16)).collect::<Option<Vec<_>>>())
            .ok_or_else(|| format!("bad {key}"))
    };
    let is = |key: &str, want: Value| match data.get(key) == Some(&want) {
        true => Ok(()),
        false => Err(format!("{key} must be {want}")),
    };
    is("sampling_rate", json!(24_000))?;
    is("codebook_size", json!(4096))?;
    is("vq_strides", json!([4, 2, 1]))?;
    is("attn_window_size", Value::Null)?;
    is("depthwise", json!(true))?;
    let (encoder, rates) = (list("encoder_rates")?, list("decoder_rates")?);
    let decoder_dim = field("decoder_dim", 2048)?;
    let latent = field("encoder_dim", 256)? << encoder.len();
    let hop = |r: &[usize]| r.iter().try_fold(1usize, |p, &r| p.checked_mul(r));
    if hop(&rates) != hop(&encoder) || hop(&rates).is_none_or(|h| h > 4096) {
        return Err("the encoder's and decoder's rates differ".into());
    }
    if latent > 4096 || !decoder_dim.is_multiple_of(1 << rates.len()) {
        return Err("unsupported widths".into());
    }
    let noise = data
        .get("noise")
        .and_then(Value::as_bool)
        .ok_or("bad noise")?;
    Ok(SnacConfig {
        decoder_dim,
        rates,
        latent,
        codebook_dim: field("codebook_dim", 64)?,
        noise,
    })
}
