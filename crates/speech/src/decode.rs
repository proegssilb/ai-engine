//! One window's decoding, as openai-whisper's `decoding.py` does it: the
//! logit filters, greedy or temperature sampling, and the average log
//! probability.

use crate::error::{Result, model_err};

/// What the filters need to know about a model and request.
pub(crate) struct Rules {
    pub eot: u32,
    pub no_timestamps: u32,
    pub timestamp_begin: u32,
    /// Tokens never produced.
    pub suppress: Vec<u32>,
    /// Tokens not produced first.
    pub begin_suppress: Vec<u32>,
    /// The first timestamp may be at most this many steps after the start.
    pub max_initial_timestamp: Option<u32>,
}

fn blank(logits: &mut [f32], from: usize, to: usize) {
    let to = to.min(logits.len());
    if from < to {
        logits[from..to].fill(f32::NEG_INFINITY);
    }
}

fn blank_ids(logits: &mut [f32], ids: &[u32]) {
    for &id in ids {
        if let Some(v) = logits.get_mut(id as usize) {
            *v = f32::NEG_INFINITY;
        }
    }
}

fn log_sum_exp(values: &[f32]) -> f32 {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if max == f32::NEG_INFINITY {
        return max;
    }
    max + values.iter().map(|v| (v - max).exp()).sum::<f32>().ln()
}

pub(crate) fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let total = log_sum_exp(logits);
    logits.iter().map(|v| v - total).collect()
}

/// Applies `SuppressBlank`, `SuppressTokens` and `ApplyTimestampRules` to the
/// next token's logits, given the tokens `sampled` so far in this window.
pub(crate) fn apply_rules(rules: &Rules, sampled: &[u32], logits: &mut [f32]) {
    let ts = rules.timestamp_begin;
    let n = logits.len();
    if sampled.is_empty() {
        blank_ids(logits, &rules.begin_suppress);
    }
    blank_ids(logits, &rules.suppress);
    blank_ids(logits, &[rules.no_timestamps]);

    // timestamps come in pairs, except directly before the end
    let last_was = sampled.last().is_some_and(|&t| t >= ts);
    let penultimate_was = sampled.len() < 2 || sampled[sampled.len() - 2] >= ts;
    if last_was {
        if penultimate_was {
            blank(logits, ts as usize, n);
        } else {
            blank(logits, 0, rules.eot as usize);
        }
    }
    // they never go back, and every segment has a length
    if let Some(&last) = sampled.iter().rev().find(|&&t| t >= ts) {
        let floor = if last_was && !penultimate_was {
            last
        } else {
            last + 1
        };
        blank(logits, ts as usize, floor as usize);
    }
    if sampled.is_empty() {
        blank(logits, 0, ts as usize);
        if let Some(max) = rules.max_initial_timestamp {
            blank(logits, (ts as usize).saturating_add(max as usize + 1), n);
        }
    }
    // if timestamps together are likelier than any one other token, take one
    let logprobs = log_softmax(logits);
    let split = (ts as usize).min(n);
    let timestamps = log_sum_exp(&logprobs[split..]);
    let text = logprobs[..split]
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    if timestamps > text {
        blank(logits, 0, split);
    }
}

/// splitmix64: small, and the same stream for the same seed everywhere.
pub(crate) struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    /// Uniform in [0, 1).
    pub(crate) fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The likeliest token, or a draw from `softmax(logits / temperature)`.
/// `None` if every token is suppressed.
pub(crate) fn pick(logits: &[f32], temperature: f32, rng: &mut Rng) -> Option<u32> {
    let mut best = None;
    let mut max = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > max {
            (best, max) = (Some(i as u32), v);
        }
    }
    best?;
    if temperature <= 0.0 {
        return best;
    }
    let t = f64::from(temperature);
    let weight = |v: f32| ((f64::from(v) - f64::from(max)) / t).exp();
    let total: f64 = logits.iter().map(|&v| weight(v)).sum();
    let mut left = rng.uniform() * total;
    for (i, &v) in logits.iter().enumerate() {
        let w = weight(v);
        if w > 0.0 {
            if left < w {
                return Some(i as u32);
            }
            left -= w;
        }
    }
    best
}

/// The tokens sampled for a window, up to the end token.
pub(crate) struct Sampled {
    pub tokens: Vec<u32>,
    /// Sum of the chosen tokens' log probabilities over `tokens + 1`.
    pub avg_logprob: f32,
}

/// Samples until the end token, `max_new` tokens, or `room` tokens (what the
/// decoder's context still takes). `next` gives the logits after the last
/// token it is given (`None` on the first call).
pub(crate) fn sample(
    rules: &Rules,
    temperature: f32,
    rng: &mut Rng,
    max_new: usize,
    room: usize,
    mut next: impl FnMut(Option<u32>) -> Result<Vec<f32>>,
) -> Result<Sampled> {
    let mut tokens = Vec::new();
    let mut sum = 0f32;
    let mut previous = None;
    for _ in 0..max_new {
        let mut logits = next(previous)?;
        if logits.iter().any(|v| v.is_nan() || *v == f32::INFINITY) {
            return model_err("the model produced values that are not finite");
        }
        apply_rules(rules, &tokens, &mut logits);
        let token = pick(&logits, temperature, rng).unwrap_or(rules.eot);
        let chosen = log_softmax(&logits)
            .get(token as usize)
            .copied()
            .unwrap_or(0.0);
        if chosen.is_finite() {
            sum += chosen;
        }
        if token == rules.eot {
            break;
        }
        tokens.push(token);
        previous = Some(token);
        if tokens.len() > room {
            break;
        }
    }
    let avg_logprob = sum / (tokens.len() + 1) as f32;
    Ok(Sampled {
        tokens,
        avg_logprob,
    })
}

/// zlib's compression ratio of the text: high for repetitive output.
pub(crate) fn compression_ratio(text: &str) -> f32 {
    text.len() as f32 / compressed_len(text.as_bytes()) as f32
}

/// The size zlib compresses `bytes` to. zlib writes each block with fixed or
/// its own Huffman codes, whichever is shorter; miniz_oxide does one or the
/// other, which for a short text is nearly twice the size. So: both.
fn compressed_len(bytes: &[u8]) -> usize {
    use miniz_oxide::deflate::core::{
        CompressionStrategy, CompressorOxide, TDEFLFlush, compress_to_output,
        create_comp_flags_from_zip_params,
    };
    [CompressionStrategy::Default, CompressionStrategy::Fixed]
        .into_iter()
        .map(|strategy| {
            let flags = create_comp_flags_from_zip_params(6, 15, strategy as i32);
            let mut len = 0;
            compress_to_output(
                &mut CompressorOxide::new(flags),
                bytes,
                TDEFLFlush::Finish,
                |out| {
                    len += out.len();
                    true
                },
            );
            len
        })
        .min()
        .unwrap_or_default()
        .max(1)
}

#[cfg(test)]
mod compression_tests {
    /// Against Python's `len(zlib.compress(text))`.
    #[test]
    fn texts_compress_to_zlibs_size() {
        for (text, zlib) in [
            (" on".repeat(20), 14),
            (" on".repeat(40), 14),
            ("Sous-titrage ST' 501 ".repeat(5), 32),
            (
                "And so, my fellow Americans, ask not what your country can do for you, \
                 ask what you can do for your country."
                    .into(),
                80,
            ),
        ] {
            assert_eq!(
                super::compressed_len(text.trim().as_bytes()),
                zlib,
                "{text}"
            );
        }
    }
}
