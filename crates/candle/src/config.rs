//! The model's hyperparameters, read from the GGUF metadata.
//!
//! Each key and default follows llama.cpp's loader (`llama-model.cpp` and
//! `src/models/*.cpp`), so a file means the same thing in both engines.

use aie_gguf::{Gguf, Value};

/// The architectures this engine runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
    Qwen3,
    Qwen3Moe,
    Llama,
    Gemma3,
}

/// The activation between the two halves of the feed-forward block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Silu,
    /// GELU with the tanh approximation (Gemma 3), not the exact erf form.
    GeluTanh,
}

/// Everything the forward pass needs to know about the model's shape.
#[derive(Clone, Debug)]
pub struct Config {
    pub arch: Arch,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    /// Width of one attention head (`attention.key_length`).
    pub head_dim: usize,
    pub rms_eps: f32,
    pub act: Activation,

    /// RoPE pairs: true = neighbours `(x[2i], x[2i+1])` (llama.cpp's NORM,
    /// Llama); false = halves `(x[i], x[i + d/2])` (NEOX, the others).
    pub rope_interleaved: bool,
    /// Frequency base and linear scale (1 / factor) of the full-attention layers.
    pub rope_base: f32,
    pub rope_scale: f32,
    /// The same for sliding-window layers.
    pub rope_base_swa: f32,
    pub rope_scale_swa: f32,

    /// Sliding window size in tokens, if the model has sliding-window layers.
    pub sliding_window: Option<usize>,
    /// Per layer: whether it is a sliding-window one (Gemma 3: five sliding
    /// layers, then a full one). Only read when `sliding_window` is set.
    pub swa_layers: Vec<bool>,

    /// Multiplier for the queries (Gemma 3), else the usual `1/sqrt(head_dim)`
    /// applied to the scores: either way, `attn_scale`.
    pub attn_scale: f32,
    /// Gemma 3 scales the embeddings by `sqrt(n_embd)`.
    pub embed_scale: Option<f32>,
    /// `logit_softcapping`: `cap * tanh(x / cap)`.
    pub logit_softcap: Option<f32>,

    pub n_expert: usize,
    pub n_expert_used: usize,
    /// Width of one expert's feed-forward layer.
    pub n_ff_exp: usize,
}

impl Config {
    /// Whether layer `il` attends only to the last `sliding_window` tokens.
    pub fn is_sliding(&self, il: usize) -> bool {
        self.sliding_window.is_some() && self.swa_layers.get(il).copied().unwrap_or(false)
    }

    /// llama.cpp's `set_swa_pattern` (without dense-first): pattern 0 makes
    /// every layer sliding, else every `n_pattern`-th one is a full one.
    pub fn swa_pattern_layers(n_layer: usize, n_pattern: usize) -> Vec<bool> {
        (0..n_layer)
            .map(|il| n_pattern == 0 || il % n_pattern < n_pattern - 1)
            .collect()
    }

    pub fn from_gguf(g: &Gguf) -> Result<Config, String> {
        let name = g
            .architecture()
            .ok_or("the file has no general.architecture")?;
        let arch = match name {
            "qwen3" => Arch::Qwen3,
            "qwen3moe" => Arch::Qwen3Moe,
            "llama" => Arch::Llama,
            "gemma3" => Arch::Gemma3,
            other => {
                return Err(format!(
                    "architecture {other:?} isn't supported by the candle backend \
                     (only qwen3, qwen3moe, llama and gemma3)"
                ));
            }
        };
        for t in ["rope_factors_long.weight", "rope_factors_short.weight"] {
            if g.tensor(t).is_some() {
                return Err(format!(
                    "the file has {t} (LongRoPE), which the candle backend doesn't implement"
                ));
            }
        }
        let key = |suffix: &str| format!("{name}.{suffix}");
        let need = |suffix: &str| -> Result<usize, String> {
            g.arch_u64(suffix)
                .map(|v| v as usize)
                .ok_or_else(|| format!("the file has no (integer) {}", key(suffix)))
        };
        let float = |suffix: &str| g.get(&key(suffix)).and_then(|v| v.as_f64());

        let n_layer = need("block_count")?;
        let n_embd = need("embedding_length")?;
        let n_head = need("attention.head_count")?;
        // llama.cpp: head_count_kv defaults to head_count
        let n_head_kv = g
            .arch_u64("attention.head_count_kv")
            .map_or(n_head, |v| v as usize);
        if n_head == 0 || n_head_kv == 0 || n_head % n_head_kv != 0 {
            return Err(format!("{n_head} heads and {n_head_kv} key/value heads"));
        }
        let head_dim = g
            .arch_u64("attention.key_length")
            .map_or(n_embd / n_head, |v| v as usize);
        if let Some(v) = g.arch_u64("attention.value_length")
            && v as usize != head_dim
        {
            return Err("attention.value_length differs from key_length".into());
        }
        // Only whole-head rotation: llama.cpp asserts n_rot == head_dim for
        // these architectures too.
        if let Some(r) = g.arch_u64("rope.dimension_count")
            && r as usize != head_dim
        {
            return Err(format!(
                "rope.dimension_count {r} differs from the head size {head_dim}"
            ));
        }
        let rms_eps = float("attention.layer_norm_rms_epsilon").ok_or_else(|| {
            format!(
                "the file has no {}",
                key("attention.layer_norm_rms_epsilon")
            )
        })? as f32;

        // Only plain and linear RoPE scaling: YaRN and the others change the math.
        match g.get_str(&key("rope.scaling.type")) {
            None | Some("none") | Some("linear") => {}
            Some(other) => return Err(format!("rope scaling {other:?} isn't supported")),
        }
        // llama.cpp: 10000 when the file gives no base; the scale is 1/factor
        let rope_base = float("rope.freq_base").map_or(10000.0, |v| v as f32);
        let factor = float("rope.scaling.factor")
            .or_else(|| float("rope.scale_linear"))
            .unwrap_or(0.0);
        let rope_scale = if factor == 0.0 {
            1.0
        } else {
            1.0 / factor as f32
        };

        let mut c = Config {
            arch,
            n_layer,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            rms_eps,
            act: Activation::Silu,
            rope_interleaved: arch == Arch::Llama,
            rope_base,
            rope_scale,
            rope_base_swa: rope_base,
            rope_scale_swa: rope_scale,
            sliding_window: None,
            swa_layers: Vec::new(),
            attn_scale: 1.0 / (head_dim as f32).sqrt(),
            embed_scale: None,
            logit_softcap: None,
            n_expert: 0,
            n_expert_used: 0,
            n_ff_exp: 0,
        };

        if arch == Arch::Qwen3Moe {
            c.n_expert = need("expert_count")?;
            c.n_expert_used = need("expert_used_count")?;
            c.n_ff_exp = need("expert_feed_forward_length")?;
            if c.n_expert_used == 0 || c.n_expert_used > c.n_expert {
                return Err(format!(
                    "{} experts, {} used per token",
                    c.n_expert, c.n_expert_used
                ));
            }
        }

        if arch == Arch::Gemma3 {
            c.act = Activation::GeluTanh;
            c.embed_scale = Some((n_embd as f32).sqrt());
            c.logit_softcap = float("final_logit_softcapping")
                .filter(|&v| v != 0.0)
                .map(|v| v as f32);
            // llama.cpp: the 27B (62 layers) scales by n_embd / n_head, the
            // others by the head size
            if n_layer == 62 {
                c.attn_scale = 1.0 / ((n_embd / n_head) as f32).sqrt();
            }
            if let Some(w) = g.arch_u64("attention.sliding_window")
                && w > 0
            {
                c.sliding_window = Some(w as usize);
                // llama.cpp: an array holds one flag per layer; otherwise a
                // number (6 when absent) gives the pattern
                let pat = key("attention.sliding_window_pattern");
                c.swa_layers = match g.get(&pat) {
                    Some(v) if v.as_array().is_some() => {
                        let a = v.as_array().unwrap_or_default();
                        if a.len() != n_layer {
                            return Err(format!(
                                "{pat} has {} entries for {n_layer} layers",
                                a.len()
                            ));
                        }
                        a.iter()
                            .map(|e| match e {
                                Value::Bool(b) => Ok(*b),
                                e => e.as_u64().map(|n| n != 0).ok_or_else(|| {
                                    format!("{pat} holds something other than flags")
                                }),
                            })
                            .collect::<Result<Vec<_>, _>>()?
                    }
                    Some(v) => {
                        let n = v
                            .as_u64()
                            .ok_or_else(|| format!("{pat} isn't a non-negative integer"))?;
                        Config::swa_pattern_layers(n_layer, n as usize)
                    }
                    None => Config::swa_pattern_layers(n_layer, 6),
                };
                // the sliding layers' own base (10000 by default) and no scaling
                c.rope_base_swa = float("rope.freq_base_swa")
                    .or_else(|| float("rope.local_freq_base"))
                    .map_or(10000.0, |v| v as f32);
                c.rope_scale_swa = 1.0;
            }
        }
        Ok(c)
    }
}

#[cfg(test)]
mod tests {
    use super::Config;

    #[test]
    fn swa_pattern_follows_llama_cpp() {
        // 5 sliding, then a full one
        assert_eq!(
            Config::swa_pattern_layers(7, 6),
            [true, true, true, true, true, false, true]
        );
        // 0: all sliding
        assert_eq!(Config::swa_pattern_layers(3, 0), [true; 3]);
        // 1: none
        assert_eq!(Config::swa_pattern_layers(3, 1), [false; 3]);
    }
}
