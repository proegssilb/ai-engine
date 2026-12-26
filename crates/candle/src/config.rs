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
    /// Qwen 4 (Qwen4-35B-A3B): DeltaNet and sparse attention layers,
    /// hyper-connections, routed plus shared experts, PLE. See [`Qwen4Config`].
    Qwen4Exp,
    /// Meta's Muse Glimmer, text only: dense layers, attention with a sigmoid
    /// output gate, no position encoding on its global layers, norms after
    /// each block, scaled and softcapped logits.
    MuseGlimmer,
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
    /// Per layer: whether attention rotates its queries and keys. A layer
    /// without has no position encoding at all (Muse Glimmer's global
    /// layers).
    pub rope_layers: Vec<bool>,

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
    /// Multiplies the logits, before the softcap (`logit_scale`, Muse
    /// Glimmer).
    pub logit_scale: Option<f32>,
    /// The epsilon of an RMS norm without weights that the embeddings go
    /// through before the first layer; `None` for no such norm.
    pub embed_norm: Option<f32>,
    /// The epsilon of the norms applied to a block's output (Gemma 3, Muse
    /// Glimmer), which need not be `rms_eps`.
    pub post_norm_eps: f32,

    pub n_expert: usize,
    pub n_expert_used: usize,
    /// Width of one expert's feed-forward layer.
    pub n_ff_exp: usize,

    /// What only `qwen4exp` has (`Some` exactly when `arch` is
    /// [`Arch::Qwen4Exp`]).
    ///
    /// For this architecture `n_layer` is the number of trunk layers
    /// (`block_count` minus the multi-token-prediction layers, as in
    /// llama.cpp), so every loop over `0..n_layer` skips the MTP layer.
    pub qwen4: Option<Box<Qwen4Config>>,
}

/// How the router's scores become expert weights (`expert_gating_func`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertGating {
    Softmax,
    Sigmoid,
}

/// DeltaNet's sizes (`qwen4exp.ssm.*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SsmConfig {
    pub conv_kernel: usize,
    /// Width of one key head and of one value head.
    pub state_size: usize,
    /// Key heads (`group_count`).
    pub n_k_heads: usize,
    /// Value heads (`time_step_rank`).
    pub n_v_heads: usize,
    /// `n_v_heads * state_size`.
    pub inner_size: usize,
}

impl SsmConfig {
    /// Width of the keys (and of the queries) of all key heads together.
    pub fn key_dim(&self) -> usize {
        self.n_k_heads * self.state_size
    }

    /// Channels the causal convolution runs over: queries, keys, values.
    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.inner_size
    }
}

/// The sparse-attention indexer (`qwen4exp.attention.indexer.*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexerConfig {
    pub n_head: usize,
    pub head_dim: usize,
    /// Tokens kept per query.
    pub top_k: usize,
}

/// The n-gram hash embeddings (`qwen4exp.ple.*`). Absent from the file when
/// the model has none.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PleConfig {
    /// The layers (0-based) that add the embedding to their streams.
    pub layers: Vec<usize>,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub conv_kernel: usize,
    /// The n-gram hash restarts after this token.
    pub eos_token_id: u32,
    /// Stands in for the positions of an image, when the file has it.
    pub image_token_id: Option<u32>,
    /// Width of one table row (`embedding_length_per_layer_input`).
    pub head_dim: usize,
    /// Hash constants, 64-bit: one per n-gram position.
    pub layer_multipliers: Vec<u64>,
    /// First row of each head's slice of the table, and its size. One head
    /// per (n-gram order from 2 up) and per head of that order.
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
}

impl PleConfig {
    /// Heads of the table: `(ngram_size - 1) * heads_per_ngram`.
    pub fn n_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    /// Rows the head ranges address: the table must have at least this many.
    pub fn min_rows(&self) -> Result<u64, String> {
        let mut max = 0u64;
        for (o, v) in self.head_offsets.iter().zip(&self.head_vocab_sizes) {
            let end = o
                .checked_add(*v)
                .ok_or_else(|| format!("PLE head range {o}+{v} overflows"))?;
            max = max.max(end);
        }
        Ok(max)
    }
}

/// Everything `qwen4exp` adds to [`Config`]; all of it comes from the file.
///
/// Keys the file may leave out, and what they default to (llama.cpp's
/// `qwen4exp.cpp`, `load_arch_hparams`):
///
/// | key | when absent |
/// |---|---|
/// | `nextn_predict_layers` | 0 |
/// | `expert_gating_func` | softmax (sigmoid is refused) |
/// | `attention.recurrent_layers` | every layer but each `full_attention_interval`-th (4 when that is absent too) |
/// | `attention.compress_ratios` | 0 for every layer (an error here: every sparse-attention layer needs a ratio above 1) |
/// | `expert_feed_forward_length` | `feed_forward_length / expert_used_count` |
/// | `expert_shared_feed_forward_length` | `feed_forward_length` |
/// | `rope.dimension_count` | the head size |
/// | `ple.*` as a group | no PLE; `ple.image_token_id` alone: none |
///
/// An absent key with no default (and no fallback key) is an error.
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4Config {
    /// Multi-token-prediction layers at the end of the file (`blk.<n_layer>`
    /// onwards). The loader ignores them for now.
    pub n_mtp_layers: usize,
    /// Per trunk layer: DeltaNet (true) or sparse attention (false).
    pub recurrent: Vec<bool>,
    /// Per trunk layer: the sparse-attention block size, 0 for DeltaNet.
    pub compress_ratios: Vec<usize>,
    /// RoPE rotates this many of the `head_dim` channels...
    pub rope_dim: usize,
    /// ...in these sections (multi-axis RoPE, as in Qwen 3 VL).
    pub rope_sections: [usize; 4],
    pub ssm: SsmConfig,
    /// Residual streams (`hyper_connection.count`).
    pub hc_streams: usize,
    /// Width of the hyper-connection's low-rank gate.
    pub hc_low_rank: usize,
    pub indexer: IndexerConfig,
    pub expert_gating: ExpertGating,
    /// Width of the shared expert's feed-forward layer.
    pub n_ff_shexp: usize,
    pub ple: Option<PleConfig>,
    /// `context_length`: the longest context the model was made for.
    pub context_length: Option<usize>,
}

impl Qwen4Config {
    /// Whether layer `il` is a PLE layer.
    pub fn is_ple(&self, il: usize) -> bool {
        self.ple.as_ref().is_some_and(|p| p.layers.contains(&il))
    }
}

/// An array of non-negative integers or flags; `None` when the key is
/// absent, `Err` when it holds anything else.
fn uint_array(g: &Gguf, key: &str) -> Result<Option<Vec<u64>>, String> {
    let Some(v) = g.get(key) else {
        return Ok(None);
    };
    let a = v
        .as_array()
        .ok_or_else(|| format!("{key} is not an array"))?;
    a.iter()
        .map(|e| match e {
            Value::Bool(b) => Ok(u64::from(*b)),
            e => e
                .as_u64()
                .ok_or_else(|| format!("{key} holds something other than integers")),
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

/// Refuse an embedding model this engine would pool wrongly: it takes the
/// last token's hidden state of a causal model and nothing else.
fn check_embedding(g: &Gguf, name: &str, c: &Config) -> Result<(), String> {
    let key = format!("{name}.pooling_type");
    let pooling = match g.get_u64(&key) {
        Some(3) => None,
        Some(1) => Some("mean pooling (1)".to_string()),
        Some(2) => Some("CLS pooling (2)".to_string()),
        Some(4) => Some("rank pooling (4), for rerankers".to_string()),
        Some(n) => Some(format!("pooling type {n}")),
        None => Some(format!("a {key} that isn't a number")),
    };
    if let Some(what) = pooling {
        return Err(format!(
            "this embedding model uses {what}; only last-token pooling (3) is supported"
        ));
    }
    let causal = g.get(&format!("{name}.attention.causal"));
    if causal.is_some_and(|v| *v == Value::Bool(false) || v.as_u64() == Some(0)) {
        return Err(format!(
            "this embedding model isn't causal ({name}.attention.causal is false), \
             which isn't supported"
        ));
    }
    if c.qwen4
        .as_ref()
        .is_some_and(|q| q.ple.is_some() || q.recurrent.contains(&true))
    {
        return Err(format!(
            "embedding models with recurrent state ({name}) aren't supported"
        ));
    }
    Ok(())
}

/// Which layers are sliding-window ones, as llama.cpp's `load_swa_pattern`
/// reads `attention.sliding_window_pattern`: an array holds one flag per
/// layer; otherwise a number (`default` when absent) gives the pattern of
/// [`Config::swa_pattern_layers`].
fn swa_pattern(g: &Gguf, name: &str, n_layer: usize, default: usize) -> Result<Vec<bool>, String> {
    let pat = format!("{name}.attention.sliding_window_pattern");
    Ok(match g.get(&pat) {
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
                    e => e
                        .as_u64()
                        .map(|n| n != 0)
                        .ok_or_else(|| format!("{pat} holds something other than flags")),
                })
                .collect::<Result<Vec<_>, _>>()?
        }
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| format!("{pat} isn't a non-negative integer"))?;
            Config::swa_pattern_layers(n_layer, n as usize)
        }
        None => Config::swa_pattern_layers(n_layer, default),
    })
}

/// The `muse-glimmer` part of the configuration, as llama.cpp's
/// `muse-glimmer.cpp` reads it: `attention.sliding_window` and `logit_scale`
/// are required; `attention.sliding_window_pattern` (every fourth layer
/// global when absent), `rope.freq_base_swa` (`rope.freq_base`) and
/// `final_logit_softcapping` (none; 0 is none too) may be left out. Only the
/// sliding layers have a position encoding.
fn muse_glimmer_config(g: &Gguf, name: &str, c: &mut Config) -> Result<(), String> {
    // `None` when the key is absent, an error when it isn't a finite number
    let float = |suffix: &str| -> Result<Option<f32>, String> {
        let key = format!("{name}.{suffix}");
        match g.get(&key) {
            None => Ok(None),
            Some(v) => v
                .as_f64()
                .map(|v| v as f32)
                .filter(|v| v.is_finite())
                .map(Some)
                .ok_or_else(|| format!("{key} is not a finite number")),
        }
    };
    let window = positive(g, &format!("{name}.attention.sliding_window"))?;
    c.sliding_window = Some(window);
    c.swa_layers = swa_pattern(g, name, c.n_layer, 4)?;
    c.rope_layers = c.swa_layers.clone();
    if let Some(base) = float("rope.freq_base_swa")? {
        if base <= 0.0 {
            return Err(format!(
                "{name}.rope.freq_base_swa {base} is not above zero"
            ));
        }
        c.rope_base_swa = base;
    }
    // llama.cpp never scales the sliding layers' frequencies
    c.rope_scale_swa = 1.0;
    c.logit_scale =
        Some(float("logit_scale")?.ok_or_else(|| format!("the file has no {name}.logit_scale"))?);
    c.logit_softcap = match float("final_logit_softcapping")? {
        Some(cap) if cap < 0.0 => {
            return Err(format!("{name}.final_logit_softcapping {cap} is negative"));
        }
        cap => cap.filter(|&v| v != 0.0),
    };
    c.embed_norm = Some(c.rms_eps);
    // fixed in llama.cpp's graph (and in transformers' config default); the
    // file has no key for it
    c.post_norm_eps = 1e-8;
    Ok(())
}

/// `key` as a positive integer.
fn positive(g: &Gguf, key: &str) -> Result<usize, String> {
    match g.get_u64(key) {
        Some(0) => Err(format!("{key} must be greater than zero")),
        Some(v) => Ok(v as usize),
        None => Err(format!("the file has no (integer) {key}")),
    }
}

/// The `qwen4exp` part of the configuration. `n_layer` is the trunk's.
fn qwen4_config(
    g: &Gguf,
    name: &str,
    n_layer: usize,
    n_mtp: usize,
    head_dim: usize,
) -> Result<Qwen4Config, String> {
    let key = |suffix: &str| format!("{name}.{suffix}");
    let n_all = n_layer + n_mtp;
    let pos = |suffix: &str| positive(g, &key(suffix));
    // a per-layer array of `n_all` entries (or just the trunk's); the trunk's part
    let per_layer = |suffix: &str| -> Result<Option<Vec<u64>>, String> {
        let k = key(suffix);
        match uint_array(g, &k)? {
            Some(a) if a.len() == n_all || a.len() == n_layer => Ok(Some(a[..n_layer].to_vec())),
            Some(a) => Err(format!(
                "{k} has {} entries for {n_layer} layers (+ {n_mtp} MTP)",
                a.len()
            )),
            None => Ok(None),
        }
    };

    let ssm = {
        let state_size = pos("ssm.state_size")?;
        let n_v_heads = pos("ssm.time_step_rank")?;
        let c = SsmConfig {
            conv_kernel: pos("ssm.conv_kernel")?,
            state_size,
            n_k_heads: pos("ssm.group_count")?,
            n_v_heads,
            inner_size: pos("ssm.inner_size")?,
        };
        if c.inner_size != n_v_heads * state_size {
            return Err(format!(
                "ssm.inner_size {} is not time_step_rank {n_v_heads} x state_size {state_size}",
                c.inner_size
            ));
        }
        if n_v_heads % c.n_k_heads != 0 {
            return Err(format!(
                "{n_v_heads} value heads over {} key heads",
                c.n_k_heads
            ));
        }
        c
    };

    let hc_streams = pos("hyper_connection.count")?;
    if hc_streams < 2 {
        return Err("hyper_connection.count must be greater than one".into());
    }
    let hc_low_rank = pos("hyper_connection.low_rank")?;

    let indexer = IndexerConfig {
        n_head: pos("attention.indexer.head_count")?,
        head_dim: pos("attention.indexer.key_length")?,
        top_k: pos("attention.indexer.top_k")?,
    };

    let recurrent: Vec<bool> = match per_layer("attention.recurrent_layers")? {
        Some(a) => a.iter().map(|&b| b != 0).collect(),
        None => {
            let interval = match g.get_u64(&key("full_attention_interval")) {
                Some(0) => return Err("full_attention_interval must be greater than zero".into()),
                Some(v) => v as usize,
                None => 4,
            };
            (0..n_layer).map(|il| (il + 1) % interval != 0).collect()
        }
    };
    let compress_ratios: Vec<usize> = match per_layer("attention.compress_ratios")? {
        Some(a) => a.iter().map(|&r| r as usize).collect(),
        None => vec![0; n_layer],
    };
    // the attention layers' pooled keys come in one block size
    // (llama.cpp reads an absent key as all zeros and then runs such a layer
    // without QSA; this loader has no such layer, so a QSA layer needs a ratio)
    if let Some(il) = (0..n_layer).find(|&il| !recurrent[il] && compress_ratios[il] <= 1) {
        return Err(format!(
            "sparse-attention layer {il} has compress ratio {} (attention.compress_ratios), it must be above 1",
            compress_ratios[il]
        ));
    }
    let mut ratios = compress_ratios
        .iter()
        .zip(&recurrent)
        .filter(|&(&r, &rec)| r != 0 && !rec)
        .map(|(&r, _)| r);
    if let Some(first) = ratios.next() {
        if ratios.any(|r| r != first) {
            return Err("the sparse-attention layers must share one compress ratio".into());
        }
        // fewer than one block of budget would leave a query that has just
        // completed a block with nothing to read (all -inf: NaN). Neither
        // transformers nor llama.cpp copes with it either (llama.cpp
        // refuses the file the same way).
        if indexer.top_k < first {
            return Err(format!(
                "the indexer budget (attention.indexer.top_k) {} is below the compress ratio {first}: it must hold at least one block",
                indexer.top_k
            ));
        }
        if first == 1 || !indexer.top_k.is_multiple_of(first) {
            return Err(format!(
                "compress ratio {first} must be above 1 and divide the indexer budget {}",
                indexer.top_k
            ));
        }
    }

    let rope_sections = {
        let k = key("rope.dimension_sections");
        let a = uint_array(g, &k)?.ok_or_else(|| format!("the file has no {k}"))?;
        let Some(s) = a.get(..4) else {
            return Err(format!("{k} has {} entries, 4 are needed", a.len()));
        };
        [s[0] as usize, s[1] as usize, s[2] as usize, s[3] as usize]
    };
    let rope_dim = g
        .arch_u64("rope.dimension_count")
        .map_or(head_dim, |v| v as usize);
    if rope_dim == 0 || rope_dim > head_dim {
        return Err(format!(
            "rope.dimension_count {rope_dim} with a head size of {head_dim}"
        ));
    }

    let expert_gating = match g.arch_u64("expert_gating_func") {
        None | Some(1) => ExpertGating::Softmax,
        Some(2) => {
            return Err(
                "expert_gating_func 2 (sigmoid) isn't supported: the router only does softmax"
                    .into(),
            );
        }
        Some(other) => return Err(format!("expert_gating_func {other} isn't supported")),
    };
    let n_ff_shexp = match g.arch_u64("expert_shared_feed_forward_length") {
        Some(v) => v as usize,
        None => g
            .arch_u64("feed_forward_length")
            .map(|v| v as usize)
            .ok_or(
                "the file has neither expert_shared_feed_forward_length nor feed_forward_length",
            )?,
    };
    if n_ff_shexp == 0 {
        return Err("the shared expert has no width".into());
    }

    let ple = match uint_array(g, &key("ple.layers"))? {
        Some(layers) if !layers.is_empty() => {
            if let Some(l) = layers.iter().find(|&&l| l as usize >= n_layer) {
                return Err(format!("PLE layer {l} is out of range"));
            }
            let layers: Vec<usize> = layers.iter().map(|&l| l as usize).collect();
            if let Some(l) = layers.iter().find(|&&l| !recurrent[l]) {
                return Err(format!("PLE layer {l} is not a DeltaNet layer"));
            }
            let ngram_size = pos("ple.ngram_size")?;
            if ngram_size < 2 {
                return Err("ple.ngram_size must be at least 2".into());
            }
            let heads_per_ngram = pos("ple.heads_per_ngram")?;
            let n_heads = (ngram_size - 1) * heads_per_ngram;
            // the first `n` entries, like llama.cpp (it ignores any tail)
            let first = |suffix: &str, n: usize| -> Result<Vec<u64>, String> {
                let k = key(suffix);
                let a = uint_array(g, &k)?.ok_or_else(|| format!("the file has no {k}"))?;
                a.get(..n).map(<[u64]>::to_vec).ok_or_else(|| {
                    format!("{k} has {} entries, at least {n} are required", a.len())
                })
            };
            let head_vocab_sizes = first("ple.head_vocab_sizes", n_heads)?;
            if head_vocab_sizes.contains(&0) {
                return Err("a PLE head has no rows".into());
            }
            let eos = g
                .arch_u64("ple.eos_token_id")
                .ok_or("the file has no ple.eos_token_id")?;
            Some(PleConfig {
                layers,
                ngram_size,
                heads_per_ngram,
                conv_kernel: pos("ple.conv_kernel")?,
                eos_token_id: eos as u32,
                image_token_id: g.arch_u64("ple.image_token_id").map(|v| v as u32),
                head_dim: pos("embedding_length_per_layer_input")?,
                layer_multipliers: first("ple.layer_multipliers", ngram_size)?,
                head_offsets: first("ple.head_offsets", n_heads)?,
                head_vocab_sizes,
            })
        }
        _ => None,
    };

    Ok(Qwen4Config {
        n_mtp_layers: n_mtp,
        recurrent,
        compress_ratios,
        rope_dim,
        rope_sections,
        ssm,
        hc_streams,
        hc_low_rank,
        indexer,
        expert_gating,
        n_ff_shexp,
        ple,
        context_length: g
            .get_u64(&key("context_length"))
            .filter(|&n| n > 0)
            .map(|n| n as usize),
    })
}

impl Config {
    /// Whether layer `il`'s attention rotates its queries and keys.
    pub fn has_rope(&self, il: usize) -> bool {
        self.rope_layers.get(il).copied().unwrap_or(true)
    }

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
            "qwen4exp" => Arch::Qwen4Exp,
            "muse-glimmer" => Arch::MuseGlimmer,
            other => {
                return Err(format!(
                    "architecture {other:?} isn't supported by the candle backend \
                     (only muse-glimmer, qwen3, qwen3moe, qwen4exp, llama and gemma3)"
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

        // qwen4exp counts its multi-token-prediction layers in block_count;
        // the trunk is what the rest of the engine loops over
        let n_mtp = if arch == Arch::Qwen4Exp {
            g.arch_u64("nextn_predict_layers").unwrap_or(0) as usize
        } else {
            0
        };
        let n_layer = need("block_count")?
            .checked_sub(n_mtp)
            .filter(|&n| n > 0)
            .ok_or_else(|| format!("{} MTP layers leave no trunk", n_mtp))?;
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
        // these architectures too (qwen4exp rotates part of the head).
        if let Some(r) = g.arch_u64("rope.dimension_count")
            && arch != Arch::Qwen4Exp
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
            rope_interleaved: matches!(arch, Arch::Llama | Arch::MuseGlimmer),
            rope_base,
            rope_scale,
            rope_base_swa: rope_base,
            rope_scale_swa: rope_scale,
            rope_layers: vec![true; n_layer],
            sliding_window: None,
            swa_layers: Vec::new(),
            attn_scale: 1.0 / (head_dim as f32).sqrt(),
            embed_scale: None,
            logit_softcap: None,
            logit_scale: None,
            embed_norm: None,
            post_norm_eps: rms_eps,
            n_expert: 0,
            n_expert_used: 0,
            n_ff_exp: 0,
            qwen4: None,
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

        if arch == Arch::Qwen4Exp {
            c.n_expert = need("expert_count")?;
            c.n_expert_used = need("expert_used_count")?;
            if c.n_expert_used == 0 || c.n_expert_used > c.n_expert {
                return Err(format!(
                    "{} experts, {} used per token",
                    c.n_expert, c.n_expert_used
                ));
            }
            // llama.cpp: without the key, the dense width split over the
            // experts used
            c.n_ff_exp = match g.arch_u64("expert_feed_forward_length") {
                Some(v) => v as usize,
                None => g
                    .arch_u64("feed_forward_length")
                    .map(|v| v as usize / c.n_expert_used)
                    .ok_or(
                        "the file has neither expert_feed_forward_length nor feed_forward_length",
                    )?,
            };
            if c.n_ff_exp == 0 {
                return Err("the experts have no width".into());
            }
            c.qwen4 = Some(Box::new(qwen4_config(g, name, n_layer, n_mtp, head_dim)?));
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
                c.swa_layers = swa_pattern(g, name, n_layer, 6)?;
                // the sliding layers' own base (10000 by default) and no scaling
                c.rope_base_swa = float("rope.freq_base_swa")
                    .or_else(|| float("rope.local_freq_base"))
                    .map_or(10000.0, |v| v as f32);
                c.rope_scale_swa = 1.0;
            }
        }
        if arch == Arch::MuseGlimmer {
            muse_glimmer_config(g, name, &mut c)?;
        }
        if aie_gguf::embeds(g) {
            check_embedding(g, name, &c)?;
        }
        Ok(c)
    }
}

#[cfg(test)]
mod tests {
    use super::{Arch, Config, ExpertGating};
    use crate::blocks::StateNeed;
    use aie_gguf::{Gguf, Value, write::Writer};

    fn ints(v: &[u64]) -> Value {
        Value::Array(10, v.iter().map(|&x| Value::U64(x)).collect())
    }

    fn flags(v: &[bool]) -> Value {
        Value::Array(7, v.iter().map(|&x| Value::Bool(x)).collect())
    }

    /// The keys of the production file (Qwen4-35B-A3B, 40 trunk layers and
    /// one MTP layer) at tiny sizes: 4 trunk layers and one MTP layer.
    /// Absent, as in the production file: `expert_gating_func`,
    /// `feed_forward_length`. Keys named in `without` are left out.
    fn production_like(without: &[&str]) -> Gguf {
        production_with(without, Vec::new())
    }

    /// [`production_like`] with the keys of `extra` set (or added).
    fn production_with(without: &[&str], extra: Vec<(&str, Value)>) -> Gguf {
        let mut w = Writer::new().str("general.architecture", "qwen4exp");
        let mut kv: Vec<(&str, Value)> = vec![
            ("block_count", Value::U32(5)),
            ("nextn_predict_layers", Value::U32(1)),
            ("embedding_length", Value::U32(32)),
            ("attention.head_count", Value::U32(4)),
            ("attention.head_count_kv", Value::U32(2)),
            ("attention.key_length", Value::U32(16)),
            ("attention.value_length", Value::U32(16)),
            ("attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
            ("rope.dimension_count", Value::U32(4)),
            ("rope.dimension_sections", ints(&[2, 1, 1, 0])),
            ("rope.freq_base", Value::F32(1e7)),
            ("full_attention_interval", Value::U32(4)),
            (
                "attention.recurrent_layers",
                flags(&[true, true, true, false, false]),
            ),
            ("attention.compress_ratios", ints(&[0, 0, 0, 4, 4])),
            ("attention.indexer.head_count", Value::U32(4)),
            ("attention.indexer.key_length", Value::U32(16)),
            ("attention.indexer.top_k", Value::U32(8)),
            ("ssm.conv_kernel", Value::U32(4)),
            ("ssm.state_size", Value::U32(8)),
            ("ssm.group_count", Value::U32(2)),
            ("ssm.time_step_rank", Value::U32(4)),
            ("ssm.inner_size", Value::U32(32)),
            ("expert_count", Value::U32(8)),
            ("expert_used_count", Value::U32(2)),
            ("expert_feed_forward_length", Value::U32(16)),
            ("expert_shared_feed_forward_length", Value::U32(24)),
            ("hyper_connection.count", Value::U32(4)),
            ("hyper_connection.low_rank", Value::U32(8)),
            ("embedding_length_per_layer_input", Value::U32(4)),
            ("ple.layers", ints(&[1])),
            ("ple.ngram_size", Value::U32(3)),
            ("ple.heads_per_ngram", Value::U32(4)),
            ("ple.conv_kernel", Value::U32(4)),
            ("ple.eos_token_id", Value::U32(0)),
            ("ple.image_token_id", Value::U32(509)),
            // 45-bit constants: they must not be narrowed
            (
                "ple.layer_multipliers",
                ints(&[4295158889763781, 17440218147737327, 1270917961434445]),
            ),
            (
                "ple.head_offsets",
                ints(&[0, 41, 84, 131, 184, 243, 304, 371]),
            ),
            (
                "ple.head_vocab_sizes",
                ints(&[41, 43, 47, 53, 59, 61, 67, 71]),
            ),
        ];
        kv.retain(|(k, _)| !without.contains(k) && !extra.iter().any(|(e, _)| e == k));
        kv.extend(extra);
        for (k, v) in kv {
            w = w.kv(format!("qwen4exp.{k}"), v);
        }
        let mut bytes = Vec::new();
        w.write(&mut bytes).unwrap();
        Gguf::from_reader(bytes.as_slice()).unwrap()
    }

    /// Per-sequence recurrent state at the production sizes (Qwen4-35B-A3B:
    /// 40 trunk layers, 30 of them DeltaNet; `ssm` 128 x 32 value heads,
    /// 16 key heads, kernel 4; PLE on blk.1 only). The n_embd, hc count and
    /// n-gram size are assumptions (2048, 4, 3): only the PLE part depends
    /// on them.
    #[test]
    fn production_recurrent_state_per_sequence() {
        let attn: Vec<usize> = (3..40).step_by(4).collect();
        let rec: Vec<bool> = (0..41).map(|i| !attn.contains(&i) && i != 40).collect();
        let ratios: Vec<u64> = (0..41).map(|i| if rec[i] { 0 } else { 4 }).collect();
        let g = production_with(
            &[],
            vec![
                ("block_count", Value::U32(41)),
                ("embedding_length", Value::U32(2048)),
                ("attention.recurrent_layers", flags(&rec)),
                ("attention.compress_ratios", ints(&ratios)),
                ("ssm.state_size", Value::U32(128)),
                ("ssm.group_count", Value::U32(16)),
                ("ssm.time_step_rank", Value::U32(32)),
                ("ssm.inner_size", Value::U32(4096)),
            ],
        );
        let c = Config::from_gguf(&g).unwrap();
        assert_eq!(c.n_layer, 40);
        let q = c.qwen4.as_ref().unwrap();
        assert_eq!(q.ssm.conv_dim(), 8192);
        let bytes = |n: &[StateNeed]| -> u64 {
            n.iter()
                .map(|n| match n {
                    StateNeed::Recurrent { buffers } => buffers.iter().map(|b| b.bytes()).sum(),
                    _ => 0,
                })
                .sum()
        };
        // DeltaNet: (32 * 128 * 128 + 3 * 8192) f32
        let delta = 4 * (32 * 128 * 128 + 3 * 8192);
        assert_eq!(delta, 2_195_456);
        // PLE (3-gram, 4 streams of 2048): 3 * 3 * 8192 history + 2 ids, f32
        let ple = 4 * (3 * 3 * 4 * 2048 + 2);
        assert_eq!(bytes(&crate::weights::declared_state(&c, 0)), delta);
        assert_eq!(bytes(&crate::weights::declared_state(&c, 1)), delta + ple);
        assert_eq!(bytes(&crate::weights::declared_state(&c, 3)), 0); // attention: KV
        let total: u64 = (0..c.n_layer)
            .map(|il| bytes(&crate::weights::declared_state(&c, il)))
            .sum();
        assert_eq!(total, 30 * delta + ple);
        println!("recurrent state per sequence: {total} bytes");
    }

    #[test]
    fn qwen4exp_reads_the_production_keys() {
        let c = Config::from_gguf(&production_like(&[])).unwrap();
        assert_eq!(c.arch, Arch::Qwen4Exp);
        // block_count counts the MTP layer, n_layer does not
        assert_eq!((c.n_layer, c.n_embd, c.head_dim), (4, 32, 16));
        assert_eq!((c.n_head, c.n_head_kv), (4, 2));
        assert_eq!((c.n_expert, c.n_expert_used, c.n_ff_exp), (8, 2, 16));
        assert_eq!(c.rope_base, 1e7);
        let q = c.qwen4.as_ref().unwrap();
        assert_eq!(q.n_mtp_layers, 1);
        // per-layer arrays hold the MTP layer's entry too: cut to the trunk
        assert_eq!(q.recurrent, [true, true, true, false]);
        assert_eq!(q.compress_ratios, [0, 0, 0, 4]);
        assert_eq!((q.rope_dim, q.rope_sections), (4, [2, 1, 1, 0]));
        assert_eq!(
            (
                q.ssm.conv_kernel,
                q.ssm.state_size,
                q.ssm.n_k_heads,
                q.ssm.n_v_heads
            ),
            (4, 8, 2, 4)
        );
        assert_eq!((q.ssm.key_dim(), q.ssm.conv_dim()), (16, 64));
        assert_eq!((q.hc_streams, q.hc_low_rank), (4, 8));
        assert_eq!(
            (q.indexer.n_head, q.indexer.head_dim, q.indexer.top_k),
            (4, 16, 8)
        );
        assert_eq!(q.n_ff_shexp, 24);
        // not in the file: the architecture's default
        assert_eq!(q.expert_gating, ExpertGating::Softmax);
        let p = q.ple.as_ref().unwrap();
        assert_eq!(p.layers, [1]);
        assert!(q.is_ple(1) && !q.is_ple(0));
        assert_eq!((p.ngram_size, p.heads_per_ngram, p.n_heads()), (3, 4, 8));
        assert_eq!((p.conv_kernel, p.head_dim), (4, 4));
        assert_eq!((p.eos_token_id, p.image_token_id), (0, Some(509)));
        assert_eq!(p.layer_multipliers[0], 4295158889763781);
        assert_eq!(p.min_rows().unwrap(), 442);
        let mut big = p.clone();
        big.head_offsets[0] = u64::MAX;
        assert!(big.min_rows().unwrap_err().contains("overflows"));
    }

    #[test]
    fn qwen4exp_qsa_layers_need_a_ratio() {
        // absent key: every ratio 0, and the attention layer has none
        let g = production_like(&["attention.compress_ratios"]);
        let e = Config::from_gguf(&g).unwrap_err();
        assert!(e.contains("compress ratio 0"), "{e}");
        // ratio 1 on the attention layer
        let g = production_with(
            &[],
            vec![("attention.compress_ratios", ints(&[0, 0, 0, 1, 1]))],
        );
        let e = Config::from_gguf(&g).unwrap_err();
        assert!(e.contains("above 1"), "{e}");
    }

    #[test]
    fn qwen4exp_refuses_a_budget_below_one_block() {
        // top_k 2 under a ratio of 4: a query that completes a block would
        // have nothing to attend to
        let g = production_with(&[], vec![("attention.indexer.top_k", Value::U32(2))]);
        let e = Config::from_gguf(&g).unwrap_err();
        assert!(e.contains("below the compress ratio"), "{e}");
    }

    #[test]
    fn qwen4exp_refuses_sigmoid_gating_at_load() {
        let g = production_with(&[], vec![("expert_gating_func", Value::U32(2))]);
        let e = Config::from_gguf(&g).unwrap_err();
        assert!(e.contains("sigmoid"), "{e}");
    }

    #[test]
    fn qwen4exp_defaults_for_absent_keys() {
        // no width for the experts anywhere: refused, not guessed
        let g = production_like(&["expert_feed_forward_length"]);
        let e = Config::from_gguf(&g).unwrap_err();
        assert!(e.contains("feed_forward_length"), "{e}");

        // the dense width gives the expert widths
        let g = production_with(
            &[
                "nextn_predict_layers",
                "attention.recurrent_layers",
                "full_attention_interval",
                "expert_feed_forward_length",
                "expert_shared_feed_forward_length",
                "ple.image_token_id",
                "rope.dimension_count",
            ],
            vec![
                ("feed_forward_length", Value::U32(48)),
                ("block_count", Value::U32(4)),
                ("attention.compress_ratios", ints(&[0, 0, 0, 4])),
            ],
        );
        let c = Config::from_gguf(&g).unwrap();
        let q = c.qwen4.as_ref().unwrap();
        assert_eq!(c.n_layer, 4);
        assert_eq!(q.n_mtp_layers, 0);
        // every fourth layer is attention
        assert_eq!(q.recurrent, [true, true, true, false]);
        assert_eq!(q.compress_ratios, [0, 0, 0, 4]);
        // 48 over the 2 experts used; the shared expert takes the whole 48
        assert_eq!((c.n_ff_exp, q.n_ff_shexp), (24, 48));
        // the whole head rotates
        assert_eq!(q.rope_dim, c.head_dim);
        assert_eq!(q.ple.as_ref().unwrap().image_token_id, None);
    }

    #[test]
    fn qwen4exp_refuses_what_it_cannot_run() {
        let e = Config::from_gguf(&production_like(&["hyper_connection.count"])).unwrap_err();
        assert!(e.contains("hyper_connection.count"), "{e}");
        let e = Config::from_gguf(&production_like(&["ssm.state_size"])).unwrap_err();
        assert!(e.contains("ssm.state_size"), "{e}");
        // a PLE layer must be a DeltaNet one: layer 3 is attention
        let g = production_with(&[], vec![("ple.layers", ints(&[3]))]);
        let e = Config::from_gguf(&g).unwrap_err();
        assert!(e.contains("not a DeltaNet layer"), "{e}");
    }

    /// A minimal `muse-glimmer` file: the required keys, without those of
    /// `without`, with those of `extra`.
    fn muse(without: &[&str], extra: Vec<(&str, Value)>) -> Result<Config, String> {
        let mut kv: Vec<(&str, Value)> = vec![
            ("block_count", Value::U32(6)),
            ("embedding_length", Value::U32(32)),
            ("attention.head_count", Value::U32(4)),
            ("attention.head_count_kv", Value::U32(2)),
            ("attention.key_length", Value::U32(16)),
            ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
            ("attention.sliding_window", Value::U32(8)),
            ("rope.freq_base", Value::F32(5e5)),
            ("logit_scale", Value::F32(0.25)),
        ];
        kv.retain(|(k, _)| !without.contains(k) && !extra.iter().any(|(e, _)| e == k));
        kv.extend(extra);
        let mut w = Writer::new().str("general.architecture", "muse-glimmer");
        for (k, v) in kv {
            w = w.kv(format!("muse-glimmer.{k}"), v);
        }
        let mut bytes = Vec::new();
        w.write(&mut bytes).unwrap();
        Config::from_gguf(&Gguf::from_reader(bytes.as_slice()).unwrap())
    }

    #[test]
    fn muse_glimmer_defaults_for_absent_keys() {
        let c = muse(&[], Vec::new()).unwrap();
        assert_eq!(c.arch, Arch::MuseGlimmer);
        assert!(c.rope_interleaved);
        assert_eq!(c.sliding_window, Some(8));
        // every fourth layer is global, and only the sliding ones rotate
        let pattern = [true, true, true, false, true, true];
        assert_eq!(c.swa_layers, pattern);
        assert_eq!(c.rope_layers, pattern);
        assert!(c.has_rope(0) && !c.has_rope(3));
        // the sliding layers' base is the model's when the file has no other
        assert_eq!((c.rope_base_swa, c.rope_scale_swa), (5e5, 1.0));
        assert_eq!((c.logit_scale, c.logit_softcap), (Some(0.25), None));
        assert_eq!((c.embed_norm, c.post_norm_eps), (Some(1e-5), 1e-8));
        assert_eq!(c.embed_scale, None);
    }

    #[test]
    fn muse_glimmer_reads_the_optional_keys() {
        let flag = [true, false, true, false, true, false];
        let c = muse(
            &[],
            vec![
                ("attention.sliding_window_pattern", flags(&flag)),
                ("rope.freq_base_swa", Value::F32(1e4)),
                ("final_logit_softcapping", Value::F32(20.0)),
            ],
        )
        .unwrap();
        assert_eq!(c.rope_layers, flag);
        assert_eq!(c.swa_layers, flag);
        assert_eq!((c.rope_base, c.rope_base_swa), (5e5, 1e4));
        assert_eq!(c.logit_softcap, Some(20.0));
        let c = muse(
            &[],
            vec![
                ("attention.sliding_window_pattern", Value::U32(2)),
                ("final_logit_softcapping", Value::F32(0.0)),
            ],
        )
        .unwrap();
        assert_eq!(c.rope_layers, [true, false, true, false, true, false]);
        assert_eq!(c.logit_softcap, None);
    }

    #[test]
    fn muse_glimmer_refuses_missing_and_bad_keys() {
        for key in ["logit_scale", "attention.sliding_window"] {
            let e = muse(&[key], Vec::new()).unwrap_err();
            assert!(e.contains(key), "{e}");
        }
        let text = || Value::String("x".into());
        for (key, value) in [
            ("logit_scale", text()),
            ("logit_scale", Value::F32(f32::NAN)),
            ("attention.sliding_window", Value::U32(0)),
            ("attention.sliding_window", text()),
            ("attention.sliding_window_pattern", text()),
            ("attention.sliding_window_pattern", flags(&[true; 5])),
            ("rope.freq_base_swa", text()),
            ("rope.freq_base_swa", Value::F32(0.0)),
            ("final_logit_softcapping", text()),
            ("final_logit_softcapping", Value::F32(-1.0)),
        ] {
            let e = muse(&[], vec![(key, value.clone())]).unwrap_err();
            assert!(e.contains(key), "{key} = {value:?}: {e}");
        }
    }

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
