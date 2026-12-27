//! Model anatomy: a model's tensors grouped into the subsystems the placement
//! UI shows (attention, routed experts, embeddings, ...), with their sizes per
//! layer, plus the shape needed to size the KV cache.
//!
//! Grouping goes by llama.cpp's tensor naming, which is shared across
//! architectures (`token_embd`, `blk.N.attn_*`, `blk.N.ffn_*_exps`, ...), so it
//! works beyond the MVP's Qwen3 families. [`Anatomy::is_supported`] says
//! whether the architecture is one we've checked.

#![forbid(unsafe_code)]

use aie_gguf::{GgmlType, Gguf};
use std::collections::BTreeMap;
use std::fmt;

/// Architectures whose anatomy has been checked against real files.
pub const SUPPORTED_ARCHITECTURES: &[&str] = &["qwen3", "qwen3moe"];

/// More layers than any real model has (the largest have a few hundred);
/// a larger `block_count` is corrupt metadata, refused before anything is
/// sized by it.
pub const MAX_LAYERS: u64 = 4096;

/// A placeable part of a model.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum Subsystem {
    /// Token embeddings (`token_embd`, `per_layer_token_embd`).
    Embeddings,
    /// The layer's token mixer: attention projections (`attn_q/k/v/output`),
    /// a recurrent mixer's in its place (`ssm_*` as in gated DeltaNet or
    /// Mamba, RWKV's `time_mix_*`, LFM2's `shortconv.*`), and a
    /// sparse-attention indexer (`indexer.*`).
    Attention,
    /// Normalisation weights inside layers (`attn_norm`, `ffn_norm`, `attn_q_norm`, ...).
    Norms,
    /// The MoE router (`ffn_gate_inp`, `exp_probs_b`).
    Router,
    /// Routed experts (`ffn_*_exps`).
    RoutedExperts,
    /// Shared experts (`ffn_*_shexp`).
    SharedExperts,
    /// The feed-forward block of a dense layer (`ffn_gate/up/down`).
    DenseFfn,
    /// Final norm and output projection (`output_norm`, `output`).
    OutputHead,
    /// What carries the hidden state between a layer's blocks rather than
    /// computing in them: hyper-connection streams (`hc_*`), per-layer
    /// embedding injection (`ple_*`), and the MTP head's input projection
    /// (`nextn.eh_proj`, `nextn.hc_*`). Small, and always with its layer.
    Wiring,
    /// Anything else (rope tables, unknown tensors).
    Other,
    /// A whole speech model, which is placed as one piece.
    Speech,
}

impl Subsystem {
    pub const ALL: [Subsystem; 11] = [
        Subsystem::Embeddings,
        Subsystem::Attention,
        Subsystem::Norms,
        Subsystem::Router,
        Subsystem::RoutedExperts,
        Subsystem::SharedExperts,
        Subsystem::DenseFfn,
        Subsystem::OutputHead,
        Subsystem::Wiring,
        Subsystem::Other,
        Subsystem::Speech,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Subsystem::Embeddings => "embeddings",
            Subsystem::Attention => "attention",
            Subsystem::Norms => "norms",
            Subsystem::Router => "router",
            Subsystem::RoutedExperts => "routed experts",
            Subsystem::SharedExperts => "shared experts",
            Subsystem::DenseFfn => "dense ffn",
            Subsystem::OutputHead => "output head",
            Subsystem::Wiring => "layer wiring",
            Subsystem::Other => "other",
            Subsystem::Speech => "speech model",
        }
    }
}

impl fmt::Display for Subsystem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Which subsystem a tensor belongs to, and its layer if it's inside one.
pub fn classify(name: &str) -> (Subsystem, Option<u32>) {
    if let Some(rest) = name.strip_prefix("blk.") {
        let mut parts = rest.splitn(2, '.');
        let layer = parts.next().and_then(|l| l.parse().ok());
        let base = parts.next().unwrap_or("");
        let s = if base.contains("_exps") {
            Subsystem::RoutedExperts
        } else if base.contains("_shexp") {
            Subsystem::SharedExperts
        } else if base.starts_with("ffn_gate_inp") || base.starts_with("exp_probs") {
            Subsystem::Router
        } else if base.contains("norm") {
            Subsystem::Norms
        } else if base.starts_with("attn_")
            || base.starts_with("ssm_")
            || base.starts_with("time_mix")
            || base.starts_with("shortconv")
            || base.starts_with("indexer.")
        {
            Subsystem::Attention
        } else if base.starts_with("ffn_") {
            Subsystem::DenseFfn
        } else if base.starts_with("nextn.embed_tokens") {
            Subsystem::Embeddings
        } else if base.starts_with("nextn.shared_head") {
            Subsystem::OutputHead
        } else if base.starts_with("hc_") || base.starts_with("ple_") || base.starts_with("nextn.")
        {
            Subsystem::Wiring
        } else {
            Subsystem::Other
        };
        return (s, layer);
    }
    // `per_layer_token_embd` (Gemma 3n, Qwen 4) is an input-side lookup
    // like `token_embd`: a few rows read per token, so it belongs with the
    // embeddings, typically in RAM.
    let s = if name.starts_with("token_embd") || name.starts_with("per_layer_token_embd") {
        Subsystem::Embeddings
    } else if name.starts_with("output") {
        Subsystem::OutputHead
    } else {
        Subsystem::Other
    };
    (s, None)
}

/// One tensor, placed in the anatomy.
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    pub name: String,
    pub subsystem: Subsystem,
    pub layer: Option<u32>,
    pub ty: GgmlType,
    pub bytes: u64,
}

/// What the KV cache's size depends on.
///
/// `layers` counts only the layers with attention K/V. Hybrid models
/// (Qwen3-Next, Qwen 4, LFM2, Nemotron-H, Granite hybrid) have K/V in a few
/// layers and a fixed-size recurrent state in the rest ([`RecurrentShape`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct KvShape {
    /// Layers with a KV cache.
    pub layers: u32,
    /// KV heads of those layers (the largest, if they differ; the sizes
    /// come from [`Anatomy::kv_bytes`], which uses each layer's own count).
    pub kv_heads: u32,
    pub key_len: u32,
    pub value_len: u32,
}

/// The recurrent (SSM / linear-attention / short-convolution) state of a
/// hybrid model's other layers: a fixed size per sequence, not per token,
/// and kept in f32 by llama.cpp.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RecurrentShape {
    /// Layers with recurrent state instead of a KV cache.
    pub layers: u32,
    /// Bytes of state per layer for one sequence.
    pub bytes_per_layer: u64,
}

/// Mixture-of-experts shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MoeShape {
    pub experts: u32,
    pub experts_used: u32,
}

/// Errors building an anatomy.
#[derive(Debug, PartialEq)]
pub enum Error {
    NoArchitecture,
    MissingKey(String),
    /// Two files of a split model hold a tensor of the same name.
    DuplicateTensor(String),
    /// Metadata that can't describe a real model.
    BadMetadata(String),
    /// A tensor names a layer at or beyond `block_count`.
    LayerOutOfRange {
        tensor: String,
        layer: u32,
        layers: u32,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NoArchitecture => write!(f, "general.architecture is missing"),
            Error::MissingKey(k) => write!(f, "metadata key {k} is missing"),
            Error::DuplicateTensor(t) => write!(f, "tensor {t} appears in more than one file"),
            Error::BadMetadata(m) => write!(f, "{m}"),
            Error::LayerOutOfRange {
                tensor,
                layer,
                layers,
            } => {
                write!(
                    f,
                    "tensor {tensor} is in layer {layer}, but the model has {layers} layers"
                )
            }
        }
    }
}

impl std::error::Error for Error {}

/// A model broken into placeable parts.
#[derive(Clone, Debug)]
pub struct Anatomy {
    pub architecture: String,
    pub layers: u32,
    pub embedding_len: Option<u64>,
    pub context_train: Option<u64>,
    pub moe: Option<MoeShape>,
    /// `None` if the metadata doesn't describe attention heads.
    pub kv: Option<KvShape>,
    /// KV heads per layer (index = layer); 0 where a layer has no KV cache.
    /// Empty when `kv` is `None`, and shorter than `layers` when the last
    /// blocks are skipped MTP heads, which have none.
    pub kv_heads_by_layer: Vec<u32>,
    /// Hybrid models: the state of the layers without a KV cache.
    pub recurrent: Option<RecurrentShape>,
    /// Cache elements per token that a sparse-attention indexer keeps in
    /// each layer with a KV cache, next to it (Qwen 4's QSA); 0 for models
    /// without one.
    pub indexer_kv_len: u32,
    /// Every tensor, in file order.
    pub parts: Vec<Part>,
}

impl Anatomy {
    /// The name of the one part of [`Anatomy::whole`].
    pub const WHOLE: &str = "model";

    /// A model that is placed as one piece (a speech model): `bytes` of
    /// weights, and no layers or cache the planner could tell apart.
    pub fn whole(architecture: &str, ty: GgmlType, bytes: u64) -> Anatomy {
        Anatomy {
            architecture: architecture.to_string(),
            layers: 0,
            embedding_len: None,
            context_train: None,
            moe: None,
            kv: None,
            kv_heads_by_layer: Vec::new(),
            recurrent: None,
            indexer_kv_len: 0,
            parts: vec![Part {
                name: Self::WHOLE.to_string(),
                subsystem: Subsystem::Speech,
                layer: None,
                ty,
                bytes,
            }],
        }
    }

    pub fn from_gguf(g: &Gguf) -> Result<Anatomy, Error> {
        Self::from_split(&[g])
    }

    /// A model split across several GGUF files ([`aie_gguf::open_shards`]):
    /// the metadata comes from the first file, the tensors from all of them,
    /// in file order.
    pub fn from_shards(shards: &[aie_gguf::Shard]) -> Result<Anatomy, Error> {
        Self::from_split(&shards.iter().map(|s| &s.gguf).collect::<Vec<_>>())
    }

    fn from_split(files: &[&Gguf]) -> Result<Anatomy, Error> {
        let g = *files.first().ok_or(Error::NoArchitecture)?;
        let arch = g.architecture().ok_or(Error::NoArchitecture)?.to_string();
        let key = |s: &str| g.arch_u64(s);
        let layers =
            key("block_count").ok_or_else(|| Error::MissingKey(format!("{arch}.block_count")))?;
        if layers > MAX_LAYERS {
            return Err(Error::BadMetadata(format!(
                "{arch}.block_count is {layers}, more than the {MAX_LAYERS} layers any model has"
            )));
        }
        let layers = layers as u32;
        // The last `nextn_predict_layers` blocks are multi-token-prediction
        // heads (GLM 4.5, Qwen3-Next, Qwen 4). llama.cpp loads them only for
        // speculative decoding, which this engine doesn't ask for, and gives
        // them no KV cache or recurrent state; so their tensors are left out
        // of the parts, the plan and the estimates. They still count in
        // `layers`, as in llama.cpp's `n_gpu_layers` and `tensor_split`,
        // which number layers over every block. A file that is all MTP
        // blocks (no trunk) is taken as it is, as llama.cpp does.
        let nextn = key("nextn_predict_layers").unwrap_or(0);
        if nextn > u64::from(layers) {
            return Err(Error::BadMetadata(format!(
                "{arch}.nextn_predict_layers is {nextn}, more than the {layers} blocks"
            )));
        }
        let trunk = match layers - nextn as u32 {
            0 => layers,
            t => t,
        };

        let moe = match (key("expert_count"), key("expert_used_count")) {
            (Some(e), Some(u)) if e > 0 => Some(MoeShape {
                experts: e as u32,
                experts_used: u as u32,
            }),
            _ => None,
        };

        let mut parts = Vec::with_capacity(files.iter().map(|f| f.tensors.len()).sum());
        let mut seen = std::collections::HashSet::new();
        for t in files.iter().flat_map(|f| &f.tensors) {
            if !seen.insert(t.name.as_str()) {
                return Err(Error::DuplicateTensor(t.name.clone()));
            }
            let (subsystem, layer) = classify(&t.name);
            if let Some(l) = layer
                && (trunk..layers).contains(&l)
            {
                continue;
            }
            if let Some(l) = layer
                && l >= layers
            {
                return Err(Error::LayerOutOfRange {
                    tensor: t.name.clone(),
                    layer: l,
                    layers,
                });
            }
            parts.push(Part {
                name: t.name.clone(),
                subsystem,
                layer,
                ty: t.ty,
                bytes: t.size,
            });
        }

        let (kv, kv_heads_by_layer) = match kv_layout(g, trunk, layers, &parts)? {
            Some((shape, by_layer)) => (Some(shape), by_layer),
            None => (None, Vec::new()),
        };
        let recurrent = kv.and_then(|kv| {
            let layers = trunk - kv.layers;
            let bytes_per_layer = recurrent_state_bytes(g)?;
            (layers > 0).then_some(RecurrentShape {
                layers,
                bytes_per_layer,
            })
        });

        let indexer_kv_len = indexer_kv_len(g, &arch)?;
        Ok(Anatomy {
            architecture: arch,
            layers,
            embedding_len: key("embedding_length"),
            context_train: key("context_length"),
            moe,
            kv,
            kv_heads_by_layer,
            recurrent,
            indexer_kv_len,
            parts,
        })
    }

    /// Bytes of KV cache that `layer` needs for `n_ctx` tokens with a cache
    /// element of `elem_bytes`, the indexer's key cache included; 0 for a
    /// layer without one.
    pub fn kv_bytes(&self, layer: u32, n_ctx: u64, elem_bytes: u64) -> u64 {
        let (Some(kv), Some(&heads)) = (self.kv, self.kv_heads_by_layer.get(layer as usize)) else {
            return 0;
        };
        if heads == 0 {
            return 0;
        }
        let per_token = u64::from(heads) * u64::from(kv.key_len + kv.value_len)
            + u64::from(self.indexer_kv_len);
        per_token * elem_bytes * n_ctx
    }

    /// Bytes of KV cache per token of context over all layers, each with its
    /// own KV head count.
    pub fn kv_bytes_per_token(&self, elem_bytes: u64) -> u64 {
        (0..self.layers)
            .map(|l| self.kv_bytes(l, 1, elem_bytes))
            .sum()
    }

    /// Bytes of recurrent state that `layer` needs for one sequence; 0 for a
    /// layer with a KV cache instead.
    pub fn recurrent_bytes(&self, layer: u32) -> u64 {
        match (self.recurrent, self.kv_heads_by_layer.get(layer as usize)) {
            (Some(r), Some(0)) => r.bytes_per_layer,
            _ => 0,
        }
    }

    pub fn is_supported(&self) -> bool {
        SUPPORTED_ARCHITECTURES.contains(&self.architecture.as_str())
    }

    pub fn is_moe(&self) -> bool {
        self.moe.is_some()
    }

    /// Total weight bytes.
    pub fn total_bytes(&self) -> u64 {
        self.parts.iter().map(|p| p.bytes).sum()
    }

    /// Bytes per subsystem (subsystems with no tensors are left out).
    pub fn subsystem_bytes(&self) -> BTreeMap<Subsystem, u64> {
        let mut m = BTreeMap::new();
        for p in &self.parts {
            *m.entry(p.subsystem).or_insert(0) += p.bytes;
        }
        m
    }

    /// Bytes of one subsystem in each layer (index = layer). Zero where a layer
    /// has none of it.
    pub fn layer_bytes(&self, s: Subsystem) -> Vec<u64> {
        let mut v = vec![0; self.layers as usize];
        for p in self.parts.iter().filter(|p| p.subsystem == s) {
            if let Some(l) = p.layer {
                v[l as usize] += p.bytes;
            }
        }
        v
    }

    /// Bytes of one expert in one layer: the layer's routed-expert bytes
    /// divided by the expert count. `None` for dense models.
    pub fn bytes_per_expert(&self, layer: u32) -> Option<u64> {
        let moe = self.moe?;
        let b = *self
            .layer_bytes(Subsystem::RoutedExperts)
            .get(layer as usize)?;
        Some(b / u64::from(moe.experts))
    }

    /// The parts of one subsystem.
    pub fn parts_of(&self, s: Subsystem) -> impl Iterator<Item = &Part> {
        self.parts.iter().filter(move |p| p.subsystem == s)
    }
}

/// Whether a layer's tensors include attention K/V projections. Qwen3-Next's
/// linear-attention layers have a fused `attn_qkv` too, so a fused projection
/// counts only in a layer without recurrent (`ssm_*`, `shortconv`) tensors.
fn layer_has_kv(names: &[&str]) -> bool {
    let recurrent = names
        .iter()
        .any(|n| n.starts_with("ssm_") || n.starts_with("shortconv") || n.starts_with("time_mix"));
    names.iter().any(|n| {
        n.starts_with("attn_k.")
            || n.starts_with("attn_v.")
            || n.starts_with("attn_k_b")
            || n.starts_with("attn_kv_a_mqa")
            || (n.starts_with("attn_qkv") && !recurrent)
    })
}

/// The KV cache's shape, and KV heads per layer. A per-layer
/// `head_count_kv` array (LFM2 writes 0 for its convolution layers) is used
/// as given, and must have an integer for every layer. Otherwise every layer
/// has the scalar count, except, when the tensor table shows K/V
/// projections in only some layers, the others. That needs a tensor in every
/// layer: a table that's missing layers (a partial header, the first file
/// of a split model) says nothing about the missing ones, so then every
/// layer keeps its cache.
/// `layers` is the trunk; a per-layer array may also have an entry for
/// every block, MTP heads included (`all_layers`), and only the first
/// `layers` count.
fn kv_layout(
    g: &Gguf,
    layers: u32,
    all_layers: u32,
    parts: &[Part],
) -> Result<Option<(KvShape, Vec<u32>)>, Error> {
    let key = |s: &str| g.arch_u64(s);
    let Some(arch) = g.architecture() else {
        return Ok(None);
    };
    let Some(heads) = key("attention.head_count") else {
        return Ok(None);
    };
    let head_dim = key("embedding_length").map(|e| e / heads.max(1));
    let kv_name = format!("{arch}.attention.head_count_kv");
    let kv_key = g.get(&kv_name);
    let by_layer: Vec<u32> = match kv_key.and_then(|v| v.as_array()) {
        Some(a) => {
            if a.len() != layers as usize && a.len() != all_layers as usize {
                let blocks = if all_layers == layers {
                    String::new()
                } else {
                    format!(" (or {all_layers}, counting the MTP blocks)")
                };
                return Err(Error::BadMetadata(format!(
                    "{kv_name} has {} entries for {layers} layers{blocks}",
                    a.len()
                )));
            }
            a.iter()
                .take(layers as usize)
                .map(|v| v.as_u64().and_then(|h| u32::try_from(h).ok()))
                .collect::<Option<Vec<u32>>>()
                .ok_or_else(|| Error::BadMetadata(format!("{kv_name} has a non-integer entry")))?
        }
        None => {
            let n = kv_key.and_then(|v| v.as_u64()).unwrap_or(heads) as u32;
            let mut names: Vec<Vec<&str>> = vec![Vec::new(); layers as usize];
            for p in parts {
                if let Some(l) = p.layer {
                    names[l as usize].push(p.name.splitn(3, '.').nth(2).unwrap_or(""));
                }
            }
            let complete = names.iter().all(|n| !n.is_empty());
            let with_kv: Vec<bool> = names.iter().map(|n| layer_has_kv(n)).collect();
            if complete && with_kv.iter().any(|&b| b) {
                with_kv.iter().map(|&kv| if kv { n } else { 0 }).collect()
            } else {
                vec![n; layers as usize]
            }
        }
    };
    Ok(Some((
        KvShape {
            layers: by_layer.iter().filter(|&&h| h > 0).count() as u32,
            kv_heads: by_layer.iter().copied().max().unwrap_or(0),
            key_len: key("attention.key_length").or(head_dim).unwrap_or(0) as u32,
            value_len: key("attention.value_length").or(head_dim).unwrap_or(0) as u32,
        },
        by_layer,
    )))
}

/// Cache elements per token of a sparse-attention indexer, per layer with a
/// KV cache. As llama.cpp sizes it for `qwen4exp`: one key of
/// `indexer.key_length` per token, and next to it the pooled key when the
/// keys are pooled (any `attention.compress_ratios` above 0). Other
/// architectures with an indexer cache it differently and aren't counted.
///
/// llama.cpp refuses a `qwen4exp` model without a nonzero
/// `attention.indexer.key_length`, so that is bad metadata here too, as is
/// a compress ratio that isn't an integer. A missing `compress_ratios`
/// means unpooled keys, as in llama.cpp.
fn indexer_kv_len(g: &Gguf, arch: &str) -> Result<u32, Error> {
    if arch != "qwen4exp" {
        return Ok(0);
    }
    let key_name = format!("{arch}.attention.indexer.key_length");
    let key_len = match g.arch_u64("attention.indexer.key_length") {
        Some(n) if n > 0 => n,
        _ => {
            return Err(Error::BadMetadata(format!(
                "{key_name} is missing or 0; a {arch} model needs it"
            )));
        }
    };
    let ratios_name = format!("{arch}.attention.compress_ratios");
    let pooled = match g.get(&ratios_name) {
        None => false,
        Some(v) => {
            let ratios: Vec<Option<u64>> = match v.as_array() {
                Some(a) => a.iter().map(|r| r.as_u64()).collect(),
                None => vec![v.as_u64()],
            };
            if ratios.iter().any(Option::is_none) {
                return Err(Error::BadMetadata(format!(
                    "{ratios_name} has a non-integer entry"
                )));
            }
            ratios.into_iter().flatten().any(|r| r > 0)
        }
    };
    let rows = if pooled { 2 } else { 1 };
    u32::try_from(key_len.saturating_mul(rows))
        .map_err(|_| Error::BadMetadata(format!("{key_name} is {key_len}, too large to be real")))
}

/// Bytes of recurrent state per layer for one sequence, in f32, as
/// llama.cpp's `n_embd_r() + n_embd_s()` computes it for Mamba-style SSMs
/// (and the gated delta nets of Qwen3-Next and Qwen 4, which use the same
/// keys) and for LFM2's short convolutions. `None` if the model has neither.
fn recurrent_state_bytes(g: &Gguf) -> Option<u64> {
    let key = |s: &str| g.arch_u64(s);
    if let Some(l_cache) = key("shortconv.l_cache") {
        return Some(key("embedding_length")? * l_cache.saturating_sub(1) * 4);
    }
    let inner = key("ssm.inner_size")?;
    let state = key("ssm.state_size").unwrap_or(0);
    let conv = key("ssm.conv_kernel").unwrap_or(0).saturating_sub(1);
    let groups = key("ssm.group_count").unwrap_or(0);
    let r = conv * (inner + 2 * groups * state);
    let s = state * inner;
    Some((r + s) * 4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classification() {
        use Subsystem::*;
        let cases = [
            ("token_embd.weight", Embeddings, None),
            ("blk.3.attn_q.weight", Attention, Some(3)),
            ("blk.3.attn_output.weight", Attention, Some(3)),
            ("blk.3.attn_q_norm.weight", Norms, Some(3)),
            ("blk.3.attn_norm.weight", Norms, Some(3)),
            ("blk.12.ffn_norm.weight", Norms, Some(12)),
            ("blk.0.ffn_gate_inp.weight", Router, Some(0)),
            ("blk.0.exp_probs_b.bias", Router, Some(0)),
            ("blk.0.ffn_up_exps.weight", RoutedExperts, Some(0)),
            ("blk.0.ffn_gate_inp_shexp.weight", SharedExperts, Some(0)),
            ("blk.0.ffn_down_shexp.weight", SharedExperts, Some(0)),
            ("blk.0.ffn_gate.weight", DenseFfn, Some(0)),
            ("output.weight", OutputHead, None),
            ("output_norm.weight", OutputHead, None),
            ("per_layer_token_embd.weight", Embeddings, None),
            ("rope_freqs.weight", Other, None),
        ];
        for (name, s, l) in cases {
            assert_eq!(classify(name), (s, l), "{name}");
        }
    }

    /// Every tensor `qwen4exp` loads (vendored llama.cpp,
    /// `src/models/qwen4exp.cpp`), in a named group: none in "other".
    #[test]
    fn qwen4_tensors_all_have_a_group() {
        use Subsystem::*;
        let cases = [
            ("token_embd.weight", Embeddings),
            ("per_layer_token_embd.weight", Embeddings),
            ("output.weight", OutputHead),
            ("output_hc_norm.weight", OutputHead),
            ("output_hc_down.weight", OutputHead),
            ("output_hc_up.weight", OutputHead),
            // full-attention (QSA) layers
            ("blk.3.attn_q.weight", Attention),
            ("blk.3.attn_output.weight", Attention),
            ("blk.3.attn_q_norm.weight", Norms),
            ("blk.3.indexer.q_proj.weight", Attention),
            ("blk.3.indexer.k_proj.weight", Attention),
            ("blk.3.indexer.k_norm.weight", Norms),
            // gated DeltaNet layers
            ("blk.0.attn_qkv_gate.weight", Attention),
            ("blk.0.attn_qkv.weight", Attention),
            ("blk.0.attn_gate.weight", Attention),
            ("blk.0.ssm_beta_alpha.weight", Attention),
            ("blk.0.ssm_beta.weight", Attention),
            ("blk.0.ssm_conv1d.weight", Attention),
            ("blk.0.ssm_dt.bias", Attention),
            ("blk.0.ssm_a", Attention),
            ("blk.0.ssm_norm.weight", Norms),
            ("blk.0.ssm_out.weight", Attention),
            // hyper-connection streams and per-layer embeddings
            ("blk.0.hc_attn_norm.weight", Norms),
            ("blk.0.hc_attn_up.weight", Wiring),
            ("blk.0.hc_attn_down_inject.weight", Wiring),
            ("blk.0.hc_attn_down.weight", Wiring),
            ("blk.0.hc_attn_inject.weight", Wiring),
            ("blk.0.hc_ffn_up.weight", Wiring),
            ("blk.0.hc_ffn_down_inject.weight", Wiring),
            ("blk.0.ple_key.weight", Wiring),
            ("blk.0.ple_value.weight", Wiring),
            ("blk.0.ple_conv1d.weight", Wiring),
            ("blk.0.ple_norm_key.weight", Norms),
            // MoE
            ("blk.0.ffn_gate_inp.weight", Router),
            ("blk.0.ffn_gate_up_exps.weight", RoutedExperts),
            ("blk.0.ffn_down_exps.weight", RoutedExperts),
            ("blk.0.ffn_gate_inp_shexp.weight", SharedExperts),
            ("blk.0.ffn_up_shexp.weight", SharedExperts),
            // the MTP head
            ("blk.40.nextn.eh_proj.weight", Wiring),
            ("blk.40.nextn.enorm.weight", Norms),
            ("blk.40.nextn.hnorm.weight", Norms),
            ("blk.40.nextn.hc_head_norm.weight", Norms),
            ("blk.40.nextn.hc_head_down.weight", Wiring),
            ("blk.40.nextn.hc_head_up.weight", Wiring),
        ];
        for (name, s) in cases {
            assert_eq!(classify(name).0, s, "{name}");
        }
        // other models' MTP heads carry vocabulary-sized tensors: not wiring
        let cases = [
            ("blk.92.nextn.embed_tokens.weight", Embeddings),
            ("blk.92.nextn.shared_head_head.weight", OutputHead),
            ("blk.92.nextn.shared_head_norm.weight", Norms),
            ("blk.0.shortconv.in_proj.weight", Attention),
            ("blk.0.time_mix_key.weight", Attention),
        ];
        for (name, s) in cases {
            assert_eq!(classify(name).0, s, "{name}");
        }
    }

    #[test]
    fn layer_kv_detection() {
        assert!(layer_has_kv(&[
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight"
        ]));
        assert!(layer_has_kv(&["attn_qkv.weight", "ffn_up.weight"]));
        assert!(!layer_has_kv(&["attn_qkv.weight", "ssm_conv1d.weight"]));
        assert!(!layer_has_kv(&[
            "shortconv.in_proj.weight",
            "attn_norm.weight"
        ]));
        assert!(!layer_has_kv(&["attn_k_norm.weight"]));
    }
}
