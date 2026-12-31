//! Memory accounting: how many bytes the model holds on each [`Place`].
//!
//! Two ways to get the same numbers, which must agree:
//!
//! - **After loading**, the loader adds up what it really allocated, from
//!   candle's own size of each tensor ([`Weights::allocated`]).
//! - **Before loading** (a dry run, a fit check), [`predict`] reads only the
//!   tensor tables of the GGUF files and applies the same rules.
//!
//! The rules follow from what the loader does with each tensor:
//!
//! | tensor | bytes held | where |
//! |---|---|---|
//! | weight matrix, embeddings, experts | its size in the file (IQ4_NL embeddings: 2 bytes a value, as F16) | its place |
//! | norm weight | `elements * 4` (it is turned into f32) | its place |
//! | router (`ffn_gate_inp`) | `elements * 4`; on the CPU twice: the tensor and a plain `Vec<f32>` copy for one-token steps | its place (and the copy, if the place is the CPU) |
//! | `rope_freqs.weight` (Llama, Gemma 4) | `elements * 4`, as a `Vec<f32>` | the CPU |
//! | PLE n-gram table (`qwen4exp`) | its size in the file, in [`Allocated::table_disk`]: never loaded, read row by row | the file |
//! | the output head of a tied model, float embeddings (F32, F16, BF16, IQ4_NL) | `elements * 4`, candle's f32 copy | the output place |
//! | the output head of a tied model, quantized embeddings on another place than the head | the embedding matrix again | the output place |
//!
//! Routed-expert stacks on disk ([`Placement::on_disk`]) are counted in
//! [`Allocated::disk`], not in any place: the file holds them. A layer split
//! per expert ([`Placement::cold_experts`]) counts each expert where it is:
//! the cold ones as disk, the others in their place, and the two add up to
//! the stack's size; the experts of a layer that are on a GPU
//! ([`Placement::gpu_experts`]) count on their GPU's row (a compact stack
//! holds just those experts' bytes). Reading the
//! experts a step selects needs host memory, which is the estimate
//! [`disk_scratch_bytes`].
//!
//! Only layers whose blocks declare a KV need ([`StateNeed::Kv`]) hold keys
//! and values; a layer that keeps recurrent state counts it per sequence
//! ([`Allocated::recurrent_per_seq`]): one state on the layer's place, and up
//! to [`MAX_SNAPSHOTS`] snapshots of it in host memory. Both the loader and [`predict`] get
//! the declarations from the same place (`weights::declared_state`).
//!
//! The KV cache is not a weight: it depends on the context, so it is given
//! per token ([`Allocated::kv_per_token`]) and sized when a session is made.
//! It lives in blocks of [`BLOCK_SIZE`] tokens, and the pool is allocated
//! whole, so [`Allocated::kv_pool_bytes`] rounds the context up to blocks.
//! Layers with a sliding window have a space of their own in the pool
//! ([`crate::kv`]), whose size [`sliding_pool_tokens`] gives and which
//! [`Allocated::pool_bytes`] counts.
//!
//! [`Weights::allocated`]: crate::weights::Weights::allocated

use crate::blocks::StateNeed;
use crate::blocks::attention::{PREFILL_ATTN_MIN_TOKENS, prefill_on_kernel};
use crate::blocks::qsa::{QSA_ATTN_ROWS, QSA_GATHER_BYTES, QSA_SCORE_BYTES, UNION_WIDTHS};
use crate::config::{Arch, Config};
use crate::kv::{BLOCK_SIZE, sliding_pool_blocks};
use crate::ops::PIECE_ROWS;
use crate::owned_util::{owned_max_keys, qsa_dense_keys};
use crate::placement::{Place, Placement};
use crate::recurrent::MAX_SNAPSHOTS;
use aie_gguf::{GgmlType, Shard, TensorInfo};
use std::collections::BTreeMap;

/// Keys per tile of the flash-attention kernels: what they pad to.
const KV_PAD: u64 = 256;

/// What a model holds, per place.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Allocated {
    /// Bytes of weights.
    pub weights: BTreeMap<Place, u64>,
    /// Bytes of KV cache for each token of context (keys and values of the
    /// layers homed there).
    pub kv_per_token: BTreeMap<Place, u64>,
    /// The part of [`kv_per_token`](Self::kv_per_token) that is layers with a
    /// sliding window.
    pub sliding_per_token: BTreeMap<Place, u64>,
    /// Bytes of recurrent state of one sequence (one copy), on the place of
    /// the layers that keep it. Empty for a model without such layers. Unlike
    /// the KV cache it does not depend on the context, only on how many
    /// sequences run: see [`recurrent_pool_bytes`](Self::recurrent_pool_bytes).
    pub recurrent_per_seq: BTreeMap<Place, u64>,
    /// Bytes of weights that stay in the GGUF files (streamed experts). They
    /// are not in `weights`: no RAM or GPU memory is held for them.
    pub disk: u64,
    /// For each layer with experts on disk, the bytes of ONE expert (its
    /// gate, up and down matrices together). See [`disk_scratch_bytes`].
    pub disk_expert_layers: BTreeMap<usize, u64>,
    /// Bytes of lookup tables that stay in the GGUF files and are read a few
    /// rows at a time (`qwen4exp`'s PLE n-gram table). Not in `weights`, and
    /// not in `disk` either: that one is the experts', and the hot-expert
    /// cache and the expert scratch are sized from it.
    pub table_disk: u64,
}

impl Allocated {
    /// Count `bytes` of weights on `place`.
    pub fn add_weights(&mut self, place: Place, bytes: u64) {
        *self.weights.entry(place).or_insert(0) += bytes;
    }

    /// Count `bytes` of one expert stack of `layer` (which has `n_expert`
    /// experts) as staying on disk.
    pub fn add_disk(&mut self, layer: usize, bytes: u64, n_expert: usize) {
        self.disk += bytes;
        *self.disk_expert_layers.entry(layer).or_insert(0) += bytes / n_expert.max(1) as u64;
    }

    /// Count `n_cold` experts of `per_expert` bytes (one stack's share of
    /// one expert) of `layer` as staying on disk, the layer's other experts
    /// being in memory.
    pub fn add_cold(&mut self, layer: usize, per_expert: u64, n_cold: usize) {
        self.disk += per_expert * n_cold as u64;
        if n_cold > 0 {
            *self.disk_expert_layers.entry(layer).or_insert(0) += per_expert;
        }
    }

    /// Count `bytes` of a lookup table as staying in the file.
    pub fn add_table_disk(&mut self, bytes: u64) {
        self.table_disk += bytes;
    }

    /// Bytes of one expert of the layer whose experts are the biggest, among
    /// those on disk (0 when none are).
    pub fn disk_expert_bytes(&self) -> u64 {
        self.disk_expert_layers.values().copied().max().unwrap_or(0)
    }

    /// Bytes of weights on every place together.
    pub fn total_weights(&self) -> u64 {
        self.weights.values().sum()
    }

    /// Bytes of KV cache per place for a context of `n_ctx` tokens: what a
    /// session's pool allocates, which is `n_ctx` rounded up to whole blocks.
    pub fn kv_pool_bytes(&self, n_ctx: u64) -> BTreeMap<Place, u64> {
        self.pool_bytes(n_ctx, n_ctx)
    }

    /// Bytes of a KV pool of `tokens` positions whose sliding layers hold
    /// `sliding` ([`sliding_pool_tokens`]), per place.
    pub fn pool_bytes(&self, tokens: u64, sliding: u64) -> BTreeMap<Place, u64> {
        let blocks = |n: u64| n.div_ceil(BLOCK_SIZE as u64) * BLOCK_SIZE as u64;
        self.kv_per_token
            .iter()
            .map(|(p, b)| {
                let s = self.sliding_per_token.get(p).copied().unwrap_or(0);
                (*p, (b - s) * blocks(tokens) + s * blocks(sliding))
            })
            .collect()
    }

    /// Bytes of recurrent state per place for `n_seqs` sequences: each has
    /// its state on the layers' places, and at most [`MAX_SNAPSHOTS`]
    /// snapshots of all of it in host memory.
    pub fn recurrent_pool_bytes(&self, n_seqs: u64) -> BTreeMap<Place, u64> {
        let mut bytes: BTreeMap<Place, u64> = self
            .recurrent_per_seq
            .iter()
            .map(|(p, b)| (*p, b * n_seqs))
            .collect();
        let snapshots = self.recurrent_snapshot_bytes(n_seqs);
        if snapshots > 0 {
            *bytes.entry(Place::Cpu).or_insert(0) += snapshots;
        }
        bytes
    }

    /// The part of [`recurrent_pool_bytes`](Self::recurrent_pool_bytes) on
    /// the host that is snapshots, taken only as requests run.
    pub fn recurrent_snapshot_bytes(&self, n_seqs: u64) -> u64 {
        let per_seq: u64 = self.recurrent_per_seq.values().sum();
        MAX_SNAPSHOTS as u64 * per_seq * n_seqs
    }

    /// Every place that holds anything. With recurrent state the host does:
    /// the snapshots are there.
    pub fn places(&self) -> Vec<Place> {
        let mut v: Vec<Place> = self
            .weights
            .keys()
            .chain(self.kv_per_token.keys())
            .chain(self.recurrent_per_seq.keys())
            .copied()
            .chain((!self.recurrent_per_seq.is_empty()).then_some(Place::Cpu))
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    }
}

/// How the loader treats a tensor, which decides what it costs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    /// Kept as stored (quantized or not): embeddings, projections, experts.
    Matrix,
    /// Turned into f32 when loaded.
    Norm,
    /// The MoE router: f32, plus a host copy.
    Router,
    /// `rope_freqs.weight`: a host `Vec<f32>`.
    HostTable,
    /// A lookup table read row by row from the file, never loaded
    /// (`per_layer_token_embd.weight`).
    FileTable,
}

/// What the loader does with the tensor `name`, or `None` if it does not
/// load it (the engine ignores tensors it has no use for).
pub(crate) fn role(cfg: &Config, name: &str) -> Option<Role> {
    match name {
        "token_embd.weight" | "output.weight" => return Some(Role::Matrix),
        "output_norm.weight" => return (cfg.arch != Arch::Qwen4Exp).then_some(Role::Norm),
        "rope_freqs.weight" => {
            return matches!(cfg.arch, Arch::Llama | Arch::Gemma4).then_some(Role::HostTable);
        }
        // Gemma 4 E-series: the per-layer embedding table and its projection
        // (qwen4exp carries a table of the same name, handled below)
        "per_layer_token_embd.weight" | "per_layer_model_proj.weight"
            if cfg.arch == Arch::Gemma4 && cfg.n_embd_per_layer > 0 =>
        {
            return Some(Role::Matrix);
        }
        "per_layer_proj_norm.weight" if cfg.arch == Arch::Gemma4 && cfg.n_embd_per_layer > 0 => {
            return Some(Role::Norm);
        }
        _ => {}
    }
    if cfg.arch == Arch::Qwen4Exp {
        return qwen4_role(cfg, name);
    }
    let rest = name.strip_prefix("blk.")?;
    let (layer, base) = rest.split_once('.')?;
    let layer = layer.parse::<usize>().ok()?;
    if layer >= cfg.n_layer {
        return None;
    }
    let qk_norms = matches!(
        cfg.arch,
        Arch::Qwen3
            | Arch::Qwen3Moe
            | Arch::Gemma3
            | Arch::Gemma4
            | Arch::MuseGlimmer
            | Arch::Flint
    );
    let post_norms = matches!(cfg.arch, Arch::Gemma3 | Arch::Gemma4 | Arch::MuseGlimmer);
    // Flint routes its experts only past the leading dense layers
    let routed = match cfg.arch {
        Arch::Qwen3Moe => true,
        Arch::Flint => layer >= cfg.dense_lead,
        // Gemma 4 routes a layer when the file gives it a router; the loader
        // makes that per-layer choice, the accounting one for all of them
        Arch::Gemma4 if cfg.n_expert > 0 => true,
        _ => false,
    };
    // Gemma 4's mixture-of-experts layers carry their own norms around the
    // shared dense MLP and the routed experts
    let gemma4_moe = cfg.arch == Arch::Gemma4 && cfg.n_expert > 0;
    // Gemma 4 E-series: every layer carries the per-layer embedding block
    let gemma4_ple = cfg.arch == Arch::Gemma4 && cfg.n_embd_per_layer > 0;
    match base {
        "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_output.weight" => {
            // a layer that shares another's keys and values computes queries
            // only: llama.cpp requests its key and value weights
            // TENSOR_NOT_REQUIRED (`gemma4.cpp`'s `kv_flags`) and never reads
            // them, and the loader here leaves them out too
            if cfg.arch == Arch::Gemma4
                && cfg.kv_source_of(layer).is_some()
                && matches!(base, "attn_k.weight" | "attn_v.weight")
            {
                return None;
            }
            Some(Role::Matrix)
        }
        "attn_gate.weight" => (cfg.arch == Arch::MuseGlimmer).then_some(Role::Matrix),
        "attn_sinks.weight" => (cfg.arch == Arch::Flint).then_some(Role::Norm),
        "attn_norm.weight" | "ffn_norm.weight" => Some(Role::Norm),
        "attn_q_norm.weight" | "attn_k_norm.weight" => {
            // as above: a shared layer's keys belong to its source
            if base == "attn_k_norm.weight"
                && cfg.arch == Arch::Gemma4
                && cfg.kv_source_of(layer).is_some()
            {
                return None;
            }
            qk_norms.then_some(Role::Norm)
        }
        "post_attention_norm.weight" | "post_ffw_norm.weight" => post_norms.then_some(Role::Norm),
        "pre_ffw_norm_2.weight" | "post_ffw_norm_1.weight" | "post_ffw_norm_2.weight" => {
            gemma4_moe.then_some(Role::Norm)
        }
        "layer_output_scale.weight" => (cfg.arch == Arch::Gemma4).then_some(Role::Norm),
        // Gemma 4 E-series: the per-layer embedding block
        "inp_gate.weight" | "proj.weight" => gemma4_ple.then_some(Role::Matrix),
        "post_norm.weight" => gemma4_ple.then_some(Role::Norm),
        "ffn_gate_inp.weight" => routed.then_some(Role::Router),
        "ffn_gate_inp.scale" => gemma4_moe.then_some(Role::Norm),
        "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight" => {
            routed.then_some(Role::Matrix)
        }
        "ffn_gate_shexp.weight" | "ffn_up_shexp.weight" | "ffn_down_shexp.weight" => {
            (routed && cfg.arch == Arch::Flint).then_some(Role::Matrix)
        }
        // Gemma 4 keeps its shared dense MLP in every layer, routed or not
        "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight" => {
            if cfg.arch == Arch::Gemma4 {
                Some(Role::Matrix)
            } else {
                (!routed).then_some(Role::Matrix)
            }
        }
        _ => None,
    }
}

/// Every per-layer tensor name (without `blk.<n>.`) some model loads;
/// [`role`] says which of them a given layer does.
const BLOCK_TENSORS: &[&str] = &[
    "attn_norm.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "attn_gate.weight",
    "attn_sinks.weight",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
    "post_attention_norm.weight",
    "post_ffw_norm.weight",
    "pre_ffw_norm_2.weight",
    "post_ffw_norm_1.weight",
    "post_ffw_norm_2.weight",
    "ffn_norm.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
    "layer_output_scale.weight",
    "inp_gate.weight",
    "proj.weight",
    "post_norm.weight",
    "ffn_gate_inp.weight",
    "ffn_gate_inp.scale",
    "ffn_gate_exps.weight",
    "ffn_up_exps.weight",
    "ffn_down_exps.weight",
    "ffn_gate_inp_shexp.weight",
    "ffn_gate_shexp.weight",
    "ffn_up_shexp.weight",
    "ffn_down_shexp.weight",
    "attn_qkv_gate.weight",
    "ssm_conv1d.weight",
    "ssm_beta_alpha.weight",
    "ssm_a",
    "ssm_dt.bias",
    "ssm_norm.weight",
    "ssm_out.weight",
    "indexer.q_proj.weight",
    "indexer.k_proj.weight",
    "indexer.q_norm.weight",
    "indexer.k_norm.weight",
    "hc_attn_norm.weight",
    "hc_attn_down_inject.weight",
    "hc_attn_up.weight",
    "hc_ffn_norm.weight",
    "hc_ffn_down_inject.weight",
    "hc_ffn_up.weight",
    "ple_key.weight",
    "ple_value.weight",
    "ple_conv1d.weight",
    "ple_norm_conv.weight",
    "ple_norm_key.weight",
    "ple_norm_query.weight",
];

/// The tensors a model of this config can't load without: [`role`]'s, less
/// the optional ones: `output.weight`, Llama's `rope_freqs.weight`, Gemma
/// 4's `attn_v` and `layer_output_scale`, and the key and value tensors of
/// Gemma 4's layers that share another layer's cache.
pub(crate) fn required_tensors(cfg: &Config) -> impl Iterator<Item = String> + '_ {
    let top = [
        "token_embd.weight",
        "output_norm.weight",
        "output_hc_norm.weight",
        "output_hc_down.weight",
        "output_hc_up.weight",
        "per_layer_token_embd.weight",
        "per_layer_model_proj.weight",
        "per_layer_proj_norm.weight",
    ];
    let gemma4 = cfg.arch == Arch::Gemma4;
    let rope_freqs =
        (gemma4 && (0..cfg.n_layer).any(|il| !cfg.is_sliding(il))).then_some("rope_freqs.weight");
    let optional =
        move |base: &str| gemma4 && matches!(base, "attn_v.weight" | "layer_output_scale.weight");
    top.into_iter()
        .chain(rope_freqs)
        .map(str::to_string)
        // lazy, so a file that claims a billion layers costs nothing
        .chain((0..cfg.n_layer).flat_map(move |il| {
            BLOCK_TENSORS
                .iter()
                .filter(move |base| !optional(base))
                .map(move |base| format!("blk.{il}.{base}"))
        }))
        .filter(|name| role(cfg, name).is_some())
}

/// [`role`] for `qwen4exp`. The multi-token-prediction layers (`blk.<n>` from
/// `cfg.n_layer` on) are not loaded yet.
fn qwen4_role(cfg: &Config, name: &str) -> Option<Role> {
    match name {
        "output_hc_down.weight" | "output_hc_up.weight" => return Some(Role::Matrix),
        "output_hc_norm.weight" => return Some(Role::Norm),
        "per_layer_token_embd.weight" => {
            let has_ple = cfg.qwen4.as_ref().is_some_and(|q| q.ple.is_some());
            return has_ple.then_some(Role::FileTable);
        }
        _ => {}
    }
    let (layer, base) = name.strip_prefix("blk.")?.split_once('.')?;
    let layer: usize = layer.parse().ok()?;
    if layer >= cfg.n_layer {
        return None;
    }
    // PLE tensors only count in the layers the file lists, and each mixer's
    // only in the layers of its kind
    let q = cfg.qwen4.as_ref()?;
    if base.starts_with("ple_") && !q.is_ple(layer) {
        return None;
    }
    let delta_net = base.starts_with("ssm_") || base == "attn_qkv_gate.weight";
    let qsa = base.starts_with("indexer.") || (base.starts_with("attn_") && !delta_net);
    if (delta_net && !q.recurrent[layer]) || (qsa && q.recurrent[layer]) {
        return None;
    }
    match base {
        "attn_q.weight"
        | "attn_k.weight"
        | "attn_v.weight"
        | "attn_output.weight"
        | "attn_qkv_gate.weight"
        | "ssm_beta_alpha.weight"
        | "ssm_out.weight"
        | "hc_attn_down_inject.weight"
        | "hc_attn_up.weight"
        | "hc_ffn_down_inject.weight"
        | "hc_ffn_up.weight"
        | "ffn_gate_shexp.weight"
        | "ffn_up_shexp.weight"
        | "ffn_down_shexp.weight"
        | "indexer.q_proj.weight"
        | "indexer.k_proj.weight"
        | "ple_key.weight"
        | "ple_value.weight"
        | "ffn_gate_exps.weight"
        | "ffn_up_exps.weight"
        | "ffn_down_exps.weight" => Some(Role::Matrix),
        "ffn_gate_inp.weight" => Some(Role::Router),
        "hc_attn_norm.weight"
        | "hc_ffn_norm.weight"
        | "attn_q_norm.weight"
        | "attn_k_norm.weight"
        | "indexer.q_norm.weight"
        | "indexer.k_norm.weight"
        | "ssm_conv1d.weight"
        | "ssm_dt.bias"
        | "ssm_a"
        | "ssm_norm.weight"
        | "ffn_gate_inp_shexp.weight"
        | "ple_conv1d.weight"
        | "ple_norm_conv.weight"
        | "ple_norm_key.weight"
        | "ple_norm_query.weight" => Some(Role::Norm),
        _ => None,
    }
}

/// The layer in `blk.<n>.…` (0 for any other name).
fn layer_of(name: &str) -> usize {
    name.strip_prefix("blk.")
        .and_then(|r| r.split('.').next())
        .and_then(|l| l.parse().ok())
        .unwrap_or(0)
}

/// The cold experts of the layer of the experts stack `name`, if the layer
/// is split per expert (and `name` is one of its stacks).
fn cold_of<'a>(
    placement: &'a Placement,
    name: &str,
) -> Option<&'a std::collections::BTreeSet<usize>> {
    if !name.contains("_exps.") {
        return None;
    }
    placement.cold_experts_of(layer_of(name))
}

/// The GPU experts of the layer of the experts stack `name`, with their
/// places, if some are (and `name` is one of the layer's stacks).
fn gpu_of<'a>(placement: &'a Placement, name: &str) -> Option<&'a BTreeMap<usize, Place>> {
    if !name.contains("_exps.") {
        return None;
    }
    placement.gpu_experts_of(layer_of(name))
}

/// Whether the experts stack `name` is split per expert (cold ones, GPU
/// ones, or both).
fn split_of(placement: &Placement, name: &str) -> bool {
    cold_of(placement, name).is_some() || gpu_of(placement, name).is_some()
}

/// Count the experts stack `name` of `bytes` as on disk.
pub(crate) fn add_disk_stack(a: &mut Allocated, cfg: &Config, name: &str, bytes: u64) {
    let layer = name
        .strip_prefix("blk.")
        .and_then(|r| r.split('.').next())
        .and_then(|l| l.parse().ok())
        .unwrap_or(0);
    a.add_disk(layer, bytes, cfg.n_expert);
}

/// Bytes of an f32 copy of a tensor.
pub(crate) fn f32_bytes(t: &TensorInfo) -> u64 {
    t.elements() * 4
}

/// What the model will hold once loaded, from the tensor tables of its
/// files. The same numbers [`Weights::allocated`] counts after loading
/// (a test checks that they agree).
///
/// [`Weights::allocated`]: crate::weights::Weights::allocated
pub fn predict(cfg: &Config, shards: &[Shard], placement: &Placement) -> Allocated {
    let mut a = Allocated::default();
    let mut tied = true;
    let mut embd = None;
    for t in shards.iter().flat_map(|s| &s.gguf.tensors) {
        let Some(role) = role(cfg, &t.name) else {
            continue;
        };
        let place = placement.of(&t.name);
        match role {
            Role::Matrix if placement.is_disk(&t.name) => {
                add_disk_stack(&mut a, cfg, &t.name, t.size);
            }
            Role::Matrix if split_of(placement, &t.name) => {
                // some experts resident, some cold, some on GPUs: the stack's
                // bytes split per expert (see `Loader::experts_split` and
                // `Loader::experts_gpu`)
                let layer = layer_of(&t.name);
                let n_cold = cold_of(placement, &t.name).map_or(0, |s| s.len());
                let per_expert = t.size / cfg.n_expert.max(1) as u64;
                let mut n_gpu = 0;
                for (_, p) in gpu_of(placement, &t.name)
                    .into_iter()
                    .flatten()
                    .filter(|(e, _)| **e < cfg.n_expert)
                {
                    a.add_weights(*p, per_expert);
                    n_gpu += 1;
                }
                a.add_weights(
                    place,
                    per_expert * (cfg.n_expert - n_cold.min(cfg.n_expert) - n_gpu) as u64,
                );
                a.add_cold(layer, per_expert, n_cold.min(cfg.n_expert));
            }
            Role::Matrix => a.add_weights(place, loaded_bytes(t)),
            Role::Norm => a.add_weights(place, f32_bytes(t)),
            Role::Router => {
                // only the CPU's one-job experts keep a plain host copy
                a.add_weights(place, f32_bytes(t));
                if place == Place::Cpu {
                    a.add_weights(Place::Cpu, f32_bytes(t));
                }
            }
            Role::HostTable => a.add_weights(Place::Cpu, f32_bytes(t)),
            Role::FileTable => a.add_table_disk(t.size),
        }
        match t.name.as_str() {
            "output.weight" => tied = false,
            "token_embd.weight" => embd = Some(t),
            _ => {}
        }
    }
    // A tied model projects with the embedding matrix. candle turns a float
    // one into an f32 tensor for that, held besides the embeddings. A
    // quantized one is shared, or read a second time where the output head is
    // on another place than the embeddings.
    let out = placement.of(if cfg.arch == Arch::Qwen4Exp {
        "output_hc_norm.weight"
    } else {
        "output_norm.weight"
    });
    if let Some(t) = embd.filter(|_| tied) {
        // IQ4_NL is loaded as F16, so it is a float matrix too
        let float = [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::BF16,
            GgmlType::IQ4_NL,
        ];
        if float.contains(&t.ty) {
            a.add_weights(out, f32_bytes(t));
        } else if out != placement.of("token_embd.weight") {
            a.add_weights(out, t.size);
        }
    }
    // what the layers' blocks would declare, as the loader finds when it
    // builds them (a test checks the two agree)
    let state = predict_state(cfg, placement);
    a.kv_per_token = state.kv_per_token;
    a.sliding_per_token = state.sliding_per_token;
    a.recurrent_per_seq = state.recurrent_per_seq;
    a
}

/// Bytes a matrix takes once loaded: its size in the file, except an IQ4_NL
/// embedding matrix, which the loader turns into F16.
fn loaded_bytes(t: &TensorInfo) -> u64 {
    if t.name == "token_embd.weight" && t.ty == GgmlType::IQ4_NL {
        2 * t.elements()
    } else {
        t.size
    }
}

/// Count what the layers keep between steps, from what their blocks declare
/// (`needs[layer]`): the keys and values of layers with a
/// [`StateNeed::Kv`] go in [`Allocated::kv_per_token`], the buffers of
/// [`StateNeed::Recurrent`] in [`Allocated::recurrent_per_seq`], each on the
/// layer's home. A layer without such a need holds nothing. The loader
/// ([`Weights::allocated`]) and [`predict`] both call this.
///
/// [`Weights::allocated`]: crate::weights::Weights::allocated
pub(crate) fn add_state(a: &mut Allocated, placement: &Placement, needs: &[Vec<StateNeed>]) {
    for (il, layer) in needs.iter().enumerate() {
        let home = placement.home(il);
        for need in layer {
            match need {
                StateNeed::None => {}
                StateNeed::Kv {
                    n_kv_head,
                    head_dim,
                    aux_width,
                } => {
                    let elem = match home {
                        Place::Cpu => 4,
                        Place::Cuda(_) => 2,
                    };
                    let bytes =
                        (2 * *n_kv_head as u64 * *head_dim as u64 + *aux_width as u64) * elem;
                    *a.kv_per_token.entry(home).or_insert(0) += bytes;
                }
                StateNeed::Recurrent { buffers } => {
                    let bytes: u64 = buffers.iter().map(|b| b.bytes()).sum();
                    if bytes > 0 {
                        *a.recurrent_per_seq.entry(home).or_insert(0) += bytes;
                    }
                }
            }
        }
    }
}

/// Fill in [`Allocated::sliding_per_token`], after [`add_state`].
pub(crate) fn add_sliding(
    a: &mut Allocated,
    cfg: &Config,
    placement: &Placement,
    needs: &[Vec<StateNeed>],
) {
    let sliding: Vec<Vec<StateNeed>> = needs
        .iter()
        .enumerate()
        .map(|(il, n)| {
            if cfg.is_sliding(il) {
                n.clone()
            } else {
                Vec::new()
            }
        })
        .collect();
    let mut only = Allocated::default();
    add_state(&mut only, placement, &sliding);
    a.sliding_per_token = only.kv_per_token;
}

/// The positions the sliding layers of `cfg` get in a pool of `tokens`
/// positions, serving `max_batch` requests of at most `n_ctx` tokens at a time
/// in steps of at most `chunk` prompt tokens (see [`crate::kv`]). It has a
/// share for each of those requests, and for as many conversations as the
/// pool holds whole contexts if that is more, so that retained ones are not
/// given up while the pool has room. The pool's own size for a model without
/// sliding layers. The engine and the worker's memory report both ask this.
pub fn sliding_pool_tokens(
    cfg: &Config,
    tokens: u64,
    n_ctx: u64,
    chunk: usize,
    max_batch: usize,
) -> u64 {
    let contexts = usize::try_from(tokens.div_ceil(n_ctx.max(1))).unwrap_or(usize::MAX);
    let seqs = max_batch.max(contexts);
    let block = BLOCK_SIZE as u64;
    let n_blocks = tokens.div_ceil(block) as usize;
    let blocks = match cfg.sliding_window {
        Some(window) if (0..cfg.n_layer).any(|il| cfg.is_sliding(il)) => {
            let n_ctx = n_ctx as usize;
            sliding_pool_blocks(window, BLOCK_SIZE, n_blocks, n_ctx, chunk, seqs)
        }
        _ => n_blocks,
    };
    blocks as u64 * block
}

/// Bytes of KV cache per token on each place: keys and values of every
/// layer that keeps them and is homed there, in the cache's storage type:
/// f16 on a GPU, f32 on the CPU (see [`crate::kv::storage_dtype`]).
pub fn kv_per_token(cfg: &Config, placement: &Placement) -> BTreeMap<Place, u64> {
    predict_state(cfg, placement).kv_per_token
}

/// The state part of [`predict`] alone.
fn predict_state(cfg: &Config, placement: &Placement) -> Allocated {
    let needs: Vec<Vec<StateNeed>> = (0..cfg.n_layer)
        .map(|il| crate::weights::declared_state(cfg, il))
        .collect();
    let mut a = Allocated::default();
    add_state(&mut a, placement, &needs);
    add_sliding(&mut a, cfg, placement, &needs);
    a
}

/// A rough estimate of the temporary memory one forward pass needs on a
/// device that runs layers, besides weights and KV cache. **An estimate, not
/// a promise**: candle allocates each intermediate result as it goes and
/// frees it soon after, so the real peak depends on the allocator.
///
/// The biggest parts, for a run of `n = min(chunk, n_ctx)` tokens over a
/// context of `n_ctx` (`chunk` is the prefill chunk):
/// - [`plain_attention_bytes`], which stops growing with the context but for
///   the keys and masks; `qwen4exp` instead holds [`qsa_scratch_bytes`], which
///   stops growing with the context, and a model whose prefill goes to the
///   flash-attention kernel holds [`kernel_attention_bytes`], which has no
///   score matrix;
/// - the feed-forward's gate and up products and their product, three f32
///   `(n, width)` where the width is taken as the larger of four times the
///   embedding width and the expert width (the dense width is not in
///   [`Config`]);
/// - the query, key, value and attention output, four f32 `(n, q_dim)`.
///
/// On a GPU, candle's fused expert kernel also holds a few buffers of its
/// own for a run of tokens (its F16 copy of the input and f32 outputs, about
/// `n * n_expert_used * width` values); the `ffn` term, which takes the
/// larger of the two widths, is meant to cover them.
///
/// `flash_gpu`: every GPU that runs layers takes the flash-attention kernels
/// ([`crate::gpu::Gpu::flash_attention`]).
pub fn scratch_bytes(cfg: &Config, n_ctx: u64, chunk: usize, flash_gpu: bool) -> u64 {
    let n = (chunk as u64).min(n_ctx.max(1));
    let scores = match cfg.arch {
        Arch::Qwen4Exp => qsa_scratch_bytes(cfg, n_ctx, chunk),
        _ if on_kernel(cfg, flash_gpu, false) => kernel_attention_bytes(cfg, n_ctx, n),
        _ => plain_attention_bytes(cfg, n_ctx, n),
    };
    let ff = (4 * cfg.n_embd).max(cfg.n_ff_exp) as u64;
    let ffn = 3 * n * ff * 4;
    let attn = 4 * n * cfg.n_head as u64 * widest(cfg).1 * 4;
    scores + ffn + attn
}

/// Whether the kernel takes every layer's prefill, or (`any`) some layer's.
fn on_kernel(cfg: &Config, flash_gpu: bool, any: bool) -> bool {
    let takes = |(n_kv, dim)| prefill_on_kernel(flash_gpu, cfg.n_head, n_kv, dim);
    let mut shapes = cfg.kv_shapes().into_iter();
    if any {
        shapes.any(takes)
    } else {
        shapes.all(takes)
    }
}

/// The most values of one key (KV heads times head width) and the widest
/// head of any layer: layers run one after the other, so the widest counts.
fn widest(cfg: &Config) -> (u64, u64) {
    cfg.kv_shapes()
        .into_iter()
        .fold((0, 0), |(kv, d), (n, dim)| {
            (kv.max((n * dim) as u64), d.max(dim as u64))
        })
}

/// candle's own scores of `n` queries over `keys`: f32, twice, the queries in
/// pieces within [`QSA_SCORE_BYTES`] ([`PIECE_ROWS`] at least).
fn score_bytes(cfg: &Config, keys: u64, n: u64) -> u64 {
    let row = cfg.n_head as u64 * keys * 4;
    2 * (n * row).min((PIECE_ROWS as u64 * row).max(QSA_SCORE_BYTES as u64))
}

/// What candle's own attention holds for a prefill piece of `n` tokens: the
/// step's masks, and the gathered keys and scores of the layer that takes the
/// most. A full layer reads `n_ctx` keys, a sliding one its window, up to a
/// block before it, and the piece.
fn plain_attention_bytes(cfg: &Config, n_ctx: u64, n: u64) -> u64 {
    let window = cfg.sliding_window.map_or(0, |w| (w + BLOCK_SIZE) as u64);
    let (mut masks, mut layer) = (0, 0);
    for sliding in [false, true] {
        let kv_values = (0..cfg.n_layer)
            .filter(|&il| cfg.is_sliding(il) == sliding)
            .map(|il| (cfg.n_head_kv_of(il) * cfg.head_dim_of(il)) as u64)
            .max();
        let Some(kv_values) = kv_values else {
            continue;
        };
        let keys = if sliding {
            n_ctx.min(window + n)
        } else {
            n_ctx
        };
        masks += n * keys * 4;
        let gathered = 12 * kv_values * keys.max(1).next_multiple_of(KV_PAD);
        layer = layer.max(gathered + score_bytes(cfg, keys, n));
    }
    masks + layer
}

/// The additive masks of a prefill piece of `n` tokens, `(n, n_ctx)` f32,
/// one for each kind of layer.
fn mask_bytes(cfg: &Config, n_ctx: u64, n: u64) -> u64 {
    let masks = 1 + u64::from(cfg.sliding_window.is_some());
    masks * n * n_ctx * 4
}

/// The keys and values one layer gathers: f32 copies, and f16 ones while they
/// are made.
fn gathered_bytes(cfg: &Config, n_ctx: u64) -> u64 {
    12 * widest(cfg).0 * n_ctx.max(1).next_multiple_of(KV_PAD)
}

/// What one layer's attention allocates for a prefill piece of up to `n`
/// tokens in a model that runs on the flash-attention kernel:
/// - the additive mask `(n, n_ctx)`, f32, which the step's tables hold even
///   though the kernel makes its own (two with a sliding window);
/// - the gathered keys and values: f32 copies and, while they are made from
///   the pool's f16 in several runs, f16 ones (`12 * n_kv * keys * dim`;
///   more than the kernel's own f16 copies beside the f32 ones);
/// - the kernel's f16 mask and per-tile key counts (its output is in the
///   `attn` term of [`scratch_bytes`]).
///
/// A piece shorter than [`PREFILL_ATTN_MIN_TOKENS`] takes candle's scores
/// instead, and which comes is known only at run time: the larger counts.
/// A Qwen 3 MoE model also has the owned decode path's attention buffers,
/// which are kept, sized by that path's longest context and not by `n_ctx`.
fn kernel_attention_bytes(cfg: &Config, n_ctx: u64, n: u64) -> u64 {
    let (kv_values, dim) = widest(cfg);
    let pad = n_ctx.max(1).next_multiple_of(KV_PAD);
    let gathered = gathered_bytes(cfg, n_ctx);
    let mask = |n: u64| mask_bytes(cfg, n_ctx, n);
    let kernel = if n >= PREFILL_ATTN_MIN_TOKENS as u64 {
        mask(n) + gathered + n.next_multiple_of(8) * pad * 2 + n.div_ceil(8) * 4
    } else {
        0
    };
    let short = n.min(PREFILL_ATTN_MIN_TOKENS as u64 - 1);
    let candle = mask(short) + gathered + score_bytes(cfg, n_ctx, short);
    let owned = if cfg.arch == Arch::Qwen3Moe {
        let keys = (owned_max_keys(None) as u64).next_multiple_of(KV_PAD);
        // k and v in f16, and the partial results of up to 512 blocks
        4 * kv_values * keys + cfg.n_head as u64 * (keys / 64).max(2) * (dim + 2) * 4
    } else {
        0
    };
    kernel.max(candle) + owned
}

/// The temporary memory of the batched decode attention on the kernel: one
/// new token for each of up to `seqs` sequences, over a pool of `tokens`
/// positions. 0 for a model that doesn't take it (candle's scores for a row
/// per sequence are within [`scratch_bytes`]'s).
///
/// A group of sequences is padded to its longest, which is at most twice its
/// shortest: its keys are at most `seqs * n_ctx`, and at most twice the pool.
pub fn decode_scratch_bytes(
    cfg: &Config,
    n_ctx: u64,
    tokens: u64,
    seqs: u64,
    flash_gpu: bool,
) -> u64 {
    if cfg.arch == Arch::Qwen4Exp || !on_kernel(cfg, flash_gpu, true) {
        return 0;
    }
    let n_head = cfg.n_head as u64;
    let (kv_values, dim) = widest(cfg);
    let keys = seqs
        .saturating_mul(n_ctx.max(1).next_multiple_of(KV_PAD))
        .min(tokens.saturating_mul(2).saturating_add(seqs * KV_PAD));
    // per key: k and v in f16, the f16 mask, the gather index and two masks
    let per_key = 4 * kv_values + 2 + 3 * 4;
    // per sequence: the partial results of up to 32 blocks, and the output
    let per_seq = n_head * 32 * (dim + 2) * 4 + n_head * dim * 4;
    keys.saturating_mul(per_key)
        .saturating_add(seqs.saturating_mul(per_seq))
}

/// The temporary memory of one QSA layer's prefill (layers run one after the
/// other, so this is all of them):
/// - while the indexer keeps every block (`dense` keys), dense attention:
///   four copies of the f32 scores `(n_head, queries, keys)`;
/// - past it, the larger of the flash-attention kernel's gather
///   ([`QSA_GATHER_BYTES`]) and candle's attention over the picked keys (four
///   copies of [`QSA_SCORE_BYTES`], and the f32 keys and values of a group);
/// - and the indexer's scores, three copies of [`QSA_SCORE_BYTES`] at most.
///
/// Only the first depends on the context, up to `dense` keys.
pub fn qsa_scratch_bytes(cfg: &Config, n_ctx: u64, chunk: usize) -> u64 {
    let Some(q) = &cfg.qwen4 else {
        return 0;
    };
    let ratio = q.compress_ratios.iter().copied().find(|&r| r > 0);
    let Some(ratio) = ratio else {
        return 0;
    };
    let dense = qsa_dense_keys(ratio, q.indexer.top_k) as u64;
    let queries = (chunk as u64).min(n_ctx.max(1)).min(QSA_ATTN_ROWS as u64);
    let heads = cfg.n_head as u64;
    let score = QSA_SCORE_BYTES as u64;
    let attention = if n_ctx <= dense {
        4 * heads * queries * n_ctx * 4
    } else {
        // a group of candle's reads at most UNION_WIDTHS selections; K and V
        let keys = UNION_WIDTHS as u64 * dense;
        let kv = 2 * keys * (cfg.n_head_kv * cfg.head_dim) as u64 * 4;
        (QSA_GATHER_BYTES as u64).max(4 * score + kv)
    };
    let indexer_scores = queries * q.indexer.n_head as u64 * (n_ctx / ratio as u64) * 4;
    let indexer = if n_ctx <= dense {
        3 * indexer_scores.min(score)
    } else {
        3 * score
    };
    attention + indexer
}

/// The host memory a step needs to read the experts it selects from disk, on
/// top of [`scratch_bytes`]. A step of `n = min(chunk, n_ctx)` rows
/// selects at most `min(n_expert, n * n_expert_used)` distinct experts in a
/// layer; each is read and cut into row chunks (a copy of its bytes), and the
/// raw read buffers of the experts in flight add up to at most as much
/// again, so this counts twice the bytes of the selected experts. 0 when no
/// expert is on disk. An upper bound for one layer: the chunks are dropped
/// when the layer is done.
pub fn disk_scratch_bytes(cfg: &Config, a: &Allocated, n_ctx: u64, chunk: usize) -> u64 {
    let n = (chunk as u64).min(n_ctx.max(1));
    let selected = (cfg.n_expert as u64).min(n * cfg.n_expert_used as u64);
    2 * selected * a.disk_expert_bytes()
}

/// The host RAM the hot-expert cache can take: its budget, but no more than
/// the experts that live on disk (nothing else is cached). Counted in the
/// host row next to [`disk_scratch_bytes`], by the dry run and the load alike.
pub fn expert_cache_bytes(a: &Allocated, budget: u64) -> u64 {
    budget.min(a.disk)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recurrent::StateBuf;

    fn kv(heads: usize, dim: usize) -> StateNeed {
        StateNeed::Kv {
            n_kv_head: heads,
            head_dim: dim,
            aux_width: 0,
        }
    }

    fn recurrent(elems: usize) -> StateNeed {
        StateNeed::Recurrent {
            buffers: vec![StateBuf::f32("s", elems), StateBuf::f32("c", 1)],
        }
    }

    #[test]
    fn only_layers_that_declare_kv_count_kv_and_state_counts_per_sequence() {
        let mut p = Placement::single(Place::Cpu);
        p.layer_home = vec![Place::Cuda(0), Place::Cuda(0), Place::Cpu, Place::Cuda(1)];
        // a hybrid: attention, recurrent, recurrent, attention + recurrent
        let needs = vec![
            vec![kv(2, 8)],
            vec![recurrent(10)],
            vec![StateNeed::None, recurrent(20)],
            vec![kv(2, 8), recurrent(30)],
        ];
        let mut a = Allocated::default();
        add_state(&mut a, &p, &needs);
        // keys and values: 2 (k, v) * 2 heads * 8 dim * 2 bytes on a GPU
        assert_eq!(a.kv_per_token.get(&Place::Cuda(0)), Some(&64));
        assert_eq!(a.kv_per_token.get(&Place::Cuda(1)), Some(&64));
        // the recurrent layers 1 and 2 hold no KV, on the CPU nothing at all
        assert_eq!(a.kv_per_token.get(&Place::Cpu), None);
        // 4 bytes per element, each buffer and its counter
        assert_eq!(a.recurrent_per_seq.get(&Place::Cuda(0)), Some(&44));
        assert_eq!(a.recurrent_per_seq.get(&Place::Cpu), Some(&84));
        assert_eq!(a.recurrent_per_seq.get(&Place::Cuda(1)), Some(&124));
        // each sequence holds a state on its layers' places, and up to four
        // snapshots of all of it on the host
        let pool = a.recurrent_pool_bytes(3);
        assert_eq!(pool.get(&Place::Cuda(0)), Some(&(3 * 44)));
        assert_eq!(pool.get(&Place::Cuda(1)), Some(&(3 * 124)));
        assert_eq!(
            pool.get(&Place::Cpu),
            Some(&(3 * 84 + 4 * 3 * (44 + 84 + 124)))
        );
        // all on a GPU: the host still has the snapshots
        a.recurrent_per_seq.retain(|p, _| *p == Place::Cuda(0));
        a.kv_per_token.clear();
        assert_eq!(a.places(), [Place::Cpu, Place::Cuda(0)]);
        assert_eq!(
            a.recurrent_pool_bytes(3).get(&Place::Cpu),
            Some(&(4 * 3 * 44))
        );
    }

    /// The tiny Qwen 4's file at Qwen4-35B-A3B's sizes: past the lengths the
    /// indexer keeps whole, the estimate does not move with the context.
    #[test]
    fn qsa_scratch_does_not_grow_with_the_context() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/goldens/tiny-qwen4.gguf"
        );
        let g = aie_gguf::Gguf::open(std::path::Path::new(path)).unwrap();
        let mut cfg = Config::from_gguf(&g).unwrap();
        (cfg.n_embd, cfg.n_head, cfg.n_head_kv, cfg.head_dim) = (2048, 16, 2, 256);
        let q = cfg.qwen4.as_mut().unwrap();
        (q.indexer.n_head, q.indexer.head_dim, q.indexer.top_k) = (4, 128, 2048);
        let at = |n_ctx| scratch_bytes(&cfg, n_ctx, 1024, true);
        assert_eq!(at(28_000), at(100_000));
        assert_eq!(at(28_000), at(262_144));
        let qsa = qsa_scratch_bytes(&cfg, 262_144, 1024);
        assert!(qsa <= 512 << 20, "{qsa}");
        // and it is less while the context is short
        assert!(qsa_scratch_bytes(&cfg, 512, 1024) < qsa);
    }

    /// Qwen3-30B-A3B's sizes on a V100: the kernel builds no score matrix.
    #[test]
    fn a_model_on_the_attention_kernel_has_no_score_matrix() {
        let cfg = Config {
            arch: Arch::Qwen3Moe,
            n_embd: 2048,
            n_head: 32,
            n_head_kv: 4,
            head_dim: 128,
            n_ff_exp: 768,
            ..plain_config()
        };
        let (n_ctx, n) = (32_768, 1024);
        let attention = kernel_attention_bytes(&cfg, n_ctx, n);
        assert!(attention < 768 << 20, "{attention}");
        let all = scratch_bytes(&cfg, n_ctx, 1024, true);
        assert!(all < 1 << 30, "{all}");
        // never less than a piece too short for the kernel takes
        assert!(attention > score_bytes(&cfg, n_ctx, 31));
        // a GPU without the kernel, or the CPU: candle's attention
        let plain = scratch_bytes(&cfg, n_ctx, 1024, false);
        assert_eq!(
            plain + attention,
            all + plain_attention_bytes(&cfg, n_ctx, n)
        );
        assert_eq!(decode_scratch_bytes(&cfg, n_ctx, n_ctx, 1, false), 0);
        // batched decode grows with the sequences, not past twice the pool
        let decode = |seqs| decode_scratch_bytes(&cfg, n_ctx, 4 * n_ctx, seqs, true);
        assert!(decode(1) < decode(4));
        assert!(decode(32) < 9 * decode(1));
    }

    /// Gemma 4 12B's shapes: full layers have 1 KV head of 512 and read the
    /// context, sliding ones 8 of 256 and read their window.
    #[test]
    fn a_sliding_model_counts_each_kind_of_layer_with_its_own_keys() {
        let mut cfg = plain_config();
        cfg.n_head = 16;
        cfg.n_head_kv_layers = (0..cfg.n_layer).map(|il| [8, 1][il % 2]).collect();
        cfg.swa_layers = (0..cfg.n_layer).map(|il| il % 2 == 0).collect();
        cfg.sliding_window = Some(1024);
        (cfg.head_dim, cfg.head_dim_swa) = (512, 256);
        assert!(!on_kernel(&cfg, true, true));
        let n_ctx = 131_072;
        let window = 1024 + BLOCK_SIZE as u64 + 1024;
        let masks = 1024 * (n_ctx + window) * 4;
        // the full layers take the most: 8 MiB a row of scores, 8 rows
        let full = 12 * 512 * n_ctx + 2 * (64 << 20);
        assert_eq!(plain_attention_bytes(&cfg, n_ctx, 1024), masks + full);
    }

    /// Llama 3.2 3B's and Qwen3-0.6B's heads are not a multiple of 8 per kv
    /// head: candle's path, on any device.
    #[test]
    fn a_model_on_the_plain_path_has_a_bounded_score_matrix() {
        for (n_head, n_head_kv) in [(24, 8), (16, 8)] {
            let cfg = Config {
                n_embd: 1024,
                n_head,
                n_head_kv,
                head_dim: 128,
                ..plain_config()
            };
            let attention =
                1024 * 32_768 * 4 + 12 * (n_head_kv * 128) as u64 * 32_768 + 2 * (64 << 20);
            let want = attention + 3 * 1024 * 4096 * 4 + 4 * 1024 * (n_head * 128) as u64 * 4;
            for flash_gpu in [false, true] {
                assert_eq!(scratch_bytes(&cfg, 32_768, 1024, flash_gpu), want);
                assert_eq!(decode_scratch_bytes(&cfg, 32_768, 32_768, 4, flash_gpu), 0);
            }
        }
    }

    fn plain_config() -> Config {
        Config {
            arch: Arch::Qwen3,
            n_layer: 3,
            n_embd: 16,
            n_head: 4,
            n_head_kv: 2,
            head_dim: 8,
            head_dim_swa: 8,
            n_head_kv_layers: Vec::new(),
            rms_eps: 1e-6,
            act: crate::config::Activation::Silu,
            rope_interleaved: false,
            rope_base: 10000.0,
            rope_scale: 1.0,
            rope_base_swa: 10000.0,
            rope_scale_swa: 1.0,
            sliding_window: None,
            swa_layers: Vec::new(),
            rope_layers: Vec::new(),
            attn_scale: 1.0,
            embed_scale: None,
            embed_norm: false,
            logit_softcap: None,
            logit_scale: None,
            post_norm_eps: None,
            n_expert: 0,
            n_expert_used: 0,
            n_ff_exp: 0,
            dense_lead: 0,
            n_ff_shexp: 0,
            n_embd_per_layer: 0,
            n_kv_shared: 0,
            qwen4: None,
        }
    }

    #[test]
    fn kv_per_token_of_an_all_attention_model_is_unchanged() {
        let cfg = plain_config();
        let mut p = Placement::single(Place::Cpu);
        p.layer_home = vec![Place::Cpu, Place::Cuda(0), Place::Cuda(0)];
        let m = kv_per_token(&cfg, &p);
        assert_eq!(m.get(&Place::Cpu), Some(&(2 * 2 * 8 * 4)));
        assert_eq!(m.get(&Place::Cuda(0)), Some(&(2 * 2 * 2 * 8 * 2)));
    }
}
