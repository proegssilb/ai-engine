//! A GGUF inference engine on candle, in safe Rust. It runs on the CPU, and
//! with the `cuda` feature on NVIDIA GPUs; models can be split over several
//! GGUF files and placed per tensor on several places ([`Placement`]): a
//! whole model on one GPU, or layers split across several.
//!
//! It implements [`aie_backend::Model`] and [`aie_backend::Session`] for
//! these architectures: `qwen3`, `qwen3moe`, `qwen4exp`, `llama`, `gemma3`,
//! `gemma4` (the dense 12B and 31B, the 26B-A4B mixture of experts and the
//! E2B/E4B per-layer-embedding models), `muse-glimmer` and `flint`.
//!
//! # Whose model code runs
//!
//! There are two sets of model code. **By default our own code runs**
//! ([`ModelCode::Own`], the modules here; every choice of math follows
//! llama.cpp's graph, so the same file gives the same text in both engines).
//! It keeps the KV cache in blocks of a pool, so it can roll a conversation
//! back to any length for every architecture, and it is the code that will
//! serve several conversations at once. The upstream code of
//! `candle-transformers` ([`ModelCode::Upstream`]) is the escape hatch: a
//! caller can pick it with [`LoadOptions::model_code`] where it works (one
//! file, one device). The speed of our own code against upstream is to be
//! measured on the target machine (the aim is to be within about 10%).
//!
//! | architecture | default | why |
//! |---|---|---|
//! | any, in several files or on several devices | our own | upstream takes one file and one device |
//! | `qwen3` | our own | block KV cache with rollback; `quantized_qwen3` stays selectable |
//! | `llama` | our own | block KV cache with rollback; `quantized_llama` stays selectable, but it ignores `rope_freqs.weight` (Llama 3.1 and later) |
//! | `gemma3` | our own | upstream's `quantized_gemma3` uses SiLU in the feed-forward block where Gemma 3 uses GELU; still unfixed on candle main as of 2026-12-13 |
//! | `gemma4` | our own | upstream has no Gemma 4 |
//! | `muse-glimmer` | our own | upstream has no Muse-Glimmer |
//! | `flint` | our own | upstream has no Flint |
//! | `qwen3moe` | our own on the CPU (one-job expert chunks, `moe.rs`), upstream (`quantized_qwen3_moe`) on one CUDA device | upstream's fused expert kernel exists on CUDA only; forcing upstream on the CPU is an error. Our own code on a CUDA layer runs the same fused expert kernel (`moe_gemm_gguf`, via `fused.rs`, with `aie-kernels` routing) |
//!
//! Upstream models can only use **one device and one file**. A model in
//! several GGUF files, or with its layers placed on several devices, always
//! runs on our own code (forcing [`ModelCode::Upstream`] for one is an
//! error).
//!
//! The two differ in how sessions reuse work. Our own code can roll its KV
//! cache back to any length (whole blocks past the kept start go back to the
//! pool), so a new prompt reuses the longest start it
//! shares with the old one. Upstream models can only drop the whole cache, so
//! a prompt reuses the cache only when it starts with *all* the cached tokens
//! (a conversation going on); any other prompt is run from scratch.
//!
//! ```no_run
//! # use aie_backend::{Model as _, Sampling, Session as _};
//! let model = aie_candle::Model::load(
//!     std::path::Path::new("model.gguf"),
//!     &aie_candle::LoadOptions::default(),
//! )?;
//! let mut session = model.new_session(4096);
//! let prompt = model.tokenize("The capital of France is", true)?;
//! let out = session.generate(&prompt, 32, &Sampling::greedy(), &mut |_| true)?;
//! # Ok::<(), aie_backend::Error>(())
//! ```

#![forbid(unsafe_code)]

mod accounting;
pub mod audio;
mod batch;
mod blocks;
mod cache;
mod config;
mod embed;
mod fused;
pub mod gpu;
mod images;
mod kv;
mod moe;
mod nudge;
mod ops;
mod q8;
#[doc(hidden)]
pub use blocks::qsa::set_qsa_prefill_test;
#[doc(hidden)]
pub use ops::set_decode_reference;
mod owned_steps;
mod owned_util;
mod placement;
mod reader;
mod recurrent;
mod sampler;
#[doc(hidden)]
pub mod scratch;
mod support;
mod testhooks;
#[doc(hidden)]
pub use testhooks::{StateBits, capture_layers, captured_layers, ggml, set_ggml_rounding};
mod upstream;
pub mod usage;
pub mod vision;
mod weights;

use aie_backend::{EmbedSpan, Error, Generation, Result, Sampling, Stop, Token};
use aie_tokenizer::Tokenizer;
use candle_core::Device;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

pub use accounting::{
    Allocated, decode_scratch_bytes, disk_scratch_bytes, expert_cache_bytes, kv_per_token, predict,
    scratch_bytes, sliding_pool_tokens,
};
pub use batch::{
    BatchOptions, Batcher, DEFAULT_REPLY_SHARE, DEFAULT_SHARED_CHUNK, MAX_REPLY_SHARE,
    check_reply_share, max_retained, max_state_seqs,
};
pub use cache::CacheStats;
pub use config::{Arch, Config, ExpertGating, IndexerConfig, PleConfig, Qwen4Config, SsmConfig};
pub use placement::{Devices, Place, Placement};
pub use sampler::Sampler;
pub use support::{gpu_support, loadable, support};
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use weights::{
    owned_decode_steps, owned_graph_memory, owned_graph_replays, set_owned_decode, set_owned_graphs,
};
/// No GPU, no graphs.
#[cfg(not(feature = "cuda"))]
pub fn owned_graph_memory() -> u64 {
    0
}

/// The default of [`LoadOptions::prefill_chunk_tokens`]: the longest run of
/// prompt tokens given to our own model code in one forward pass. A longer
/// prompt is cut into pieces of this size; the result is the same up to
/// rounding. (Upstream models get the whole prompt in one call.)
pub const DEFAULT_PREFILL_CHUNK: usize = 1024;

/// The smallest prefill chunk that can be configured.
pub const MIN_PREFILL_CHUNK: usize = 64;

/// The largest prefill chunk that can be configured.
pub const MAX_PREFILL_CHUNK: usize = 8192;

/// `n` if it can be a prefill chunk size, else why not.
pub fn check_prefill_chunk(n: usize) -> std::result::Result<usize, String> {
    if (MIN_PREFILL_CHUNK..=MAX_PREFILL_CHUNK).contains(&n) {
        Ok(n)
    } else {
        Err(format!(
            "a prefill chunk of {n} tokens is outside {MIN_PREFILL_CHUNK}..={MAX_PREFILL_CHUNK}"
        ))
    }
}

/// Every token needs its row of the embedding matrix.
fn check_vocab(tokens: usize, rows: usize) -> std::result::Result<(), String> {
    if tokens > rows {
        return Err(format!(
            "the vocabulary has {tokens} tokens but the embedding matrix {rows} rows"
        ));
    }
    Ok(())
}

/// Candle's errors as ours. Running out of GPU memory is told apart (the
/// scheduler recovers from it); candle and cudarc only give it as text.
fn err(e: impl std::fmt::Display) -> Error {
    let what = e.to_string();
    if what.contains("CUDA_ERROR_OUT_OF_MEMORY") || what.contains("out of memory") {
        Error::out_of_memory(&what)
    } else if what.contains("CUBLAS_STATUS_EXECUTION_FAILED")
        || what.contains("CUBLAS_STATUS_ALLOC_FAILED")
    {
        // What cuBLAS says when it can't get memory for its workspace. If it
        // was something else, trying again fails too, and that is limited.
        Error::out_of_memory(&format!("{what} (cuBLAS, likely for its workspace)"))
    } else {
        Error(what)
    }
}

/// Whose model code runs an architecture. See the crate docs for the
/// defaults.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelCode {
    /// The code of `candle-transformers`.
    ///
    /// Forcing it for a model in several files or on several devices is an
    /// error: upstream takes one file and one device.
    ///
    /// Forcing it for `gemma3` is allowed but gives wrong text: upstream's
    /// `quantized_gemma3` uses SiLU where Gemma 3 uses GELU. Forcing it for
    /// `qwen3moe` is an error on the CPU (upstream's kernel is CUDA only).
    Upstream,
    /// Our own code (the backup door): follows llama.cpp's graph, and can
    /// cut the KV cache back to any length.
    Own,
}

/// The model code an architecture gets when the caller doesn't say.
/// `single` is whether the model is one file on one device.
///
/// Upstream models take one file and one device, so a model in several
/// files, or placed on several devices, always gets our own code, whatever
/// the architecture.
pub fn default_model_code(arch: Arch, single: bool) -> ModelCode {
    if !single {
        return ModelCode::Own;
    }
    match arch {
        // Our own code can roll the KV cache back to any length and (next)
        // serve several sequences from one pool; upstream can do neither.
        // `ModelCode::Upstream` stays selectable as an escape hatch.
        Arch::Qwen3 => ModelCode::Own,
        // (upstream's quantized_llama also ignores the per-frequency
        // divisors of `rope_freqs.weight`, so `rope_freqs` doesn't matter)
        Arch::Llama => ModelCode::Own,
        // upstream's quantized_gemma3 has SiLU in its MLP, Gemma 3 has GELU
        // (still so on candle main, 2026-12-13)
        Arch::Gemma3 => ModelCode::Own,
        // upstream candle has no Gemma 4
        Arch::Gemma4 => ModelCode::Own,
        // Our own code on every device. On the CPU, upstream's FusedMoeGGUF /
        // moe_gemm_gguf doesn't run at all (CUDA only). On a V100 with
        // Qwen3-30B-A3B Q4_K_M (2026-12-14), upstream's model prefilled at
        // 9.5 tokens/s against 174 for ours (same fused expert kernel, ours
        // feeds it the whole prompt at once), and decoded at 64 against 72.
        // That is the "upstream lacks what we need to compete" exception.
        Arch::Qwen3Moe => ModelCode::Own,
        // upstream candle has no Qwen 4
        Arch::Qwen4Exp => ModelCode::Own,
        // upstream candle has no Muse-Glimmer
        Arch::MuseGlimmer => ModelCode::Own,
        // upstream candle has no Flint
        Arch::Flint => ModelCode::Own,
    }
}

/// How to load a model.
#[derive(Clone, Debug)]
pub struct LoadOptions {
    /// How many threads the matrix products use; `None` leaves it to rayon
    /// (one per core).
    ///
    /// Candle's own global thread pool (the "barrier pool" that runs the
    /// quantized matmuls and the MoE jobs) and its matmul thread count are
    /// fixed at process start, from `CANDLE_NUM_THREADS` / `RAYON_NUM_THREADS`
    /// in the environment. The daemon sets them; without them everything still
    /// works, only slower (the pool may not match the cores).
    pub threads: Option<usize>,
    /// Force one model code for the file's architecture; `None` takes the
    /// default ([`default_model_code`]).
    pub model_code: Option<ModelCode>,
    /// Where the whole model runs: shorthand for a [`Placement::single`] on
    /// this device, used when `placement` is `None`. On a CUDA device (build
    /// with the `cuda` feature) our own model code keeps the embeddings in
    /// RAM, where their rows are read.
    pub device: Device,
    /// Where each tensor lives and each layer runs. Overrides `device`.
    pub placement: Option<Placement>,
    /// How places become candle devices. The default makes real ones; tests
    /// pass [`Devices::all_cpu`].
    pub devices: Devices,
    /// How the experts of a Qwen 3 MoE run on the CPU (our own code only).
    pub moe: MoeMode,
    /// RAM for the hot-expert cache: recently used experts that live on disk
    /// stay in memory, up to this many bytes (0 = read every selected expert
    /// every step). It is the intent's `expert_ram_cache_bytes`.
    pub expert_ram_cache_bytes: u64,
    /// Tell the kernel to drop the page-cache pages of each expert range read
    /// from disk (`posix_fadvise(DONTNEED)`, best effort), so the hot cache
    /// is not doubled by the page cache. On by default.
    pub drop_page_cache: bool,
    /// Threads that do the disk reads for streamed experts (at least 1), so
    /// the pool's threads wait on a channel instead of in `pread`.
    pub reader_threads: usize,
    /// Steps per halving of the experts' usage counts (0 = never): see
    /// [`usage`]. The counts drive the cache's admission and the routing
    /// profile.
    pub usage_halflife: u64,
    /// Counts to start from, `[layer][expert]` (a routing profile's). A
    /// table of another shape is ignored.
    pub usage_seed: Option<Vec<Vec<f32>>>,
    /// For tests of recurrent state: give every layer of our own model code
    /// a block that keeps a little state per sequence and changes nothing
    /// else. [`predict`] does not know of it.
    #[doc(hidden)]
    pub state_probe: bool,
    /// The longest run of prompt tokens a session gives our own model code
    /// in one forward pass ([`MIN_PREFILL_CHUNK`] to [`MAX_PREFILL_CHUNK`]).
    /// A batcher has its own: [`BatchOptions::step_tokens`].
    pub prefill_chunk_tokens: usize,
    /// Sample as vLLM does, for a model that was made to be run with it
    /// (Orpheus): penalties take every token, the special and end ones too
    /// (its audio tokens are user-defined, so otherwise none of them would
    /// be), and temperature comes before top-p and min-p, not after them as
    /// in llama.cpp.
    pub sample_as_vllm: bool,
}

/// How a mixture-of-experts layer runs on the CPU. Chosen when loading,
/// because it decides how the expert weights are laid out in memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MoeMode {
    /// The experts' rows are cut into chunks and a layer step runs as two
    /// pool jobs (see `moe.rs`).
    #[default]
    OneJob,
    /// One `QMatMul` per expert matrix, run one after the other.
    PerExpert,
}

impl Default for LoadOptions {
    fn default() -> Self {
        LoadOptions {
            threads: None,
            model_code: None,
            device: Device::Cpu,
            placement: None,
            devices: Devices::new(),
            moe: MoeMode::default(),
            expert_ram_cache_bytes: 0,
            drop_page_cache: true,
            reader_threads: 2,
            usage_halflife: usage::DEFAULT_HALFLIFE,
            usage_seed: None,
            state_probe: false,
            prefill_chunk_tokens: DEFAULT_PREFILL_CHUNK,
            sample_as_vllm: false,
        }
    }
}

impl LoadOptions {
    /// The defaults with `threads` threads.
    pub fn with_threads(threads: usize) -> LoadOptions {
        LoadOptions {
            threads: Some(threads),
            ..Default::default()
        }
    }
}

/// What [`Model::routing_usage`] reports.
#[derive(Clone, Debug, PartialEq)]
pub struct RoutingUsage {
    /// `[layer][expert]`, in steps (see [`usage`]).
    pub counts: Vec<Vec<f32>>,
    /// Forward steps counted since loading (the busiest layer's).
    pub steps: u64,
    /// Steps per halving.
    pub halflife: u64,
}

enum Engine {
    Own(Box<weights::Weights>),
    /// A model with an empty cache that sessions copy.
    Upstream(Box<upstream::Upstream>),
}

/// A loaded model: weights and vocabulary, shared by all sessions.
pub struct Model {
    engine: Engine,
    cfg: Config,
    /// The device of the upstream model code (which has just one).
    device: Device,
    path: PathBuf,
    alloc: Allocated,
    tokenizer: Tokenizer,
    /// The tokens no penalty touches: those that end generation and the
    /// special ones, so a reply can end, thinking close and a call start.
    unpenalised: Arc<HashSet<Token>>,
    suppressed: Arc<Vec<Token>>,
    /// [`LoadOptions::sample_as_vllm`].
    temperature_first: bool,
    /// Our own thread pool when a thread count was asked for.
    pool: Option<rayon::ThreadPool>,
    /// [`LoadOptions::prefill_chunk_tokens`].
    prefill_chunk: usize,
    /// An embedding model ([`aie_gguf::embeds`]).
    embeds: bool,
}

impl Model {
    /// Load a GGUF file, or a split one given its first file
    /// (`NAME-00001-of-0000N.gguf`; the others must be next to it).
    pub fn load(path: &Path, opts: &LoadOptions) -> Result<Arc<Model>> {
        let prefill_chunk = check_prefill_chunk(opts.prefill_chunk_tokens).map_err(Error)?;
        let shards = aie_gguf::open_shards(path, true).map_err(err)?;
        let header = &shards[0].gguf;
        let cfg = Config::from_gguf(header).map_err(Error)?;
        let tokenizer = Tokenizer::from_gguf(header)?;
        let at = |e: &dyn std::fmt::Display| Error(format!("{}: {e}", path.display()));
        // `from_device`: the placement is just "all on `opts.device`"
        let (placement, from_device) = match &opts.placement {
            Some(p) => (p.clone(), false),
            None => {
                let place = Place::of_device(&opts.device)
                    .ok_or_else(|| at(&"this kind of device isn't supported"))?;
                opts.devices.insert(place, opts.device.clone());
                (Placement::single(place), true)
            }
        };
        let one_place = placement.single_place();
        let single = shards.len() == 1 && one_place.is_some();
        let main_device = opts.devices.get(one_place.unwrap_or(placement.home(0)));
        let main_device = main_device.map_err(|e| at(&e))?;
        let code = opts
            .model_code
            .unwrap_or_else(|| default_model_code(cfg.arch, single));
        let embeds = aie_gguf::embeds(header);
        if embeds && code == ModelCode::Upstream {
            return Err(at(&"embedding models need the engine's own model code"));
        }
        // Our own code reads embedding rows on the host: when the whole model
        // is "on a GPU", the embeddings are the one thing that stays in RAM.
        let mut placement = placement;
        if from_device && code == ModelCode::Own && matches!(placement.default, Place::Cuda(_)) {
            placement
                .by_tensor
                .insert("token_embd.weight".into(), Place::Cpu);
            // the same for qwen4exp's n-gram table (it is read from the
            // file and the loader ignores its place; this keeps the
            // placement honest)
            placement
                .by_tensor
                .insert("per_layer_token_embd.weight".into(), Place::Cpu);
        }
        let (engine, n_vocab, alloc) = match code {
            ModelCode::Own => {
                let w = weights::Weights::load(
                    &shards,
                    cfg.clone(),
                    &placement,
                    &opts.devices,
                    opts.moe,
                    weights::DiskOptions {
                        ram_cache_bytes: opts.expert_ram_cache_bytes,
                        drop_page_cache: opts.drop_page_cache,
                        reader_threads: opts.reader_threads,
                    },
                    weights::UsageOptions {
                        halflife: opts.usage_halflife,
                        seed: opts.usage_seed.as_deref(),
                    },
                    opts.state_probe,
                )
                .map_err(|e| at(&e))?;
                let n = w.n_vocab();
                let alloc = w.allocated().clone();
                (Engine::Own(Box::new(w)), n, alloc)
            }
            ModelCode::Upstream => {
                if !placement.on_disk.is_empty()
                    || !placement.cold_experts.is_empty()
                    || !placement.gpu_experts.is_empty()
                {
                    return Err(at(
                        &"experts on disk or on a GPU need the engine's own model code",
                    ));
                }
                if !single {
                    return Err(at(&format!(
                        "the upstream model code runs one file on one device, but this model is \
                         in {} file(s) and placed on {} (use ModelCode::Own)",
                        shards.len(),
                        if one_place.is_some() {
                            "one device"
                        } else {
                            "several devices"
                        },
                    )));
                }
                let m =
                    upstream::Upstream::load(cfg.arch, path, &main_device).map_err(|e| at(&e))?;
                // GGUF lists a matrix's dimensions innermost first: (width, rows)
                let n = header
                    .tensor("token_embd.weight")
                    .and_then(|t| t.dims.get(1).copied())
                    .ok_or_else(|| at(&"no token_embd.weight"))? as usize;
                // upstream does its own loading: this is the prediction
                (
                    Engine::Upstream(Box::new(m)),
                    n,
                    predict(&cfg, &shards, &placement),
                )
            }
        };
        check_vocab(tokenizer.n_vocab(), n_vocab).map_err(Error)?;
        let pool = match opts.threads {
            Some(n) => Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(n.max(1))
                    .build()
                    .map_err(err)?,
            ),
            None => None,
        };
        let unpenalised = if opts.sample_as_vllm {
            HashSet::new()
        } else {
            (0..tokenizer.n_vocab() as Token)
                .filter(|&t| tokenizer.is_eog(t) || tokenizer.is_special(t))
                .collect()
        };
        Ok(Arc::new(Model {
            unpenalised: Arc::new(unpenalised),
            suppressed: Arc::new(tokenizer.suppressed().to_vec()),
            temperature_first: opts.sample_as_vllm,
            engine,
            cfg,
            device: main_device,
            path: path.to_path_buf(),
            alloc,
            tokenizer,
            pool,
            prefill_chunk,
            embeds,
        }))
    }

    /// Whether the layers keep recurrent state per sequence (and so a
    /// sequence can only go back to a snapshot). Never for upstream's code.
    pub(crate) fn has_recurrent_state(&self) -> bool {
        match &self.engine {
            Engine::Own(w) => w.has_recurrent_state(),
            Engine::Upstream(_) => false,
        }
    }

    /// Whose model code this model runs.
    pub fn model_code(&self) -> ModelCode {
        match self.engine {
            Engine::Own(_) => ModelCode::Own,
            Engine::Upstream(_) => ModelCode::Upstream,
        }
    }

    /// What the model holds in memory, per place: weights as loaded, and the
    /// KV cache's bytes per token of context. For upstream model code this
    /// is the prediction ([`predict`]) rather than a count: upstream does
    /// its own loading.
    pub fn allocated(&self) -> &Allocated {
        &self.alloc
    }

    /// What the hot-expert cache has done (all zero when no expert is on
    /// disk, and for upstream's model code).
    pub fn expert_cache_stats(&self) -> CacheStats {
        match &self.engine {
            Engine::Own(w) => w.expert_cache_stats(),
            Engine::Upstream(_) => CacheStats::default(),
        }
    }

    /// The decaying per-expert usage counts, `[layer][expert]` (empty for
    /// models without routed experts, and for upstream's model code), with
    /// the steps counted and the halving period.
    pub fn routing_usage(&self) -> Option<RoutingUsage> {
        match &self.engine {
            Engine::Own(w) => w.routing_usage(),
            Engine::Upstream(_) => None,
        }
    }

    /// Test hook: with a `seed` other than 0, move every element of every
    /// block's input (after its norm or hyper-connection mix) by exactly one
    /// ulp, up or down as the seed says, on candle's path of our own model
    /// code. The tests of the owned decode path, which ignores this, use it
    /// to see how far rounding alone moves the reference's logits. 0 (the
    /// default) is off and changes nothing.
    #[doc(hidden)]
    pub fn set_input_nudge(&self, seed: u64) {
        if let Engine::Own(w) = &self.engine {
            w.set_input_nudge(seed);
        }
    }

    /// How many times a hidden state (or the logits) moved between places
    /// since loading; 0 unless layers run on different places. Our own
    /// model code only.
    pub fn transfers(&self) -> usize {
        match &self.engine {
            Engine::Own(w) => w.transfers(),
            Engine::Upstream(_) => 0,
        }
    }

    /// An empty session with room for `n_ctx` tokens.
    pub fn new_session(self: &Arc<Self>, n_ctx: u32) -> Session {
        Session {
            model: self.clone(),
            n_ctx,
            pool: None,
            seq: kv::SeqKv::new(),
            up: None,
            single_steps: false,
            cached: Vec::new(),
        }
    }

    /// The kind of each block of each layer, in the order they run
    /// (`"delta_net"`, `"qsa"`, `"moe_shared"`, ...). For tests and tools;
    /// empty for the upstream model code.
    #[doc(hidden)]
    pub fn layer_kinds(&self) -> Vec<Vec<&'static str>> {
        match &self.engine {
            Engine::Own(w) => w.layer_kinds(),
            Engine::Upstream(_) => Vec::new(),
        }
    }

    /// The launches of one token on the owned GPU decode path, one string
    /// per launch (`layer.sublayer kernel`), or why the model's blocks have
    /// no owned step (our own code only). Shapes, types and places are
    /// checked later, on the GPU.
    #[doc(hidden)]
    pub fn owned_decode_launches(&self) -> std::result::Result<Vec<String>, String> {
        match &self.engine {
            Engine::Own(w) => w.owned_decode_launches(),
            Engine::Upstream(_) => Err("the upstream model code has no owned path".into()),
        }
    }

    /// The place each sublayer of each layer runs on (our own code only).
    pub fn sublayer_places(&self) -> Vec<Vec<Place>> {
        match &self.engine {
            Engine::Own(w) => w.sublayer_places(),
            Engine::Upstream(_) => Vec::new(),
        }
    }

    /// A one-line summary for status pages: architecture, layer count and
    /// engine, like llama.cpp's model description.
    pub fn description(&self) -> String {
        let arch = match self.cfg.arch {
            Arch::Qwen3 => "qwen3",
            Arch::Qwen3Moe => "qwen3moe",
            Arch::Llama => "llama",
            Arch::Gemma3 => "gemma3",
            Arch::Gemma4 => "gemma4",
            Arch::Qwen4Exp => "qwen4exp",
            Arch::MuseGlimmer => "muse-glimmer",
            Arch::Flint => "flint",
        };
        format!("{arch}, {} layers, candle", self.cfg.n_layer)
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Whether `t` ends generation.
    pub fn is_eog(&self, t: Token) -> bool {
        self.tokenizer.is_eog(t)
    }

    /// Feed `tokens` to `session` after whatever it holds, and return the
    /// logits for the token after the last one (one value per vocabulary
    /// entry). For tests and tools; [`Session::generate`] is the normal way
    /// in. The tokens join the session's cache.
    pub fn forward_logits(&self, session: &mut Session, tokens: &[Token]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(Error("no tokens".into()));
        }
        if session.cached.len() + tokens.len() > session.n_ctx as usize {
            return Err(Error("the context is full".into()));
        }
        self.forward_chunks(session, tokens)
    }

    /// A pool of KV blocks for up to `n_tokens` positions in total, to be
    /// shared by the sequences of [`forward_batch_logits`](Self::forward_batch_logits).
    /// Only our own model code can batch.
    #[doc(hidden)]
    pub fn new_batch_pool(&self, n_tokens: usize) -> Result<BatchPool> {
        // room for a few sequences' recurrent state
        self.new_batch_pool_for(n_tokens, n_tokens.div_ceil(kv::BLOCK_SIZE).min(16))
    }

    /// [`new_batch_pool`](Self::new_batch_pool) with room for the recurrent
    /// state of `state_seqs` sequences (for a model that has any).
    #[doc(hidden)]
    pub fn new_batch_pool_for(&self, n_tokens: usize, state_seqs: usize) -> Result<BatchPool> {
        self.new_batch_pool_with(n_tokens, n_tokens, state_seqs)
    }

    /// [`new_batch_pool_for`](Self::new_batch_pool_for) whose sliding layers
    /// hold `sliding_tokens` positions ([`sliding_pool_tokens`]).
    pub(crate) fn new_batch_pool_with(
        &self,
        n_tokens: usize,
        sliding_tokens: usize,
        state_seqs: usize,
    ) -> Result<BatchPool> {
        let blocks = |n: usize| n.div_ceil(kv::BLOCK_SIZE);
        match &self.engine {
            Engine::Own(w) => Ok(BatchPool {
                pool: w
                    .new_pool_with(blocks(n_tokens), blocks(sliding_tokens), state_seqs)
                    .map_err(err)?,
            }),
            Engine::Upstream(_) => Err(Error("batching needs the engine's own model code".into())),
        }
    }

    /// One step for several sequences at once: each entry of `work` is a
    /// sequence, the tokens to add to it, and whether to return the logits
    /// after the last of them. See `Weights::forward_batch`. If the step fails
    /// after it started, the sequences are usable again: a model with KV caches
    /// only has them at their old lengths, one with recurrent state (qwen4exp)
    /// has them back at their snapshot or, without one, emptied (length 0),
    /// and the caller feeds the tokens after that again.
    ///
    /// Not a session API yet: a scheduler will own the pool and sequences.
    #[doc(hidden)]
    pub fn forward_batch_logits(
        &self,
        pool: &mut BatchPool,
        work: &mut [(&mut BatchSeq, &[Token], bool)],
    ) -> Result<Vec<Option<Vec<f32>>>> {
        let Engine::Own(w) = &self.engine else {
            return Err(Error("batching needs the engine's own model code".into()));
        };
        let n_vocab = self.tokenizer.n_vocab();
        let mut ids: Vec<Vec<u32>> = Vec::with_capacity(work.len());
        for (_, tokens, _) in work.iter() {
            let mut v = Vec::with_capacity(tokens.len());
            for &t in *tokens {
                match u32::try_from(t) {
                    Ok(id) if (id as usize) < n_vocab => v.push(id),
                    _ => return Err(Error(format!("token {t} is outside the vocabulary"))),
                }
            }
            ids.push(v);
        }
        let mut seq_work: Vec<weights::SeqWork> = work
            .iter_mut()
            .zip(&ids)
            .map(|((seq, _, want), ids)| weights::SeqWork {
                kv: &mut seq.0,
                tokens: ids,
                want: if *want {
                    weights::Want::Logits
                } else {
                    weights::Want::Nothing
                },
            })
            .collect();
        let mut out = self
            .run(|| w.forward_batch(&mut pool.pool, &mut seq_work, usize::MAX))
            .map_err(err)?;
        // as in `forward_chunks`: logits of padding rows are dropped
        for l in out.iter_mut().flatten() {
            if l.len() < n_vocab {
                return Err(Error(
                    "the model gave fewer logits than the vocabulary".into(),
                ));
            }
            l.truncate(n_vocab);
        }
        Ok(out)
    }

    /// Test hook for developing blocks one at a time: a pool and per-block
    /// sequences for [`BlockSession::run`]. Room for `n_ctx` positions per
    /// block. Only our own model code has blocks.
    #[doc(hidden)]
    pub fn block_session(self: &Arc<Self>, n_ctx: usize) -> Result<BlockSession> {
        let Engine::Own(w) = &self.engine else {
            return Err(Error("blocks need the engine's own model code".into()));
        };
        let n_blocks: usize = w.layer_kinds().iter().map(Vec::len).sum();
        Ok(BlockSession {
            model: self.clone(),
            pool: w
                .new_pool(
                    (n_ctx.div_ceil(kv::BLOCK_SIZE) + 1) * n_blocks.max(1),
                    // a sequence per block
                    n_blocks,
                )
                .map_err(err)?,
            seqs: std::collections::BTreeMap::new(),
        })
    }

    /// Test hook: the norm before layer `layer`'s sublayer `sub`'s block
    /// applied to `h`, `(rows, n_embd)` (the block's input in a plain
    /// residual model; a no-op where the block has no such norm).
    #[doc(hidden)]
    pub fn sublayer_pre_norm(
        &self,
        layer: usize,
        sub: usize,
        h: &candle_core::Tensor,
    ) -> Result<candle_core::Tensor> {
        let Engine::Own(w) = &self.engine else {
            return Err(Error("blocks need the engine's own model code".into()));
        };
        w.sublayer_pre_norm(layer, sub, h).map_err(err)
    }

    /// Test hook: the hyper-connection of layer `layer`'s sublayer `sub` on
    /// the residual streams `h`, `(rows, streams * n_embd)`: returns the
    /// block's input `(rows, n_embd)` and the injection weights `(rows,
    /// streams)`.
    #[doc(hidden)]
    pub fn hyper_pre(
        &self,
        layer: usize,
        sub: usize,
        h: &candle_core::Tensor,
    ) -> Result<(candle_core::Tensor, candle_core::Tensor)> {
        let Engine::Own(w) = &self.engine else {
            return Err(Error("blocks need the engine's own model code".into()));
        };
        w.run_hyper_pre(layer, sub, h).map_err(err)
    }

    /// Test hook: the streams after the block of `layer`'s sublayer `sub`
    /// added its output `y`, `(rows, n_embd)`, with `inject_w` to `h`.
    #[doc(hidden)]
    pub fn hyper_inject(
        &self,
        layer: usize,
        sub: usize,
        h: &candle_core::Tensor,
        y: &candle_core::Tensor,
        inject_w: &candle_core::Tensor,
    ) -> Result<candle_core::Tensor> {
        let Engine::Own(w) = &self.engine else {
            return Err(Error("blocks need the engine's own model code".into()));
        };
        w.run_hyper_inject(layer, sub, h, y, inject_w).map_err(err)
    }

    /// Test hook: the head mixer (the final hyper-connection) on `h`,
    /// `(rows, streams * n_embd)`, giving what the output matrix reads.
    #[doc(hidden)]
    pub fn hyper_head(&self, h: &candle_core::Tensor) -> Result<candle_core::Tensor> {
        let Engine::Own(w) = &self.engine else {
            return Err(Error("blocks need the engine's own model code".into()));
        };
        w.run_head(h).map_err(err)
    }

    /// Make the calling thread one that can free GPU memory. CUDA frees
    /// memory only on a thread with a current context, and dropping a tensor
    /// doesn't set one: the memory would stay allocated. Any call that uses
    /// the GPU sets it; waiting for the GPU is the one that needs no memory.
    pub(crate) fn use_gpus_here(&self) {
        if let Engine::Own(w) = &self.engine
            && let Err(e) = w.use_gpus_here()
        {
            eprintln!("aie-candle: the scheduler can't use the GPU: {e}");
        }
    }

    /// After a step ran out of GPU memory: free what a later step can make
    /// again (the owned decode path's graphs), and wait for the GPUs, so
    /// that memory already freed goes back to the driver's pool.
    pub(crate) fn free_for_retry(&self) {
        if let Engine::Own(w) = &self.engine
            && let Err(e) = w.free_for_retry()
        {
            eprintln!("aie-candle: could not wait for the GPU: {e}");
        }
    }

    /// The width of an image's embeddings, for a model whose attention can
    /// place images (Qwen 4 with `rope.dimension_sections`); `None` for the
    /// others, which refuse them.
    pub fn image_width(&self) -> Option<usize> {
        let q = self.cfg.qwen4.as_ref()?;
        // as llama.cpp's `use_mrope`
        let mrope = q.rope_sections[0] > 0 && q.rope_sections[1] > 0;
        (matches!(self.engine, Engine::Own(_)) && mrope).then_some(self.cfg.n_embd)
    }

    /// The width of an audio embedding, for a model that takes recordings:
    /// `Some(n_embd)` whenever the engine substitutes spans, whatever the
    /// architecture. Whether one arrives is the `mmproj` file's projector's
    /// business ([`audio`](crate::audio)); the runtime gates (the projector's
    /// width, the placeholder tokens, the batched engine) decide the rest.
    /// M-RoPE models are out until audio positions there are verified.
    pub fn audio_width(&self) -> Option<usize> {
        let mrope = self
            .cfg
            .qwen4
            .as_ref()
            .is_some_and(|q| q.rope_sections[0] > 0 && q.rope_sections[1] > 0);
        (matches!(self.engine, Engine::Own(_)) && !mrope).then_some(self.cfg.n_embd)
    }

    /// Run `f` on our thread pool, if we have one.
    fn run<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        match &self.pool {
            Some(pool) => pool.install(f),
            None => f(),
        }
    }

    /// Run `tokens` through the model, adding them to the session's cache,
    /// and return the logits after the last one. If anything fails, the
    /// session is cleared: what its cache holds is no longer known.
    fn forward_chunks(&self, session: &mut Session, tokens: &[Token]) -> Result<Vec<f32>> {
        let mut ids = Vec::with_capacity(tokens.len());
        for &t in tokens {
            match u32::try_from(t) {
                Ok(id) if (id as usize) < self.tokenizer.n_vocab() => ids.push(id),
                _ => return Err(Error(format!("token {t} is outside the vocabulary"))),
            }
        }
        let mut logits = match &self.engine {
            Engine::Own(w) => self.forward_own(w, session, &ids, tokens)?,
            Engine::Upstream(template) => self.forward_upstream(template, session, &ids, tokens)?,
        };
        // The embedding matrix may have padding rows past the vocabulary
        // (llama.cpp sizes the logits to the vocabulary): drop their logits.
        if logits.len() < self.tokenizer.n_vocab() {
            session.keep(0);
            return Err(Error(format!(
                "the model gave {} logits for a vocabulary of {}",
                logits.len(),
                self.tokenizer.n_vocab()
            )));
        }
        logits.truncate(self.tokenizer.n_vocab());
        Ok(logits)
    }

    fn forward_own(
        &self,
        w: &weights::Weights,
        session: &mut Session,
        ids: &[u32],
        tokens: &[Token],
    ) -> Result<Vec<f32>> {
        let mut logits = None;
        let max_len = session.n_ctx as usize;
        let size = self.prefill_chunk;
        for (i, chunk) in ids.chunks(size).enumerate() {
            let last = (i + 1) * size >= ids.len();
            if session.pool.is_none() {
                // the whole pool at once: a session that was given its
                // memory can't run out of it halfway through a conversation
                let n_blocks = max_len.div_ceil(kv::BLOCK_SIZE);
                let n = max_len as u64;
                let sliding = sliding_pool_tokens(&self.cfg, n, n, size, 1) as usize;
                match w.new_pool_with(n_blocks, sliding / kv::BLOCK_SIZE, 1) {
                    Ok(p) => session.pool = Some(p),
                    Err(e) => return Err(err(e)),
                }
            }
            let pool = session.pool.as_mut().expect("just made");
            let seq = &mut session.seq;
            let r = self.run(|| w.forward(pool, seq, chunk, last));
            match r {
                Ok(l) => logits = l.or(logits),
                Err(e) => {
                    session.keep(0);
                    return Err(err(e));
                }
            }
            let from = i * size;
            session
                .cached
                .extend_from_slice(&tokens[from..from + chunk.len()]);
        }
        logits.ok_or_else(|| Error("no logits".into()))
    }

    /// Upstream models take the whole run in one call (their causal masks
    /// are built for one call per run).
    fn forward_upstream(
        &self,
        template: &upstream::Upstream,
        session: &mut Session,
        ids: &[u32],
        tokens: &[Token],
    ) -> Result<Vec<f32>> {
        if session.up.is_none() {
            session.up = Some(
                template
                    .fresh(self.cfg.arch, &self.path, &self.device)
                    .map_err(err)?,
            );
        }
        // quantized_qwen3 on the CPU has two caches, one of which a
        // single-token step skips: after such a step, a run of several
        // tokens must go one at a time.
        let up = session.up.as_mut().expect("just made");
        let one_by_one =
            ids.len() > 1 && session.single_steps && !up.batch_after_single_steps(&self.device);
        session.single_steps |= ids.len() == 1;
        let r = self.run(|| {
            let mut offset = session.cached.len();
            if one_by_one {
                let mut out = Vec::new();
                for id in ids {
                    out = up.forward(&[*id], offset, &self.device)?;
                    offset += 1;
                }
                Ok(out)
            } else {
                up.forward(ids, offset, &self.device)
            }
        });
        match r {
            Ok(l) => {
                session.cached.extend_from_slice(tokens);
                Ok(l)
            }
            Err(e) => {
                session.keep(0);
                Err(err(e))
            }
        }
    }
}

impl aie_backend::Model for Model {
    fn tokenize(&self, text: &str, special: bool) -> Result<Vec<Token>> {
        self.tokenizer.tokenize(text, special)
    }

    fn piece(&self, token: Token, special: bool) -> Vec<u8> {
        self.tokenizer.piece(token, special)
    }
}

/// KV blocks shared by the sequences of a batch (see
/// [`Model::forward_batch_logits`]).
#[doc(hidden)]
pub struct BatchPool {
    pool: kv::BlockPool,
}

impl BatchPool {
    /// Give back the blocks of `seq`; it can start over.
    pub fn release(&mut self, seq: &mut BatchSeq) {
        self.pool.release(&mut seq.0);
    }

    /// How many blocks are free.
    pub(crate) fn free_blocks(&self) -> usize {
        self.pool.n_free()
    }

    /// Test hook: make the next step fail with "out of memory" after the
    /// model has done its work.
    pub(crate) fn fail_next_step(&mut self) {
        self.pool.fail_after_step = true;
    }

    /// Test hook: make the next snapshot fail.
    pub(crate) fn fail_next_snapshot(&mut self) {
        self.pool.fail_snapshot = true;
    }

    /// How long a start of `seq` a prompt with `images` may reuse, as far as
    /// images go (see `Images::reusable`).
    pub(crate) fn image_reusable(&self, seq: &BatchSeq, images: &[EmbedSpan]) -> usize {
        seq.0.images.reusable(images)
    }

    /// Make sure `seq` has blocks for `n` positions, apart from those of
    /// the sliding layers, which each step takes.
    pub(crate) fn reserve(&mut self, seq: &mut BatchSeq, n: usize) -> Result<()> {
        self.pool.reserve_full(&mut seq.0, n).map_err(err)
    }

    /// See [`kv::BlockPool::pin`].
    pub(crate) fn pin(&mut self, seq: &mut BatchSeq, at: usize) {
        self.pool.pin(&mut seq.0, at);
    }

    /// The size of the sliding layers' space in blocks and how many are
    /// free, if the model has such layers.
    #[doc(hidden)]
    pub fn sliding_blocks(&self) -> Option<(usize, usize)> {
        self.pool.sliding_blocks()
    }

    /// Roll `seq` back to its first `n` positions. Returns how many it
    /// kept: for a model with recurrent state, the length of a snapshot
    /// (or 0), which may be less than `n`; the tokens after it must be fed
    /// again.
    pub fn truncate(&mut self, seq: &mut BatchSeq, n: usize) -> usize {
        self.pool.truncate(&mut seq.0, n)
    }

    /// How many positions `truncate(seq, n)` would keep.
    pub(crate) fn reusable_len(&self, seq: &BatchSeq, n: usize) -> usize {
        self.pool.reusable_len(&seq.0, n)
    }

    /// The window of the sliding layers, if the model has any.
    pub(crate) fn window(&self) -> Option<usize> {
        self.pool.window()
    }

    /// Whether the model keeps recurrent state (see [`Model::has_recurrent_state`]).
    pub(crate) fn has_state(&self) -> bool {
        self.pool.has_state()
    }

    /// Keep a copy of the recurrent state of `seq` for `truncate` to go
    /// back to (nothing for a model without any).
    pub(crate) fn snapshot(&mut self, seq: &mut BatchSeq) -> Result<()> {
        self.pool.snapshot(&mut seq.0).map_err(err)
    }

    /// The length of the longest snapshot of `seq`, 0 without any.
    pub(crate) fn last_snapshot(&self, seq: &BatchSeq) -> usize {
        self.pool.snapshot_lens(&seq.0).last().copied().unwrap_or(0)
    }

    /// A [`snapshot`](Self::snapshot) that may fail without harm.
    /// It takes the place of the one at length `instead_of`. Whether one was
    /// taken.
    pub(crate) fn try_snapshot(&mut self, seq: &mut BatchSeq, instead_of: Option<usize>) -> bool {
        self.pool.try_snapshot(&mut seq.0, instead_of)
    }
}

/// Test hook (see [`Model::block_session`]): runs single blocks of a layer,
/// each (layer, sublayer) with its own sequence, so its KV cache, recurrent
/// state and positions continue from one [`run`](Self::run) to the next.
///
/// ```ignore
/// let mut s = model.block_session(64)?;
/// let pre = s.run(layer, sub, &prefill_in, &prefill_tokens)?; // (44, n_embd)
/// let d0 = s.run(layer, sub, &decode0_in, &[decode_tokens[0]])?; // position 44
/// ```
#[doc(hidden)]
pub struct BlockSession {
    model: Arc<Model>,
    pool: kv::BlockPool,
    seqs: std::collections::BTreeMap<(usize, usize), kv::SeqKv>,
}

impl BlockSession {
    /// Run `layer`'s sublayer `sub` block alone, exactly its `Block::forward`
    /// (not the norms, not the residual), on `x`, `(tokens.len(), n_embd)`:
    /// the block's input rows for the new `tokens` (their ids matter to PLE),
    /// at the positions after those of earlier calls for the same
    /// (layer, sublayer). Returns the block's output, f32, same shape. A
    /// block that is not written yet returns its error.
    pub fn run(
        &mut self,
        layer: usize,
        sub: usize,
        x: &candle_core::Tensor,
        tokens: &[Token],
    ) -> Result<candle_core::Tensor> {
        let Engine::Own(w) = &self.model.engine else {
            return Err(Error("blocks need the engine's own model code".into()));
        };
        let n_vocab = self.model.tokenizer.n_vocab();
        let mut ids = Vec::with_capacity(tokens.len());
        for &t in tokens {
            match u32::try_from(t) {
                Ok(id) if (id as usize) < n_vocab => ids.push(id),
                _ => return Err(Error(format!("token {t} is outside the vocabulary"))),
            }
        }
        let seq = self.seqs.entry((layer, sub)).or_default();
        let pool = &mut self.pool;
        self.model
            .run(|| w.run_block(pool, seq, layer, sub, x, &ids))
            .map_err(err)
    }

    /// The images of the tokens later [`run`](Self::run)s of that block
    /// feed (for their positions; the block gets its input from the caller).
    pub fn set_images(&mut self, layer: usize, sub: usize, images: Vec<EmbedSpan>) {
        let seq = self.seqs.entry((layer, sub)).or_default();
        seq.images.set_input(images);
    }

    /// Start (or stop) keeping the token positions that the sparse-attention
    /// block of `layer`'s sublayer `sub` selects, for
    /// [`last_selection`](Self::last_selection).
    pub fn record_selection(&self, layer: usize, sub: usize, on: bool) -> Result<()> {
        let Engine::Own(w) = &self.model.engine else {
            return Err(Error("blocks need the engine's own model code".into()));
        };
        w.qsa_block(layer, sub).map_err(err)?.record_selection(on);
        Ok(())
    }

    /// The selection of the last [`run`](Self::run) of that block, if it was
    /// recording: `(rows, width)`, where row `r` of the flat vector lists
    /// the positions query `r` attends to (the best blocks in score order,
    /// then the unfinished one), `-1` where there is none.
    pub fn last_selection(&self, layer: usize, sub: usize) -> Result<Option<(usize, Vec<i64>)>> {
        let Engine::Own(w) = &self.model.engine else {
            return Err(Error("blocks need the engine's own model code".into()));
        };
        Ok(w.qsa_block(layer, sub).map_err(err)?.last_selection())
    }
}

/// One sequence of a batch: its claim on a [`BatchPool`].
#[doc(hidden)]
#[derive(Default)]
pub struct BatchSeq(kv::SeqKv);

impl BatchSeq {
    pub fn new() -> BatchSeq {
        BatchSeq::default()
    }

    /// How many positions it holds.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// How many snapshots of its recurrent state it holds.
    pub(crate) fn n_snapshots(&self) -> usize {
        self.0.n_snapshots()
    }

    /// The images of the prompt it is fed from now on, where
    /// [`EmbedSpan::start`] counts from the sequence's first token. The
    /// batcher sets them; they must be in order, not overlapping, and match
    /// the embedding width (tests that call this check that themselves).
    #[doc(hidden)]
    pub fn set_images(&mut self, images: Vec<EmbedSpan>) {
        self.0.images.set_input(images);
    }

    /// Drop the embeddings, keeping which pictures the cache holds.
    pub(crate) fn clear_images(&mut self) {
        self.0.images.clear_input();
    }

    /// How many blocks it holds, reserved ones included.
    pub(crate) fn n_blocks(&self) -> usize {
        self.0.n_blocks()
    }

    /// How many blocks of the sliding layers' space it holds.
    pub(crate) fn n_sliding_blocks(&self) -> usize {
        self.0.n_sliding_blocks()
    }

    /// Whether it holds nothing.
    pub fn is_empty(&self) -> bool {
        self.0.len() == 0
    }
}

/// One conversation's KV cache and generation state.
pub struct Session {
    model: Arc<Model>,
    n_ctx: u32,
    /// Our own code: the blocks of KV cache, for `n_ctx` tokens. Made by the
    /// first forward pass, so that a session that never runs costs nothing.
    pool: Option<kv::BlockPool>,
    /// Our own code: this session's claim on `pool`.
    seq: kv::SeqKv,
    /// Upstream code: this session's copy of the model, which holds the cache.
    up: Option<upstream::Upstream>,
    /// Whether a single-token step has run since the cache was last cleared.
    single_steps: bool,
    /// The tokens whose keys and values are in the cache, in order from
    /// position 0: the next prompt that starts the same reuses them.
    cached: Vec<Token>,
}

impl Session {
    /// How many tokens are in the cache.
    pub fn cached_len(&self) -> usize {
        self.cached.len()
    }

    /// Keep the first `n` cached tokens and drop the rest. Only our own
    /// code can cut at any `n`; for upstream models `n` is 0 or everything.
    ///
    /// A model with recurrent state can only go back to a snapshot, so
    /// less than `n` may be kept. Returns how many tokens are kept.
    fn keep(&mut self, n: usize) -> usize {
        if n > 0 && n >= self.cached.len() {
            return self.cached.len();
        }
        debug_assert!(n == 0 || !self.is_upstream());
        let mut n = n;
        if let Some(pool) = &mut self.pool {
            if n == 0 {
                pool.release(&mut self.seq);
            } else {
                n = pool.truncate(&mut self.seq, n);
            }
        }
        self.cached.truncate(n);
        if n == 0 {
            self.single_steps = false;
            if let Some(up) = &mut self.up
                && !up.clear()
            {
                // no way to clear it: a new copy is made on the next run
                self.up = None;
            }
        }
        n
    }

    /// Keep a copy of the recurrent state as it is now, for `keep` to go
    /// back to (nothing for a model without any).
    fn snapshot(&mut self) -> Result<()> {
        match &mut self.pool {
            Some(pool) => pool.snapshot(&mut self.seq).map_err(err),
            None => Ok(()),
        }
    }

    /// A [`snapshot`](Self::snapshot) that may fail without harm.
    fn try_snapshot(&mut self) {
        if let Some(pool) = &mut self.pool {
            pool.try_snapshot(&mut self.seq, None);
        }
    }

    fn is_upstream(&self) -> bool {
        matches!(self.model.engine, Engine::Upstream(_))
    }
}

impl aie_backend::Session for Session {
    fn n_ctx(&self) -> u32 {
        self.n_ctx
    }

    fn clear(&mut self) {
        self.keep(0);
    }

    fn generate(
        &mut self,
        prompt: &[Token],
        max_tokens: usize,
        sampling: &Sampling,
        on_token: &mut dyn FnMut(Token) -> bool,
    ) -> Result<Generation> {
        self.generate_constrained(prompt, max_tokens, sampling, None, on_token)
    }

    fn generate_constrained(
        &mut self,
        prompt: &[Token],
        max_tokens: usize,
        sampling: &Sampling,
        mut constraint: Option<Box<dyn aie_backend::Constraint>>,
        on_token: &mut dyn FnMut(Token) -> bool,
    ) -> Result<Generation> {
        let n_ctx = self.n_ctx as usize;
        if prompt.is_empty() {
            return Err(Error("empty prompt".into()));
        }
        if prompt.len() >= n_ctx {
            return Err(Error(format!(
                "prompt is {} tokens, context is {n_ctx}",
                prompt.len()
            )));
        }
        let shared = self
            .cached
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count();
        let reused = if self.is_upstream() {
            // The cache can't be cut: it is kept only when the prompt starts
            // with all of it and has more (the last prompt token is always
            // run, for its logits). Otherwise everything is run again.
            if shared == self.cached.len() && shared < prompt.len() {
                shared
            } else {
                0
            }
        } else {
            // The longest start the prompt shares with the cache is kept; at
            // least the last prompt token is run again, for its logits.
            shared.min(prompt.len() - 1)
        };
        // a model with recurrent state or sliding layers may keep less
        let reused = self.keep(reused);
        // where the next turn will want to go back to
        match &mut self.pool {
            Some(pool) => pool.pin(&mut self.seq, prompt.len() - 1),
            None => self.seq.set_pin(prompt.len() - 1),
        }

        let model = self.model.clone();
        let mut sampler = Sampler::new(sampling, prompt, &model.unpenalised)
            .suppressing(&model.suppressed)
            .temperature_first(model.temperature_first);
        let t0 = Instant::now();
        let mut logits = if model.has_recurrent_state() {
            // The snapshot is taken one token before the end of the prompt:
            // that is the longest start a later prompt can reuse (it never
            // reuses the last token, which is run for its logits). So the
            // last token is a step of its own. (A model without recurrent
            // state keeps its one prefill: it needs no snapshot.)
            let split = prompt.len() - 1;
            if reused < split {
                // and one where the last chunk before it starts, for a later
                // prompt that differs a little before the end (see `batch`)
                let last = batch::last_chunk_start(reused, split, model.prefill_chunk);
                if reused < last {
                    model.forward_chunks(self, &prompt[reused..last])?;
                }
                if last > 0 {
                    self.try_snapshot();
                }
                model.forward_chunks(self, &prompt[last..split])?;
            }
            self.snapshot()?;
            model.forward_chunks(self, &prompt[split..])?
        } else {
            model.forward_chunks(self, &prompt[reused..])?
        };
        let prefill = t0.elapsed();

        let t1 = Instant::now();
        let mut out = Vec::new();
        let mut stop = Stop::Length;
        let mut pos = prompt.len();
        while out.len() < max_tokens {
            let Some(t) = sampler.next(&logits, constraint.as_deref_mut()) else {
                stop = Stop::Length;
                break;
            };
            if model.is_eog(t) {
                stop = Stop::EndOfText;
                break;
            }
            out.push(t);
            if !on_token(t) {
                stop = Stop::Caller;
                break;
            }
            if constraint.as_ref().is_some_and(|c| c.finished()) {
                stop = Stop::EndOfText;
                break;
            }
            if out.len() == max_tokens {
                break;
            }
            if pos + 1 >= n_ctx {
                stop = Stop::ContextFull;
                break;
            }
            logits = model.forward_chunks(self, &[t])?;
            pos += 1;
        }
        Ok(Generation {
            prompt_tokens: prompt.len(),
            reused_tokens: reused,
            tokens: out,
            stop,
            prefill,
            decode: t1.elapsed(),
        })
    }
}
