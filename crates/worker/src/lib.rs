//! The worker: one process per loaded model (decision D3, architecture.md).
//!
//! It loads the model with a compiled placement, checks where every weight
//! really is against the plan, then serves the [`aie_proto::worker`] gRPC
//! service on a Unix socket. Requests run one at a time (an MVP-only limit;
//! the protocol already allows more in flight).

#![forbid(unsafe_code)]

mod candle_backend;
pub use candle_backend::{DeviceNeed, candle_fit};
pub mod chat;
mod embed;
mod engine;
mod images;
pub mod numa;
pub mod profile;
mod recordings;
/// llama.cpp's dry-run memory row, for callers of [`dry_run`].
pub use aie_llama::fit::Measured;
pub mod ram_tier;
pub mod speech;
pub mod stop;
pub use speech::Bundle;

/// Whether an embedding model in these files (as [`aie_gguf::open_shards`]
/// gives them) can be run, and if not, why. The candle loader's own checks of
/// the headers, for the daemon to make before it asks for a worker.
pub fn embedding_support(shards: &[aie_gguf::Shard]) -> Result<(), String> {
    aie_candle::loadable(shards)
}

/// Whether the candle engine can run the model in these files (as
/// [`aie_gguf::open_shards`] gives them) for chat, and if not, why. Reads
/// their headers only.
pub fn chat_support(shards: &[aie_gguf::Shard]) -> Result<(), String> {
    aie_candle::support(shards)
}

use aie_backend::{PenaltyScope, Sampling};
/// Whether an `mmproj` file may hold pictures a worker can take: not Gemma
/// 4's. One that doesn't read is only found out at load.
pub fn mmproj_has_pictures(mmproj: &std::path::Path) -> bool {
    !aie_gguf::Gguf::open_header(mmproj).is_ok_and(|g| candle_backend::gemma4_mmproj(&g))
}

/// Whether the model and its `mmproj` file are ones whose audio candle runs:
/// the model loads, and the file holds an audio projector this engine
/// implements — whichever architecture the model is. One that doesn't read is
/// only found out at load.
pub fn takes_audio(shards: &[aie_gguf::Shard], mmproj: &std::path::Path) -> bool {
    chat_support(shards).is_ok()
        && aie_gguf::Gguf::open_header(mmproj)
            .is_ok_and(|g| aie_candle::audio::AudioProjector::from_mmproj(&g).is_some())
}

pub use aie_backend::{Stop, Utf8Stream};
pub use aie_llama::ContextParams;
pub use aie_llama::pinned::PinOptions;
use aie_llama::verify;
use aie_llama::{Context, LoadOptions, Model};
use aie_plan::Plan;
use aie_plan::llama::Settings;
use aie_proto::MAX_MESSAGE_BYTES;
use aie_proto::worker::generate_event::Event;
use aie_proto::worker::generate_request::Input;
use aie_proto::worker::worker_server::{Worker, WorkerServer};
use aie_proto::worker::{self as pb, done::Reason};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use tokio::sync::OwnedSemaphorePermit;
use tokio::sync::{Mutex, mpsc};
use tokio_stream::wrappers::{ReceiverStream, UnixListenerStream};
use tonic::{Request, Response, Status};

/// How the worker decides where weights go.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Placement {
    /// llama.cpp's own fit to the memory free right now (the MVP's auto-place).
    /// Its settings are resolved into a predicted plan for dry runs; a load
    /// records where the weights were measured instead (see
    /// [`measured_plan`]). Runs in the worker so the daemon never initialises
    /// CUDA.
    Auto {
        /// Smallest context the fit may shrink to when the requested one doesn't fit.
        n_ctx_min: u32,
        /// Bytes to leave free on each GPU.
        margin: u64,
    },
    /// A plan the daemon made and compiled.
    Planned { plan: Plan, settings: Settings },
    /// A saved intent ("experts: 10% GPU 1, 80% RAM, rest on disk"), planned
    /// here because planning needs the devices. Refused, with the reason, if
    /// it doesn't fit.
    Intent { intent: aie_plan::Intent },
}

/// Everything a worker needs, passed as JSON by the daemon.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    pub model: PathBuf,
    pub placement: Placement,
    /// How the RAM tier's pinned buffer behaves.
    pub pin: PinOptions,
    pub context: ContextParams,
    /// Bytes per device (`CUDA0`, `RAM`) that will be free
    /// by the time this placement loads, though they're in use now: what
    /// the copies of this model that are loaded hold, since applying a new
    /// placement unloads them first. The daemon gives it to dry runs only.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub reclaim: std::collections::BTreeMap<String, u64>,
    /// Settings for the candle engine only.
    #[serde(default)]
    pub candle: CandleSettings,
    /// Set when `model` is a speech model, to its family: a safetensors
    /// bundle's directory, or a GGUF with an audio codec. Otherwise `model`
    /// is a language or embedding model's GGUF.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle: Option<Bundle>,
    /// The folder of a GGUF speech model's codec.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub codec: Option<PathBuf>,
}

pub use aie_candle::{
    DEFAULT_PREFILL_CHUNK, DEFAULT_REPLY_SHARE, DEFAULT_SHARED_CHUNK, check_prefill_chunk,
    check_reply_share,
};

/// The default of `max_image_tokens`: llama.cpp's cap for this vision tower.
pub const DEFAULT_MAX_IMAGE_TOKENS: usize = 4096;

/// What the daemon tells a candle worker beyond the placement.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct CandleSettings {
    /// Tell the kernel to drop the page-cache pages of each expert read from
    /// disk (`posix_fadvise(DONTNEED)`), so the expert cache is not doubled
    /// by the page cache. On by default; under a memory cap it may leave
    /// memory unused, so it can be turned off.
    pub drop_page_cache: bool,
    /// The routing profile file of this model (phase 4d): read when
    /// planning (if it exists and fits the model), to keep the most used
    /// experts in RAM. The daemon writes it; the worker never does.
    pub routing_profile: Option<PathBuf>,
    /// Prompt tokens per prefill step
    /// ([`MIN_PREFILL_CHUNK`](aie_candle::MIN_PREFILL_CHUNK) to
    /// [`MAX_PREFILL_CHUNK`](aie_candle::MAX_PREFILL_CHUNK)).
    pub prefill_chunk_tokens: usize,
    /// The model's vision file (an `mmproj` GGUF), if it has one.
    pub vision: Option<PathBuf>,
    /// The most tokens one picture may take; bigger pictures are scaled
    /// down. 0 turns image input off.
    pub max_image_tokens: usize,
    /// The model's name, for errors that say how to fetch a vision file.
    pub model_name: String,
    /// The same while other requests' replies are being written (never more
    /// than `prefill_chunk_tokens`): see `aie_candle::BatchOptions`.
    pub shared_chunk_tokens: usize,
    /// The part of the time replies get to themselves while a prompt is read.
    pub reply_share: f32,
    /// Load without the vision file: there is no memory for it beside the
    /// layout chosen. Set by the worker when it chooses one.
    pub no_pictures: bool,
    /// The user set `max_batch` or `kv_tokens`: the KV pool is what they
    /// make it, never shrunk to fit.
    pub fixed_pool: bool,
}

impl Default for CandleSettings {
    fn default() -> Self {
        CandleSettings {
            drop_page_cache: true,
            routing_profile: None,
            prefill_chunk_tokens: DEFAULT_PREFILL_CHUNK,
            vision: None,
            max_image_tokens: DEFAULT_MAX_IMAGE_TOKENS,
            model_name: String::new(),
            shared_chunk_tokens: DEFAULT_SHARED_CHUNK,
            reply_share: DEFAULT_REPLY_SHARE,
            no_pictures: false,
            fixed_pool: false,
        }
    }
}

impl Config {
    /// The engine the config asks for: the intent's, [`Backend::Auto`] with
    /// no saved placement (the worker decides before it loads). A plan the
    /// daemon compiled for llama.cpp is llama.cpp's.
    ///
    /// [`Backend::Auto`]: aie_plan::Backend::Auto
    pub fn backend(&self) -> aie_plan::Backend {
        match &self.placement {
            Placement::Intent { intent } => intent.backend,
            Placement::Auto { .. } => aie_plan::Backend::Auto,
            Placement::Planned { .. } => aie_plan::Backend::Llama,
        }
    }
}

/// Bytes of weights the load check found in llama.cpp's own host buffers
/// (`CPU`, `CPU_REPACK`, `CUDA_Host`): process memory. Not counted: the RAM
/// tier (measured by its pages) and the mapped file (the check gives those as
/// tiers), and what it saw only through copies or not at all, which it can't
/// place.
fn host_weight_bytes(report: &verify::Report, parts: &[aie_anatomy::Part]) -> u64 {
    let in_host_buffer = |name: &str| {
        matches!(report.weights.get(name), Some(verify::Where::Buffer(b))
            if (b.starts_with("CPU") || b.ends_with("_Host")) && b != "CPU_Mapped")
    };
    parts
        .iter()
        .filter(|p| in_host_buffer(&p.name))
        .map(|p| p.bytes)
        .sum()
}

/// What `ai-engine probe` prints: the devices as llama.cpp sees them, host RAM
/// and its NUMA nodes. Runs in a short-lived process so the daemon never
/// initialises CUDA.
pub fn probe() -> serde_json::Value {
    let devices: Vec<serde_json::Value> = aie_llama::devices()
        .into_iter()
        .map(|d| {
            // unknown stays unknown here: the UI decides where such a device goes
            let node = d.pci_bus_id.as_deref().and_then(|p| numa::pci_node_opt(Path::new("/"), p));
            serde_json::json!({ "name": d.name, "description": d.description, "total": d.total, "free": d.free, "gpu": d.is_gpu, "pci_bus_id": d.pci_bus_id, "numa_node": node })
        })
        .collect();
    let m = machine();
    let root = Path::new("/");
    let topo = numa::Topology::read(root);
    let numa: Vec<serde_json::Value> = topo
        .nodes
        .iter()
        .map(|n| serde_json::json!({ "node": n.id, "total": n.total, "free": n.free, "cpus": n.cpulist }))
        .collect();
    serde_json::json!({
        "devices": devices,
        "ram": { "total": m.ram.total, "available": m.ram.free },
        "numa": numa,
        "cuda_build": aie_llama::CUDA,
    })
}

/// GPUs as llama.cpp sees them, and host RAM from /proc/meminfo.
pub fn machine() -> aie_plan::fit::Machine {
    let gpus = aie_llama::devices()
        .into_iter()
        .filter(|d| d.is_gpu)
        .map(|d| aie_plan::fit::Capacity {
            name: d.name,
            total: d.total,
            free: d.free,
        })
        .collect();
    aie_plan::fit::Machine { gpus, ram: ram() }
}

/// Host RAM from /proc/meminfo. Asks no GPU, unlike [`machine`], which opens
/// a CUDA context on each.
fn ram() -> aie_plan::fit::Capacity {
    let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let kib = |key: &str| {
        meminfo
            .lines()
            .find(|l| l.starts_with(key))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0)
            * 1024
    };
    aie_plan::fit::Capacity {
        name: "RAM".into(),
        total: kib("MemTotal:"),
        free: kib("MemAvailable:"),
    }
}

/// Plan an intent on `machine`, refuse it if it doesn't fit there, and
/// compile it to load settings.
fn plan_intent(
    anatomy: &aie_anatomy::Anatomy,
    intent: &aie_plan::Intent,
    machine: &aie_plan::fit::Machine,
) -> Result<(Plan, Settings), String> {
    let gpus = machine.gpus.len() as u32;
    let plan = aie_plan::plan(anatomy, intent, gpus).map_err(|e| e.to_string())?;
    let report = aie_plan::fit::check(
        anatomy,
        &plan,
        machine,
        &aie_plan::fit::Overheads::default(),
    );
    if !report.fits() {
        return Err(format!("this placement doesn't fit:\n{report}"));
    }
    let settings = aie_plan::llama::compile(anatomy, &plan, gpus).map_err(|e| e.to_string())?;
    Ok((plan, settings))
}

/// The machine as it will be once `reclaim` is freed: each device's free
/// memory plus what's reclaimed there, capped at its total.
fn with_reclaimed(
    mut m: aie_plan::fit::Machine,
    reclaim: &std::collections::BTreeMap<String, u64>,
) -> aie_plan::fit::Machine {
    for c in m.gpus.iter_mut().chain(std::iter::once(&mut m.ram)) {
        if let Some(b) = reclaim.get(&c.name) {
            c.free = c.free.saturating_add(*b).min(c.total.max(c.free));
        }
    }
    m
}

/// Resolve the placement mode into a plan and load settings, checking an
/// intent against `machine`.
fn decide(
    cfg: &Config,
    anatomy: &aie_anatomy::Anatomy,
    machine: aie_plan::fit::Machine,
) -> Result<(Plan, Settings), String> {
    match &cfg.placement {
        Placement::Planned { plan, settings } => Ok((plan.clone(), settings.clone())),
        Placement::Intent { intent } => plan_intent(anatomy, intent, &machine),
        Placement::Auto { n_ctx_min, margin } => {
            let fitted = aie_llama::fit::fit(&cfg.model, cfg.context.n_ctx, *n_ctx_min, *margin)
                .map_err(|e| e.to_string())?;
            let s = fitted.settings;
            // The prediction must split layers as llama.cpp will: with no
            // split given (all zero, what the fit leaves when everything
            // fits), it splits by each GPU's free memory. The settings
            // passed to the load stay as the fit left them.
            let mut predict = s.clone();
            if predict.tensor_split.iter().all(|&x| x == 0.0) {
                let free: Vec<f32> = aie_llama::devices()
                    .iter()
                    .filter(|d| d.is_gpu)
                    .map(|d| d.free as f32)
                    .collect();
                if free.len() == predict.tensor_split.len() && free.iter().any(|&f| f > 0.0) {
                    predict.tensor_split = free;
                }
            }
            let tensors = aie_plan::llama::resolve(anatomy, &predict).map_err(|e| e.to_string())?;
            let plan = Plan {
                layer_home: aie_plan::llama::resolve_layer_homes(anatomy, &predict),
                tensors,
                n_ctx: s.n_ctx,
                expert_cache_bytes: 0,
                expert_ram_cache_bytes: 0,
                allow_repack: false,
                host_node: None,
                expert_tiers: Default::default(),
            };
            Ok((plan, s))
        }
    }
}

/// The plan as measured, for automatic placement, where nothing was asked
/// for and so what happened is the plan: each weight on the tier the load
/// check found it on, and each layer at home on the GPU holding most of its
/// attention and norm bytes (else in RAM). Also returns how many weights keep
/// their predicted tier because the check never located them: never read,
/// seen only through run-time copies (host memory, but the file's mapping
/// or a host buffer can't be told apart), or in a device buffer outside the
/// planner's tiers.
///
/// A weight in a host buffer of llama.cpp's own (`CPU_REPACK`, `CUDA_Host`)
/// is held in RAM, and is counted there: it uses host memory that a
/// placement check must not take for free.
fn measured_plan(
    mut plan: Plan,
    report: &verify::Report,
    anatomy: &aie_anatomy::Anatomy,
) -> (Plan, u32) {
    use aie_anatomy::Subsystem;
    use aie_plan::Tier;
    use std::collections::BTreeMap;
    use verify::Where;
    let mut unmeasured = 0;
    for p in &anatomy.parts {
        let tier = match report.weights.get(&p.name) {
            Some(Where::Tier(t)) => *t,
            Some(Where::Buffer(b)) if host_buffer(b) => Tier::Ram,
            // seen only through copies: in host memory, but whether the
            // file's mapping or a host buffer of llama.cpp's (CUDA_Host,
            // with a GPU) isn't known, so the prediction stands
            Some(Where::HostViaCopy | Where::Buffer(_)) | None => {
                unmeasured += 1;
                continue;
            }
        };
        plan.tensors.insert(p.name.clone(), tier);
    }
    for (layer, home) in plan.layer_home.iter_mut().enumerate() {
        // bytes of the layer's attention and norm weights per place: where
        // its KV cache and compute go with it
        let mut bytes: BTreeMap<Tier, u64> = BTreeMap::new();
        for p in anatomy.parts.iter().filter(|p| {
            p.layer == Some(layer as u32)
                && matches!(p.subsystem, Subsystem::Attention | Subsystem::Norms)
        }) {
            let at = match report.weights.get(&p.name) {
                Some(Where::Tier(Tier::Gpu(g))) => Tier::Gpu(*g),
                Some(Where::Tier(_) | Where::HostViaCopy) => Tier::Ram,
                Some(Where::Buffer(b)) if host_buffer(b) => Tier::Ram,
                Some(Where::Buffer(_)) | None => continue,
            };
            *bytes.entry(at).or_default() += p.bytes;
        }
        // most bytes wins; on a tie the first in Tier order (lowest GPU)
        if let Some((t, _)) = bytes.into_iter().rev().max_by_key(|(_, b)| *b) {
            *home = t;
        }
    }
    (plan, unmeasured)
}

/// Whether a llama.cpp buffer, by name, is in host memory (`CPU`,
/// `CPU_REPACK`, `CUDA_Host`) rather than on a device.
fn host_buffer(name: &str) -> bool {
    name.starts_with("CPU") || name.ends_with("_Host")
}

/// How a loaded model runs its requests, through the engine-neutral seam
/// (`aie-backend`): the serving path never names llama.cpp or candle.
enum Serving {
    /// One request at a time on one context; the others wait their turn
    /// (#19). llama.cpp's way, and candle's with `max_batch` 0.
    Queue {
        ctx: Arc<Mutex<Box<dyn aie_backend::Session>>>,
        /// Whose request left the context's cache
        /// (`GenerateRequest.cache_key`); changed only while `ctx` is locked.
        cache_owner: Arc<std::sync::Mutex<Option<u64>>>,
    },
    /// Up to `max_batch` requests at once in one engine (continuous
    /// batching, candle).
    Batch(Arc<dyn aie_backend::Engine>),
    /// An embedding model (candle): `Embed` only, see [`embed`].
    Embed(Arc<embed::Embedder>),
}

impl Serving {
    fn queue(session: impl aie_backend::Session + 'static) -> Serving {
        Serving::Queue {
            ctx: Arc::new(Mutex::new(Box::new(session))),
            cache_owner: Default::default(),
        }
    }
}

struct Loaded {
    /// What the model is, and what serving it takes.
    kind: Kind,
    /// Requests waiting or running (the batcher counts its own for Status).
    in_flight: std::sync::atomic::AtomicUsize,
    status: pb::StatusReply,
    /// File ranges (offset, length) of weights on the disk tier, per file
    /// of the model.
    disk_ranges: Vec<(PathBuf, Vec<(u64, u64)>)>,
    /// Every file of the model (several for a split GGUF).
    model_files: Vec<PathBuf>,
    stats: std::sync::Mutex<Stats>,
    /// Where the host side was pinned (see [`numa`]), and the machine's sockets.
    host: numa::Applied,
    topo: numa::Topology,
    threads: i32,
    /// What llama.cpp allocated on the host for this context (KV cache, scratch).
    host_alloc: numa::HostAlloc,
}

/// A language or embedding model, or a speech model.
enum Kind {
    Llm(Arc<Llm>),
    Speech(Arc<speech::Speech>),
}

/// What serving a GGUF model takes.
struct Llm {
    /// How requests are run: one at a time or batched.
    serving: Serving,
    model: Arc<dyn aie_backend::Model>,
    /// The same model as the candle engine's type, for what only it reports
    /// (the hot-expert cache's counters); `None` on llama.cpp.
    candle: Option<Arc<aie_candle::Model>>,
    /// Chat templates and BOS, read from the file's metadata.
    chat: ChatMeta,
    /// The vocabulary as structured output's token mask needs it, built on
    /// the first such request.
    vocab: std::sync::OnceLock<Arc<aie_constrain::Vocab>>,
    /// Set once the log has said that penalties are ignored.
    penalties_warned: std::sync::Once,
    /// The tokens that end reasoning, read on the first thinking budget.
    /// By [`chat::ThinkTags`], as a model's templates may differ.
    think_close: [std::sync::OnceLock<Option<Arc<aie_constrain::ThinkClose>>>; 2],
    /// Set once the log has said that thinking budgets are ignored.
    budget_warned: std::sync::Once,
    /// The vision tower and its cache of encoded pictures, or why pictures
    /// can't be taken.
    images: images::Images,
    /// The same for recordings.
    recordings: recordings::Recordings,
}

impl Loaded {
    /// The GGUF model, or why a request for one can't have this model.
    fn llm(&self) -> Result<&Arc<Llm>, Status> {
        match &self.kind {
            Kind::Llm(llm) => Ok(llm),
            Kind::Speech(s) => Err(Status::invalid_argument(format!(
                "{} is a {} model: it doesn't generate or embed text",
                s.name,
                s.bundle().task()
            ))),
        }
    }
}

/// What the serving path needs from a GGUF's metadata to render chats.
/// Read the same way whichever engine loaded the model, so both go through
/// [`ChatMeta::read`].
struct ChatMeta {
    /// The model's Jinja chat template, or why there's none usable.
    template: Result<Arc<chat::Template>, String>,
    /// Its named `tool_use` variant, if it has one: what a request offering
    /// tools is rendered with (as llama.cpp's server does). Other named
    /// variants (`rag`, say) aren't chosen by anything in a request.
    tool_template: Option<Arc<chat::Template>>,
    /// The BOS token's id, if the file names one.
    bos: Option<aie_backend::Token>,
    /// The token a picture's place is marked with, if the model has one.
    image_pad: Option<aie_backend::Token>,
    /// The tokens around and in a recording's place, if the model has them.
    audio_marks: Option<recordings::Marks>,
    /// For llama.cpp, whose tokenizer can't be told where a client's text is:
    /// ours, which reads text the same. `None` with candle (it has this one
    /// already) or if it doesn't support the model's.
    tokenizer: Option<aie_tokenizer::Tokenizer>,
}

impl ChatMeta {
    fn read(meta: &aie_gguf::Gguf) -> ChatMeta {
        ChatMeta {
            template: chat_template(meta, None),
            tool_template: chat_template(meta, Some("tool_use")).ok(),
            bos: meta
                .get_u64("tokenizer.ggml.bos_token_id")
                .and_then(|id| aie_backend::Token::try_from(id).ok()),
            image_pad: image_pad(meta),
            audio_marks: audio_marks(meta),
            tokenizer: None,
        }
    }
}

/// The image placeholder's id: what the model names, else the vocabulary's
/// `<|image_pad|>`.
fn image_pad(meta: &aie_gguf::Gguf) -> Option<aie_backend::Token> {
    let id = meta.arch_u64("ple.image_token_id").or_else(|| {
        let tokens = meta.get("tokenizer.ggml.tokens")?.as_array()?;
        let at = tokens
            .iter()
            .position(|t| t.as_str() == Some("<|image_pad|>"))?;
        u64::try_from(at).ok()
    })?;
    aie_backend::Token::try_from(id).ok()
}

/// The audio marks, by their texts in the vocabulary: whatever the model's
/// architecture, a recording's place is marked with these.
fn audio_marks(meta: &aie_gguf::Gguf) -> Option<recordings::Marks> {
    let tokens = meta.get("tokenizer.ggml.tokens")?.as_array()?;
    let id = |text: &str| {
        let at = tokens.iter().position(|t| t.as_str() == Some(text))?;
        aie_backend::Token::try_from(at).ok()
    };
    Some(recordings::Marks {
        begin: id("<|audio>")?,
        placeholder: id("<|audio|>")?,
        end: id("<audio|>")?,
    })
}

/// A chat template from a GGUF's metadata, with its BOS and EOS texts: the
/// default (`tokenizer.chat_template`), or a named variant
/// (`tokenizer.chat_template.NAME`).
fn chat_template(g: &aie_gguf::Gguf, variant: Option<&str>) -> Result<Arc<chat::Template>, String> {
    let key = match variant {
        Some(name) => format!("tokenizer.chat_template.{name}"),
        None => "tokenizer.chat_template".to_string(),
    };
    let source = g.get_str(&key).ok_or("the model has no chat template")?;
    let tokens = g
        .get("tokenizer.ggml.tokens")
        .and_then(|v| v.as_array())
        .unwrap_or_default();
    let text = |key: &str| {
        g.get_u64(key)
            .and_then(|id| tokens.get(usize::try_from(id).ok()?))
            .and_then(|t| t.as_str())
            .unwrap_or("")
            .to_string()
    };
    // without the token list, nothing could be kept out of the prompt
    let special = aie_tokenizer::markup_texts(g).map_err(|e| e.to_string())?;
    chat::Template::new(
        source,
        &text("tokenizer.ggml.bos_token_id"),
        &text("tokenizer.ggml.eos_token_id"),
    )
    .map(|t| Arc::new(t.guard(&special)))
}

/// Render a chat template off the async runtime: a costly template can take
/// seconds (up to its fuel cap), which would stall other RPCs on the thread.
async fn render(
    t: Arc<chat::Template>,
    req: serde_json::Value,
) -> Result<(chat::Rendered, serde_json::Value), Status> {
    tokio::task::spawn_blocking(move || t.render(&req).map(|r| (r, req)))
        .await
        .map_err(|e| Status::internal(format!("rendering the chat template: {e}")))?
        .map_err(Status::invalid_argument)
}

/// Drop a doubled BOS at the start of a tokenized prompt.
fn dedupe_bos(prompt: &mut Vec<aie_backend::Token>, bos: Option<aie_backend::Token>) {
    if let Some(b) = bos
        && prompt.len() >= 2
        && prompt[0] == b
        && prompt[1] == b
    {
        prompt.remove(0);
    }
}

/// Streams a chat's parsed output as events.
struct ChatStream {
    parser: chat::Parser,
    /// `parallel_tool_calls: false`: generation ends with the first call.
    one_call: bool,
}

impl ChatStream {
    /// Parse more of the answer. True once the one call allowed has been
    /// read; false to go on. `None` when the client has gone.
    fn feed(&mut self, text: &str, send: impl FnMut(Event) -> bool) -> Option<bool> {
        let mut events = ChatStream::events(self.parser.feed(text));
        events
            .all(send)
            .then(|| self.one_call && self.parser.called())
    }

    /// The end of the answer: what was held back, and the tool calls.
    fn finish(&mut self, cut_off: bool) -> (Vec<chat::Out>, Vec<chat::ToolCall>) {
        let (outs, mut calls) = self.parser.finish(cut_off);
        if self.one_call {
            calls.truncate(1);
        }
        (outs, calls)
    }

    fn events(outs: Vec<chat::Out>) -> impl Iterator<Item = Event> {
        outs.into_iter().map(|o| match o {
            chat::Out::Content(t) => Event::Text(t),
            chat::Out::Reasoning(t) => Event::Reasoning(t),
        })
    }
}

/// What one request's token stream needs, whichever way it is served
/// (the queue's `Session::generate` or the batcher's callbacks): tokens
/// become text without splitting a UTF-8 character, stop strings are cut
/// out, a chat's text goes through its parser, and the events go to the
/// client.
struct RequestStream {
    loaded: Arc<Loaded>,
    utf8: Utf8Stream,
    scan: stop::StopScanner,
    /// `Some` for a chat, whose text says what is answer and what reasoning.
    chat: Option<ChatStream>,
    /// Sends one event to the client; false when the client has gone.
    send: Box<dyn FnMut(Event) -> bool + Send>,
    hit_stop: bool,
    cancelled: bool,
    /// Ended here: the one call allowed has been made.
    one_call_made: bool,
    /// Set while a thinking budget writes the end of the reasoning.
    forced: Option<Arc<AtomicBool>>,
    /// Of the prompt's tokens, the recordings' frames, for [`pb::Done`].
    audio_tokens: u32,
}

impl RequestStream {
    fn new(
        loaded: Arc<Loaded>,
        stops: Vec<String>,
        chat: Option<ChatStream>,
        forced: Option<Arc<AtomicBool>>,
        send: impl FnMut(Event) -> bool + Send + 'static,
    ) -> RequestStream {
        RequestStream {
            loaded,
            utf8: Utf8Stream::default(),
            scan: stop::StopScanner::new(stops),
            chat,
            send: Box::new(send),
            hit_stop: false,
            cancelled: false,
            one_call_made: false,
            forced,
            audio_tokens: 0,
        }
    }

    /// Plain text streams as it comes; a chat's text goes through its
    /// parser. False when the client has gone.
    fn emit(&mut self, out: String) -> bool {
        if out.is_empty() {
            return true;
        }
        match &mut self.chat {
            None => (self.send)(Event::Text(out)),
            Some(c) => match c.feed(&out, &mut self.send) {
                Some(done) => {
                    self.one_call_made = done;
                    true
                }
                None => false,
            },
        }
    }

    /// Show one new token. False to stop generating: a stop string was
    /// reached, or the client has gone.
    fn on_token(&mut self, t: aie_backend::Token) -> bool {
        // a chat's tags (<think>, <tool_call>) can be special
        // tokens: show those, and no other special token
        // only a GGUF model makes a request stream
        let Ok(llm) = self.loaded.llm() else {
            return false;
        };
        let model = &llm.model;
        let mut piece = model.piece(t, false);
        // Gemma 4's marks are told by their token, not by their text
        let marker = self
            .chat
            .as_ref()
            .and_then(|c| c.parser.marker(&model.piece(t, true)));
        if let Some(m) = marker {
            piece = m.into();
        } else if self.chat.is_some() && piece.is_empty() {
            let special = model.piece(t, true);
            if chat::TAGS
                .iter()
                .any(|tag| tag.as_bytes() == special.as_slice())
            {
                piece = special;
            }
        }
        let text = self.utf8.push(&piece);
        let forced = |f: &Arc<AtomicBool>| f.load(Ordering::Relaxed);
        // a stop string ends the model's text, not the server's
        let (out, hit) = if self.forced.as_ref().is_some_and(forced) {
            (self.scan.pass(&text), false)
        } else {
            self.scan.push(&text)
        };
        if !self.emit(out) {
            self.cancelled = true;
            return false;
        }
        self.hit_stop = hit;
        !hit && !self.one_call_made
    }

    /// The request is over: flush what is held back, send a chat's tool
    /// calls, count the request in the worker's totals, and say how it went.
    fn finish(mut self, g: &aie_backend::Generation) -> pb::Done {
        if !self.hit_stop && !self.cancelled && !self.one_call_made {
            let (rest, _) = self.scan.push(&self.utf8.finish());
            let rest = rest + &self.scan.finish();
            self.emit(rest);
        }
        if let Some(c) = self.chat.as_mut()
            && !self.cancelled
        {
            let cut_off = self.hit_stop || matches!(g.stop, Stop::Length | Stop::ContextFull);
            let (outs, calls) = c.finish(cut_off && !self.one_call_made);
            for e in ChatStream::events(outs) {
                (self.send)(e);
            }
            if !calls.is_empty() {
                let calls = serde_json::to_string(&calls).expect("tool calls serialize");
                (self.send)(Event::ToolCallsJson(calls));
            }
        }
        let reason = match (g.stop, self.hit_stop, self.cancelled) {
            (_, _, true) => Reason::Cancelled,
            _ if self.one_call_made => Reason::EndOfText,
            (_, true, _) => Reason::StopString,
            (Stop::EndOfText, ..) => Reason::EndOfText,
            (Stop::Length, ..) => Reason::Length,
            (Stop::ContextFull, ..) => Reason::ContextFull,
            (Stop::Caller, ..) => Reason::Cancelled,
        };
        {
            let mut s = self.loaded.stats.lock().unwrap();
            s.requests += 1;
            s.prompt_tokens += g.prompt_tokens as u64;
            s.cached_tokens += g.reused_tokens as u64;
            s.completion_tokens += g.tokens.len() as u64;
            s.prefill_ns += g.prefill.as_nanos() as u64;
            s.decode_ns += g.decode.as_nanos() as u64;
            s.last_prefill_tps = g.prefill_tps() as f32;
            s.last_decode_tps = g.decode_tps() as f32;
        }
        pb::Done {
            reason: reason as i32,
            stop_sequence: self.scan.matched().unwrap_or_default().to_string(),
            prompt_tokens: g.prompt_tokens as u32,
            cached_tokens: g.reused_tokens as u32,
            completion_tokens: g.tokens.len() as u32,
            prefill_ns: g.prefill.as_nanos() as u64,
            decode_ns: g.decode.as_nanos() as u64,
            audio_tokens: self.audio_tokens,
        }
    }
}

#[derive(Default)]
struct Stats {
    requests: u64,
    /// Every prompt token, including those reused from the cache.
    prompt_tokens: u64,
    /// Of those, reused from the cache (no prefill time spent on them).
    cached_tokens: u64,
    completion_tokens: u64,
    prefill_ns: u64,
    decode_ns: u64,
    last_prefill_tps: f32,
    last_decode_tps: f32,
}

/// Problems with the RAM tier's buffers that don't stop the load.
fn load_warnings() -> Vec<String> {
    let mut out = Vec::new();
    for b in aie_llama::pinned::buffers().iter().filter(|b| !b.freed) {
        if let Some(Err(e)) = b.hugetlb_result {
            out.push(format!(
                "the RAM tier asked for reserved huge pages but got normal ones (mmap errno {e}); reserve more (vm.nr_hugepages / /sys/kernel/mm/hugepages)"
            ));
        }
        if let Some(Err(e)) = b.mbind_result {
            out.push(format!(
                "the RAM tier couldn't be bound to its NUMA node (mbind errno {e})"
            ));
        }
    }
    out.dedup();
    out
}

/// The disk tier's weights as file ranges (offset, length), per file of the
/// model: a tensor's offset is within its own file.
fn disk_ranges(shards: &[aie_gguf::Shard], plan: &Plan) -> Vec<(PathBuf, Vec<(u64, u64)>)> {
    shards
        .iter()
        .map(|s| {
            let ranges = s
                .gguf
                .tensors
                .iter()
                .filter(|t| plan.tensors.get(&t.name) == Some(&aie_plan::Tier::Disk))
                .map(|t| (s.gguf.file_offset(t), t.size))
                .collect();
            (s.path.clone(), ranges)
        })
        .filter(|(_, r): &(PathBuf, Vec<_>)| !r.is_empty())
        .collect()
}

/// GPUs with much less free memory than they have, before this worker
/// allocates anything: other processes, the display or the driver hold it,
/// and an automatic placement will quietly put more on the host or disk
/// (issue #12). A GiB is allowed for the CUDA context and other small change.
/// Integrated GPUs are left out: their memory is the host's RAM, which is
/// always partly in use, so the warning would be noise. Only GPUs this load
/// puts something on (`used`, by name) are reported: another GPU being full
/// is nothing to this model.
fn busy_gpu_warnings(devices: &[aie_llama::Device], used: &[String]) -> Vec<String> {
    const SLACK: u64 = 1 << 30;
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    devices
        .iter()
        .filter(|d| d.is_gpu && d.total > 0 && d.free.saturating_add(SLACK) < d.total)
        .filter(|d| used.contains(&d.name))
        .map(|d| {
            format!(
                "{}: {:.1} of {:.1} GiB free at load ({:.1} GiB already in use or reserved, by other processes or other models this engine has loaded)",
                d.name,
                gib(d.free),
                gib(d.total),
                gib(d.total - d.free)
            )
        })
        .collect()
}

/// What a placement would need, without loading the model: the plan, and
/// llama.cpp's own dry-run breakdown per device (the same numbers the load
/// checks against). Nothing is pinned or allocated, so the daemon can ask
/// about several pending placements before applying any of them.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DryRun {
    pub plan: Plan,
    pub measured: Vec<aie_llama::fit::Measured>,
    /// The engine this is for.
    #[serde(default)]
    pub backend: aie_plan::Backend,
    /// Why that one, when the choice was the engine's ([`engine`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend_reason: Option<String>,
}

/// [`DryRun`] for the engine [`engine::settle`] chooses for the config.
pub fn dry_run(cfg: &Config) -> Result<DryRun, String> {
    let (cfg, reason) = engine::settle(cfg)?;
    let mut run = match cfg.bundle {
        Some(bundle) => speech::dry_run(&cfg, bundle),
        None => match cfg.backend() {
            aie_plan::Backend::Candle => candle_backend::dry_run_candle(&cfg),
            // `Auto` left over means llama.cpp's own fit
            aie_plan::Backend::Llama | aie_plan::Backend::Auto => dry_run_llama(&cfg),
        },
    }?;
    run.backend_reason = reason;
    Ok(run)
}

fn dry_run_llama(cfg: &Config) -> Result<DryRun, String> {
    let shards = aie_gguf::open_shards(&cfg.model, true).map_err(|e| e.to_string())?;
    if let Some(first) = shards.first() {
        refuse_embedder(&first.gguf)?;
    }
    let anatomy = aie_anatomy::Anatomy::from_shards(&shards).map_err(|e| e.to_string())?;
    let topo = numa::Topology::read(Path::new("/"));
    let requested = match &cfg.placement {
        Placement::Intent { intent } => intent.host_node,
        Placement::Planned { plan, .. } => plan.host_node,
        Placement::Auto { .. } => None,
    };
    numa::choose(&topo, requested, None, |_| None)?;
    // Checked against what will be free once this model's loaded copies
    // are unloaded to apply it, not against now: they hold memory the new
    // placement will reuse (the daemon says how much, in `reclaim`).
    let (plan, settings) = decide(cfg, &anatomy, with_reclaimed(machine(), &cfg.reclaim))?;
    // Same buffer types as a real load, minus anything with side effects.
    let pin = aie_llama::pinned::PinOptions {
        numa_node: None,
        mlock: false,
        cuda_register: false,
        ..cfg.pin.clone()
    };
    let opts = LoadOptions { settings, pin };
    let measured =
        aie_llama::fit::measure(&cfg.model, &opts, &cfg.context).map_err(|e| e.to_string())?;
    Ok(DryRun {
        plan,
        measured,
        backend: aie_plan::Backend::Llama,
        backend_reason: None,
    })
}

/// Load the model with the engine [`engine::settle`] chooses for the config.
/// Once chosen, a load that fails is an error: there is no second choice.
/// Blocking; run before serving.
fn load(cfg: &Config) -> Result<Loaded, String> {
    let (cfg, reason) = engine::settle(cfg)?;
    if let Some(why) = &reason {
        eprintln!("{why}");
    }
    let backend = cfg.backend();
    let mut loaded = match cfg.bundle {
        Some(bundle) => speech::load(&cfg, bundle),
        None => match backend {
            aie_plan::Backend::Candle => candle_backend::load_candle(&cfg),
            aie_plan::Backend::Llama | aie_plan::Backend::Auto => load_llama(&cfg),
        },
    }?;
    loaded.status.backend = match backend {
        aie_plan::Backend::Candle => "candle",
        aie_plan::Backend::Llama | aie_plan::Backend::Auto => "llama",
    }
    .into();
    loaded.status.backend_reason = reason.unwrap_or_default();
    Ok(loaded)
}

/// Embedding models are the candle engine's: llama.cpp would be asked to
/// generate with one.
fn refuse_embedder(model: &aie_gguf::Gguf) -> Result<(), String> {
    match aie_gguf::embeds(model) {
        true => Err(
            "embedding models run on the candle engine: set \"backend\": \"candle\" in \
                     this model's placement"
                .into(),
        ),
        false => Ok(()),
    }
}

/// Load the model with llama.cpp and check its placement.
fn load_llama(cfg: &Config) -> Result<Loaded, String> {
    // Every file of a split model: tensors in later files are placed and
    // checked like the rest (issue #8).
    let shards = aie_gguf::open_shards(&cfg.model, true).map_err(|e| e.to_string())?;
    if let Some(first) = shards.first() {
        refuse_embedder(&first.gguf)?;
    }
    let anatomy = aie_anatomy::Anatomy::from_shards(&shards).map_err(|e| e.to_string())?;
    // Refuse a socket that doesn't exist before doing anything expensive.
    let root = Path::new("/");
    let topo = numa::Topology::read(root);
    let requested = match &cfg.placement {
        Placement::Intent { intent } => intent.host_node,
        Placement::Planned { plan, .. } => plan.host_node,
        Placement::Auto { .. } => None,
    };
    numa::choose(&topo, requested, None, |_| None)?;
    let (plan, settings) = decide(cfg, &anatomy, machine())?;

    // Pin the host side to one socket before llama.cpp allocates or starts
    // threads: next to the GPU the model uses most, unless chosen. With
    // everything in RAM that's still GPU 0 where llama.cpp copies weights to
    // it to read large prompts.
    let gpu = numa::main_gpu(&plan).or(settings.op_offload.then_some(0));
    let choice = numa::choose(&topo, plan.host_node, gpu, |gpu| {
        let devices = aie_llama::devices();
        let gpu = devices.iter().filter(|d| d.is_gpu).nth(gpu as usize)?;
        numa::pci_node_opt(root, gpu.pci_bus_id.as_deref()?)
    })?;
    let host = numa::apply(&topo, &choice)?;
    let mut context = cfg.context.clone();
    if context.threads <= 0 {
        context.threads = numa::default_threads(&host);
    }
    let threads = context.threads;

    // Driver features are used when they're there (spikes/memory): CUDA
    // registration only with a CUDA build and a GPU to copy to.
    let mut pin = cfg.pin.clone();
    pin.cuda_register &= aie_llama::CUDA && aie_llama::devices().iter().any(|d| d.is_gpu);
    // The RAM tier binds strictly to the node. On one socket there's nothing
    // to bind to, so it stays as it always was.
    if topo.multi() {
        pin.numa_node = Some(host.node);
    }
    let opts = LoadOptions { settings, pin };
    // llama.cpp's own dry run: the authoritative check before allocating.
    let measured =
        aie_llama::fit::measure(&cfg.model, &opts, &context).map_err(|e| e.to_string())?;
    // How much of each GPU others hold, sampled as late as it can be: after
    // planning and the dry run (which free what they used), right before
    // this worker allocates, so memory taken meanwhile is counted too.
    // only the GPUs the dry run puts weights, cache or scratch on
    let used: Vec<String> = measured
        .iter()
        .filter(|m| m.kind == "device" && m.model + m.context + m.compute > 0)
        .map(|m| m.name.clone())
        .collect();
    let busy_gpus = busy_gpu_warnings(&aie_llama::devices(), &used);
    for w in &busy_gpus {
        eprintln!("warning: {w}");
    }
    if matches!(cfg.placement, Placement::Intent { .. }) {
        let short: Vec<String> = measured
            .iter()
            .filter(|m| m.kind == "device" && m.total > 0 && m.need() > m.free)
            .map(|m| {
                format!(
                    "{} needs {} MiB, has {} MiB free",
                    m.name,
                    m.need() >> 20,
                    m.free >> 20
                )
            })
            .collect();
        if !short.is_empty() {
            return Err(format!(
                "llama.cpp's dry run says this placement doesn't fit: {}",
                short.join("; ")
            ));
        }
    }
    let memory_json = serde_json::to_string(&measured).map_err(|e| e.to_string())?;

    let t0 = Instant::now();
    let model = Arc::new(Model::load(&cfg.model, &opts).map_err(|e| e.to_string())?);
    let load_ms = t0.elapsed().as_millis() as u64;

    let prompt = model
        .tokenize(
            &"The placement check reads every weight once. ".repeat(4),
            true,
        )
        .map_err(|e| e.to_string())?;
    let report = verify::check(
        &model,
        &context,
        &prompt,
        anatomy.parts.iter().map(|p| p.name.clone()),
    )
    .map_err(|e| e.to_string())?;
    // Automatic placement predicted the plan from llama.cpp's fit before
    // loading; record what the load did instead (#14). There's no plan to
    // be misplaced against then.
    let (plan, misplaced, plan_measured, unmeasured) = match cfg.placement {
        Placement::Auto { .. } => {
            let (measured, unmeasured) = measured_plan(plan, &report, &anatomy);
            (measured, 0, true, unmeasured)
        }
        _ => {
            let misplaced = report.compare(&plan).len() as u32;
            (plan, misplaced, false, 0)
        }
    };
    let placement_json = serde_json::to_string(&report).map_err(|e| e.to_string())?;
    let plan_json = serde_json::to_string(&plan).map_err(|e| e.to_string())?;

    let disk_ranges = disk_ranges(&shards, &plan);
    let disk_tier_bytes = disk_ranges.iter().flat_map(|(_, r)| r).map(|r| r.1).sum();
    let model_files: Vec<PathBuf> = shards.iter().map(|s| s.path.clone()).collect();
    // the first file carries the model's metadata (tokenizer, chat template)
    let meta = &shards.first().ok_or("the model has no files")?.gguf;
    let mut warnings = load_warnings();
    warnings.extend(busy_gpus);

    let ctx = Context::new(model.clone(), context.clone()).map_err(|e| e.to_string())?;
    // Measure where things landed; on several sockets, say what isn't where promised.
    // What the live context really allocated, per device and on the host.
    // The table the UI shows is this, with the free memory the dry run saw
    // before the load.
    let mut live = ctx.memory_breakdown();
    for row in &mut live {
        if let Some(m) = measured.iter().find(|m| m.name == row.name) {
            row.total = m.total;
            row.free = m.free;
        }
    }
    let host_alloc = live
        .iter()
        .find(|r| r.kind == "host")
        .map(|r| numa::HostAlloc {
            // not the row's `model`: that counts mapped files too
            weights: host_weight_bytes(&report, &anatomy.parts),
            kv_cache: r.context,
            compute: r.compute,
        })
        .unwrap_or_default();
    let memory_json = if live.is_empty() {
        memory_json
    } else {
        serde_json::to_string(&live).map_err(|e| e.to_string())?
    };
    let hr = numa::report(&topo, &host, threads, &model_files, host_alloc);
    for p in &hr.problems {
        if !warnings.contains(p) {
            warnings.push(p.clone());
        }
    }
    let status = pb::StatusReply {
        model_path: cfg.model.display().to_string(),
        description: model.description(),
        n_ctx: ctx.n_ctx(),
        weight_bytes: model.size(),
        placement_json,
        misplaced,
        load_ms,
        plan_json,
        disk_tier_bytes,
        warnings,
        memory_json,
        plan_measured,
        unmeasured,
        // the daemon reads the host parts of a copy's usage from here
        host_json: serde_json::to_string(&hr).unwrap_or_default(),
        ..Default::default()
    };
    Ok(Loaded {
        kind: Kind::Llm(Arc::new(Llm {
            serving: Serving::queue(ctx),
            candle: None,
            chat: ChatMeta {
                tokenizer: aie_tokenizer::Tokenizer::from_gguf(meta).ok(),
                ..ChatMeta::read(meta)
            },
            model,
            vocab: Default::default(),
            penalties_warned: std::sync::Once::new(),
            think_close: Default::default(),
            budget_warned: std::sync::Once::new(),
            images: images::Images::unavailable(
                "images need the candle backend: set \"backend\": \"candle\" in this model's placement",
            ),
            recordings: recordings::Recordings::unavailable(
                "audio needs the candle backend: set \"backend\": \"candle\" in this model's placement",
            ),
        })),
        in_flight: Default::default(),
        status,
        disk_ranges,
        model_files,
        stats: Default::default(),
        host,
        topo,
        threads,
        host_alloc,
    })
}

impl Llm {
    /// The token whose text is `name`, if the model has it.
    fn token_of(&self, name: &str) -> Result<Vec<aie_backend::Token>, Status> {
        let mut tokens = self
            .model
            .tokenize(name, true)
            .map_err(|e| Status::internal(format!("tokenize {name}: {e}")))?;
        tokens.retain(|&t| self.model.piece(t, true) == name.as_bytes());
        Ok(tokens)
    }

    /// A prompt's tokens. `breaks` are a rendered chat's
    /// ([`chat::Rendered::breaks`]): with none, the whole text is read with
    /// its special tokens, which a raw prompt's sender writes on purpose.
    fn tokenize_prompt(
        &self,
        text: &str,
        breaks: &[usize],
    ) -> Result<Vec<aie_backend::Token>, Status> {
        let ours = match &self.candle {
            Some(m) => Some(m.tokenizer()),
            None => self.chat.tokenizer.as_ref(),
        };
        let tokens = match ours {
            _ if breaks.is_empty() => self.model.tokenize(text, true),
            Some(t) => t.tokenize_guarded(text, breaks),
            None => tokenize_apart(self.model.as_ref(), self.chat.bos, text, breaks),
        };
        tokens.map_err(|e| Status::invalid_argument(e.to_string()))
    }
}

/// [`aie_tokenizer::Tokenizer::tokenize_guarded`] by way of a tokenizer that
/// takes no breaks: the text is cut at each and the pieces tokenized one by
/// one, so no token is read across a cut. The tokens beside a cut may differ
/// from those of the whole text.
fn tokenize_apart(
    model: &dyn aie_backend::Model,
    bos: Option<aie_backend::Token>,
    text: &str,
    breaks: &[usize],
) -> aie_backend::Result<Vec<aie_backend::Token>> {
    // what the model puts around every text, to keep only around the whole
    let around = model.tokenize("", true)?;
    let before = usize::from(bos.is_some() && around.first() == bos.as_ref());
    let after = around.len() - before;
    let mut out = Vec::new();
    let mut start = 0;
    let ends = breaks.iter().copied().chain([text.len()]);
    for (i, end) in ends.enumerate() {
        let tokens = model.tokenize(&text[start..end], true)?;
        let from = if i == 0 { 0 } else { before };
        // a break may be at the very end, leaving an empty last piece
        let to = tokens.len() - if i == breaks.len() { 0 } else { after };
        out.extend_from_slice(&tokens[from..to]);
        start = end;
    }
    Ok(out)
}

#[derive(Clone)]
struct Service(Arc<Loaded>);

fn sampling(s: Option<pb::Sampling>) -> Sampling {
    match s {
        None => Sampling::default(),
        Some(s) => Sampling {
            temperature: s.temperature,
            top_k: s.top_k,
            top_p: s.top_p,
            min_p: s.min_p,
            seed: s.seed,
            presence_penalty: s.presence_penalty,
            frequency_penalty: s.frequency_penalty,
            count_scope: penalty_scope(s.count_scope, PenaltyScope::Output),
            // unset is 0 on the wire, and means off
            repetition_penalty: if s.repetition_penalty == 0.0 {
                1.0
            } else {
                s.repetition_penalty
            },
            repetition_scope: penalty_scope(s.repetition_scope, PenaltyScope::All),
            banned: Vec::new(),
        },
    }
}

fn penalty_scope(s: Option<pb::PenaltyScope>, unset: PenaltyScope) -> PenaltyScope {
    use pb::penalty_scope::Scope;
    match s.and_then(|s| s.scope) {
        None => unset,
        Some(Scope::Output(_)) => PenaltyScope::Output,
        Some(Scope::All(_)) => PenaltyScope::All,
        Some(Scope::Last(n)) => PenaltyScope::Last(n),
    }
}

impl Llm {
    /// What the backend can do with a request's penalties. llama.cpp applies
    /// none: it refuses those the request asked for, apart from the
    /// `repeat_penalty` of 1.1 that clients send unasked, and ignores a
    /// model's defaults with one warning.
    fn penalties(&self, sampling: &mut Sampling, requested: bool) -> Result<(), Status> {
        if self.candle.is_some() || !sampling.penalised() {
            return Ok(());
        }
        let usual = sampling.presence_penalty == 0.0
            && sampling.frequency_penalty == 0.0
            && (sampling.repetition_penalty - 1.1).abs() < 1e-6;
        if !usual {
            if requested {
                return Err(Status::invalid_argument(
                    "penalties are not supported on this backend (llama.cpp)",
                ));
            }
            self.penalties_warned.call_once(|| {
                eprintln!(
                    "warning: penalties are not supported on this backend (llama.cpp); \
                     ignoring them"
                );
            });
        }
        sampling.presence_penalty = 0.0;
        sampling.frequency_penalty = 0.0;
        sampling.repetition_penalty = 1.0;
        Ok(())
    }

    /// Whether to cap this reply's thinking. llama.cpp can't, nor can a
    /// template with other tags: a budget the request insists on is then
    /// refused, any other ignored with one warning.
    fn can_budget(&self, shape: &Shape, requested: bool) -> Result<bool, Status> {
        // thinking is switched off: nothing to cap
        if shape.start == (aie_constrain::Start::Answer { may_think: false }) {
            return Ok(false);
        }
        let why = if self.candle.is_none() {
            "this backend (llama.cpp)"
        } else if shape.think_tags.is_none() {
            "a model whose chat template doesn't use <think>...</think>"
        } else {
            return Ok(true);
        };
        if requested {
            return Err(Status::invalid_argument(format!(
                "thinking_token_budget is not supported on {why}"
            )));
        }
        self.budget_warned.call_once(|| {
            eprintln!("warning: thinking budgets are not supported on {why}; ignoring them");
        });
        Ok(false)
    }
}

#[tonic::async_trait]
impl Worker for Service {
    async fn status(
        &self,
        _: Request<pb::StatusRequest>,
    ) -> Result<Response<pb::StatusReply>, Status> {
        let mut st = self.0.status.clone();
        {
            let s = self.0.stats.lock().unwrap_or_else(|e| e.into_inner());
            st.requests = s.requests;
            st.prompt_tokens = s.prompt_tokens;
            st.cached_tokens = s.cached_tokens;
            st.completion_tokens = s.completion_tokens;
            st.prefill_ns = s.prefill_ns;
            st.decode_ns = s.decode_ns;
            st.last_prefill_tps = s.last_prefill_tps;
            st.last_decode_tps = s.last_decode_tps;
        }
        // by turns: the running ones and those that wait
        let taking_turns = |st: &mut pb::StatusReply, places: usize, running: usize| {
            let n = self.0.in_flight.load(Ordering::SeqCst) as u32;
            st.max_batch = places as u32;
            st.active_requests = running as u32;
            st.queued_requests = n.saturating_sub(st.active_requests);
        };
        let llm = match &self.0.kind {
            Kind::Llm(llm) => Some(llm),
            Kind::Speech(s) => {
                st.vision_unavailable = "speech models don't take pictures".into();
                let running = s.places.saturating_sub(s.turn.available_permits());
                taking_turns(&mut st, s.places, running);
                None
            }
        };
        if let Some(llm) = llm {
            match llm.images.check() {
                Ok(()) => st.vision = true,
                Err(e) => st.vision_unavailable = e.message().to_string(),
            }
            st.audio = llm.recordings.check().is_ok();
            match &llm.serving {
                Serving::Embed(e) => {
                    // one group is computed at a time
                    let running = usize::from(e.turn.available_permits() == 0);
                    taking_turns(&mut st, 1, running);
                }
                Serving::Queue { .. } => {
                    // one at a time: the first in flight runs, the rest wait
                    let n = self.0.in_flight.load(Ordering::SeqCst);
                    taking_turns(&mut st, 1, usize::from(n > 0));
                }
                Serving::Batch(e) => {
                    let s = e.stats();
                    st.max_batch = e.max_batch() as u32;
                    st.active_requests = s.active as u32;
                    st.queued_requests = s.queued as u32;
                    st.kv_blocks_total = s.kv_blocks_total as u64;
                    st.kv_blocks_free = s.kv_blocks_free as u64;
                }
            }
        }
        if let Some(m) = llm.and_then(|l| l.candle.as_ref()) {
            let c = m.expert_cache_stats();
            st.expert_cache_budget = c.budget;
            st.expert_cache_resident = c.resident_bytes;
            st.expert_cache_hits = c.hits;
            st.expert_cache_misses = c.misses;
            st.expert_cache_evictions = c.evictions;
            st.expert_cache_bytes_read = c.bytes_read;
            st.expert_cache_read_ns = c.read_ns;
            st.expert_cache_rejected = c.rejected;
        }
        st.ram_tier_json = serde_json::to_string(&ram_tier::status()).unwrap_or_default();
        st.host_json = numa::report_json(
            &self.0.topo,
            &self.0.host,
            self.0.threads,
            &self.0.model_files,
            self.0.host_alloc,
        );
        st.disk_tier_resident = self
            .0
            .disk_ranges
            .iter()
            .map(|(path, ranges)| aie_llama::residency::resident_file_bytes(path, ranges))
            .sum();
        Ok(Response::new(st))
    }

    async fn routing_profile(
        &self,
        _: Request<pb::RoutingProfileRequest>,
    ) -> Result<Response<pb::RoutingProfileReply>, Status> {
        let profile_json = self
            .0
            .llm()
            .ok()
            .and_then(|l| l.candle.as_ref())
            .and_then(|m| m.routing_usage())
            .and_then(|u| profile::from_usage(&u))
            .and_then(|p| serde_json::to_string(&p).ok())
            .unwrap_or_default();
        Ok(Response::new(pb::RoutingProfileReply { profile_json }))
    }

    async fn tokenize(
        &self,
        r: Request<pb::TokenizeRequest>,
    ) -> Result<Response<pb::TokenizeReply>, Status> {
        let req = r.into_inner();
        let chat = req.chat_json.is_some();
        let llm = self.0.llm()?;
        let (text, breaks, pictures) = match req.chat_json {
            // rendered and tokenized as `generate` would
            Some(j) => {
                let (r, _, pictures) = llm.render_chat_json(&j).await?;
                (r.prompt, r.breaks, pictures)
            }
            None => (req.text, Vec::new(), Vec::new()),
        };
        let mut tokens = llm.tokenize_prompt(&text, &breaks)?;
        if chat {
            dedupe_bos(&mut tokens, llm.chat.bos);
        }
        // the pictures are counted, not encoded; a count may pass the context
        if !pictures.is_empty() {
            let images = &llm.images;
            tokens = images.layout(tokens, pictures, u32::MAX).await?.tokens;
        }
        Ok(Response::new(pb::TokenizeReply { tokens }))
    }

    type EmbedStream = ReceiverStream<Result<pb::Embedding, Status>>;

    async fn embed(
        &self,
        r: Request<pb::EmbedRequest>,
    ) -> Result<Response<Self::EmbedStream>, Status> {
        embed::embed(&self.0, r.into_inner()).await
    }

    type SpeakStream = speech::SpeakEvents;

    async fn speak(
        &self,
        r: Request<pb::SpeakRequest>,
    ) -> Result<Response<Self::SpeakStream>, Status> {
        speech::speak(&self.0, r.into_inner()).await
    }

    type TranscribeStream = speech::Events;

    async fn transcribe(
        &self,
        r: Request<tonic::Streaming<pb::TranscribeRequest>>,
    ) -> Result<Response<Self::TranscribeStream>, Status> {
        speech::transcribe(&self.0, r.into_inner()).await
    }

    type GenerateStream = ReceiverStream<Result<pb::GenerateEvent, Status>>;

    async fn generate(
        &self,
        r: Request<pb::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        let req = r.into_inner();
        let llm = self.0.llm()?;
        if let Serving::Embed(e) = &llm.serving {
            return Err(e.cannot_generate());
        }
        let mut chat: Option<ChatStream> = None;
        // a raw prompt's answer starts at once
        let mut shape = Shape {
            start: aie_constrain::Start::Answer { may_think: false },
            tools: false,
            think_tags: None,
            channels: false,
        };
        // the grammar of the tool calls, where one holds them
        let mut calls = Grammar::Free;
        // a chat's pictures, in the order the template marks their places
        let mut pictures = Vec::new();
        let clips = req.audio;
        if !clips.is_empty() {
            if !matches!(req.input, Some(Input::ChatJson(_))) {
                return Err(Status::invalid_argument("audio needs a chat request"));
            }
            llm.recordings.check()?;
        }
        let (text, breaks) = match req.input {
            // used as is: whoever sends it writes the template's markup too
            Some(Input::Prompt(p)) => (p, Vec::new()),
            // plain role and content messages: the same path, without tools
            Some(Input::Chat(c)) => {
                let messages: Vec<serde_json::Value> = c
                    .messages
                    .into_iter()
                    .map(|m| serde_json::json!({ "role": m.role, "content": m.content }))
                    .collect();
                let t = llm
                    .chat
                    .template
                    .clone()
                    .map_err(Status::invalid_argument)?;
                let (r, _) = render(t, serde_json::json!({ "messages": messages })).await?;
                shape = Shape::of_chat(&r);
                chat = Some(ChatStream {
                    parser: chat::Parser::new(&r),
                    one_call: false,
                });
                (r.prompt, r.breaks)
            }
            Some(Input::ChatJson(j)) => {
                let (r, chat_req, found) = llm.render_chat_json(&j).await?;
                pictures = found;
                // building the grammar walks every tool's schema
                let ((grammar, one_call), r) = tokio::task::spawn_blocking(move || {
                    call_grammar(&chat_req, &r).map(|g| (g, r))
                })
                .await
                .map_err(|e| Status::internal(format!("tool calls: {e}")))??;
                calls = grammar;
                shape = Shape::of_chat(&r);
                chat = Some(ChatStream {
                    parser: chat::Parser::new(&r),
                    one_call,
                });
                (r.prompt, r.breaks)
            }
            None => return Err(Status::invalid_argument("no prompt or chat given")),
        };
        let mut prompt = llm.tokenize_prompt(&text, &breaks)?;
        // A template that writes `{{ bos_token }}` (Llama 3, Gemma, Mistral)
        // plus the tokenizer adding the model's BOS gives two: keep one.
        if chat.is_some() {
            dedupe_bos(&mut prompt, llm.chat.bos);
        }
        // Each picture's place becomes one token per patch of it, each
        // recording's one per frame. Encoding is left until the request is
        // known to fit. (A model takes one of the two.)
        let mut audio_tokens = 0;
        let unencoded = if !pictures.is_empty() {
            let taken = std::mem::take(&mut prompt);
            let images = &llm.images;
            let n_ctx = self.0.status.n_ctx;
            let mut layout = images.layout(taken, pictures, n_ctx).await?;
            prompt = std::mem::take(&mut layout.tokens);
            Some(Unencoded::Pictures(layout))
        } else if !clips.is_empty() {
            let taken = std::mem::take(&mut prompt);
            let n_ctx = self.0.status.n_ctx;
            let (placed, pending) = llm.recordings.layout(taken, clips, n_ctx)?;
            prompt = placed;
            audio_tokens = pending.tokens() as u32;
            Some(Unencoded::Recordings(pending))
        } else {
            None
        };
        // Refuse an oversized prompt here, before the stream starts, so the
        // daemon can answer with a client error instead of a stream that
        // fails (issue #13). Context::generate keeps its own check.
        if let Some(e) = context_overflow(prompt.len(), self.0.status.n_ctx) {
            return Err(e);
        }
        let max = if req.max_tokens == 0 {
            u32::MAX as usize
        } else {
            req.max_tokens as usize
        };
        let requested = req.sampling.as_ref().is_some_and(|s| s.penalties_requested);
        let mut sampling = sampling(req.sampling);
        llm.penalties(&mut sampling, requested)?;
        // Gemma 4 with thinking off: the prompt ends with a closed thought,
        // and the model must not open another
        if shape.channels && shape.start == (aie_constrain::Start::Answer { may_think: false }) {
            sampling.banned = llm.token_of(chat::GEMMA4_CHANNEL)?;
        }
        // a raw prompt's reply isn't read for reasoning, so has no cap
        let budget = match req.thinking_budget {
            Some(n)
                if chat.is_some() && llm.can_budget(&shape, req.thinking_budget_requested)? =>
            {
                shape.think_tags.map(|tags| (tags, n))
            }
            _ => None,
        };
        let start = shape.start;
        if req.json_schema.is_some()
            && let Some(why) = shape.refuses_schema()
        {
            return Err(Status::invalid_argument(why));
        }
        // a forced call leaves no answer for a JSON schema to hold
        let constraint = match (calls, &req.json_schema) {
            (Grammar::Forced(calls), _) => Some(constraint(llm, Holds::Calls(calls), shape).await?),
            (Grammar::Strict(calls), s) if llm.candle.is_some() => {
                Some(constraint(llm, Holds::Strict(s.as_deref(), calls), shape).await?)
            }
            (_, Some(s)) => Some(constraint(llm, Holds::Json(s), shape).await?),
            (Grammar::Strict(_), None) => {
                eprintln!("warning: strict tools aren't enforced on the llama.cpp backend");
                None
            }
            (Grammar::Free, None) => None,
        };
        let mut forced = None;
        let constraint = match budget {
            Some((tags, n)) => {
                let b = budgeted(llm, constraint, start, tags, (n, max)).await?;
                forced = Some(b.forced());
                Some(Box::new(b) as Box<dyn aie_backend::Constraint>)
            }
            None => constraint,
        };
        let stops = req.stop;
        let cache_key = req.cache_key;

        let job = Job {
            prompt,
            spans: Vec::new(),
            room: None,
            audio_tokens,
            max,
            sampling,
            constraint,
            forced,
            stops,
            cache_key,
            retain: !req.no_retain,
            chat,
        };
        // known before anything is generated, for a stream's first event
        let prompt_tokens = job.prompt.len() as u64;
        let events = match unencoded {
            Some(unencoded) => self.serve_after_encoding(llm, unencoded, job),
            None => self.serve(job)?,
        };
        let mut response = Response::new(events);
        response
            .metadata_mut()
            .insert(aie_proto::PROMPT_TOKENS, prompt_tokens.into());
        Ok(response)
    }
}

impl Service {
    /// Run a request whose pictures or recordings, if any, are encoded.
    fn serve(&self, job: Job) -> Result<Events, Status> {
        match &self.0.llm()?.serving {
            Serving::Queue { ctx, cache_owner } => Ok(self.serve_queued(ctx, cache_owner, job)),
            Serving::Batch(engine) => self.serve_batched(engine, job),
            Serving::Embed(e) => Err(e.cannot_generate()),
        }
    }

    /// Encode a request's pictures or recordings and then run it, all behind
    /// the stream returned: encoding takes seconds (minutes on the CPU), and
    /// recordings may wait for room, while the client gets its response's
    /// headers, and the daemon's keep-alives.
    /// What goes wrong from here on is the stream's error. A client that
    /// hangs up stops the wait, or the encoding before the next picture.
    fn serve_after_encoding(&self, llm: &Arc<Llm>, what: Unencoded, mut job: Job) -> Events {
        let (tx, rx) = mpsc::channel(64);
        let service = self.clone();
        let llm = llm.clone();
        // counted from now, so that an exit waits for it
        let counted = InFlight::new(&self.0);
        tokio::spawn(async move {
            let encoded = tokio::select! {
                e = llm.encode(what) => e,
                _ = tx.closed() => return,
            };
            let served = encoded.and_then(|(spans, room)| {
                job.spans = spans;
                job.room = room;
                service.serve(job)
            });
            // `serve` counts the request itself
            drop(counted);
            let mut events = match served {
                Ok(events) => events.into_inner(),
                Err(e) => {
                    let _ = tx.send(Err(e)).await;
                    return;
                }
            };
            // dropping `events` tells its sender the client has gone
            loop {
                let event = tokio::select! {
                    event = events.recv() => event,
                    _ = tx.closed() => return,
                };
                let Some(event) = event else { return };
                if tx.send(event).await.is_err() {
                    return;
                }
            }
        });
        ReceiverStream::new(rx)
    }
}

impl Llm {
    /// Render a `chat_json` request with the template it calls for. Also the
    /// request, and its pictures' data, taken out of it before rendering.
    async fn render_chat_json(
        &self,
        j: &str,
    ) -> Result<(chat::Rendered, serde_json::Value, Vec<String>), Status> {
        let mut v: serde_json::Value = serde_json::from_str(j)
            .map_err(|e| Status::invalid_argument(format!("chat request: {e}")))?;
        let pictures = images::take(&mut v).map_err(Status::invalid_argument)?;
        if !pictures.is_empty() {
            self.images.check()?;
        }
        let offers_tools =
            v["tools"].as_array().is_some_and(|t| !t.is_empty()) && v["tool_choice"] != "none";
        let t = match &self.chat.tool_template {
            Some(t) if offers_tools => t.clone(),
            _ => self
                .chat
                .template
                .clone()
                .map_err(Status::invalid_argument)?,
        };
        let (r, v) = render(t, v).await?;
        Ok((r, v, pictures))
    }
}

/// Where structured output starts in a request's text.
struct Shape {
    start: aie_constrain::Start,
    tools: bool,
    /// The template writes reasoning as `<think>...</think>`.
    think_tags: Option<chat::ThinkTags>,
    /// The output is in Gemma 4's channels, which the constraints don't
    /// know.
    channels: bool,
}

impl Shape {
    /// Why a JSON schema can't hold this answer, if it can't: it would hold
    /// Gemma 4's output from the first token, taking away the thought channel
    /// or any tool call.
    fn refuses_schema(&self) -> Option<&'static str> {
        if !self.channels {
            None
        } else if self.start == (aie_constrain::Start::Answer { may_think: true }) {
            Some("structured output with thinking on is not supported for this model")
        } else if self.tools {
            Some("structured output with tools is not supported for this model")
        } else {
            None
        }
    }

    fn of_chat(r: &chat::Rendered) -> Shape {
        let start = if let Some(may_think) = r.channels {
            aie_constrain::Start::Answer { may_think }
        } else if r.thinking_open {
            aie_constrain::Start::Reasoning
        } else {
            // a template that closed an empty think block turned thinking off
            aie_constrain::Start::Answer {
                may_think: !r.prompt.trim_end().ends_with("</think>"),
            }
        };
        Shape {
            start,
            tools: r.tools,
            think_tags: r.think_tags,
            channels: r.channels.is_some(),
        }
    }
}

/// What holds a chat's tool calls.
enum Grammar {
    Free,
    /// The calls `tool_choice` demands.
    Forced(aie_constrain::Schema),
    /// The calls the model chooses to make, as some tool is `strict`.
    Strict(aie_constrain::Schema),
}

/// The grammar of a chat's tool calls, and whether only one call may be
/// made.
fn call_grammar(req: &serde_json::Value, r: &chat::Rendered) -> Result<(Grammar, bool), Status> {
    let one_call = req["parallel_tool_calls"] == false;
    let forced = chat::forced_call(req).map_err(Status::invalid_argument)?;
    let strict = |name: &str| {
        req["strict_tools"]
            .as_array()
            .is_some_and(|s| s.iter().any(|n| n == name))
    };
    let named = forced.as_ref().and_then(|f| f.name);
    let tools: Vec<aie_constrain::Tool<'_>> = r
        .tool_specs
        .iter()
        .filter_map(|t| {
            let f = t.get("function").unwrap_or(t);
            let name = f["name"].as_str()?;
            Some(aie_constrain::Tool {
                name,
                parameters: &f["parameters"],
                strict: strict(name),
            })
        })
        .filter(|t| named.is_none_or(|n| n == t.name))
        .collect();
    let Some(forced) = forced else {
        // the model's own calls: held where a tool is strict, if the
        // template's way of writing them is known
        let (Some(syntax), true) = (r.call_syntax, tools.iter().any(|t| t.strict)) else {
            return Ok((Grammar::Free, one_call));
        };
        // the others' arguments stay free: no schema of theirs is used
        let null = serde_json::Value::Null;
        let tools: Vec<_> = tools
            .into_iter()
            .map(|t| aie_constrain::Tool {
                parameters: if t.strict { t.parameters } else { &null },
                ..t
            })
            .collect();
        return aie_constrain::Schema::tool_calls(syntax, &tools, false)
            .map(|g| (Grammar::Strict(g), one_call))
            .map_err(Status::invalid_argument);
    };
    if tools.is_empty() {
        return Err(Status::invalid_argument(match forced.name {
            Some(n) => format!("tool_choice names no tool: {n:?}"),
            None => "tool_choice required needs tools".to_string(),
        }));
    }
    let syntax = r.call_syntax.ok_or_else(|| {
        Status::invalid_argument("tool_choice required is not supported for this model's template")
    })?;
    aie_constrain::Schema::tool_calls(syntax, &tools, forced.parallel)
        .map(|g| (Grammar::Forced(g), one_call))
        .map_err(|e| Status::invalid_argument(format!("tool_choice: {e}")))
}

/// What a constraint holds the answer to.
enum Holds<'a> {
    Json(&'a str),
    Calls(aie_constrain::Schema),
    /// The model's own calls, and the rest of the answer to a schema if one
    /// is given.
    Strict(Option<&'a str>, aie_constrain::Schema),
}

/// The model's tokens as constraints need them, read on first use.
async fn vocab(
    llm: &Arc<Llm>,
    candle: Arc<aie_candle::Model>,
) -> Result<Arc<aie_constrain::Vocab>, Status> {
    let llm = llm.clone();
    tokio::task::spawn_blocking(move || {
        llm.vocab
            .get_or_init(|| {
                Arc::new(aie_constrain::Vocab::new(
                    candle.tokenizer().n_vocab(),
                    |t, special| llm.model.piece(t, special),
                    |t| candle.is_eog(t),
                ))
            })
            .clone()
    })
    .await
    .map_err(|e| Status::internal(format!("reading the vocabulary: {e}")))
}

/// `inner` with the reasoning held to `budget` tokens, of a reply of at most
/// `max`: a budget that ends inside it leaves room to close the reasoning.
async fn budgeted(
    llm: &Arc<Llm>,
    inner: Option<Box<dyn aie_backend::Constraint>>,
    start: aie_constrain::Start,
    tags: chat::ThinkTags,
    (budget, max): (u32, usize),
) -> Result<aie_constrain::ThinkingBudget, Status> {
    let candle = llm
        .candle
        .clone()
        .ok_or_else(|| Status::internal("a thinking budget needs the candle backend"))?;
    let vocab = vocab(llm, candle).await?;
    let own_line = tags == chat::ThinkTags::OwnLine;
    let close = llm.think_close[usize::from(own_line)].get_or_init(|| {
        let tokenize = |s: &str| llm.model.tokenize(s, false).ok();
        aie_constrain::ThinkClose::new(&vocab, own_line, tokenize).map(Arc::new)
    });
    let close = close
        .clone()
        .ok_or_else(|| Status::internal("the model can't tokenize </think>"))?;
    let budget = within(budget, max, close.len());
    Ok(aie_constrain::ThinkingBudget::new(
        vocab, close, inner, start, budget,
    ))
}

/// The budget, or less if the reply's `max` tokens would end before the
/// `close` tokens after it. One of `max` or more never comes into play.
fn within(budget: u32, max: usize, close: usize) -> u32 {
    if budget as usize >= max {
        return budget;
    }
    let room = u32::try_from(max.saturating_sub(close)).unwrap_or(u32::MAX);
    budget.min(room)
}

/// The token mask that holds a request's answer.
async fn constraint(
    llm: &Arc<Llm>,
    holds: Holds<'_>,
    shape: Shape,
) -> Result<Box<dyn aie_backend::Constraint>, Status> {
    let Some(candle) = llm.candle.clone() else {
        return Err(Status::invalid_argument(match holds {
            Holds::Json(_) | Holds::Strict(..) => {
                "structured output (format / response_format) is not supported on this \
                 backend (llama.cpp)"
            }
            Holds::Calls(_) => "tool_choice required is not supported on this backend (llama.cpp)",
        }));
    };
    let parse = |s: &str| {
        aie_constrain::Schema::parse(s)
            .map_err(|e| Status::invalid_argument(format!("unsupported JSON schema: {e}")))
    };
    // the schema is compiled before the vocabulary is read
    let answer = match &holds {
        Holds::Json(s) | Holds::Strict(Some(s), _) => Some(parse(s)?),
        _ => None,
    };
    let vocab = vocab(llm, candle).await?;
    use aie_constrain::TokenConstraint;
    let Shape { start, tools, .. } = shape;
    Ok(Box::new(match (holds, answer) {
        (Holds::Calls(calls), _) => TokenConstraint::tool_calls(vocab, calls, start),
        (Holds::Strict(_, calls), Some(answer)) => {
            TokenConstraint::new(vocab, answer, start, tools).with_calls(calls)
        }
        (Holds::Strict(_, calls), None) => TokenConstraint::strict_calls(vocab, calls, start),
        (Holds::Json(_), answer) => {
            let answer = answer.ok_or_else(|| Status::internal("no schema to hold"))?;
            TokenConstraint::new(vocab, answer, start, tools)
        }
    }))
}

/// A request's pictures or recordings, not yet encoded.
enum Unencoded {
    Pictures(images::Layout),
    Recordings(recordings::Pending),
}

impl Llm {
    /// The spans of `what`, and what recordings' embeddings take of their
    /// room.
    async fn encode(
        &self,
        what: Unencoded,
    ) -> Result<(Vec<aie_backend::EmbedSpan>, Option<OwnedSemaphorePermit>), Status> {
        match what {
            Unencoded::Pictures(layout) => Ok((self.images.encode(layout).await?, None)),
            Unencoded::Recordings(pending) => {
                let (spans, room) = self.recordings.encode(pending).await?;
                Ok((spans, Some(room)))
            }
        }
    }
}

/// A request ready to run: the prompt is tokenized and the options read.
struct Job {
    prompt: Vec<aie_backend::Token>,
    /// The pictures at their places in `prompt`; only the batch path takes any.
    spans: Vec<aie_backend::EmbedSpan>,
    /// Held while the recordings' embeddings are.
    room: Option<OwnedSemaphorePermit>,
    audio_tokens: u32,
    /// `max_tokens`, with 0 (no limit) already turned into a big number.
    max: usize,
    sampling: Sampling,
    constraint: Option<Box<dyn aie_backend::Constraint>>,
    /// Whether a thinking budget wrote the last token.
    forced: Option<Arc<AtomicBool>>,
    stops: Vec<String>,
    cache_key: Option<u64>,
    /// Keep the cache for a later request with the same key (batch path).
    retain: bool,
    chat: Option<ChatStream>,
}

/// Counts a request in `Loaded::in_flight` while it lives.
struct InFlight(Arc<Loaded>);

impl InFlight {
    fn new(loaded: &Arc<Loaded>) -> InFlight {
        loaded.in_flight.fetch_add(1, Ordering::SeqCst);
        InFlight(loaded.clone())
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        self.0.in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

/// The end of the error for a request that came to a worker which is about to
/// exit; the daemon asks a fresh one instead.
pub const RESTARTS: &str = "; the worker restarts";

type Events = ReceiverStream<Result<pb::GenerateEvent, Status>>;

fn event(e: Event) -> Result<pb::GenerateEvent, Status> {
    Ok(pb::GenerateEvent { event: Some(e) })
}

impl Service {
    /// Run a request on the single context, after the ones before it.
    fn serve_queued(
        &self,
        ctx: &Arc<Mutex<Box<dyn aie_backend::Session>>>,
        cache_owner: &Arc<std::sync::Mutex<Option<u64>>>,
        job: Job,
    ) -> Events {
        let (tx, rx) = mpsc::channel(64);
        let loaded = self.0.clone();
        let (ctx, owner) = (ctx.clone(), cache_owner.clone());
        // counted from now, not from when the task first runs
        let counted = InFlight::new(&loaded);
        tokio::spawn(async move {
            let _counted = counted;
            // One request at a time: wait for the context. tokio's mutex is
            // fair, so waiting requests run in the order they arrived (#19).
            // One whose client hangs up while waiting leaves the queue.
            let mut ctx = tokio::select! {
                ctx = ctx.lock_owned() => ctx,
                _ = tx.closed() => return,
            };
            let tx2 = tx.clone();
            let result = tokio::task::spawn_blocking(move || {
                // Reuse the cache only within one client session: another
                // client's could tell from cached_tokens how much of its
                // prompt matched the last one.
                // `ctx` is ours alone here, so the owner can be read, the
                // cache cleared and the owner set in separate steps: the lock
                // isn't held while clearing, and the new owner is recorded
                // only once the old content is gone.
                let lock = || {
                    owner
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                };
                if !reuses_cache(*lock(), job.cache_key) {
                    ctx.clear();
                }
                *lock() = job.cache_key;
                let send = move |e: Event| tx2.blocking_send(event(e)).is_ok();
                let mut stream = RequestStream::new(loaded, job.stops, job.chat, job.forced, send);
                stream.audio_tokens = job.audio_tokens;
                let g = ctx.generate_constrained(
                    &job.prompt,
                    job.max,
                    &job.sampling,
                    job.constraint,
                    &mut |t| stream.on_token(t),
                )?;
                Ok::<_, aie_backend::Error>(stream.finish(&g))
            })
            .await;
            let last = match result {
                Ok(Ok(done)) => event(Event::Done(done)),
                Ok(Err(e)) => Err(Status::internal(e.to_string())),
                Err(e) => Err(Status::internal(format!("generation panicked: {e}"))),
            };
            let _ = tx.send(last).await;
        });
        ReceiverStream::new(rx)
    }

    /// Hand a request to the batching engine, which runs it together with
    /// the others. The engine calls back on its own thread, which must never
    /// wait for a slow client: events go into an unbounded channel, and a
    /// task forwards them to the client's stream, setting `cancel` when the
    /// client hangs up.
    fn serve_batched(
        &self,
        engine: &Arc<dyn aie_backend::Engine>,
        job: Job,
    ) -> Result<Events, Status> {
        let (utx, mut urx) = mpsc::unbounded_channel();
        let cancel = Arc::new(AtomicBool::new(false));
        // `on_token` and `done` run one after the other on the engine's
        // thread, and both need the stream: `done` takes it out to finish it.
        let send = {
            let utx = utx.clone();
            move |e: Event| utx.send(event(e)).is_ok()
        };
        let mut stream = RequestStream::new(self.0.clone(), job.stops, job.chat, job.forced, send);
        stream.audio_tokens = job.audio_tokens;
        let stream = Arc::new(std::sync::Mutex::new(Some(stream)));
        let on_token = {
            let stream = stream.clone();
            Box::new(move |t| {
                let mut s = stream
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                s.as_mut().is_some_and(|s| s.on_token(t))
            })
        };
        let eng = engine.clone();
        let loaded = self.0.clone();
        // counted until the engine is done with the request
        let counted = InFlight::new(&self.0);
        // dropped with `done`, when the engine has let the request go
        let room = job.room;
        let done = Box::new(
            move |result: aie_backend::Result<aie_backend::Generation>| {
                let _counted = counted;
                let _room = room;
                let taken = stream
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take();
                let last = match (result, taken) {
                    (Ok(g), Some(s)) => event(Event::Done(s.finish(&g))),
                    (Ok(_), None) => Err(Status::internal("request finished twice")),
                    (Err(e), _) => {
                        if let Some(why) = eng.failed() {
                            exit_soon(&loaded, &format!("the batching engine failed: {why}"));
                        }
                        Err(Status::internal(e.to_string()))
                    }
                };
                let _ = utx.send(last);
            },
        );
        let request = aie_backend::Request {
            prompt: job.prompt,
            spans: job.spans,
            max_tokens: job.max,
            sampling: job.sampling,
            constraint: job.constraint,
            cache_key: job.cache_key,
            retain: job.retain,
            cancel: cancel.clone(),
            on_token,
            done,
        };
        if let Err(e) = engine.submit(request) {
            if let Some(why) = engine.failed() {
                exit_soon(&self.0, &format!("the batching engine has stopped: {why}"));
                return Err(Status::internal(format!("{e}{RESTARTS}")));
            }
            // a request the pool is too small for is a limit of this
            // server, not a mistake of the client's
            return Err(if e.is_kv_exhausted() {
                Status::resource_exhausted(e.to_string())
            } else {
                Status::invalid_argument(e.to_string())
            });
        }
        let (tx, rx) = mpsc::channel(64);
        tokio::spawn(async move {
            // whether the client has had its last event (`Done` or an error)
            let mut terminal = false;
            loop {
                tokio::select! {
                    ev = urx.recv() => match ev {
                        Some(ev) => {
                            terminal |= !matches!(
                                &ev,
                                Ok(pb::GenerateEvent { event: Some(e) })
                                    if !matches!(e, Event::Done(_))
                            );
                            if tx.send(ev).await.is_err() { break }
                        }
                        // the engine is done with the request
                        None => {
                            if !terminal {
                                let _ = tx
                                    .send(Err(Status::internal("engine dropped the request")))
                                    .await;
                            }
                            return;
                        }
                    },
                    _ = tx.closed() => break,
                }
            }
            // the client hung up: stop the request, free its place
            cancel.store(true, Ordering::SeqCst);
        });
        Ok(ReceiverStream::new(rx))
    }
}

/// The engine behind the batcher is dead. Candle's kernel thread pool is a
/// process-wide static that a panic inside a kernel poisons for good, so a
/// new engine would die at its first step: only a new process recovers. Exit
/// shortly (so the reply to the request that found out can go out); the
/// daemon forgets a worker whose process has exited and starts a new one
/// with the next request.
fn exit_soon(loaded: &Arc<Loaded>, why: &str) {
    use std::time::{Duration, Instant};
    eprintln!(
        "fatal: {why}; exiting so the daemon starts a fresh worker ({})",
        aie_sys::rfc3339(std::time::SystemTime::now())
    );
    let loaded = loaded.clone();
    std::thread::spawn(move || {
        // wait for the requests in flight to get their error, at most 5 s
        let limit = Instant::now() + Duration::from_secs(5);
        while loaded.in_flight.load(Ordering::SeqCst) > 0 && Instant::now() < limit {
            std::thread::sleep(Duration::from_millis(50));
        }
        // and a moment for the last replies to leave
        std::thread::sleep(Duration::from_millis(100));
        std::process::exit(1);
    });
}

/// `OutOfRange` when a prompt of `prompt_len` tokens leaves no room to
/// generate in a context of `n_ctx`.
fn context_overflow(prompt_len: usize, n_ctx: u32) -> Option<Status> {
    (prompt_len >= n_ctx as usize).then(|| {
        Status::out_of_range(format!(
            "prompt is {prompt_len} tokens, context is {n_ctx}; shorten the conversation or load the model with a larger n_ctx"
        ))
    })
}

/// Load, then serve on `socket` until the process is killed.
pub async fn run(cfg: Config, socket: &Path) -> Result<(), String> {
    // The worker's stderr is its log file (logs/<model>.log): keep
    // llama.cpp's load lines there (buffer sizes per device, KV and compute
    // buffers), not only when a load fails (issue #12).
    aie_llama::log::set_echo_level(aie_llama::log::Level::Info);
    let loaded = tokio::task::spawn_blocking(move || load(&cfg))
        .await
        .map_err(|e| e.to_string())??;
    // after the load, only what's worth a look: the log would otherwise grow
    // with every request's routine lines
    aie_llama::log::set_echo_level(aie_llama::log::Level::Warn);
    let _ = std::fs::remove_file(socket);
    let listener =
        tokio::net::UnixListener::bind(socket).map_err(|e| format!("{}: {e}", socket.display()))?;
    tonic::transport::Server::builder()
        .add_service(
            WorkerServer::new(Service(Arc::new(loaded)))
                .max_decoding_message_size(MAX_MESSAGE_BYTES)
                .max_encoding_message_size(MAX_MESSAGE_BYTES),
        )
        .serve_with_incoming(UnixListenerStream::new(listener))
        .await
        .map_err(|e| e.to_string())
}

/// Connect to a worker's socket.
pub async fn connect(
    socket: &Path,
) -> Result<pb::worker_client::WorkerClient<tonic::transport::Channel>, tonic::transport::Error> {
    let path = socket.to_path_buf();
    // The URI is required by tonic but unused: the connector dials the socket.
    let channel = tonic::transport::Endpoint::from_static("http://worker.local")
        .connect_with_connector(tower::service_fn(move |_| {
            let path = path.clone();
            async move {
                Ok::<_, std::io::Error>(hyper_util::rt::TokioIo::new(
                    tokio::net::UnixStream::connect(path).await?,
                ))
            }
        }))
        .await?;
    Ok(client(channel))
}

/// A worker's client over `channel`, with the protocol's message limit.
pub fn client(
    channel: tonic::transport::Channel,
) -> pb::worker_client::WorkerClient<tonic::transport::Channel> {
    pb::worker_client::WorkerClient::new(channel)
        .max_decoding_message_size(MAX_MESSAGE_BYTES)
        .max_encoding_message_size(MAX_MESSAGE_BYTES)
}

/// Whether a request with `key` may reuse the cache that a request with
/// `owner` left: only when both come from the same client session, or
/// neither has one (requests without a session share one cache).
fn reuses_cache(owner: Option<u64>, key: Option<u64>) -> bool {
    owner == key
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_schema_is_refused_where_it_would_silence_gemma4() {
        let refusal = |channels, tools| {
            let r = chat::Rendered {
                prompt: String::new(),
                breaks: Vec::new(),
                thinking_open: false,
                think_tags: None,
                tools,
                tool_specs: Vec::new(),
                call_syntax: None,
                channels,
            };
            super::Shape::of_chat(&r).refuses_schema()
        };
        assert!(refusal(Some(true), false).unwrap().contains("thinking"));
        assert!(refusal(Some(false), true).unwrap().contains("tools"));
        assert_eq!(refusal(Some(false), false), None);
        assert_eq!(refusal(None, true), None);
    }

    #[test]
    fn host_buffer_weights_are_those_in_process_memory() {
        use aie_llama::verify::{Report, Where};
        let found = [
            Where::Buffer("CPU".into()),
            Where::Buffer("CPU_REPACK".into()),
            Where::Buffer("CUDA_Host".into()),
            Where::Buffer("CPU_Mapped".into()),
            Where::Tier(Tier::Ram),
            Where::Tier(Tier::Disk),
            Where::Tier(Tier::Gpu(0)),
            Where::HostViaCopy,
        ];
        let part = |i: usize| aie_anatomy::Part {
            name: format!("t{i}"),
            subsystem: aie_anatomy::Subsystem::Other,
            layer: None,
            ty: aie_gguf::GgmlType::F32,
            bytes: 1 << i,
        };
        // one more part than found: a tensor the check never saw
        let parts: Vec<_> = (0..=found.len()).map(part).collect();
        let report = Report {
            weights: parts.iter().map(|p| p.name.clone()).zip(found).collect(),
            ..Default::default()
        };
        assert_eq!(host_weight_bytes(&report, &parts), 1 + 2 + 4);
    }

    #[test]
    fn a_thinking_budget_leaves_room_to_close() {
        assert_eq!(within(1024, 4096, 24), 1024);
        assert_eq!(within(1024, 1040, 24), 1016);
        assert_eq!(within(5, 10, 24), 0);
        // the reply ends first: nothing to cap
        assert_eq!(within(8192, 1000, 24), 8192);
        assert_eq!(within(8192, u32::MAX as usize, 24), 8192);
    }

    #[test]
    fn the_backend_comes_from_the_intent_and_defaults_to_auto() {
        use super::{Config, Placement};
        use aie_plan::{Backend, Intent, Tier};
        let with = |placement| Config {
            model: "m.gguf".into(),
            placement,
            pin: Default::default(),
            context: Default::default(),
            reclaim: Default::default(),
            candle: Default::default(),
            bundle: None,
            codec: None,
        };
        let mut intent = Intent::all_on(Tier::Ram, 128);
        assert_eq!(
            with(Placement::Intent {
                intent: intent.clone()
            })
            .backend(),
            Backend::Auto
        );
        intent.backend = Backend::Candle;
        assert_eq!(
            with(Placement::Intent { intent }).backend(),
            Backend::Candle
        );
        let auto = Placement::Auto {
            n_ctx_min: 1,
            margin: 0,
        };
        assert_eq!(with(auto).backend(), Backend::Auto);
    }

    #[test]
    fn a_doubled_bos_is_dropped() {
        let mut p = vec![1, 1, 5];
        super::dedupe_bos(&mut p, Some(1));
        assert_eq!(p, [1, 5]);
        let mut p = vec![1, 5];
        super::dedupe_bos(&mut p, Some(1));
        assert_eq!(p, [1, 5]);
        let mut p = vec![1, 1];
        super::dedupe_bos(&mut p, None);
        assert_eq!(p, [1, 1]);
    }

    use super::*;
    use aie_anatomy::{Anatomy, Part, Subsystem};
    use aie_plan::Tier;
    use verify::{Report, Where};

    fn part(name: &str, subsystem: Subsystem, layer: Option<u32>, bytes: u64) -> Part {
        Part {
            name: name.into(),
            subsystem,
            layer,
            ty: aie_gguf::GgmlType::F32,
            bytes,
        }
    }

    /// A model that half fills each of two 32 GiB GPUs, moved onto GPU 0
    /// alone: 20 GiB of weights against the 16 GiB free while it's loaded.
    #[test]
    fn a_loaded_model_can_be_moved_into_the_memory_it_frees() {
        const G: u64 = 1 << 30;
        let a = Anatomy {
            architecture: "t".into(),
            layers: 2,
            embedding_len: None,
            context_train: None,
            moe: None,
            kv: None,
            kv_heads_by_layer: Vec::new(),
            recurrent: None,
            indexer_kv_len: 0,
            parts: vec![
                part("blk.0.attn_q.weight", Subsystem::Attention, Some(0), 10 * G),
                part("blk.1.attn_q.weight", Subsystem::Attention, Some(1), 10 * G),
            ],
        };
        let cap = |name: &str, total: u64, free: u64| aie_plan::fit::Capacity {
            name: name.into(),
            total,
            free,
        };
        let now = aie_plan::fit::Machine {
            gpus: vec![cap("CUDA0", 32 * G, 16 * G), cap("CUDA1", 32 * G, 16 * G)],
            ram: cap("RAM", 64 * G, 32 * G),
        };
        let intent = aie_plan::Intent::all_on(Tier::Gpu(0), 512).resolved(aie_plan::Engine::Llama);
        // against what's free now, it doesn't fit
        let err = plan_intent(&a, &intent, &now).unwrap_err();
        assert!(err.contains("DOES NOT FIT"), "{err}");
        // with the 15 GiB per GPU the loaded copy frees, it does
        let reclaim = [("CUDA0".to_string(), 15 * G), ("CUDA1".to_string(), 15 * G)].into();
        let then = with_reclaimed(now.clone(), &reclaim);
        assert_eq!((then.gpus[0].free, then.ram.free), (31 * G, 32 * G));
        let (plan, _) = plan_intent(&a, &intent, &then).unwrap();
        assert_eq!(plan.layer_home, vec![Tier::Gpu(0); 2]);
        // and never more than the device has
        let too_much = [("CUDA0".to_string(), 64 * G)].into();
        assert_eq!(with_reclaimed(now, &too_much).gpus[0].free, 32 * G);
    }

    #[test]
    fn automatic_placement_records_what_was_measured() {
        let a = Anatomy {
            architecture: "t".into(),
            layers: 3,
            embedding_len: None,
            context_train: None,
            moe: None,
            kv: None,
            kv_heads_by_layer: Vec::new(),
            recurrent: None,
            indexer_kv_len: 0,
            parts: vec![
                part("token_embd", Subsystem::Embeddings, None, 10),
                part("blk.0.attn_q", Subsystem::Attention, Some(0), 10),
                part("blk.0.attn_norm", Subsystem::Norms, Some(0), 1),
                part("blk.0.ffn_up", Subsystem::DenseFfn, Some(0), 10),
                part("blk.1.attn_norm", Subsystem::Norms, Some(1), 1),
                part("blk.1.rope_freqs", Subsystem::Other, Some(1), 10),
                part("blk.1.ffn_up_exps", Subsystem::RoutedExperts, Some(1), 10),
                part("blk.2.attn_q", Subsystem::Attention, Some(2), 10),
                part("blk.2.ffn_up", Subsystem::DenseFfn, Some(2), 10),
                part("output", Subsystem::OutputHead, None, 10),
            ],
        };
        // The prediction: all on disk, every layer in RAM (issue #14, case 1).
        let predicted = Plan {
            layer_home: vec![Tier::Ram; 3],
            tensors: a
                .parts
                .iter()
                .map(|p| (p.name.clone(), Tier::Disk))
                .collect(),
            n_ctx: 1,
            expert_cache_bytes: 0,
            expert_ram_cache_bytes: 0,
            allow_repack: false,
            host_node: None,
            expert_tiers: Default::default(),
        };
        let report = Report {
            weights: [
                ("token_embd", Where::Tier(Tier::Disk)),
                ("blk.0.attn_q", Where::Tier(Tier::Gpu(0))),
                // split across GPUs: the layer goes where most bytes are
                ("blk.0.attn_norm", Where::Tier(Tier::Gpu(1))),
                ("blk.0.ffn_up", Where::HostViaCopy),
                ("blk.1.attn_norm", Where::Tier(Tier::Gpu(1))),
                // not attention or norms: doesn't move the layer
                ("blk.1.rope_freqs", Where::Tier(Tier::Gpu(0))),
                ("blk.1.ffn_up_exps", Where::Tier(Tier::Disk)),
                ("blk.2.attn_q", Where::Buffer("CPU_REPACK".into())),
                ("blk.2.ffn_up", Where::Buffer("CUDA_Split".into())),
            ]
            .into_iter()
            .map(|(n, w)| (n.to_string(), w))
            .collect(),
            unseen: vec!["output".into()],
            ..Default::default()
        };
        let (plan, unmeasured) = measured_plan(predicted, &report, &a);
        assert_eq!(plan.tensors["blk.0.attn_q"], Tier::Gpu(0));
        // seen only through a copy: where in host memory isn't known, so
        // the prediction stands (and it counts as unmeasured)
        assert_eq!(plan.tensors["blk.0.ffn_up"], Tier::Disk);
        // a host buffer of llama.cpp's own (a repacked copy) is RAM it uses
        assert_eq!(plan.tensors["blk.2.attn_q"], Tier::Ram);
        // a device buffer outside the tiers and an unread weight keep the
        // prediction, and say so
        assert_eq!(plan.tensors["blk.2.ffn_up"], Tier::Disk);
        assert_eq!(plan.tensors["output"], Tier::Disk);
        assert_eq!(unmeasured, 3);
        // layer 2's attention is in host memory: at home in RAM
        assert_eq!(plan.layer_home, vec![Tier::Gpu(0), Tier::Gpu(1), Tier::Ram]);
    }

    #[test]
    fn a_tie_between_gpus_goes_to_the_lowest() {
        let a = Anatomy {
            architecture: "t".into(),
            layers: 1,
            embedding_len: None,
            context_train: None,
            moe: None,
            kv: None,
            kv_heads_by_layer: Vec::new(),
            recurrent: None,
            indexer_kv_len: 0,
            parts: vec![
                part("blk.0.attn_q", Subsystem::Attention, Some(0), 5),
                part("blk.0.attn_k", Subsystem::Attention, Some(0), 5),
            ],
        };
        let predicted = Plan {
            layer_home: vec![Tier::Ram],
            tensors: Default::default(),
            n_ctx: 1,
            expert_cache_bytes: 0,
            expert_ram_cache_bytes: 0,
            allow_repack: false,
            host_node: None,
            expert_tiers: Default::default(),
        };
        let report = Report {
            weights: [
                ("blk.0.attn_q".to_string(), Where::Tier(Tier::Gpu(1))),
                ("blk.0.attn_k".to_string(), Where::Tier(Tier::Gpu(0))),
            ]
            .into(),
            ..Default::default()
        };
        let (plan, _) = measured_plan(predicted, &report, &a);
        assert_eq!(plan.layer_home, vec![Tier::Gpu(0)]);
    }

    fn shard(path: &str, tensors: &[&str]) -> aie_gguf::Shard {
        let mut w = aie_gguf::write::Writer::new();
        for t in tensors {
            w = w.tensor(*t, aie_gguf::GgmlType::F32, &[8]);
        }
        let gguf = aie_gguf::Gguf::from_reader(&w.header().unwrap()[..]).unwrap();
        aie_gguf::Shard {
            path: path.into(),
            gguf,
        }
    }

    #[test]
    fn disk_ranges_are_per_file_of_a_split_model() {
        let shards = [shard("/m-1.gguf", &["a", "b"]), shard("/m-2.gguf", &["c"])];
        let plan = Plan {
            layer_home: vec![],
            tensors: [("a", Tier::Gpu(0)), ("b", Tier::Disk), ("c", Tier::Disk)]
                .into_iter()
                .map(|(n, t)| (n.to_string(), t))
                .collect(),
            n_ctx: 0,
            expert_cache_bytes: 0,
            expert_ram_cache_bytes: 0,
            allow_repack: false,
            host_node: None,
            expert_tiers: Default::default(),
        };
        let r = disk_ranges(&shards, &plan);
        let off = |s: &aie_gguf::Shard, n: &str| s.gguf.file_offset(s.gguf.tensor(n).unwrap());
        assert_eq!(
            r,
            [
                (PathBuf::from("/m-1.gguf"), vec![(off(&shards[0], "b"), 32)]),
                (PathBuf::from("/m-2.gguf"), vec![(off(&shards[1], "c"), 32)]),
            ]
        );
    }

    fn dev(name: &str, gpu: bool, free_gib: f64, total_gib: f64) -> aie_llama::Device {
        let b = |g: f64| (g * (1u64 << 30) as f64) as u64;
        aie_llama::Device {
            name: name.into(),
            description: String::new(),
            free: b(free_gib),
            total: b(total_gib),
            is_gpu: gpu,
            pci_bus_id: None,
        }
    }

    #[test]
    fn warns_about_a_gpu_another_process_holds() {
        let devices = [
            dev("CPU", false, 1.0, 64.0),
            dev("CUDA0", true, 5.7, 31.7),
            dev("CUDA1", true, 31.2, 31.7),
            dev("CUDA2", true, 2.0, 31.7),
        ];
        let used = ["CUDA0".to_string(), "CUDA1".to_string()];
        let w = busy_gpu_warnings(&devices, &used);
        // CUDA2 is full too, but this load puts nothing on it
        assert_eq!(
            w,
            [
                "CUDA0: 5.7 of 31.7 GiB free at load (26.0 GiB already in use or reserved, by other processes or other models this engine has loaded)"
            ]
        );
    }

    #[test]
    fn the_cache_is_reused_only_within_one_session() {
        assert!(reuses_cache(Some(7), Some(7)));
        assert!(!reuses_cache(Some(7), Some(8)));
        assert!(!reuses_cache(None, Some(7)));
        assert!(!reuses_cache(Some(7), None));
        assert!(reuses_cache(None, None));
    }

    fn json(s: &str) -> serde_json::Value {
        serde_json::from_str(s).unwrap()
    }

    /// What the OpenAI API's `required` and named choices rely on.
    #[test]
    fn a_forced_call_with_no_tools_is_refused() {
        let r = chat::Rendered {
            prompt: String::new(),
            breaks: Vec::new(),
            thinking_open: false,
            think_tags: None,
            tools: false,
            tool_specs: Vec::new(),
            call_syntax: Some(aie_constrain::CallSyntax::Json),
            channels: None,
        };
        for choice in [
            r#""required""#,
            r#"{"type":"function","function":{"name":"f"}}"#,
        ] {
            let req = format!(r#"{{"tool_choice":{choice},"tools":[]}}"#);
            let e = call_grammar(&json(&req), &r).map(|_| ()).unwrap_err();
            assert_eq!(e.code(), tonic::Code::InvalidArgument, "{choice}");
        }
    }

    #[test]
    fn the_models_own_calls_are_held_where_a_tool_is_strict() {
        use aie_constrain::CallSyntax;
        let tool = |name: &str, parameters: serde_json::Value| {
            serde_json::json!({ "type": "function",
                "function": { "name": name, "parameters": parameters } })
        };
        let text =
            serde_json::json!({ "type": "object", "properties": { "a": { "type": "string" } } });
        let mut r = chat::Rendered {
            prompt: String::new(),
            thinking_open: false,
            think_tags: None,
            breaks: Vec::new(),
            tools: true,
            tool_specs: vec![tool("f", text.clone()), tool("g", text)],
            call_syntax: Some(CallSyntax::Xml),
            channels: None,
        };
        let strict = |r: &chat::Rendered, req: &str| {
            matches!(call_grammar(&json(req), r).unwrap().0, Grammar::Strict(_))
        };
        assert!(strict(&r, r#"{"strict_tools":["f"]}"#));
        assert!(strict(&r, r#"{"tool_choice":"auto","strict_tools":["g"]}"#));
        assert!(!strict(&r, "{}"));
        assert!(!strict(&r, r#"{"strict_tools":["other"]}"#));
        // a template whose calls aren't known: nothing to hold them with
        r.call_syntax = None;
        assert!(!strict(&r, r#"{"strict_tools":["f"]}"#));
        // a strict tool that can't be held is refused
        r.call_syntax = Some(CallSyntax::Json);
        r.tool_specs = vec![tool(
            "f",
            serde_json::json!({ "type": "object", "not": {} }),
        )];
        let e = call_grammar(&json(r#"{"strict_tools":["f"]}"#), &r)
            .map(|_| ())
            .unwrap_err();
        assert_eq!(e.code(), tonic::Code::InvalidArgument, "{e}");
    }

    /// Under `tool_choice` `auto` with parallel calls off, nothing holds the
    /// model to one call: the answer is ended at the end of the first.
    #[test]
    fn auto_ends_after_the_first_call_when_only_one_is_allowed() {
        let answer = [
            "Let me look. <tool",
            "_call>\n{\"name\": \"f\", \"arguments\": {\"n\": 1}}\n</tool_",
            "call>",
            "\n<tool_call>\n{\"name\": \"f\", \"arguments\": {\"n\": 2}}\n</tool_call>",
        ];
        let run = |one_call: bool, pieces: &[&str]| {
            let r = chat::Rendered {
                prompt: String::new(),
                breaks: Vec::new(),
                thinking_open: false,
                think_tags: None,
                tools: true,
                tool_specs: Vec::new(),
                call_syntax: Some(aie_constrain::CallSyntax::Json),
                channels: None,
            };
            let mut c = ChatStream {
                parser: chat::Parser::new(&r),
                one_call,
            };
            let mut read = 0;
            for p in pieces {
                read += 1;
                if c.feed(p, |_| true).expect("the client is there") {
                    break;
                }
            }
            let (_, calls) = c.finish(false);
            let args: Vec<String> = calls.into_iter().map(|c| c.arguments).collect();
            (read, args)
        };
        // generation stops with the first call's closing tag
        let (read, args) = run(true, &answer);
        assert_eq!((read, args.len()), (3, 1), "{args:?}");
        assert!(args[0].contains('1'), "{args:?}");
        // both calls in one token: still one
        let (_, args) = run(true, &[&answer.concat()]);
        assert_eq!(args.len(), 1, "{args:?}");
        let (read, args) = run(false, &answer);
        assert_eq!((read, args.len()), (4, 2), "{args:?}");
    }

    #[test]
    fn a_prompt_must_leave_room_to_generate() {
        assert!(context_overflow(7, 8).is_none());
        for len in [8, 9, 130_368] {
            let s = context_overflow(len, 8).expect("overflow");
            assert_eq!(s.code(), tonic::Code::OutOfRange);
            assert!(
                s.message()
                    .starts_with(&format!("prompt is {len} tokens, context is 8"))
            );
        }
    }

    /// Reads "<e>" as one token, and puts BOS (1) and EOS (2) around a text.
    struct Words;

    impl aie_backend::Model for Words {
        fn tokenize(&self, text: &str, _: bool) -> aie_backend::Result<Vec<aie_backend::Token>> {
            let mut out = vec![1];
            for (i, part) in text.split("<e>").enumerate() {
                if i > 0 {
                    out.push(3);
                }
                out.extend(part.bytes().map(aie_backend::Token::from));
            }
            out.push(2);
            Ok(out)
        }

        fn piece(&self, _: aie_backend::Token, _: bool) -> Vec<u8> {
            Vec::new()
        }
    }

    /// Without a tokenizer that takes breaks, a chat is still answered, with
    /// no token read across one.
    #[test]
    fn a_prompt_is_tokenized_in_pieces_around_its_breaks() {
        let ids = |s: &str| s.bytes().map(aie_backend::Token::from).collect::<Vec<_>>();
        let apart = |text, breaks: &[usize]| tokenize_apart(&Words, Some(1), text, breaks).unwrap();
        // ordinary text ending in the start of a name
        assert_eq!(apart("a <", &[3]), [vec![1], ids("a <"), vec![2]].concat());
        // the template's "<e>", then the client's, broken after its "<"
        assert_eq!(
            apart("<e><e>x", &[4]),
            [vec![1, 3], ids("<e>x"), vec![2]].concat()
        );
    }
}
