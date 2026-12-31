//! Loading a model with the candle engine instead of llama.cpp.
//!
//! The user picks it per model with `"backend": "candle"` in the intent.
//! This is phase 2c-2 of `docs/backend-replacement.md`: the engine places
//! every tensor and every layer on a place of its own, reads split GGUF
//! files, and (in a build with the `cuda` feature) runs layers on CUDA
//! devices, a whole model on one GPU or layers split across several. So:
//!
//! * a GPU in the placement is refused by a build without CUDA, with a
//!   message saying so; the embeddings must be in RAM (the engine reads a few
//!   rows per token on the host); and the disk tier is accepted for the routed
//!   experts only (phase 4a: the selected experts are read from the file at
//!   each step; every other tensor on disk is refused);
//! * NUMA by CPU affinity only: the worker pins itself (and so the engine's
//!   pool threads, which inherit it) to the chosen node's CPUs before loading,
//!   and first touch puts the weights there. No memory policy, no pinned RAM
//!   tier. What the engine loaded is what the plan said, so nothing can be
//!   misplaced.
//!
//! Anything the engine can't do is refused with a message saying why, rather
//! than being quietly ignored. Serving (`generate`, `tokenize`, `status`) is
//! shared with llama.cpp: it only sees the [`aie_backend`] traits.

use crate::engine::Fit;
use crate::{ChatMeta, Config, DryRun, Kind, Llm, Loaded, Placement, Serving, numa};
use aie_anatomy::Subsystem;
use aie_candle::Place;
use aie_plan::Tier;
use aie_plan::candle::Map;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

/// What both the load and the dry run start from: the files' headers, the
/// plan, and where the engine will put every tensor, after refusing
/// everything the engine can't do yet.
struct Prepared<'a> {
    shards: &'a [aie_gguf::Shard],
    plan: aie_plan::Plan,
    placement: aie_candle::Placement,
    model_cfg: &'a aie_candle::Config,
    warnings: Vec<String>,
    /// What the routing profile says about the model (empty: no profile, or
    /// one that does not fit it).
    hints: &'a aie_plan::candle::Hints,
    /// The socket the host side runs on.
    choice: numa::Choice,
}

/// What [`prepare`] reads from the files, once however many placements of a
/// model are tried.
struct Files<'a> {
    shards: &'a [aie_gguf::Shard],
    anatomy: aie_anatomy::Anatomy,
    model_cfg: aie_candle::Config,
    hints: aie_plan::candle::Hints,
    warnings: Vec<String>,
}

fn open(cfg: &Config) -> Result<Vec<aie_gguf::Shard>, String> {
    aie_gguf::open_shards(&cfg.model, true).map_err(|e| e.to_string())
}

impl<'a> Files<'a> {
    fn read(cfg: &Config, shards: &'a [aie_gguf::Shard]) -> Result<Files<'a>, String> {
        let anatomy = aie_anatomy::Anatomy::from_shards(shards).map_err(|e| e.to_string())?;
        let header = &shards.first().ok_or("the model has no files")?.gguf;
        let model_cfg = aie_candle::Config::from_gguf(header)?;
        let mut warnings = Vec::new();
        let hints = if anatomy.moe.is_some() {
            read_hints(
                cfg.candle.routing_profile.as_deref(),
                &anatomy,
                &mut warnings,
            )
        } else {
            Default::default()
        };
        Ok(Files {
            shards,
            anatomy,
            model_cfg,
            hints,
            warnings,
        })
    }
}

/// The socket for the plan: the one asked for, else next to the GPU it uses
/// most, else the freest.
pub(crate) fn choose_node(
    topo: &numa::Topology,
    plan: &aie_plan::Plan,
    pci_address: impl Fn(usize) -> Option<String>,
) -> Result<numa::Choice, String> {
    numa::choose(topo, plan.host_node, numa::main_gpu(plan), |gpu| {
        numa::pci_node_opt(Path::new("/"), &pci_address(gpu as usize)?)
    })
}

/// What the GPUs say, each asked once however many placements are tried
/// ([`aie_candle::gpu::probe`]: no context is left open).
#[derive(Default)]
struct Gpus(std::cell::RefCell<BTreeMap<usize, Option<aie_candle::gpu::Gpu>>>);

impl Gpus {
    fn get(&self, n: usize) -> Option<aie_candle::gpu::Gpu> {
        self.0
            .borrow_mut()
            .entry(n)
            .or_insert_with(|| aie_candle::gpu::probe(n))
            .clone()
    }

    fn mem(&self, n: usize) -> Option<(u64, u64)> {
        self.get(n).map(|g| (g.free, g.total))
    }

    /// Whether every GPU that runs layers takes the flash-attention kernels;
    /// false when none does run any.
    fn flash_attention(&self, placement: &aie_candle::Placement, n_layer: usize) -> bool {
        let mut gpus = (0..n_layer)
            .filter_map(|il| match placement.home(il) {
                Place::Cuda(n) => Some(n),
                Place::Cpu => None,
            })
            .peekable();
        gpus.peek().is_some() && gpus.all(|n| self.get(n).is_some_and(|g| g.flash_attention))
    }
}

/// The candle engine's place for a tier: RAM is the CPU, `Gpu(n)` is CUDA
/// device `n`. Disk (routed experts only, see [`aie_plan::candle::compile`])
/// is computed on the CPU, and listed in `Placement::on_disk`.
fn place_of(t: Tier) -> Place {
    match t {
        Tier::Gpu(n) => Place::Cuda(n as usize),
        Tier::Ram | Tier::Disk => Place::Cpu,
    }
}

/// The engine's placement for a compiled map.
fn to_placement(map: &Map) -> aie_candle::Placement {
    aie_candle::Placement {
        by_tensor: map
            .tensors
            .iter()
            .map(|(name, t)| (name.clone(), place_of(*t)))
            .collect(),
        default: place_of(map.layer_home.first().copied().unwrap_or(Tier::Ram)),
        layer_home: map.layer_home.iter().map(|t| place_of(*t)).collect(),
        cold_experts: map
            .expert_tiers
            .keys()
            .map(|l| (*l as usize, map.cold_experts(*l).into_iter().collect()))
            .collect(),
        gpu_experts: map
            .expert_tiers
            .keys()
            .map(|l| {
                let gpu = map
                    .gpu_experts(*l)
                    .into_iter()
                    .map(|(e, i)| (e, Place::Cuda(i as usize)))
                    .collect();
                (*l as usize, gpu)
            })
            .filter(|(_, m): &(usize, BTreeMap<usize, Place>)| !m.is_empty())
            .collect(),
        on_disk: map
            .tensors
            .iter()
            .filter(|(_, t)| **t == Tier::Disk)
            .map(|(name, _)| name.clone())
            .collect(),
    }
}

/// Plan an intent for the candle engine. The planner leaves what the user
/// did not choose to llama.cpp's defaults (the mapped file, i.e. disk), which
/// the engine has no use for, so the two defaults are made here: the
/// embeddings in RAM (a few rows are read per token, so the CPU is the place
/// for the big matrix), and the output head with the last layer.
fn plan_for_candle(
    anatomy: &aie_anatomy::Anatomy,
    intent: &aie_plan::Intent,
    gpus: u32,
    hints: &aie_plan::candle::Hints,
) -> Result<aie_plan::Plan, String> {
    let mut intent = intent.clone();
    // the planner splits experts inside a layer for this engine only
    intent.backend = aie_plan::Backend::Candle;
    intent.embeddings.get_or_insert(Tier::Ram);
    // Hybrid MoE: the router goes where the experts go (the engine runs them
    // together), so an intent that only places `routed_experts` is enough.
    // Experts on disk are computed in RAM, and their router is read there.
    if let Some(mut shares) = intent.subsystems.get(&Subsystem::RoutedExperts).cloned() {
        for s in &mut shares {
            if s.tier == Tier::Disk {
                s.tier = Tier::Ram;
            }
        }
        intent.subsystems.entry(Subsystem::Router).or_insert(shares);
    }
    if intent.output.is_none() {
        // plan once to learn where the last layer lives, then again with the
        // head put there
        let mut first = intent.clone();
        first.output = Some(Tier::Ram);
        let home = aie_plan::plan_with_hints(anatomy, &first, gpus, hints)
            .map_err(|e| e.to_string())?
            .layer_home
            .last()
            .copied()
            .unwrap_or(Tier::Ram);
        intent.output = Some(home);
    }
    aie_plan::plan_with_hints(anatomy, &intent, gpus, hints).map_err(|e| e.to_string())
}

/// The hints in the routing profile file, if there is one and it fits the
/// model. A file that does not (damaged, another model's, another version)
/// is ignored with a warning: the profile is never trusted.
fn read_hints(
    path: Option<&Path>,
    anatomy: &aie_anatomy::Anatomy,
    warnings: &mut Vec<String>,
) -> aie_plan::candle::Hints {
    let Some(path) = path.filter(|p| p.exists()) else {
        return Default::default();
    };
    match crate::profile::load(path).and_then(|p| aie_plan::candle::Hints::from_profile(p, anatomy))
    {
        Ok(h) => h,
        Err(e) => {
            warnings.push(format!("ignoring the routing profile: {e}"));
            Default::default()
        }
    }
}

/// Refuse a placement that names GPUs (`named` is the highest GPU number + 1,
/// 0 for none) in a build that cannot use them.
pub(crate) fn gpu_support(named: u32, built_with_cuda: bool) -> Result<(), String> {
    if named > 0 && !built_with_cuda {
        return Err(format!(
            "this ai-engine was built without CUDA support, but the placement uses GPU {}: \
             place everything in RAM, or use a build with the `cuda` feature",
            named - 1
        ));
    }
    Ok(())
}

fn prepare<'a>(cfg: &Config, files: &'a Files, gpu_info: &Gpus) -> Result<Prepared<'a>, String> {
    let Placement::Intent { intent } = &cfg.placement else {
        return Err("the candle backend needs a placement written as an intent".into());
    };
    let anatomy = &files.anatomy;
    // The GPUs the intent names, as a count (highest number + 1).
    let named = [intent.embeddings, intent.output]
        .into_iter()
        .flatten()
        .chain(intent.layers.iter().map(|s| s.tier))
        .chain(intent.subsystems.values().flatten().map(|s| s.tier))
        .filter_map(|t| match t {
            Tier::Gpu(n) => Some(n.saturating_add(1)),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    gpu_support(named, aie_candle::gpu::BUILT_WITH_CUDA)?;
    // The real count, so the planner's own "no such GPU" check and its
    // automatic spread over GPUs see the machine. Without CUDA there are
    // none (and `named` is 0, checked above).
    let gpus = u32::try_from(aie_candle::gpu::device_count()).unwrap_or(u32::MAX);
    let mut warnings = files.warnings.clone();
    let plan = plan_for_candle(anatomy, intent, gpus, &files.hints)?;
    let map = aie_plan::candle::compile(anatomy, &plan, gpus).map_err(|e| e.to_string())?;
    if let Tier::Gpu(n) = map.embeddings {
        return Err(format!(
            "the embeddings are placed on GPU {n}: the candle backend reads a few rows per token \
             on the host, so place them in RAM"
        ));
    }
    // Refuse a socket that doesn't exist before doing anything expensive.
    let topo = numa::Topology::read(Path::new("/"));
    let choice = choose_node(&topo, &plan, |n| gpu_info.get(n)?.pci_address)?;
    if intent.allow_repack {
        warnings.push("the candle backend ignores allow_repack: it never repacks weights".into());
    }
    Ok(Prepared {
        placement: to_placement(&map),
        shards: files.shards,
        plan,
        model_cfg: &files.model_cfg,
        warnings,
        hints: &files.hints,
        choice,
    })
}

/// How many token positions of KV cache the engine allocates, how many of
/// those the layers with a sliding window get
/// ([`aie_candle::sliding_pool_tokens`]), and how much scratch it needs, for
/// these settings. `batched` is false for a model
/// served one request at a time (the worker's queue): one context's worth.
///
/// A batcher's pool holds `kv_tokens` positions (0 = `n_ctx` for each of
/// `max_batch` requests) and each step also holds one row of logits per
/// request: `vocab` floats each.
///
/// An embedding model (`embeds`) has one group of inputs at a time, with a
/// pool of its own: at most the longer of a prefill chunk and `n_ctx`, and
/// no logits.
fn kv_and_scratch(
    ctx: &aie_llama::ContextParams,
    batched: bool,
    embeds: bool,
    model: &aie_candle::Config,
    vocab: u64,
    chunk: usize,
    flash_gpu: bool,
) -> (u64, u64, u64) {
    let n_ctx = u64::from(ctx.n_ctx);
    let n_ctx = if embeds {
        n_ctx.max(chunk as u64)
    } else {
        n_ctx
    };
    let scratch = aie_candle::scratch_bytes(model, n_ctx, chunk, flash_gpu);
    let sliding = |tokens, seqs| aie_candle::sliding_pool_tokens(model, tokens, n_ctx, chunk, seqs);
    if embeds {
        // a pool per group of inputs, all of which it holds
        return (n_ctx, n_ctx, scratch);
    }
    if !batched {
        return (n_ctx, sliding(n_ctx, 1), scratch);
    }
    let slots = ctx.max_batch.max(1) as u64;
    let tokens = if ctx.kv_tokens > 0 {
        ctx.kv_tokens
    } else {
        n_ctx.saturating_mul(slots)
    };
    // a step is a prefill piece or a group of decoding rows at its largest
    let scratch = scratch.max(aie_candle::decode_scratch_bytes(
        model, n_ctx, tokens, slots, flash_gpu,
    ));
    (
        tokens,
        sliding(tokens, ctx.max_batch.max(1)),
        scratch.saturating_add(slots.saturating_mul(vocab).saturating_mul(4)),
    )
}

/// The context of an embedding model: what was asked for (0: the default),
/// but no longer than the model was trained for. Never 0.
fn embed_n_ctx(asked: u32, header: &aie_gguf::Gguf) -> u32 {
    let asked = match asked {
        0 => crate::ContextParams::default().n_ctx,
        n => n,
    };
    header
        .arch_u64("context_length")
        .filter(|&n| n > 0)
        .map_or(asked, |n| asked.min(u32::try_from(n).unwrap_or(u32::MAX)))
}

/// The vocabulary size, from the shape of the embedding matrix (0 if the
/// files have none).
fn vocab_size(shards: &[aie_gguf::Shard]) -> u64 {
    shards
        .iter()
        .flat_map(|s| &s.gguf.tensors)
        .find(|t| t.name == "token_embd.weight")
        .and_then(|t| t.dims.get(1).copied())
        .unwrap_or(0)
}

/// How many sequences hold recurrent state (and snapshots of it) at once:
/// the batcher's running and retained ones (`aie_candle::max_state_seqs`), or
/// the one of a session. Only matters for models with recurrent layers.
fn state_seqs(ctx: &aie_llama::ContextParams, batched: bool) -> u64 {
    if batched {
        aie_candle::max_state_seqs(ctx.max_batch.max(1)) as u64
    } else {
        1
    }
}

/// Print each GPU's memory, and what the batcher holds, every `every`, when
/// it differs from the last line printed (`AIE_GPU_MEM_LOG`). The thread
/// lives as long as the worker.
fn log_gpu_memory(
    every: std::time::Duration,
    gpus: Vec<usize>,
    engine: Option<std::sync::Arc<dyn aie_backend::Engine>>,
) -> Result<(), String> {
    std::thread::Builder::new()
        .name("aie-gpu-mem-log".into())
        .spawn(move || {
            let mut last = String::new();
            loop {
                let mut now: Vec<String> = gpus
                    .iter()
                    .filter_map(|&n| aie_candle::gpu::memory_report(n))
                    .collect();
                if let Some(s) = engine.as_ref().map(|e| e.stats()) {
                    let sliding = match s.sliding_blocks_total {
                        0 => String::new(),
                        total => format!(
                            " and {} of {total} of the sliding layers",
                            total.saturating_sub(s.sliding_blocks_free)
                        ),
                    };
                    now.push(format!(
                        "KV blocks {} of {} used{sliding}, {} retained sequences (the prompt cache), {} snapshots, {} requests active",
                        s.kv_blocks_total.saturating_sub(s.kv_blocks_free),
                        s.kv_blocks_total,
                        s.retained,
                        s.snapshots,
                        s.active
                    ));
                }
                let now = now.join("; ");
                if now != last {
                    eprintln!("aie-candle: gpu memory: {now}");
                    last = now;
                }
                std::thread::sleep(every);
            }
        })
        .map(drop)
        .map_err(|e| format!("cannot start the GPU memory log: {e}"))
}

/// One memory row per place the model uses: the weights, the KV pool
/// for `n_ctx` tokens (rounded up to whole blocks) and the recurrent state of
/// `n_seqs` sequences that the engine's accounting gives for it.
/// (`n_ctx` is the pool's size in tokens and `sliding` what its sliding
/// layers get: see [`kv_and_scratch`].)
///
/// A GPU row also carries the GPU's `(free, total)` memory from `gpu_mem`
/// (the daemon ignores a device row whose total is 0) and the engine's
/// scratch estimate as `compute`: candle allocates its temporaries as it
/// goes (and candle's fused expert kernel its buffers), so `scratch` is an
/// estimate, not a measurement. The host row has, as context, the snapshots
/// of recurrent state, and `host_scratch` (the buffers
/// that read experts from disk, zero when none are); experts on disk are in no
/// row: they are not in memory (the status carries them as `disk_tier_bytes`).
fn memory_rows(
    a: &aie_candle::Allocated,
    n_ctx: u64,
    sliding: u64,
    n_seqs: u64,
    scratch: u64,
    host_scratch: u64,
    gpu_mem: impl Fn(usize) -> Option<(u64, u64)>,
) -> Vec<aie_llama::fit::Measured> {
    let kv = a.pool_bytes(n_ctx, sliding);
    // recurrent state of every sequence that can be alive, and the snapshots
    // of it in host memory (none for most models)
    let recurrent = a.recurrent_pool_bytes(n_seqs);
    let snapshots = a.recurrent_snapshot_bytes(n_seqs);
    a.places()
        .into_iter()
        .map(|place| {
            let (name, kind, (free, total), compute) = match place {
                Place::Cpu => ("Host".to_string(), "host", (0, 0), host_scratch),
                Place::Cuda(n) => (
                    format!("CUDA{n}"),
                    "device",
                    gpu_mem(n).unwrap_or((0, 0)),
                    // only a GPU that runs layers has activations
                    if kv.contains_key(&place) { scratch } else { 0 },
                ),
            };
            // a GPU's scratch is an estimate; the host's disk read buffers
            // are a passing upper bound and the expert cache a budget
            let soft = compute + if place == Place::Cpu { snapshots } else { 0 };
            aie_llama::fit::Measured {
                name,
                kind: kind.into(),
                total,
                free,
                model: a.weights.get(&place).copied().unwrap_or(0),
                context: kv.get(&place).copied().unwrap_or(0)
                    + recurrent.get(&place).copied().unwrap_or(0),
                compute,
                context_estimated: false,
                // temporaries come and go: never a measurement on a GPU
                compute_estimated: matches!(place, Place::Cuda(_)),
                soft,
            }
        })
        .collect()
}

/// The size of every file of the model together.
fn files_size(shards: &[aie_gguf::Shard]) -> Result<u64, String> {
    shards
        .iter()
        .map(|s| {
            std::fs::metadata(&s.path)
                .map(|m| m.len())
                .map_err(|e| format!("{}: {e}", s.path.display()))
        })
        .sum()
}

/// The thread count: what was asked for, else one per available core.
pub(crate) fn threads_for(cfg: &Config) -> usize {
    if cfg.context.threads > 0 {
        cfg.context.threads as usize
    } else {
        std::thread::available_parallelism().map_or(1, |n| n.get())
    }
}

/// The host memory beyond weights and KV that reading experts from disk
/// takes: the read buffers of a step, and the hot-expert cache (the intent's
/// `expert_ram_cache_bytes`, host RAM, capped at the bytes
/// that are on disk). Both the dry run and the live report use it.
fn host_scratch(p: &Prepared, a: &aie_candle::Allocated, n_ctx: u64, chunk: usize) -> u64 {
    aie_candle::disk_scratch_bytes(p.model_cfg, a, n_ctx, chunk)
        + aie_candle::expert_cache_bytes(a, p.plan.expert_ram_cache_bytes)
}

/// Device memory to allow for the vision tower before it is loaded and can
/// say ([`aie_candle::vision::Vision::scratch_bytes`]): what it says for Qwen4's
/// tower with the largest picture.
const VISION_SCRATCH_ESTIMATE: u64 = 700 << 20;

/// Add the vision tower's memory to the rows: its weights, which stay in host
/// memory, and the scratch of encoding, on the GPU that encodes (`gpu`; in
/// host memory when there is none). The host row counts the weights under
/// `compute`: the daemon's RAM check adds up its context and compute, and
/// takes weights from the plan, which has none of these.
fn add_vision(rows: &mut [aie_llama::fit::Measured], gpu: Option<usize>, host: u64, scratch: u64) {
    let device = gpu.and_then(|n| {
        let name = format!("CUDA{n}");
        rows.iter().position(|r| r.name == name)
    });
    // all of it soft: a model is never refused for pictures
    if let Some(d) = device {
        rows[d].compute += scratch;
        rows[d].soft += scratch;
    }
    if let Some(row) = rows.iter_mut().find(|r| r.kind == "host") {
        let bytes = host + if device.is_none() { scratch } else { 0 };
        row.compute += bytes;
        row.soft += bytes;
    }
}

/// An embedding model's pool is made for each request, at the size of its
/// tokens: none of its context is certain to be needed.
fn soften_embedder(rows: &mut [aie_llama::fit::Measured]) {
    for r in rows {
        r.soft = r.context + r.compute;
    }
}

/// Whether the owned decode path can run here: as [`aie_candle`] requires,
/// every layer and the output (`out_norm`, the last norm) on one GPU.
fn one_gpu_decodes(placement: &aie_candle::Placement, n_layer: usize, out_norm: &str) -> bool {
    let out = placement.of(out_norm);
    matches!(out, Place::Cuda(_)) && (0..n_layer).all(|il| placement.home(il) == out)
}

/// The GPU that will encode pictures: that of the first layer on one, in
/// layer order, as [`aie_candle::vision::Vision::gpu`] says once loaded.
fn vision_gpu(placement: &aie_candle::Placement, n_layer: usize) -> Option<usize> {
    (0..n_layer).find_map(|il| match placement.home(il) {
        Place::Cuda(n) => Some(n),
        Place::Cpu => None,
    })
}

/// Whether a GPU with `free` bytes can hold `scratch` more, beside what the
/// model has yet to take there (`model_needs`: its own compute scratch, counted
/// in full although a piece of a prompt and a layer of the tower take turns). A device that doesn't say (`None`) is
/// taken to.
fn vision_fits_gpu(free: Option<u64>, model_needs: u64, scratch: u64) -> Result<(), String> {
    match free.map(|f| f.saturating_sub(model_needs)) {
        Some(left) if left < scratch => Err(format!(
            "encoding a picture takes {} MiB of GPU memory and {} MiB are free",
            scratch >> 20,
            left >> 20
        )),
        _ => Ok(()),
    }
}

/// The same for host memory, which takes `bytes` of the tower. `available`
/// is 0 where the system doesn't say.
fn vision_fits_ram(available: u64, model_needs: u64, bytes: u64) -> Result<(), String> {
    let left = available.saturating_sub(model_needs);
    if available > 0 && bytes > left {
        return Err(format!(
            "it takes {} MiB of memory and {} MiB are free",
            bytes >> 20,
            left >> 20
        ));
    }
    Ok(())
}

/// The host memory the tower takes: its weights (the size of its file), and
/// the scratch of encoding when no GPU does it.
fn vision_host_bytes(file: u64, gpu: Option<usize>) -> u64 {
    file + if gpu.is_none() {
        VISION_SCRATCH_ESTIMATE
    } else {
        0
    }
}

/// Why pictures can't be taken, for a model that has no vision file to load
/// or isn't to use it.
fn no_vision(cfg: &Config, batched: bool) -> Option<String> {
    if cfg.candle.no_pictures {
        return Some("there is no memory for this model's vision file beside it".into());
    }
    if cfg.candle.max_image_tokens == 0 {
        return Some("image input is turned off on this server (max_image_tokens = 0)".into());
    }
    if cfg.candle.vision.is_none() {
        let how = how_to_add_mmproj(&cfg.candle.model_name);
        return Some(format!("this model has no vision file; {how}"));
    }
    (!batched).then(|| {
        "images need the candle backend's batching engine (max_batch 1 or more, and a model \
         it serves itself)"
            .into()
    })
}

/// How to get the model `name` its `mmproj` file.
fn how_to_add_mmproj(name: &str) -> String {
    if name.starts_with("local/") {
        "add it again with `ai-engine add --vision <mmproj file>`".to_string()
    } else if name.is_empty() || Path::new(name).is_absolute() {
        "put its mmproj*.gguf file beside it".to_string()
    } else {
        format!("run `ai-engine pull {name}` again to fetch it, if its repository has one")
    }
}

/// The header of the model's `mmproj` file, if it has one that reads.
fn mmproj_header(cfg: &Config) -> Option<aie_gguf::Gguf> {
    aie_gguf::Gguf::open_header(cfg.candle.vision.as_ref()?).ok()
}

/// Whether an `mmproj` file is Gemma 4's, whose pictures nothing here runs.
pub(crate) fn gemma4_mmproj(g: &aie_gguf::Gguf) -> bool {
    ["clip.vision.projector_type", "clip.audio.projector_type"]
        .iter()
        .any(|k| g.get_str(k).is_some_and(|p| p.starts_with("gemma4")))
}

/// The host memory the audio weights will take: the `mmproj` file's audio
/// projector's, for whichever architecture the model is.
fn audio_bytes(cfg: &Config, batched: bool, embeds: bool) -> u64 {
    if embeds || !batched {
        return 0;
    }
    mmproj_header(cfg)
        .filter(|g| aie_candle::audio::AudioProjector::from_mmproj(g).is_some())
        .and_then(|g| aie_candle::audio::weight_bytes(&g))
        .unwrap_or(0)
}

/// Why this model takes no pictures: it says so by name, and — when the file
/// beside it is an audio one — by its projector.
fn why_no_pictures(cfg: &Config) -> String {
    let name = match cfg.candle.model_name.as_str() {
        "" => "this model",
        name => name,
    };
    match mmproj_header(cfg).and_then(|g| aie_candle::audio::AudioProjector::from_mmproj(&g)) {
        Some(projector) => format!(
            "{name} takes audio (its mmproj file holds a {} projector), not pictures",
            projector.name()
        ),
        None => format!("{name} doesn't take pictures"),
    }
}

/// Load the audio embedder, if the model has one. As for pictures, the model
/// loads without it, and whoever sends a recording is told why.
fn load_audio(
    cfg: &Config,
    model: &aie_candle::Model,
    marks: Option<crate::recordings::Marks>,
    batched: bool,
    warnings: &mut Vec<String>,
) -> (crate::recordings::Recordings, u64) {
    use crate::recordings::Recordings;
    let name = match cfg.candle.model_name.as_str() {
        "" => "this model",
        name => name,
    };
    let no = |why: String| (Recordings::unavailable(why), 0);
    if model.audio_width().is_none() {
        return no(format!("{name} doesn't take audio"));
    }
    let Some(path) = &cfg.candle.vision else {
        let how = how_to_add_mmproj(&cfg.candle.model_name);
        return no(format!(
            "{name} takes audio with its mmproj file, which it doesn't have; {how}"
        ));
    };
    if !batched {
        return no(format!(
            "{name}: audio needs the candle backend's batching engine (max_batch 1 or more)"
        ));
    }
    // the projector decides, never the architecture: any supported model with
    // an audio mmproj beside it gets an attempted load here
    let header = mmproj_header(cfg);
    if !header.as_ref().is_some_and(aie_candle::audio::in_file) {
        let why = match header
            .as_ref()
            .and_then(|g| g.get_str("clip.audio.projector_type"))
        {
            Some(kind) => format!(
                "{name} doesn't take audio: its mmproj file's audio projector {kind:?} isn't \
                 one that runs here"
            ),
            None => format!("{name} doesn't take audio: its mmproj file has no audio projector"),
        };
        return no(why);
    }
    let marks = marks.filter(|m| model.tokenizer().is_special(m.placeholder));
    let loaded = marks
        .ok_or_else(|| "it has no audio tokens".to_string())
        .and_then(|marks| {
            let embedder =
                aie_candle::audio::Embedder::load(path, model).map_err(|e| e.to_string())?;
            Ok((embedder, marks))
        });
    match loaded {
        Ok((embedder, marks)) => {
            let bytes = embedder.host_bytes();
            (Recordings::new(std::sync::Arc::new(embedder), marks), bytes)
        }
        Err(e) => {
            let why = format!("{name}'s audio weights didn't load: {e}");
            eprintln!("warning: {why}; serving text only");
            warnings.push(format!("{why}; serving text only"));
            no(why)
        }
    }
}

/// Load the vision tower, if the model has one that can be used. It never
/// stops the model from loading: what goes wrong is warned about, and told to
/// whoever sends a picture.
fn load_vision(
    cfg: &Config,
    model: &std::sync::Arc<aie_candle::Model>,
    image_pad: Option<aie_backend::Token>,
    batched: bool,
    gpu: Option<usize>,
    rows: &mut [aie_llama::fit::Measured],
    warnings: &mut Vec<String>,
) -> (crate::images::Images, u64) {
    use crate::images::Images;
    if let Some(why) = no_vision(cfg, batched) {
        return (Images::unavailable(why), 0);
    }
    let Some(path) = &cfg.candle.vision else {
        return (Images::unavailable("this model has no vision file"), 0);
    };
    let loaded = (|| {
        if model.image_width().is_none() {
            return Err(why_no_pictures(cfg));
        }
        let placeholder = image_pad
            // a token text can spell must not stand for a picture
            .filter(|&t| model.tokenizer().is_special(t))
            .ok_or("the model names no image placeholder token")?;
        let file = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
        // the model's weights and cache are allocated by now, its compute
        // scratch is not
        let to_come = |name: &str| {
            let row = rows.iter().find(|r| r.name == name);
            row.map_or(0, |r| r.compute)
        };
        vision_fits_ram(
            crate::ram().free,
            to_come("Host"),
            vision_host_bytes(file.len(), gpu),
        )?;
        let mut vision =
            aie_candle::vision::Vision::load(path, model).map_err(|e| e.to_string())?;
        // before asking for its scratch, which depends on it
        vision.lower_max_tokens(cfg.candle.max_image_tokens);
        if let Some(n) = vision.gpu() {
            let free = aie_candle::gpu::mem_info(n).map(|(free, _)| free);
            let needs = to_come(&format!("CUDA{n}"));
            vision_fits_gpu(free, needs, vision.scratch_bytes())?;
        }
        Ok::<_, String>((vision, placeholder))
    })();
    match loaded {
        Ok((vision, placeholder)) => {
            add_vision(
                rows,
                vision.gpu(),
                vision.host_bytes(),
                vision.scratch_bytes(),
            );
            let bytes = vision.host_bytes();
            let images = Images::new(std::sync::Arc::new(vision), placeholder);
            (images, bytes)
        }
        Err(e) => {
            let why = format!("this model's vision file didn't load: {e}");
            eprintln!("warning: {why}; serving text only");
            warnings.push(format!("{why}; serving text only"));
            (Images::unavailable(why), 0)
        }
    }
}

/// The memory a load will take, row by row, worked out from the files'
/// headers: what both the dry run and the check before a load use. Pictures
/// aren't in it.
struct Predicted {
    rows: Vec<aie_llama::fit::Measured>,
    batched: bool,
    embeds: bool,
}

fn predicted_rows(cfg: &Config, p: &Prepared, gpus: &Gpus) -> Result<Predicted, String> {
    let predicted = aie_candle::predict(p.model_cfg, p.shards, &p.placement);
    // the same choice as `load_candle` makes, from the model code the load
    // would pick (no options force one)
    let single = p.shards.len() == 1 && p.placement.single_place().is_some();
    let own =
        aie_candle::default_model_code(p.model_cfg.arch, single) == aie_candle::ModelCode::Own;
    let header = &p.shards.first().ok_or("the model has no files")?.gguf;
    let embeds = aie_gguf::embeds(header);
    let mut context = cfg.context.clone();
    if embeds {
        context.n_ctx = embed_n_ctx(context.n_ctx, header);
    }
    let batched = context.max_batch >= 1 && own && !embeds;
    let chunk = cfg.candle.prefill_chunk_tokens;
    let (kv, sliding, scratch) = kv_and_scratch(
        &context,
        batched,
        embeds,
        p.model_cfg,
        vocab_size(p.shards),
        chunk,
        gpus.flash_attention(&p.placement, p.model_cfg.n_layer),
    );
    let mut rows = memory_rows(
        &predicted,
        kv,
        sliding,
        state_seqs(&context, batched),
        scratch,
        host_scratch(p, &predicted, context.n_ctx.into(), chunk),
        |n| gpus.mem(n),
    );
    if embeds {
        soften_embedder(&mut rows);
    }
    // the owned decode path's graphs fill with use
    let out_norm = match header.tensor("output_hc_norm.weight") {
        Some(_) => "output_hc_norm.weight",
        None => "output_norm.weight",
    };
    use aie_candle::Arch;
    let shared = !embeds
        // the architectures it runs
        && matches!(p.model_cfg.arch, Arch::Qwen3Moe | Arch::Qwen4Exp)
        && one_gpu_decodes(&p.placement, p.model_cfg.n_layer, out_norm);
    if shared {
        for r in rows.iter_mut().filter(|r| r.kind == "device") {
            let graphs = aie_candle::owned_graph_memory();
            r.compute += graphs;
            r.soft += graphs;
        }
    }
    Ok(Predicted {
        rows,
        batched,
        embeds,
    })
}

/// What a candle load needs on one device, and whether it can be allowed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceNeed {
    /// `CUDA0`, or `RAM`.
    pub name: String,
    pub weights: u64,
    /// The KV cache and state, for all of `max_batch` or `kv_tokens`.
    pub kv_cache: u64,
    /// What may be needed on top ([`aie_llama::fit::Measured::soft`]). It
    /// never refuses a load.
    pub estimated: u64,
    /// `None` where it isn't known. On a GPU this process's CUDA context is
    /// open already, so it is not in `free` and is not counted in the need.
    pub free: Option<u64>,
    pub verdict: aie_plan::fit::Verdict,
}

impl DeviceNeed {
    pub fn firm(&self) -> u64 {
        self.weights + self.kv_cache
    }

    /// How much is missing, when it is refused.
    pub fn shortfall(&self) -> u64 {
        self.free.map_or(0, |f| self.firm().saturating_sub(f))
    }

    fn device(&self) -> String {
        match self.name.strip_prefix("CUDA") {
            Some(n) => format!("GPU {n}"),
            None => self.name.clone(),
        }
    }
}

/// What the candle load that `cfg` describes needs per device, against what
/// is free now, from the files' headers alone: nothing is loaded. An error is
/// a placement candle can't run, not one that doesn't fit. Opens a CUDA
/// context on the GPUs it uses, so call it in a worker, not in the daemon.
pub fn candle_fit(cfg: &Config) -> Result<Vec<DeviceNeed>, String> {
    let shards = open(cfg)?;
    let files = Files::read(cfg, &shards)?;
    let gpus = Gpus::default();
    fit(cfg, &prepare(cfg, &files, &gpus)?, &gpus, false)
}

/// The size of the vision file that would be loaded beside the model.
fn vision_file(cfg: &Config, batched: bool, embeds: bool) -> Option<u64> {
    cfg.candle
        .vision
        .as_ref()
        .filter(|_| !embeds && no_vision(cfg, batched).is_none())
        .filter(|_| !mmproj_header(cfg).is_some_and(|g| gemma4_mmproj(&g)))
        .and_then(|f| std::fs::metadata(f).ok())
        .map(|m| m.len())
}

/// What the placement needs per device; with `pictures`, the vision tower
/// too.
fn fit(cfg: &Config, p: &Prepared, gpus: &Gpus, pictures: bool) -> Result<Vec<DeviceNeed>, String> {
    let Predicted {
        mut rows,
        batched,
        embeds,
    } = predicted_rows(cfg, p, gpus)?;
    add_vision(&mut rows, None, audio_bytes(cfg, batched, embeds), 0);
    if let Some(bytes) = vision_file(cfg, batched, embeds).filter(|_| pictures) {
        let gpu = vision_gpu(&p.placement, p.model_cfg.n_layer);
        add_vision(&mut rows, gpu, bytes, VISION_SCRATCH_ESTIMATE);
    }
    Ok(needs(&rows, crate::ram(), &cfg.reclaim))
}

/// Whether the placement puts the tensor `name` on a GPU, or any of its
/// experts.
fn on_gpu(p: &aie_candle::Placement, name: &str) -> bool {
    let split = name.ends_with("_exps.weight")
        && name
            .strip_prefix("blk.")
            .and_then(|r| r.split_once('.'))
            .and_then(|(l, _)| l.parse::<usize>().ok())
            .is_some_and(|l| p.gpu_experts.contains_key(&l));
    split || matches!(p.of(name), Place::Cuda(_))
}

/// [`fit`] of `cfg` with `intent` and a KV pool of `kv_tokens`, after
/// refusing a tensor type the GPU it lands on can't take.
fn fit_as(
    cfg: &Config,
    files: &Files,
    gpus: &Gpus,
    intent: &aie_plan::Intent,
    kv_tokens: u64,
    pictures: bool,
) -> Result<Vec<DeviceNeed>, String> {
    let mut cfg = cfg.clone();
    cfg.context.kv_tokens = kv_tokens;
    cfg.placement = Placement::Intent {
        intent: intent.clone(),
    };
    let p = prepare(&cfg, files, gpus)?;
    aie_candle::gpu_support(files.shards, |name| on_gpu(&p.placement, name))?;
    fit(&cfg, &p, gpus, pictures)
}

/// The KV pool the user fixed, if they set `max_batch` or `kv_tokens`.
fn fixed_pool(cfg: &Config) -> Option<u64> {
    cfg.candle.fixed_pool.then(|| match cfg.context.kv_tokens {
        0 => u64::from(cfg.context.n_ctx).saturating_mul(cfg.context.max_batch.max(1) as u64),
        t => t,
    })
}

/// Host memory a layout the worker chooses leaves free: what the prediction
/// doesn't count (the worker's code and libraries, the tokenizer, thread
/// stacks), a few hundred MiB.
const RAM_MARGIN: u64 = 512 << 20;

/// Whether everything predicted, the estimates too, fits each device with
/// `gpu_margin` or `ram_margin` to spare.
fn all_fits(needs: &[DeviceNeed], gpu_margin: u64, ram_margin: u64) -> bool {
    needs.iter().all(|n| {
        let margin = if n.name == "RAM" {
            ram_margin
        } else {
            gpu_margin
        };
        let need = n.firm().saturating_add(n.estimated).saturating_add(margin);
        n.free.is_none_or(|free| need <= free)
    })
}

/// The pool for a saved placement, from `pools` (biggest first), with or
/// without pictures. The biggest where everything fits, pictures kept if any
/// pool has room for them; failing that the smallest, if the load would take
/// it (its estimates may not fit: the load only warns about those).
fn choose_pool(
    pools: &[u64],
    pictures: bool,
    mut needs: impl FnMut(u64, bool) -> Result<Vec<DeviceNeed>, String>,
) -> Result<Fit, String> {
    let with: &[bool] = if pictures { &[true, false] } else { &[false] };
    for &with in with {
        for &kv_tokens in pools {
            if all_fits(&needs(kv_tokens, with)?, 0, 0) {
                return Ok(Fit {
                    kv_tokens,
                    no_pictures: pictures && !with,
                });
            }
        }
    }
    let &kv_tokens = pools.last().ok_or("no KV pool to try")?;
    // the load doesn't count the tower: it checks that for itself
    match needs(kv_tokens, false)?.iter().find(|n| n.shortfall() > 0) {
        None => Ok(Fit {
            kv_tokens,
            no_pictures: false,
        }),
        Some(n) => Err(format!(
            "it doesn't fit, {} is {} MiB short",
            n.device(),
            n.shortfall().div_ceil(1 << 20)
        )),
    }
}

/// Whether candle can run the saved `intent` in the memory free now, and with
/// what beside it ([`choose_pool`] of [`aie_plan::auto::pool_sizes`]).
pub(crate) fn saved_pool(
    cfg: &Config,
    shards: &[aie_gguf::Shard],
    intent: &aie_plan::Intent,
) -> Result<Fit, String> {
    if intent.expert_cache_bytes > 0 {
        return Err("it sets expert_cache_bytes, a cache only llama.cpp has".into());
    }
    let files = Files::read(cfg, shards)?;
    let intent = intent.clone().resolved(aie_plan::Engine::Candle);
    let gpus = Gpus::default();
    choose_pool(
        &aie_plan::auto::pool_sizes(cfg.context.n_ctx.into(), fixed_pool(cfg)),
        cfg.candle.vision.is_some() && no_vision(cfg, true).is_none(),
        |pool, pictures| fit_as(cfg, &files, &gpus, &intent, pool, pictures),
    )
}

/// Whether nothing the layout places is off the GPUs (the embeddings, read a
/// few rows at a time, aside).
fn whole_on_gpu(intent: &aie_plan::Intent) -> bool {
    intent
        .layers
        .iter()
        .chain(intent.subsystems.values().flatten())
        .all(|s| matches!(s.tier, Tier::Gpu(_)))
}

/// [`aie_plan::auto::candle_layout`] for a model that may have `pictures`.
/// They cost a smaller pool, or a spread over more GPUs; they are left out
/// (`true` in the answer) where keeping them would take the model off the
/// GPUs further than it has to be, or where nothing fits with them.
fn choose_layout(
    anatomy: &aie_anatomy::Anatomy,
    want: &aie_plan::auto::Want,
    pictures: bool,
    fits: impl Fn(&aie_plan::Intent, u64, bool) -> bool,
) -> Option<(aie_plan::auto::Choice, bool)> {
    let layout = |with| aie_plan::auto::candle_layout(anatomy, want, |i, pool| fits(i, pool, with));
    let with = if pictures { layout(true) } else { None };
    match with {
        Some(with) if whole_on_gpu(&with.intent) => Some((with, false)),
        with => {
            let without = layout(false)?;
            match with {
                Some(with) if with.intent == without.intent => Some((with, false)),
                _ => Some((without, pictures)),
            }
        }
    }
}

/// A layout for a model with no saved placement ([`choose_layout`]) and what
/// fits beside it, leaving `margin` bytes free on each GPU.
pub(crate) fn auto_layout(
    cfg: &Config,
    shards: &[aie_gguf::Shard],
    margin: u64,
) -> Result<(aie_plan::Intent, Fit), String> {
    let files = Files::read(cfg, shards)?;
    let count = if aie_candle::gpu::BUILT_WITH_CUDA {
        aie_candle::gpu::device_count()
    } else {
        0
    };
    // expert types a GPU lacks only keep the experts in RAM; a layer's
    // weights that it lacks would keep the whole model there
    if count > 0 {
        aie_candle::gpu_support(shards, |name| !name.ends_with("_exps.weight"))?;
    }
    let gpus = Gpus::default();
    let want = aie_plan::auto::Want {
        gpu_free: (0..count)
            .map(|n| {
                let (free, total) = gpus.mem(n).unwrap_or((0, 0));
                let back = cfg.reclaim.get(&format!("CUDA{n}")).copied().unwrap_or(0);
                free.saturating_add(back).min(total.max(free))
            })
            .collect(),
        ram_free: crate::ram().free,
        n_ctx: cfg.context.n_ctx.into(),
        kv_tokens: fixed_pool(cfg),
    };
    let refused = std::cell::RefCell::new(None);
    let fits = |intent: &aie_plan::Intent, pool, pictures| match fit_as(
        cfg, &files, &gpus, intent, pool, pictures,
    ) {
        Ok(needs) => all_fits(&needs, margin, RAM_MARGIN),
        Err(e) => {
            refused.replace(Some(e));
            false
        }
    };
    let pictures = cfg.candle.vision.is_some() && no_vision(cfg, true).is_none();
    choose_layout(&files.anatomy, &want, pictures, fits)
        .map(|(c, no_pictures)| {
            let fit = Fit {
                kv_tokens: c.kv_tokens,
                no_pictures,
            };
            (c.intent, fit)
        })
        .ok_or_else(|| {
            refused
                .take()
                .unwrap_or_else(|| "it doesn't fit the free memory".into())
        })
}

/// See [`DeviceNeed`]. An unbatched chat model's KV cache is firm though its
/// pool is only made at the first request: it will be needed
/// ([`aie_plan::fit::verdict`]).
fn needs(
    rows: &[aie_llama::fit::Measured],
    ram: aie_plan::fit::Capacity,
    reclaim: &BTreeMap<String, u64>,
) -> Vec<DeviceNeed> {
    rows.iter()
        .map(|r| {
            let host = r.kind == "host";
            let (name, total, free) = match host {
                true => ("RAM", ram.total, ram.free),
                false => (r.name.as_str(), r.total, r.free),
            };
            let free = (total > 0).then(|| {
                let back = reclaim.get(name).copied().unwrap_or(0);
                free.saturating_add(back).min(total.max(free))
            });
            let firm = r.need().saturating_sub(r.soft);
            DeviceNeed {
                name: name.to_string(),
                weights: r.model,
                kv_cache: firm.saturating_sub(r.model),
                estimated: r.soft,
                free,
                verdict: aie_plan::fit::verdict(firm, r.soft, free),
            }
        })
        .collect()
}

/// Refuse a load that can't fit, before anything is allocated; else the
/// warnings about what may not fit later.
fn check_memory(needs: &[DeviceNeed]) -> Result<Vec<String>, String> {
    use aie_plan::fit::Verdict;
    let mib = |b: u64| b.div_ceil(1 << 20);
    let mut refused = Vec::new();
    let mut warnings = Vec::new();
    for n in needs {
        let device = n.device();
        let free = n.free.unwrap_or(0) >> 20;
        match n.verdict {
            Verdict::Fits => {}
            Verdict::Tight => {
                let what = match n.name.as_str() {
                    "RAM" => "may run out of memory later",
                    _ => "may run out of GPU memory while serving requests",
                };
                warnings.push(format!(
                    "{what}: {device} needs {} MiB and up to {} MiB more, and has {free} MiB free",
                    mib(n.firm()),
                    mib(n.estimated)
                ));
            }
            Verdict::Refused => {
                refused.push(format!(
                    "{device} needs {} MiB (weights {} MiB, KV cache {} MiB) and has {free} MiB free",
                    mib(n.firm()),
                    mib(n.weights),
                    mib(n.kv_cache)
                ));
            }
        }
    }
    if !refused.is_empty() {
        return Err(format!(
            "{}: {}. Use a smaller context (n_ctx), fewer kv_tokens or a \
             smaller max_batch, or move layers to another device",
            aie_plan::fit::DOESNT_FIT,
            refused.join("; ")
        ));
    }
    Ok(warnings)
}

/// Plan and memory for a placement, without loading the weights.
pub(crate) fn dry_run_candle(cfg: &Config) -> Result<DryRun, String> {
    let shards = open(cfg)?;
    let files = Files::read(cfg, &shards)?;
    let gpus = Gpus::default();
    let p = prepare(cfg, &files, &gpus)?;
    let Predicted {
        rows: mut measured,
        batched,
        embeds,
    } = predicted_rows(cfg, &p, &gpus)?;
    add_vision(&mut measured, None, audio_bytes(cfg, batched, embeds), 0);
    // Counted only where it fits, in host memory and on the GPU, after the
    // model's own need: a model that fits without pictures must not be refused
    // for them (it then loads without).
    if let Some(bytes) = vision_file(cfg, batched, embeds) {
        let gpu = vision_gpu(&p.placement, p.model_cfg.n_layer);
        let row = |name: &str| measured.iter().find(|r| r.name == name);
        let gpu_fits = gpu.is_none_or(|n| {
            let name = format!("CUDA{n}");
            row(&name).filter(|r| r.total > 0).is_none_or(|r| {
                let free = r.free + cfg.reclaim.get(&name).copied().unwrap_or(0);
                vision_fits_gpu(Some(free), r.need(), VISION_SCRATCH_ESTIMATE).is_ok()
            })
        });
        let host = aie_plan::fit::Machine {
            gpus: Vec::new(),
            ram: crate::ram(),
        };
        let ram = crate::with_reclaimed(host, &cfg.reclaim).ram.free;
        let model = row("Host").map_or(0, aie_llama::fit::Measured::need);
        let ram_fits = vision_fits_ram(ram, model, vision_host_bytes(bytes, gpu)).is_ok();
        if gpu_fits && ram_fits {
            add_vision(&mut measured, gpu, bytes, VISION_SCRATCH_ESTIMATE);
        }
    }
    Ok(DryRun {
        measured,
        plan: p.plan,
        backend: aie_plan::Backend::Candle,
        backend_reason: None,
    })
}

/// Load the model with candle. Blocking; run before serving.
pub(crate) fn load_candle(cfg: &Config) -> Result<Loaded, String> {
    load_candle_into(cfg, crate::ram())
}

/// [`load_candle`] on a host with this much memory.
fn load_candle_into(cfg: &Config, ram: aie_plan::fit::Capacity) -> Result<Loaded, String> {
    let shards = open(cfg)?;
    let files = Files::read(cfg, &shards)?;
    let gpus = Gpus::default();
    let p = prepare(cfg, &files, &gpus)?;
    let predicted = predicted_rows(cfg, &p, &gpus)?;
    let tight = check_memory(&needs(&predicted.rows, ram, &cfg.reclaim))?;
    for w in p.warnings.iter().chain(&tight) {
        eprintln!("warning: {w}");
    }
    // Pin before the engine loads or starts its pool: first touch then puts
    // the weights on the node, and pool threads inherit the affinity.
    let topo = numa::Topology::read(Path::new("/"));
    let host = numa::apply_affinity(&topo, &p.choice)?;
    // after the pin, `available_parallelism` is the node's CPUs
    let threads = threads_for(cfg);
    let t0 = Instant::now();
    let model = aie_candle::Model::load(
        &cfg.model,
        &aie_candle::LoadOptions {
            placement: Some(p.placement.clone()),
            expert_ram_cache_bytes: p.plan.expert_ram_cache_bytes,
            drop_page_cache: cfg.candle.drop_page_cache,
            prefill_chunk_tokens: cfg.candle.prefill_chunk_tokens,
            // the profile's counts are where this run's start, so the
            // profile keeps accumulating across loads
            usage_seed: p.hints.profile().map(|pr| pr.counts.clone()),
            ..aie_candle::LoadOptions::with_threads(threads)
        },
    )
    .map_err(|e| e.to_string())?;
    let load_ms = t0.elapsed().as_millis() as u64;

    let header = &p.shards.first().ok_or("the model has no files")?.gguf;
    let embeds = model.embeds();
    let mut context = cfg.context.clone();
    if embeds {
        context.n_ctx = embed_n_ctx(context.n_ctx, header);
    }
    let n_ctx = context.n_ctx;
    // Batching needs the engine's own model code; upstream's models, and a
    // `max_batch` of 0, are served one request at a time.
    let batched =
        !embeds && context.max_batch >= 1 && model.model_code() == aie_candle::ModelCode::Own;
    let chunk = cfg.candle.prefill_chunk_tokens;
    let (kv_tokens, sliding, scratch) = kv_and_scratch(
        &context,
        batched,
        embeds,
        p.model_cfg,
        vocab_size(p.shards),
        chunk,
        gpus.flash_attention(&p.placement, p.model_cfg.n_layer),
    );
    let serving = if embeds {
        let name = match cfg.candle.model_name.as_str() {
            "" => cfg.model.display().to_string(),
            name => name.to_string(),
        };
        Serving::Embed(std::sync::Arc::new(crate::embed::Embedder::new(
            model.clone(),
            name,
            n_ctx,
            header,
        )))
    } else if batched {
        let engine = model
            .batcher(aie_candle::BatchOptions {
                max_batch: cfg.context.max_batch,
                kv_tokens: kv_tokens as usize,
                step_tokens: chunk,
                shared_chunk: cfg.candle.shared_chunk_tokens,
                reply_share: cfg.candle.reply_share,
                n_ctx,
            })
            .map_err(|e| e.to_string())?;
        Serving::Batch(engine)
    } else {
        Serving::queue(model.new_session(n_ctx))
    };
    if let Some(every) = aie_candle::gpu::memory_log_interval() {
        let gpus: Vec<usize> = model
            .allocated()
            .places()
            .into_iter()
            .filter_map(|place| match place {
                Place::Cuda(n) => Some(n),
                Place::Cpu => None,
            })
            .collect();
        let engine = match &serving {
            Serving::Batch(engine) => Some(engine.clone()),
            _ => None,
        };
        log_gpu_memory(every, gpus, engine)?;
    }
    let weight_bytes = files_size(p.shards)?;
    let disk_scratch = host_scratch(&p, model.allocated(), n_ctx.into(), chunk);
    let mut rows = memory_rows(
        model.allocated(),
        kv_tokens,
        sliding,
        state_seqs(&context, batched),
        scratch,
        disk_scratch,
        aie_candle::gpu::mem_info,
    );
    if embeds {
        soften_embedder(&mut rows);
    }
    // these make their KV pool when a request needs it, not at load
    if embeds || !batched {
        for r in &mut rows {
            r.context_estimated = r.kind == "device";
        }
    }
    let chat = ChatMeta::read(header);
    let mut warnings = p.warnings.clone();
    warnings.extend(tight);
    let (images, vision_bytes) = if embeds {
        let why = "embedding models don't take pictures";
        (crate::images::Images::unavailable(why), 0)
    } else {
        load_vision(
            cfg,
            &model,
            chat.image_pad,
            batched,
            vision_gpu(&p.placement, p.model_cfg.n_layer),
            &mut rows,
            &mut warnings,
        )
    };
    let (recordings, audio_weights) = if embeds {
        let why = "embedding models don't take audio";
        (crate::recordings::Recordings::unavailable(why), 0)
    } else {
        load_audio(cfg, &model, chat.audio_marks, batched, &mut warnings)
    };
    add_vision(&mut rows, None, audio_weights, 0);
    let host_row = rows.iter().find(|r| r.kind == "host");
    let host_alloc = numa::HostAlloc {
        // the vision tower's weights are under the row's `compute`, for the
        // placement check; here they are weights
        weights: host_row.map_or(0, |r| r.model) + vision_bytes + audio_weights,
        kv_cache: host_row.map_or(0, |r| r.context),
        // the buffers that read experts from disk and the expert cache,
        // as the dry run counts them
        compute: disk_scratch,
    };
    let memory_json = serde_json::to_string(&rows).map_err(|e| e.to_string())?;
    let plan_json = serde_json::to_string(&p.plan).map_err(|e| e.to_string())?;
    // what the engine did, in the shape of llama.cpp's placement report: it
    // puts every tensor where the plan says (the load fails otherwise)
    let weights: std::collections::BTreeMap<_, _> = p
        .plan
        .tensors
        .keys()
        .map(|name| {
            (
                name.clone(),
                aie_llama::verify::Where::Tier(tier_of(&p, name)),
            )
        })
        .collect();
    let placement_json = serde_json::json!({ "weights": weights }).to_string();

    let status = aie_proto::worker::StatusReply {
        model_path: cfg.model.display().to_string(),
        description: model.description(),
        n_ctx,
        weight_bytes,
        // streamed experts: bytes the engine reads from the files
        disk_tier_bytes: model.allocated().disk,
        placement_json,
        misplaced: 0,
        load_ms,
        plan_json,
        warnings,
        memory_json,
        // the engine placed each tensor as the plan says, by construction
        plan_measured: true,
        embeds,
        // the pool the batcher made; without one, a session's context
        kv_tokens: if embeds { 0 } else { kv_tokens },
        // the daemon reads the host parts of a copy's usage from here
        host_json: serde_json::to_string(&numa::report(
            &topo,
            &host,
            threads as i32,
            &p.shards.iter().map(|s| s.path.clone()).collect::<Vec<_>>(),
            host_alloc,
        ))
        .unwrap_or_default(),
        ..Default::default()
    };
    Ok(Loaded {
        kind: Kind::Llm(std::sync::Arc::new(Llm {
            serving,
            candle: Some(model.clone()),
            model,
            chat,
            vocab: Default::default(),
            penalties_warned: std::sync::Once::new(),
            think_close: Default::default(),
            budget_warned: std::sync::Once::new(),
            images,
            recordings,
        })),
        in_flight: Default::default(),
        status,
        disk_ranges: Vec::new(),
        model_files: p.shards.iter().map(|s| s.path.clone()).collect(),
        stats: Default::default(),
        host,
        topo,
        threads: threads as i32,
        host_alloc,
    })
}

/// The tier a tensor was loaded on, from the engine's placement.
fn tier_of(p: &Prepared, name: &str) -> Tier {
    match p.placement.of(name) {
        Place::Cpu if p.placement.is_disk(name) => Tier::Disk,
        Place::Cpu => Tier::Ram,
        Place::Cuda(n) => Tier::Gpu(n as u32),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_embedding_context_is_never_0_nor_past_the_training_length() {
        let header = |trained: Option<u32>| {
            let mut w = aie_gguf::write::Writer::new().str("general.architecture", "qwen3");
            if let Some(n) = trained {
                w = w.u32("qwen3.context_length", n);
            }
            let mut bytes = Vec::new();
            w.write(&mut bytes).unwrap();
            aie_gguf::Gguf::from_reader(&bytes[..]).unwrap()
        };
        let default = crate::ContextParams::default().n_ctx;
        assert_eq!(embed_n_ctx(0, &header(None)), default);
        assert_eq!(embed_n_ctx(0, &header(Some(64))), 64);
        assert_eq!(embed_n_ctx(32, &header(Some(64))), 32);
        assert_eq!(embed_n_ctx(100, &header(Some(64))), 64);
        assert_eq!(embed_n_ctx(100, &header(None)), 100);
    }

    /// A GPU row needing `firm` and up to `estimated` more of `free`.
    fn need(name: &str, firm: u64, estimated: u64, free: u64) -> DeviceNeed {
        DeviceNeed {
            name: name.into(),
            weights: firm,
            kv_cache: 0,
            estimated,
            free: Some(free),
            verdict: aie_plan::fit::verdict(firm, estimated, Some(free)),
        }
    }

    #[test]
    fn a_chosen_layout_leaves_room_for_the_estimates_and_the_margins() {
        let gpu = [need("CUDA0", 70, 20, 100)];
        assert!(all_fits(&gpu, 10, 50));
        assert!(!all_fits(&gpu, 11, 0));
        let ram = [need("RAM", 70, 20, 100)];
        assert!(all_fits(&ram, 50, 10));
        assert!(!all_fits(&ram, 0, 11));
    }

    #[test]
    fn a_saved_placement_takes_the_pool_where_all_fits() {
        const POOLS: [u64; 3] = [40, 20, 10];
        // `tower` is what pictures take, `est` the scratch
        let run = |free: u64, est: u64, tower: Option<u64>| {
            choose_pool(&POOLS, tower.is_some(), |pool, pictures| {
                let more = est + tower.filter(|_| pictures).unwrap_or(0);
                Ok(vec![need("CUDA0", 100 + pool, more, free)])
            })
            .map(|f| (f.kv_tokens, f.no_pictures))
        };
        assert_eq!(run(200, 10, None), Ok((40, false)));
        // the estimates shrink the pool though the load would take 40
        assert_eq!(run(140, 10, None), Ok((20, false)));
        // at the smallest, what the load takes
        assert_eq!(run(115, 10, None), Ok((10, false)));
        assert!(run(109, 10, None).unwrap_err().contains("GPU 0"));
        // pictures cost pool before they are dropped
        assert_eq!(run(170, 10, Some(30)), Ok((20, false)));
        // 30 for the tower fits at no pool: without it, the biggest that does
        assert_eq!(run(139, 10, Some(30)), Ok((20, true)));
        assert_eq!(run(115, 10, Some(30)), Ok((10, false)));
    }

    #[test]
    fn pictures_are_dropped_rather_than_leave_the_gpus() {
        let anatomy = moe_anatomy();
        let want = aie_plan::auto::Want {
            gpu_free: vec![1000],
            ram_free: 1000,
            n_ctx: 64,
            kv_tokens: None,
        };
        // the GPU layers a layout keeps room for, without and with pictures
        let run = |without: f64, with: f64, pictures: bool| {
            let on_gpu = |i: &aie_plan::Intent| {
                if whole_on_gpu(i) {
                    2.0
                } else if i.layers.iter().any(|s| matches!(s.tier, Tier::Gpu(_))) {
                    1.0
                } else {
                    0.0
                }
            };
            choose_layout(&anatomy, &want, pictures, |i, _, p| {
                on_gpu(i) <= if p { with } else { without }
            })
            .map(|(c, dropped)| (on_gpu(&c.intent), dropped))
        };
        assert_eq!(run(2.0, 2.0, true), Some((2.0, false)));
        assert_eq!(run(2.0, 1.0, true), Some((2.0, true)));
        // the same layout either way: kept
        assert_eq!(run(1.0, 1.0, true), Some((1.0, false)));
        assert_eq!(run(1.0, 0.0, true), Some((1.0, true)));
        assert_eq!(run(1.0, -1.0, true), Some((1.0, true)));
        assert_eq!(run(2.0, -1.0, false), Some((2.0, false)));
    }

    /// A tiny MoE model's anatomy, header only.
    fn moe_anatomy() -> aie_anatomy::Anatomy {
        use aie_gguf::{GgmlType, write::Writer};
        let f = GgmlType::F32;
        let mut w = Writer::new()
            .str("general.architecture", "qwen3moe")
            .u32("qwen3moe.block_count", 2)
            .u32("qwen3moe.embedding_length", 64)
            .u32("qwen3moe.attention.head_count", 4)
            .u32("qwen3moe.attention.head_count_kv", 2)
            .u32("qwen3moe.attention.key_length", 16)
            .u32("qwen3moe.context_length", 512)
            .u32("qwen3moe.expert_count", 4)
            .u32("qwen3moe.expert_used_count", 2)
            .tensor("token_embd.weight", f, &[64, 100])
            .tensor("output_norm.weight", f, &[64])
            .tensor("output.weight", f, &[64, 100]);
        for l in 0..2 {
            let p = |s: &str| format!("blk.{l}.{s}");
            for n in ["attn_q", "attn_k", "attn_v", "attn_output"] {
                w = w.tensor(p(&format!("{n}.weight")), f, &[64, 64]);
            }
            for n in ["attn_norm", "ffn_norm", "attn_q_norm", "attn_k_norm"] {
                w = w.tensor(p(&format!("{n}.weight")), f, &[64]);
            }
            w = w.tensor(p("ffn_gate_inp.weight"), f, &[64, 4]);
            for n in ["gate", "up", "down"] {
                w = w.tensor(p(&format!("ffn_{n}_exps.weight")), f, &[64, 32, 4]);
            }
        }
        // tests run side by side: every file needs a name of its own
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("aie-worker-hybrid-{}-{n}.gguf", std::process::id()));
        w.write_header_file(&path).unwrap();
        let g = aie_gguf::Gguf::open_header(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        aie_anatomy::Anatomy::from_gguf(&g).unwrap()
    }

    /// An intent with every layer on GPU 0 and only the experts in RAM
    /// becomes a hybrid placement: the router follows the experts, attention
    /// stays on the GPU, and the memory accounting puts the experts in RAM.
    #[test]
    fn an_experts_in_ram_intent_makes_a_hybrid_placement() {
        let a = moe_anatomy();
        let mut intent = aie_plan::Intent::all_on(Tier::Gpu(0), 128);
        intent.subsystems.insert(
            Subsystem::RoutedExperts,
            vec![aie_plan::Share::all(Tier::Ram)],
        );
        let plan = plan_for_candle(&a, &intent, 1, &Default::default()).unwrap();
        let map = aie_plan::candle::compile(&a, &plan, 1).unwrap();
        let p = to_placement(&map);
        assert_eq!(p.home(1), Place::Cuda(0));
        assert_eq!(p.experts_place(1), Place::Cpu);
        assert_eq!(p.of("blk.1.ffn_gate_inp.weight"), Place::Cpu);
        assert_eq!(p.of("blk.1.attn_q.weight"), Place::Cuda(0));
        // the output head follows the (GPU) layers
        assert_eq!(p.of("output.weight"), Place::Cuda(0));
    }

    /// The anatomy numbers layers over every block, MTP ones included, so a
    /// planned placement has a home for them; the loader accepts that.
    #[test]
    fn a_planned_placement_has_homes_for_mtp_blocks() {
        let mut a = moe_anatomy();
        a.layers = 3; // two trunk layers and one MTP block
        let intent = aie_plan::Intent::all_on(Tier::Gpu(0), 128);
        let plan = plan_for_candle(&a, &intent, 1, &Default::default()).unwrap();
        let p = to_placement(&aie_plan::candle::compile(&a, &plan, 1).unwrap());
        assert_eq!(p.layer_home.len(), 3);
        let names = || a.parts.iter().map(|t| t.name.as_str());
        assert!(p.check_with_mtp(names(), 2, 1).is_ok());
        assert!(p.check(names(), 2).is_err());
    }

    /// An intent with the experts on disk streams them: the experts are in
    /// the placement's disk set, computed on the CPU, with the router in RAM.
    /// With partial shares only some layers stream. Anything else on disk is
    /// refused.
    #[test]
    fn an_experts_on_disk_intent_makes_a_streaming_placement() {
        let a = moe_anatomy();
        let mut intent = aie_plan::Intent::all_on(Tier::Ram, 128);
        intent.subsystems.insert(
            Subsystem::RoutedExperts,
            vec![aie_plan::Share::all(Tier::Disk)],
        );
        let plan = plan_for_candle(&a, &intent, 0, &Default::default()).unwrap();
        let map = aie_plan::candle::compile(&a, &plan, 0).unwrap();
        let p = to_placement(&map);
        assert_eq!(p.on_disk.len(), 6, "{:?}", p.on_disk);
        assert!(p.is_disk("blk.1.ffn_up_exps.weight"));
        assert!(!p.is_disk("blk.1.ffn_gate_inp.weight"));
        assert_eq!(p.experts_place(1), Place::Cpu);
        assert_eq!(map.tensors["blk.0.ffn_gate_inp.weight"], Tier::Ram);
        assert!(p.check(a.parts.iter().map(|t| t.name.as_str()), 2).is_ok());
        // half the layers
        intent.subsystems.insert(
            Subsystem::RoutedExperts,
            vec![
                aie_plan::Share::new(Tier::Disk, aie_plan::Amount::Fraction(0.5)),
                aie_plan::Share::all(Tier::Ram),
            ],
        );
        let plan = plan_for_candle(&a, &intent, 0, &Default::default()).unwrap();
        let p = to_placement(&aie_plan::candle::compile(&a, &plan, 0).unwrap());
        assert_eq!(p.on_disk.len(), 3);
        // attention on disk is refused with the reason
        let mut intent = aie_plan::Intent::all_on(Tier::Ram, 128);
        intent
            .subsystems
            .insert(Subsystem::Attention, vec![aie_plan::Share::all(Tier::Disk)]);
        let plan = plan_for_candle(&a, &intent, 0, &Default::default()).unwrap();
        let e = aie_plan::candle::compile(&a, &plan, 0)
            .unwrap_err()
            .to_string();
        assert!(e.contains("only stream routed experts"), "{e}");
    }

    /// "Experts: 60% RAM, the rest on disk" splits a layer's experts: the
    /// placement has the cold ones listed, none of the stacks on disk.
    #[test]
    fn a_share_that_does_not_fit_whole_layers_splits_experts_in_a_layer() {
        let a = moe_anatomy();
        let mut intent = aie_plan::Intent::all_on(Tier::Ram, 128);
        intent.subsystems.insert(
            Subsystem::RoutedExperts,
            vec![
                aie_plan::Share::new(Tier::Ram, aie_plan::Amount::Fraction(0.6)),
                aie_plan::Share::all(Tier::Disk),
            ],
        );
        let plan = plan_for_candle(&a, &intent, 0, &Default::default()).unwrap();
        let map = aie_plan::candle::compile(&a, &plan, 0).unwrap();
        let p = to_placement(&map);
        // 5 of the 8 experts in RAM: layer 0 and the first expert of layer 1
        assert!(p.on_disk.is_empty());
        assert_eq!(p.cold_experts.len(), 1);
        assert_eq!(p.cold_experts_of(1).unwrap(), &[1, 2, 3].into());
        assert!(p.cold_experts_of(0).is_none());
        assert!(p.check(a.parts.iter().map(|t| t.name.as_str()), 2).is_ok());
    }

    /// Experts on a GPU (phase 4e): a share of the experts on GPU 0, some in
    /// RAM, the rest on disk gives a placement that lists the GPU experts
    /// with their places and passes the engine's own check.
    #[test]
    fn gpu_expert_shares_become_gpu_experts_in_the_placement() {
        let a = moe_anatomy();
        let mut intent = aie_plan::Intent::all_on(Tier::Ram, 128);
        let share = |t, f| aie_plan::Share::new(t, aie_plan::Amount::Fraction(f));
        intent.subsystems.insert(
            Subsystem::RoutedExperts,
            vec![
                share(Tier::Gpu(0), 0.25),
                share(Tier::Ram, 0.25),
                aie_plan::Share::all(Tier::Disk),
            ],
        );
        let plan = plan_for_candle(&a, &intent, 1, &Default::default()).unwrap();
        let map = aie_plan::candle::compile(&a, &plan, 1).unwrap();
        let p = to_placement(&map);
        // 8 experts: 2 on the GPU (layer 0's first two), 2 in RAM, 4 on disk
        assert_eq!(
            p.gpu_experts_of(0).unwrap(),
            &[(0, Place::Cuda(0)), (1, Place::Cuda(0))].into()
        );
        assert!(p.gpu_experts_of(1).is_none());
        assert!(p.cold_experts_of(0).is_none());
        assert!(p.check(a.parts.iter().map(|t| t.name.as_str()), 2).is_ok());
        // the stacks stay in RAM, where the resident experts are
        assert_eq!(p.of("blk.0.ffn_up_exps.weight"), Place::Cpu);
    }

    #[test]
    fn tiers_and_places_convert_both_ways() {
        let map = Map {
            tensors: [
                ("a".to_string(), Tier::Ram),
                ("b".to_string(), Tier::Gpu(2)),
            ]
            .into(),
            layer_home: vec![Tier::Gpu(2), Tier::Ram],
            embeddings: Tier::Ram,
            output: Tier::Ram,
            expert_tiers: Default::default(),
        };
        let p = to_placement(&map);
        assert_eq!(p.of("a"), Place::Cpu);
        assert_eq!(p.of("b"), Place::Cuda(2));
        assert_eq!(p.layer_home, [Place::Cuda(2), Place::Cpu]);
        assert_eq!(p.default, Place::Cuda(2));
    }

    #[test]
    fn one_memory_row_per_place_with_its_own_bytes() {
        let mut a = aie_candle::Allocated::default();
        a.add_weights(Place::Cpu, 100);
        a.add_weights(Place::Cuda(1), 40);
        a.kv_per_token.insert(Place::Cuda(1), 8);
        let rows = memory_rows(&a, 10, 10, 1, 7, 5, |n| (n == 1).then_some((50, 1000)));
        assert_eq!(rows.len(), 2);
        assert_eq!(
            (rows[0].name.as_str(), rows[0].kind.as_str()),
            ("Host", "host")
        );
        assert_eq!((rows[0].model, rows[0].context), (100, 0));
        assert_eq!(
            (rows[1].name.as_str(), rows[1].kind.as_str()),
            ("CUDA1", "device")
        );
        // 10 tokens of context are one block of 16
        assert_eq!((rows[1].model, rows[1].context), (40, 128));
        // the GPU row has its memory and the scratch, the host row only the disk-read buffers
        assert_eq!(
            (rows[1].free, rows[1].total, rows[1].compute),
            (50, 1000, 7)
        );
        assert_eq!((rows[0].free, rows[0].total, rows[0].compute), (0, 0, 5));
    }

    #[test]
    fn recurrent_state_counts_every_sequence_that_can_be_alive() {
        let mut a = aie_candle::Allocated::default();
        a.kv_per_token.insert(Place::Cuda(1), 8);
        a.recurrent_per_seq.insert(Place::Cuda(1), 1000);
        let ctx = aie_llama::ContextParams {
            max_batch: 4,
            ..Default::default()
        };
        // batched: 4 running and 4 retained, one state each on the GPU and up
        // to 4 snapshots each on the host
        let n = state_seqs(&ctx, true);
        assert_eq!(n, 8);
        let rows = memory_rows(&a, 16, 16, n, 0, 0, |_| None);
        assert_eq!((rows[0].name.as_str(), rows[0].context), ("Host", 32_000));
        assert_eq!(
            (rows[1].name.as_str(), rows[1].context),
            ("CUDA1", 128 + 8000)
        );
        // one session: its state and its snapshots
        assert_eq!(state_seqs(&ctx, false), 1);
        let rows = memory_rows(&a, 16, 16, 1, 0, 0, |_| None);
        assert_eq!((rows[0].context, rows[1].context), (4000, 128 + 1000));
    }

    #[test]
    fn only_the_firm_need_refuses_a_load() {
        const M: u64 = 1 << 20;
        let ram = |free| aie_plan::fit::Capacity {
            name: "RAM".into(),
            total: 1000 * M,
            free,
        };
        let mut a = aie_candle::Allocated::default();
        a.add_weights(Place::Cpu, 100 * M);
        a.add_weights(Place::Cuda(0), 400 * M);
        a.add_weights(Place::Cuda(1), 500 * M);
        let gpus = |free: [u64; 2]| {
            memory_rows(&a, 16, 16, 1, 200 * M, 0, move |n| {
                Some((free[n] * M, 1000 * M))
            })
        };
        // no layer has a KV cache here, so no scratch either: give them some
        let with_scratch = |free| {
            let mut rows = gpus(free);
            for r in rows.iter_mut().filter(|r| r.kind == "device") {
                r.compute = 200 * M;
                r.soft = r.compute;
            }
            rows
        };
        let none = BTreeMap::new();
        let check = |rows: &[_], free, reclaim| check_memory(&needs(rows, ram(free), reclaim));
        assert_eq!(
            check(&with_scratch([600, 700]), 100 * M, &none),
            Ok(Vec::new())
        );
        // the estimate doesn't fit: a warning, one per GPU
        let w = check(&with_scratch([400, 500]), 100 * M, &none).unwrap();
        assert_eq!(w.len(), 2, "{w:?}");
        assert!(
            w[0].starts_with("may run out of GPU memory while serving requests: GPU 0"),
            "{w:?}"
        );
        // the weights don't fit: refused, naming every device that is short
        let e = check(&with_scratch([399, 499]), 99 * M, &none).unwrap_err();
        for part in [
            "GPU 0 needs 400 MiB (weights 400 MiB, KV cache 0 MiB) and has 399 MiB free",
            "GPU 1 needs 500 MiB",
            "RAM needs 100 MiB (weights 100 MiB",
            "kv_tokens",
            "max_batch",
        ] {
            assert!(e.contains(part), "{part}: {e}");
        }
        // what is reclaimed counts as free
        let reclaim = [
            ("CUDA0".to_string(), M),
            ("CUDA1".into(), M),
            ("RAM".into(), M),
        ]
        .into();
        assert!(check(&with_scratch([399, 499]), 99 * M, &reclaim).is_ok());
        // unknown totals never refuse
        let rows = memory_rows(&a, 16, 16, 1, 0, 0, |_| None);
        let unknown = aie_plan::fit::Capacity {
            name: "RAM".into(),
            total: 0,
            free: 0,
        };
        assert_eq!(check_memory(&needs(&rows, unknown, &none)), Ok(Vec::new()));
    }

    #[test]
    fn what_may_never_be_needed_in_ram_only_warns() {
        let mut a = aie_candle::Allocated::default();
        a.add_weights(Place::Cpu, 100 << 20);
        a.recurrent_per_seq.insert(Place::Cpu, 1 << 20);
        // the host row's buffers: disk reads and the expert cache
        let mut rows = memory_rows(&a, 16, 16, 1, 0, 60 << 20, |_| None);
        // and pictures
        add_vision(&mut rows, None, 30 << 20, 10 << 20);
        let snapshots = a.recurrent_snapshot_bytes(1);
        assert!(snapshots > 0);
        assert_eq!(rows[0].soft, snapshots + (100 << 20));
        // the live state stays firm
        assert_eq!(rows[0].need() - rows[0].soft, 101 << 20);
        let ram = |free: u64| aie_plan::fit::Capacity {
            name: "RAM".into(),
            total: 1 << 30,
            free: free << 20,
        };
        let check = |free| check_memory(&needs(&rows, ram(free), &BTreeMap::new()));
        assert_eq!(check(500), Ok(Vec::new()));
        assert!(check(101).unwrap()[0].contains("may run out of memory later"));
        assert!(check(100).is_err());
    }

    #[test]
    fn an_embedding_context_only_warns_and_an_unbatched_one_refuses() {
        let mut a = aie_candle::Allocated::default();
        a.add_weights(Place::Cuda(0), 100);
        a.kv_per_token.insert(Place::Cuda(0), 8);
        let rows = |free| memory_rows(&a, 16, 16, 1, 7, 0, move |_| Some((free, 1000)));
        let ram = aie_plan::fit::Capacity {
            name: "RAM".into(),
            total: 0,
            free: 0,
        };
        let check = |rows: &[_]| check_memory(&needs(rows, ram.clone(), &BTreeMap::new()));
        // room for the weights, not the pool: a chat model needs the pool
        assert!(check(&rows(150)).is_err());
        let mut embedder = rows(150);
        soften_embedder(&mut embedder);
        assert_eq!(check(&embedder).unwrap().len(), 1);
    }

    #[test]
    fn decode_graphs_need_every_layer_and_the_output_on_one_gpu() {
        let out = "output_norm.weight";
        // embeddings are always in RAM
        let mut p = aie_candle::Placement::single(Place::Cuda(0));
        p.by_tensor.insert("token_embd.weight".into(), Place::Cpu);
        assert!(one_gpu_decodes(&p, 2, out));
        p.layer_home = vec![Place::Cuda(0), Place::Cuda(1)];
        assert!(!one_gpu_decodes(&p, 2, out));
        p.layer_home = vec![Place::Cuda(0); 2];
        p.by_tensor.insert(out.into(), Place::Cpu);
        assert!(!one_gpu_decodes(&p, 2, out));
    }

    /// Before anything is allocated: the check comes before the engine's load.
    #[test]
    fn a_load_too_big_for_the_memory_is_refused() {
        let goldens = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/goldens");
        let ram = aie_plan::fit::Capacity {
            name: "RAM".into(),
            total: 1 << 30,
            free: 1,
        };
        let refused = load_candle_into(&tiny_config(goldens.join("tiny-qwen3.gguf")), ram);
        let Err(e) = refused else {
            panic!("it loaded");
        };
        assert!(
            e.starts_with("this placement doesn't fit: RAM needs"),
            "{e}"
        );
    }

    #[test]
    fn vision_memory_is_counted_and_never_required() {
        let mut a = aie_candle::Allocated::default();
        a.add_weights(Place::Cpu, 100);
        a.add_weights(Place::Cuda(0), 40);
        a.add_weights(Place::Cuda(1), 40);
        a.kv_per_token.insert(Place::Cuda(0), 8);
        a.kv_per_token.insert(Place::Cuda(1), 8);
        let mut rows = memory_rows(&a, 10, 10, 1, 7, 5, |_| Some((50, 1000)));
        // the GPU asked for, not the lowest-numbered one
        add_vision(&mut rows, Some(1), 900, 300);
        let compute = |rows: &[aie_llama::fit::Measured], name: &str| {
            rows.iter().find(|r| r.name == name).unwrap().compute
        };
        assert_eq!(compute(&rows, "Host"), 905);
        assert_eq!((compute(&rows, "CUDA0"), compute(&rows, "CUDA1")), (7, 307));
        // no GPU runs layers: the scratch is host memory too
        add_vision(&mut rows, None, 900, 300);
        assert_eq!(compute(&rows, "Host"), 905 + 1200);
    }

    #[test]
    fn the_encoding_gpu_is_that_of_the_first_layer_on_one() {
        let mut placement = aie_candle::Placement::single(Place::Cpu);
        placement.layer_home = vec![Place::Cpu, Place::Cuda(1), Place::Cuda(0)];
        assert_eq!(vision_gpu(&placement, 3), Some(1));
        placement.layer_home = vec![Place::Cpu; 3];
        assert_eq!(vision_gpu(&placement, 3), None);
    }

    #[test]
    fn vision_must_fit_beside_what_the_model_has_yet_to_take() {
        const M: u64 = 1 << 20;
        // the live server's card: what is free once the weights, KV cache and
        // state are on it, the model's compute, and the tower's scratch
        let free = (32768 - 22724 - 6425) * M;
        assert!(vision_fits_gpu(Some(free), 644 * M, 669 * M).is_ok());
        // as little free as its engine reports
        assert!(vision_fits_gpu(Some(1944 * M), 644 * M, 669 * M).is_ok());
        let e = vision_fits_gpu(Some(1300 * M), 644 * M, 669 * M).unwrap_err();
        assert!(e.contains("669 MiB") && e.contains("656 MiB"), "{e}");
        assert!(vision_fits_gpu(None, 644 * M, 669 * M).is_ok());

        assert!(vision_fits_ram(1000 * M, 100 * M, 900 * M).is_ok());
        let e = vision_fits_ram(1000 * M, 200 * M, 900 * M).unwrap_err();
        assert!(e.contains("900 MiB") && e.contains("800 MiB"), "{e}");
        // unknown is not full
        assert!(vision_fits_ram(0, 200 * M, 900 * M).is_ok());
        assert_eq!(vision_host_bytes(900, Some(0)), 900);
        assert_eq!(vision_host_bytes(900, None), 900 + VISION_SCRATCH_ESTIMATE);
    }

    /// A vision file too large for this machine is not counted: the model is
    /// planned as it is without one.
    #[test]
    fn the_dry_run_leaves_out_a_tower_that_does_not_fit() {
        let goldens = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/goldens");
        let mut cfg = tiny_config(goldens.join("tiny-qwen3.gguf"));
        let host = |cfg: &Config| {
            let rows = dry_run_candle(cfg).unwrap().measured;
            rows.iter().find(|r| r.name == "Host").unwrap().compute
        };
        let without = host(&cfg);
        let file = std::env::temp_dir().join(format!("aie-huge-mmproj-{}", std::process::id()));
        // sparse: it has a size and takes no disk
        let made = std::fs::File::create(&file).unwrap();
        cfg.candle.vision = Some(file.clone());
        made.set_len(1 << 20).unwrap();
        let small = host(&cfg);
        made.set_len(1 << 43).unwrap();
        let huge = host(&cfg);
        std::fs::remove_file(file).unwrap();
        assert!(small > without, "{small} {without}");
        assert_eq!(huge, without);
    }

    /// A tiny model in host memory, batched.
    fn tiny_config(model: std::path::PathBuf) -> Config {
        let mut intent = aie_plan::Intent::all_on(Tier::Ram, 128);
        intent.backend = aie_plan::Backend::Candle;
        Config {
            model,
            placement: Placement::Intent { intent },
            context: aie_llama::ContextParams {
                n_ctx: 128,
                threads: 2,
                max_batch: 2,
                ..Default::default()
            },
            pin: Default::default(),
            candle: Default::default(),
            reclaim: Default::default(),
            bundle: None,
            codec: None,
        }
    }

    #[test]
    fn why_pictures_are_refused() {
        let mut cfg = Config {
            model: "m.gguf".into(),
            placement: Placement::Auto {
                n_ctx_min: 1,
                margin: 0,
            },
            pin: Default::default(),
            context: Default::default(),
            reclaim: Default::default(),
            candle: Default::default(),
            bundle: None,
            codec: None,
        };
        cfg.candle.model_name = "hf.co/o/r:Q4_K_M".into();
        let why = |cfg: &Config| no_vision(cfg, true).unwrap_or_default();
        assert!(why(&cfg).contains("`ai-engine pull hf.co/o/r:Q4_K_M` again"));
        cfg.candle.model_name = "local/m:latest".into();
        assert!(why(&cfg).contains("--vision"));
        cfg.candle.vision = Some("v.gguf".into());
        assert_eq!(why(&cfg), "");
        assert!(no_vision(&cfg, false).unwrap().contains("batching"));
        cfg.candle.max_image_tokens = 0;
        assert!(why(&cfg).contains("turned off"));
    }

    #[test]
    fn a_build_without_cuda_refuses_a_gpu_and_says_so() {
        assert!(gpu_support(0, false).is_ok());
        assert!(gpu_support(3, true).is_ok());
        let e = gpu_support(2, false).unwrap_err();
        assert!(e.contains("built without CUDA support"), "{e}");
        assert!(e.contains("GPU 1"), "{e}");
    }

    /// A vision tower that says when it starts a picture, then waits to be
    /// told to fail it.
    struct Slow {
        started: std::sync::mpsc::Sender<u8>,
        fail: std::sync::Mutex<std::sync::mpsc::Receiver<()>>,
    }

    impl crate::images::Tower for Slow {
        fn prepare(&self, file: &[u8]) -> Result<aie_image::Prepared, String> {
            Ok(aie_image::Prepared {
                width: 1,
                height: 1,
                rgb: Vec::new(),
                id: [file[0]; 32],
            })
        }

        fn grid(&self, _: &aie_image::Prepared) -> (usize, usize) {
            (1, 1)
        }

        fn encode(&self, picture: &aie_image::Prepared) -> Result<Vec<f32>, String> {
            self.started.send(picture.id[0]).unwrap();
            self.fail.lock().unwrap().recv().unwrap();
            Err("no memory".into())
        }
    }

    /// The reply's stream starts before the pictures are encoded: a failure
    /// is its error, and a client that goes stops before the next picture.
    #[tokio::test]
    async fn pictures_are_encoded_behind_the_stream() {
        use crate::pb::worker_server::Worker as _;
        use tokio_stream::StreamExt as _;

        let goldens = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/goldens");
        let mut loaded = load_candle(&tiny_config(goldens.join("tiny-qwen3.gguf"))).unwrap();
        // any special token stands for a picture's place
        let crate::Kind::Llm(llm) = &mut loaded.kind else {
            panic!("a language model");
        };
        let llm = std::sync::Arc::get_mut(llm).unwrap();
        let pad = llm.model.tokenize("<|im_start|>", true).unwrap()[0];
        let source = "{% for m in messages %}{% for p in m.content %}\
            <|im_start|>{% endfor %}{% endfor %}";
        llm.chat.template = Ok(crate::chat::Template::new(source, "", "").unwrap().into());
        llm.chat.bos = None;
        let (started, starts) = std::sync::mpsc::channel();
        let (fail, failing) = std::sync::mpsc::channel();
        let tower = Slow {
            started,
            fail: std::sync::Mutex::new(failing),
        };
        llm.images = crate::images::Images::new(std::sync::Arc::new(tower), pad);
        let service = crate::Service(std::sync::Arc::new(loaded));
        // two pictures, files of one byte: 1 and 2
        let request = || {
            let chat = serde_json::json!({ "messages": [{ "role": "user", "content": [
                { "type": "image", "data": "AQ==" }, { "type": "image", "data": "Ag==" } ] }] });
            tonic::Request::new(crate::pb::GenerateRequest {
                audio: Vec::new(),
                input: Some(crate::pb::generate_request::Input::ChatJson(
                    chat.to_string(),
                )),
                max_tokens: 1,
                ..Default::default()
            })
        };
        let wait = std::time::Duration::from_secs(10);

        // answered while the first picture is still being encoded
        let response = tokio::time::timeout(wait, service.generate(request()));
        let mut stream = response.await.unwrap().unwrap().into_inner();
        let starts = tokio::task::spawn_blocking(move || {
            assert_eq!(starts.recv_timeout(wait), Ok(1));
            starts
        })
        .await
        .unwrap();
        fail.send(()).unwrap();
        let e = stream.next().await.unwrap().unwrap_err();
        assert!(e.message().contains("encoding image 1: no memory"), "{e}");
        assert!(stream.next().await.is_none());

        // the client goes during the first picture: the second isn't started
        let stream = service.generate(request()).await.unwrap().into_inner();
        let starts = tokio::task::spawn_blocking(move || {
            assert_eq!(starts.recv_timeout(wait), Ok(1));
            starts
        })
        .await
        .unwrap();
        drop(stream);
        while service
            .0
            .in_flight
            .load(std::sync::atomic::Ordering::SeqCst)
            > 0
        {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        fail.send(()).unwrap();
        assert!(starts.try_recv().is_err());
    }

    // ---- the audio seam through the worker's load path ----

    fn goldens(name: &str) -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/goldens")
            .join(name)
    }

    /// Deterministic values in `[-scale, scale)` (as `aie-candle`'s
    /// `audio_seam` builds its fixtures with).
    fn seeded(n: usize, scale: f32, seed: u64) -> Vec<f32> {
        let mut state = seed | 1;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let u = (state >> 40) as f32 / (1u64 << 24) as f32;
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn le_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// Every fixture below gets a name of its own: tests run side by side.
    fn temp(name: &str) -> std::path::PathBuf {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "aie-worker-audio-{name}-{}-{n}.gguf",
            std::process::id()
        ))
    }

    /// The goldens' tiny Qwen 3 with `<|audio>`, `<|audio|>` and `<audio|>`
    /// added to its vocabulary (as control tokens, as the real files mark
    /// them) and its embedding and output matrices padded to match. Built
    /// here, never committed — an independent copy of `aie-candle`'s
    /// `audio_seam` builder.
    fn qwen3_with_audio_marks() -> std::path::PathBuf {
        use aie_gguf::{Gguf, Value, write::Writer};
        const WIDTH: usize = 64; // tiny-qwen3's embedding width
        const N_MARKS: u32 = 3;
        let source = goldens("tiny-qwen3.gguf");
        let g = Gguf::open(&source).unwrap();
        let bytes = std::fs::read(&source).unwrap();
        let mut w = Writer::new();
        for (k, v) in &g.metadata {
            w = match k.as_str() {
                "tokenizer.ggml.tokens" => {
                    let mut tokens: Vec<Value> = v.as_array().unwrap().to_vec();
                    for mark in ["<|audio>", "<|audio|>", "<audio|>"] {
                        tokens.push(Value::String(mark.into()));
                    }
                    w.kv(k.clone(), Value::Array(8, tokens))
                }
                "tokenizer.ggml.token_type" => {
                    let mut types: Vec<Value> = v.as_array().unwrap().to_vec();
                    // 3 is control: a special token
                    types.extend((0..N_MARKS).map(|_| Value::I32(3)));
                    w.kv(k.clone(), Value::Array(5, types))
                }
                _ => w.kv(k.clone(), v.clone()),
            };
        }
        for t in &g.tensors {
            let from = g.file_offset(t) as usize;
            let mut data = bytes[from..from + t.size as usize].to_vec();
            // the matrices keyed by the vocabulary gain a row per new mark
            if matches!(t.name.as_str(), "token_embd.weight" | "output.weight") {
                assert_eq!(t.dims, vec![WIDTH as u64, 512]);
                data.extend(le_bytes(&seeded(WIDTH * N_MARKS as usize, 0.5, 7)));
                w = w.tensor_data(
                    t.name.clone(),
                    t.ty,
                    &[t.dims[0], t.dims[1] + N_MARKS as u64],
                    data,
                );
            } else {
                w = w.tensor_data(t.name.clone(), t.ty, &t.dims, data);
            }
        }
        let path = temp("qwen3-audio");
        w.write_file(&path).unwrap();
        path
    }

    /// An `mmproj` file with one audio projector: `projector` as written
    /// under `clip.audio.projector_type` (`None` leaves the key out), giving
    /// embeddings `width` wide from frames of `frame` samples.
    fn audio_mmproj(
        name: &str,
        projector: Option<&str>,
        width: usize,
        frame: usize,
    ) -> std::path::PathBuf {
        use aie_gguf::{GgmlType, Value, write::Writer};
        let mut w = Writer::new()
            .str("general.architecture", "clip")
            .str("general.type", "mmproj")
            .str("general.name", name)
            .kv("clip.has_audio_encoder", Value::Bool(true))
            .u32("clip.audio.projection_dim", width as u32)
            .u32("clip.audio.embedding_length", frame as u32);
        if let Some(p) = projector {
            w = w.str("clip.audio.projector_type", p);
        }
        // GGUF lists dimensions innermost first: [frame, width]
        let weight = seeded(width * frame, 0.05, 11);
        w = w.tensor_data(
            "mm.a.input_projection.weight",
            GgmlType::F32,
            &[frame as u64, width as u64],
            le_bytes(&weight),
        );
        let path = temp(name);
        w.write_file(&path).unwrap();
        path
    }

    /// The goldens' tiny Qwen 4 with its `ple.image_token_id` marked special.
    /// The golden points that id at an ordinary vocab word; a real conversion
    /// marks the placeholder as a control token, and the worker refuses a
    /// placeholder text can spell (see [`load_vision`]). Built here, never
    /// committed.
    fn qwen4_with_special_image_token() -> std::path::PathBuf {
        use aie_gguf::{Gguf, Value, write::Writer};
        let source = goldens("tiny-qwen4.gguf");
        let g = Gguf::open(&source).unwrap();
        let bytes = std::fs::read(&source).unwrap();
        let image = g.arch_u64("ple.image_token_id").expect("an image token");
        let mut w = Writer::new();
        for (k, v) in &g.metadata {
            w = match k.as_str() {
                "tokenizer.ggml.token_type" => {
                    let (elem, types) = match v {
                        Value::Array(elem, types) => (*elem, types.clone()),
                        _ => panic!("token types are an array"),
                    };
                    let mut types = types;
                    let at = usize::try_from(image).unwrap();
                    // 3 is control, in the array's own element type
                    types[at] = match types[at] {
                        Value::U32(_) => Value::U32(3),
                        _ => Value::I32(3),
                    };
                    w.kv(k.clone(), Value::Array(elem, types))
                }
                _ => w.kv(k.clone(), v.clone()),
            };
        }
        for t in &g.tensors {
            let from = g.file_offset(t) as usize;
            w = w.tensor_data(
                t.name.clone(),
                t.ty,
                &t.dims,
                bytes[from..from + t.size as usize].to_vec(),
            );
        }
        let path = temp("qwen4-image-token");
        w.write_file(&path).unwrap();
        path
    }

    /// The audio embedder's bytes join the prediction through the seam: the
    /// projector's weight bytes when the engine is batched, nothing otherwise.
    #[test]
    fn the_audio_embedders_bytes_join_the_prediction() {
        let mmproj = goldens("tiny-gemma4-audio-mmproj.gguf");
        let mut cfg = tiny_config(goldens("tiny-gemma4-audio.gguf"));
        cfg.candle.vision = Some(mmproj.clone());
        let header = aie_gguf::Gguf::open_header(&mmproj).unwrap();
        let want = aie_candle::audio::weight_bytes(&header).expect("the file has the matrix");
        assert!(want > 0);
        assert_eq!(audio_bytes(&cfg, true, false), want);
        // an unbatched engine or an embedding context loads no embedder
        assert_eq!(audio_bytes(&cfg, false, false), 0);
        assert_eq!(audio_bytes(&cfg, true, true), 0);
        // a file whose projector this engine doesn't run counts nothing here
        cfg.candle.vision = None;
        assert_eq!(audio_bytes(&cfg, true, false), 0);
    }

    /// Whether the model in `path` and the `mmproj` file are ones whose audio
    /// candle runs: the projector decides, never the architecture.
    #[test]
    fn takes_audio_follows_the_projector_not_the_architecture() {
        let shards = |p: &Path| aie_gguf::open_shards(p, false).unwrap();
        let marked = qwen3_with_audio_marks();
        let audio = audio_mmproj("seam", Some("gemma4ua"), 64, 160);
        // a Qwen 3 — no audio of its own in llama.cpp's world — with a
        // gemma4ua mmproj of a matching width
        assert!(crate::takes_audio(&shards(&marked), &audio));
        // the golden Gemma 4 with its own audio mmproj still says yes
        assert!(crate::takes_audio(
            &shards(&goldens("tiny-gemma4-audio.gguf")),
            &goldens("tiny-gemma4-audio-mmproj.gguf")
        ));
        // a vision-only mmproj doesn't
        assert!(!crate::takes_audio(
            &shards(&marked),
            &goldens("tiny-qwen4-mmproj.gguf")
        ));
        // nor one with no audio projector key, nor a file that isn't an mmproj
        let none = audio_mmproj("none", None, 64, 160);
        assert!(!crate::takes_audio(&shards(&marked), &none));
        assert!(!crate::takes_audio(
            &shards(&marked),
            &goldens("tiny-qwen3.gguf")
        ));
        // the marks are not this check's business: a Qwen 3 without them
        // still says yes here, and the load degrades instead (below)
        assert!(crate::takes_audio(
            &shards(&goldens("tiny-qwen3.gguf")),
            &audio
        ));
        std::fs::remove_file(&marked).ok();
        std::fs::remove_file(&audio).ok();
        std::fs::remove_file(&none).ok();
    }

    /// A Qwen 3 with audio marks and a gemma4ua mmproj loads through the real
    /// path with recordings available; pictures are refused, and the reason
    /// names the projector.
    #[test]
    fn a_qwen3_with_an_audio_mmproj_loads_with_recordings_available() {
        let marked = qwen3_with_audio_marks();
        let audio = audio_mmproj("qwen3-seam", Some("gemma4ua"), 64, 160);
        let mut cfg = tiny_config(marked.clone());
        cfg.candle.vision = Some(audio.clone());
        let loaded = load_candle(&cfg).expect("it loads");
        let crate::Kind::Llm(llm) = &loaded.kind else {
            panic!("a language model");
        };
        assert!(llm.recordings.check().is_ok());
        let e = llm.images.check().unwrap_err();
        assert!(e.message().contains("gemma4ua"), "{e}");
        assert!(e.message().contains("takes audio"), "{e}");
        assert!(
            loaded
                .status
                .warnings
                .iter()
                .any(|w| w.contains("gemma4ua")),
            "{:?}",
            loaded.status.warnings
        );
        std::fs::remove_file(&marked).ok();
        std::fs::remove_file(&audio).ok();
    }

    /// Without the marks in the vocabulary the load degrades to text only,
    /// with the documented reason as a warning.
    #[test]
    fn missing_audio_marks_degrade_to_text_with_a_warning() {
        let audio = audio_mmproj("no-marks", Some("gemma4ua"), 64, 160);
        let mut cfg = tiny_config(goldens("tiny-qwen3.gguf"));
        cfg.candle.vision = Some(audio.clone());
        let loaded = load_candle(&cfg).expect("it loads");
        let crate::Kind::Llm(llm) = &loaded.kind else {
            panic!("a language model");
        };
        let e = llm.recordings.check().unwrap_err();
        assert!(e.message().contains("no audio tokens"), "{e}");
        assert!(
            loaded
                .status
                .warnings
                .iter()
                .any(|w| w.contains("no audio tokens")),
            "{:?}",
            loaded.status.warnings
        );
        std::fs::remove_file(&audio).ok();
    }

    /// A non-batched engine (`max_batch` 0) refuses audio — and pictures —
    /// with the batching engine's reason.
    #[test]
    fn an_unbatched_engine_refuses_audio_with_the_batching_reason() {
        let marked = qwen3_with_audio_marks();
        let audio = audio_mmproj("unbatched", Some("gemma4ua"), 64, 160);
        let mut cfg = tiny_config(marked.clone());
        cfg.context.max_batch = 0;
        cfg.candle.vision = Some(audio.clone());
        let loaded = load_candle(&cfg).expect("it loads");
        let crate::Kind::Llm(llm) = &loaded.kind else {
            panic!("a language model");
        };
        let e = llm.recordings.check().unwrap_err();
        assert!(e.message().contains("batching engine"), "{e}");
        assert!(e.message().contains("max_batch 1 or more"), "{e}");
        let e = llm.images.check().unwrap_err();
        assert!(e.message().contains("batching engine"), "{e}");
        std::fs::remove_file(&marked).ok();
        std::fs::remove_file(&audio).ok();
    }

    /// The accepted change pinned: Gemma 4's audio shards with its audio
    /// mmproj still load with audio working, and the load now warns about
    /// pictures — naming the projector — instead of silently skipping them.
    #[test]
    fn gemma4_audio_loads_with_a_vision_warning_naming_the_projector() {
        let mut cfg = tiny_config(goldens("tiny-gemma4-audio.gguf"));
        cfg.candle.vision = Some(goldens("tiny-gemma4-audio-mmproj.gguf"));
        let loaded = load_candle(&cfg).expect("it loads");
        let crate::Kind::Llm(llm) = &loaded.kind else {
            panic!("a language model");
        };
        assert!(llm.recordings.check().is_ok());
        let e = llm.images.check().unwrap_err();
        assert!(e.message().contains("gemma4ua"), "{e}");
        assert!(e.message().contains("not pictures"), "{e}");
        assert!(
            loaded
                .status
                .warnings
                .iter()
                .any(|w| w.contains("gemma4ua") && w.contains("serving text only")),
            "{:?}",
            loaded.status.warnings
        );
    }

    /// Qwen 4's vision path is untouched by the audio seam: its mmproj still
    /// loads as a vision tower, and audio stays out (M-RoPE).
    #[test]
    fn qwen4_vision_is_unaffected_by_the_audio_seam() {
        let model = qwen4_with_special_image_token();
        let mut cfg = tiny_config(model.clone());
        cfg.candle.vision = Some(goldens("tiny-qwen4-mmproj.gguf"));
        let loaded = load_candle(&cfg).expect("it loads");
        let crate::Kind::Llm(llm) = &loaded.kind else {
            panic!("a language model");
        };
        // pictures load as they always did
        assert!(llm.images.check().is_ok());
        // and audio stays out: M-RoPE until its positions are verified
        let e = llm.recordings.check().unwrap_err();
        assert!(e.message().contains("doesn't take audio"), "{e}");
        std::fs::remove_file(&model).ok();
    }
}
