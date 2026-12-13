//! Loading a model with the candle engine instead of llama.cpp.
//!
//! The user picks it per model with `"backend": "candle"` in the intent.
//! This is phase 2c-1 of `docs/backend-replacement.md`: the engine can place
//! every tensor and every layer on a place of its own, and reads split GGUF
//! files, but this build can only create CPU places, so:
//!
//! * every tensor must be placed in RAM; a GPU is refused with a message
//!   saying GPU support comes with phase 2c-2, and the disk tier is refused
//!   (the engine reads every weight into memory it owns until phase 4);
//! * no NUMA binding and no pinned RAM tier. Weights are plain host memory,
//!   and what the engine loaded is what the plan said, so nothing can be
//!   misplaced.
//!
//! Anything the engine can't do is refused with a message saying why, rather
//! than being quietly ignored. Serving (`generate`, `tokenize`, `status`) is
//! shared with llama.cpp: it only sees the [`aie_backend`] traits.

use crate::{ChatMeta, Config, DryRun, Loaded, Placement, numa};
use aie_candle::Place;
use aie_plan::Tier;
use aie_plan::candle::Map;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::Mutex;

/// What both the load and the dry run start from: the files' headers, the
/// plan, and where the engine will put every tensor, after refusing
/// everything the engine can't do yet.
struct Prepared {
    shards: Vec<aie_gguf::Shard>,
    plan: aie_plan::Plan,
    placement: aie_candle::Placement,
    model_cfg: aie_candle::Config,
    warnings: Vec<String>,
}

/// The candle engine's place for a tier: RAM is the CPU, `Gpu(n)` is CUDA
/// device `n`. (Disk never gets here: [`aie_plan::candle::compile`] refuses it.)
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
) -> Result<aie_plan::Plan, String> {
    let mut intent = intent.clone();
    intent.embeddings.get_or_insert(Tier::Ram);
    if intent.output.is_none() {
        // plan once to learn where the last layer lives, then again with the
        // head put there
        let mut first = intent.clone();
        first.output = Some(Tier::Ram);
        let home = aie_plan::plan(anatomy, &first, gpus)
            .map_err(|e| e.to_string())?
            .layer_home
            .last()
            .copied()
            .unwrap_or(Tier::Ram);
        intent.output = Some(home);
    }
    aie_plan::plan(anatomy, &intent, gpus).map_err(|e| e.to_string())
}

fn prepare(cfg: &Config) -> Result<Prepared, String> {
    let Placement::Intent { intent } = &cfg.placement else {
        return Err("the candle backend needs a placement written as an intent".into());
    };
    let shards = aie_gguf::open_shards(&cfg.model, true).map_err(|e| e.to_string())?;
    let anatomy = aie_anatomy::Anatomy::from_shards(&shards).map_err(|e| e.to_string())?;
    let model_cfg = aie_candle::Config::from_gguf(&shards[0].gguf)?;
    // How many GPUs there are is not known to this build (it can't use
    // any), so take the ones the intent names: the planner's own "no such
    // GPU" check is not the message the user needs. The GPU refusal is below.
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
    let plan = plan_for_candle(&anatomy, intent, named)?;
    let map = aie_plan::candle::compile(&anatomy, &plan, named).map_err(|e| e.to_string())?;
    if let Some(gpu) = map.gpus().first() {
        return Err(format!(
            "this build of the candle backend has no GPU support yet (phase 2c-2); \
             this placement uses GPU {gpu}: place everything in RAM"
        ));
    }
    let mut warnings = Vec::new();
    if intent.host_node.is_some() {
        warnings.push(
            "the candle backend ignores host_node: it doesn't bind to a NUMA node yet".into(),
        );
    }
    if intent.allow_repack {
        warnings.push("the candle backend ignores allow_repack: it never repacks weights".into());
    }
    Ok(Prepared {
        placement: to_placement(&map),
        shards,
        plan,
        model_cfg,
        warnings,
    })
}

/// One memory row per place the model uses: the weights and the KV cache
/// for `n_ctx` tokens that the engine's accounting gives for it. The engine
/// allocates its compute scratch as it goes (`aie_candle::scratch_bytes` is
/// an estimate, not a measurement), so `compute` is 0 rather than a guess.
fn memory_rows(a: &aie_candle::Allocated, n_ctx: u64) -> Vec<aie_llama::fit::Measured> {
    let kv = a.kv_bytes(n_ctx);
    a.places()
        .into_iter()
        .map(|place| {
            let (name, kind) = match place {
                Place::Cpu => ("Host".to_string(), "host"),
                Place::Cuda(n) => (format!("CUDA{n}"), "device"),
            };
            aie_llama::fit::Measured {
                name,
                kind: kind.into(),
                total: 0,
                free: 0,
                model: a.weights.get(&place).copied().unwrap_or(0),
                context: kv.get(&place).copied().unwrap_or(0),
                compute: 0,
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

/// Plan and memory for a placement, without loading the weights.
pub(crate) fn dry_run_candle(cfg: &Config) -> Result<DryRun, String> {
    let p = prepare(cfg)?;
    let predicted = aie_candle::predict(&p.model_cfg, &p.shards, &p.placement);
    Ok(DryRun {
        measured: memory_rows(&predicted, u64::from(cfg.context.n_ctx)),
        plan: p.plan,
    })
}

/// Load the model with candle. Blocking; run before serving.
pub(crate) fn load_candle(cfg: &Config) -> Result<Loaded, String> {
    let p = prepare(cfg)?;
    for w in &p.warnings {
        eprintln!("warning: {w}");
    }
    let threads = threads_for(cfg);
    let t0 = Instant::now();
    let model = aie_candle::Model::load(
        &cfg.model,
        &aie_candle::LoadOptions {
            placement: Some(p.placement.clone()),
            ..aie_candle::LoadOptions::with_threads(threads)
        },
    )
    .map_err(|e| e.to_string())?;
    let load_ms = t0.elapsed().as_millis() as u64;

    let n_ctx = cfg.context.n_ctx;
    let session = model.new_session(n_ctx);
    let weight_bytes = files_size(&p.shards)?;
    let rows = memory_rows(model.allocated(), u64::from(n_ctx));
    let kv_on_host = rows
        .iter()
        .find(|r| r.kind == "host")
        .map_or(0, |r| r.context);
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
        placement_json,
        misplaced: 0,
        load_ms,
        plan_json,
        warnings: p.warnings,
        memory_json,
        // the engine placed each tensor as the plan says, by construction
        plan_measured: true,
        ..Default::default()
    };
    // No NUMA binding yet: say so, so the status page doesn't claim one.
    let host = numa::Applied {
        node: 0,
        auto: true,
        reason: "candle backend: no NUMA binding yet".into(),
        cpus: Vec::new(),
        affinity_error: None,
        policy: "default".into(),
        policy_verified: false,
        policy_error: None,
    };
    let meta = &p.shards.first().ok_or("the model has no files")?.gguf;
    Ok(Loaded {
        ctx: Arc::new(Mutex::new(Box::new(session))),
        cache_owner: Default::default(),
        model,
        status,
        disk_ranges: Vec::new(),
        model_files: p.shards.iter().map(|s| s.path.clone()).collect(),
        stats: Default::default(),
        host,
        topo: numa::Topology::read(Path::new("/")),
        threads: threads as i32,
        host_alloc: numa::HostAlloc {
            kv_cache: kv_on_host,
            compute: 0,
        },
        chat: ChatMeta::read(meta),
    })
}

/// The tier a tensor was loaded on, from the engine's placement.
fn tier_of(p: &Prepared, name: &str) -> Tier {
    match p.placement.of(name) {
        Place::Cpu => Tier::Ram,
        Place::Cuda(n) => Tier::Gpu(n as u32),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let rows = memory_rows(&a, 10);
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
        assert_eq!((rows[1].model, rows[1].context), (40, 80));
    }
}
