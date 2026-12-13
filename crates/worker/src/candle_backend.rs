//! Loading a model with the candle engine instead of llama.cpp.
//!
//! This is the first step of the candle backend (phase 2b-1 of
//! `docs/backend-replacement.md`): the user picks it per model with
//! `"backend": "candle"` in the intent. What it can do is deliberately small:
//!
//! * the CPU only, so every tensor must be placed in RAM;
//! * one GGUF file, not a split one;
//! * no NUMA binding, no pinned RAM tier, no placement check (the weights
//!   are plain host memory, so there is nothing to be misplaced).
//!
//! Anything else is refused with a message saying why, rather than being
//! quietly ignored. Serving (`generate`, `tokenize`, `status`) is shared with
//! llama.cpp: it only sees the [`aie_backend`] traits.

use crate::{ChatMeta, Config, DryRun, Loaded, Placement, numa};
use aie_plan::Tier;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::Mutex;

/// Whether the plan is all RAM, or why not. Pure, so
/// it is tested without a model: candle runs on the CPU, so every
/// tensor must be in RAM.
pub(crate) fn all_ram_check(plan: &aie_plan::Plan) -> Result<(), String> {
    match plan.tensors.values().find(|t| **t != Tier::Ram) {
        None => Ok(()),
        Some(t) => Err(format!(
            "the candle backend runs on the CPU in this release; place everything in RAM (this placement puts weights on {t})"
        )),
    }
}

/// What both the load and the dry run start from: the file's anatomy and
/// an all-RAM plan, after refusing everything candle can't do yet.
struct Prepared {
    shards: Vec<aie_gguf::Shard>,
    plan: aie_plan::Plan,
    warnings: Vec<String>,
}

fn prepare(cfg: &Config) -> Result<Prepared, String> {
    let Placement::Intent { intent } = &cfg.placement else {
        return Err("the candle backend needs a placement written as an intent".into());
    };
    let shards = aie_gguf::open_shards(&cfg.model, true).map_err(|e| e.to_string())?;
    if shards.len() > 1 {
        return Err("the candle backend doesn't read split GGUF files yet".into());
    }
    let anatomy = aie_anatomy::Anatomy::from_shards(&shards).map_err(|e| e.to_string())?;
    // "No choice" for the embeddings and the output head means llama.cpp's
    // choice (the mapped file, i.e. disk). There is no such choice here:
    // candle reads everything into RAM, so an unset one means RAM. An
    // explicit tier is kept, and refused below if it isn't RAM.
    let mut intent = intent.clone();
    intent.embeddings.get_or_insert(Tier::Ram);
    intent.output.get_or_insert(Tier::Ram);
    // Zero GPUs: candle runs on the CPU, so a plan that wants a GPU is
    // refused by the planner with its usual message.
    let plan = aie_plan::plan(&anatomy, &intent, 0).map_err(|e| e.to_string())?;
    all_ram_check(&plan)?;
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
        shards,
        plan,
        warnings,
    })
}

/// Bytes of the KV cache for `n_ctx` tokens: keys and values, per layer, as
/// f32 (candle's cache keeps the activations' type).
fn kv_bytes(cfg: &aie_candle::Config, n_ctx: u64) -> u64 {
    2 * cfg.n_layer as u64 * cfg.n_head_kv as u64 * cfg.head_dim as u64 * n_ctx * 4
}

/// The one memory row candle has: the model and its KV cache in host RAM.
/// llama.cpp reports compute scratch too; candle allocates its own as it
/// goes, so it's 0 here rather than a guess.
fn host_row(model_bytes: u64, kv: u64) -> aie_llama::fit::Measured {
    aie_llama::fit::Measured {
        name: "Host".into(),
        kind: "host".into(),
        total: 0,
        free: 0,
        model: model_bytes,
        context: kv,
        compute: 0,
    }
}

fn file_size(path: &Path) -> Result<u64, String> {
    std::fs::metadata(path)
        .map(|m| m.len())
        .map_err(|e| format!("{}: {e}", path.display()))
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
    let header = &p.shards[0].gguf;
    let model_cfg = aie_candle::Config::from_gguf(header)?;
    let kv = kv_bytes(&model_cfg, u64::from(cfg.context.n_ctx));
    let measured = vec![host_row(file_size(&cfg.model)?, kv)];
    Ok(DryRun {
        plan: p.plan,
        measured,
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
    let model =
        aie_candle::Model::load(&cfg.model, &aie_candle::LoadOptions::with_threads(threads))
            .map_err(|e| e.to_string())?;
    let load_ms = t0.elapsed().as_millis() as u64;

    let n_ctx = cfg.context.n_ctx;
    let session = model.new_session(n_ctx);
    let weight_bytes = file_size(&cfg.model)?;
    let kv = kv_bytes(model.config(), u64::from(n_ctx));
    let memory_json =
        serde_json::to_string(&[host_row(weight_bytes, kv)]).map_err(|e| e.to_string())?;
    let plan_json = serde_json::to_string(&p.plan).map_err(|e| e.to_string())?;

    let status = aie_proto::worker::StatusReply {
        model_path: cfg.model.display().to_string(),
        description: model.description(),
        n_ctx,
        weight_bytes,
        // nothing is placed by the engine, so there is nothing to compare
        placement_json: "{}".into(),
        misplaced: 0,
        load_ms,
        plan_json,
        warnings: p.warnings,
        memory_json,
        // all RAM by construction: what the plan says is what happened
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
            kv_cache: kv,
            compute: 0,
        },
        chat: ChatMeta::read(meta),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn plan_with(tiers: &[Tier]) -> aie_plan::Plan {
        aie_plan::Plan {
            layer_home: vec![Tier::Ram],
            tensors: tiers
                .iter()
                .enumerate()
                .map(|(i, t)| (format!("t{i}"), *t))
                .collect::<BTreeMap<_, _>>(),
            n_ctx: 128,
            expert_cache_bytes: 0,
            allow_repack: false,
            host_node: None,
        }
    }

    #[test]
    fn only_an_all_ram_plan_is_accepted() {
        assert!(all_ram_check(&plan_with(&[Tier::Ram, Tier::Ram])).is_ok());
        let e = all_ram_check(&plan_with(&[Tier::Ram, Tier::Gpu(0)])).unwrap_err();
        assert!(
            e.contains("place everything in RAM") && e.contains("GPU 0"),
            "{e}"
        );
        assert!(all_ram_check(&plan_with(&[Tier::Disk])).is_err());
    }
}
