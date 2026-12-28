//! Placement API: what the placement UI and `ai-engine place` use.
//!
//! GET  /api/aie/placement?model=NAME  anatomy, saved intent, and (if loaded)
//!                                    the plan and where the weights really are
//! PUT  /api/aie/placement             {model, intent | null, reload?}: save or
//!                                    forget a placement; applies at next load

use super::{Body, State};
use crate::ApiError;
use crate::workers::Worker;
use aie_anatomy::Anatomy;
use aie_plan::{Intent, Plan, Tier};
use axum::Json;
use axum::extract::Query;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Deserialize)]
pub struct ModelQuery {
    model: String,
}

/// The anatomy of the model whose first (or only) file is `path`, with every
/// file of a split model read (issue #8). A speech model (`path` is its
/// folder, or its GGUF with the `codec`) is one piece, whose size depends on
/// whether it is `on_gpu`.
pub(crate) fn anatomy(
    path: &std::path::Path,
    codec: Option<&std::path::Path>,
    on_gpu: bool,
) -> Result<Anatomy, ApiError> {
    if codec.is_some() || path.is_dir() {
        let r = crate::Resolved {
            name: path.display().to_string(),
            path: path.to_path_buf(),
            manifest: None,
            vision: None,
            codec: codec.map(Into::into),
        };
        let bundle =
            crate::speech::bundle(&r)?.ok_or_else(|| ApiError::internal("not a model folder"))?;
        let files = aie_speech::Files { model: path, codec };
        return aie_worker::speech::anatomy(files, bundle, on_gpu).map_err(ApiError::internal);
    }
    let shards =
        aie_gguf::open_shards(path, false).map_err(|e| ApiError::internal(e.to_string()))?;
    Anatomy::from_shards(&shards).map_err(|e| ApiError::internal(e.to_string()))
}

fn tier_key(t: &Tier) -> String {
    match t {
        Tier::Gpu(i) => format!("gpu{i}"),
        Tier::Ram => "ram".into(),
        Tier::Disk => "disk".into(),
    }
}

/// Live numbers from a worker: speeds, totals, disk-tier residency.
pub async fn live_stats(w: &Worker) -> Value {
    let Ok(st) = w.client().status(aie_proto::worker::StatusRequest {}).await else {
        return Value::Null;
    };
    let st = st.into_inner();
    let rate = |tokens: u64, ns: u64| {
        if ns == 0 {
            0.0
        } else {
            tokens as f64 / (ns as f64 / 1e9)
        }
    };
    json!({
        "requests": st.requests,
        "prompt_tokens": st.prompt_tokens,
        "cached_tokens": st.cached_tokens,
        "completion_tokens": st.completion_tokens,
        // only decoded tokens took prefill time
        "prefill_tps": rate(st.prompt_tokens.saturating_sub(st.cached_tokens), st.prefill_ns),
        "decode_tps": rate(st.completion_tokens.saturating_sub(st.requests), st.decode_ns),
        // the candle batcher's KV pool, in blocks of 16 tokens (0 for llama.cpp)
        "kv_blocks_total": st.kv_blocks_total,
        "kv_blocks_free": st.kv_blocks_free,
        "last_prefill_tps": st.last_prefill_tps,
        "last_decode_tps": st.last_decode_tps,
        "disk_tier_bytes": st.disk_tier_bytes,
        // the candle engine's hot-expert cache (all 0 without experts on disk)
        "expert_cache": {
            "budget": st.expert_cache_budget,
            "resident": st.expert_cache_resident,
            "hits": st.expert_cache_hits,
            "misses": st.expert_cache_misses,
            "evictions": st.expert_cache_evictions,
            "bytes_read": st.expert_cache_bytes_read,
            "read_ns": st.expert_cache_read_ns,
            // reads the cache did not keep (admission refused them)
            "rejected": st.expert_cache_rejected,
        },
        "disk_tier_resident": st.disk_tier_resident,
        "ram_tier": serde_json::from_str::<Value>(&st.ram_tier_json).unwrap_or(Value::Null),
        "host": serde_json::from_str::<Value>(&st.host_json).unwrap_or(Value::Null),
    })
}

/// GET /api/aie/stats: every loaded model's live numbers, by model name:
/// its first copy's, with every copy's under `copies` when it has several.
pub async fn stats(st: State) -> Json<Value> {
    let mut out = serde_json::Map::new();
    for w in st.0.workers.list().await {
        let mut s = live_stats(&w).await;
        if let Value::Object(m) = &mut s {
            m.insert("copy".into(), json!(w.copy));
            // of this daemon's claims on the copy: running now, how many it
            // runs at once, and the ones that wait (#19)
            m.insert("active".into(), json!(w.active()));
            m.insert("max_batch".into(), json!(w.capacity()));
            m.insert("queued".into(), json!(w.queued()));
        }
        match out.get_mut(&w.name) {
            // list() gives a model's copies together, lowest first
            Some(first) => {
                if first.get("copies").is_none() {
                    let me = first.clone();
                    first["copies"] = json!([me]);
                }
                if let Some(Value::Array(all)) = first.get_mut("copies") {
                    all.push(s);
                }
            }
            None => {
                out.insert(w.name.clone(), s);
            }
        }
    }
    Json(Value::Object(out))
}

/// `backend_reason` of a status, `null` where there is none.
pub(crate) fn reason(st: &aie_proto::worker::StatusReply) -> Option<&str> {
    Some(st.backend_reason.as_str()).filter(|r| !r.is_empty())
}

/// Whether a placement is a speech model's on a GPU.
pub(crate) fn speech_on_gpu(i: Option<&Intent>) -> bool {
    i.is_some_and(|i| matches!(aie_worker::speech::placement_tier(i), Ok(Tier::Gpu(_))))
}

/// [`anatomy`] of a running copy's model, as it is loaded.
fn worker_anatomy(w: &Worker) -> Result<Anatomy, ApiError> {
    let on_gpu = serde_json::from_str::<Plan>(&w.status.plan_json)
        .is_ok_and(|p| p.layer_home.iter().any(|t| matches!(t, Tier::Gpu(_))));
    anatomy(&w.model_path, w.codec.as_deref(), on_gpu)
}

/// Bytes of the "other" subsystem that belong to no layer.
fn other_outside_layers(a: &Anatomy) -> u64 {
    a.parts
        .iter()
        .filter(|p| p.layer.is_none() && p.subsystem == aie_anatomy::Subsystem::Other)
        .map(|p| p.bytes)
        .sum()
}

/// What's in the "other" subsystem, by tensor name with the layer number
/// taken out (`blk.*.foo.weight`): how many tensors, how many bytes, and
/// whether they're inside layers (and so follow them). Biggest first.
fn other_parts(a: &Anatomy) -> Vec<Value> {
    let mut by: BTreeMap<String, (u64, u64, bool)> = BTreeMap::new();
    for p in &a.parts {
        if p.subsystem != aie_anatomy::Subsystem::Other {
            continue;
        }
        let family = match (p.layer, p.name.strip_prefix("blk.")) {
            (Some(_), Some(rest)) => {
                format!("blk.*.{}", rest.split_once('.').map_or("", |(_, r)| r))
            }
            _ => p.name.clone(),
        };
        let e = by.entry(family).or_insert((0, 0, p.layer.is_some()));
        e.0 += 1;
        e.1 += p.bytes;
    }
    let mut out: Vec<(String, (u64, u64, bool))> = by.into_iter().collect();
    out.sort_by(|x, y| y.1.1.cmp(&x.1.1).then_with(|| x.0.cmp(&y.0)));
    out.into_iter()
        .map(|(name, (tensors, bytes, in_layers))| {
            json!({ "name": name, "tensors": tensors, "bytes": bytes, "in_layers": in_layers })
        })
        .collect()
}

/// Bytes per subsystem per tier key, as a plan puts them.
fn planned_by_subsystem(a: &Anatomy, plan: &Plan) -> BTreeMap<String, BTreeMap<String, u64>> {
    let mut by_sub: BTreeMap<String, BTreeMap<String, u64>> = BTreeMap::new();
    for part in &a.parts {
        for (t, bytes) in plan.part_bytes(part) {
            *by_sub
                .entry(part.subsystem.label().to_string())
                .or_default()
                .entry(tier_key(&t))
                .or_default() += bytes;
        }
    }
    by_sub
}

/// Where each MoE layer's routed experts are, expert by expert: per layer the
/// number of experts on each tier (`gpuN`, `ram`, `disk`), then the totals.
/// A layer the plan does not split has all its experts where its stacks are.
/// Empty for a model without routed experts.
fn expert_tier_counts(a: &Anatomy, plan: &Plan) -> Value {
    let n = a.moe.map_or(0, |m| m.experts as usize);
    let mut layers: BTreeMap<u32, Vec<Tier>> = BTreeMap::new();
    for p in a.parts_of(aie_anatomy::Subsystem::RoutedExperts) {
        let Some(l) = p.layer else { continue };
        if layers.contains_key(&l) {
            continue;
        }
        let tiers = match plan.expert_tiers.get(&l).filter(|t| !t.is_empty()) {
            Some(t) => t.clone(),
            None => match plan.tensors.get(&p.name) {
                Some(&t) => vec![t; n],
                None => continue,
            },
        };
        layers.insert(l, tiers);
    }
    let mut total: BTreeMap<String, u64> = BTreeMap::new();
    let per_layer: Vec<Value> = layers
        .iter()
        .map(|(l, tiers)| {
            let mut by: BTreeMap<String, u64> = BTreeMap::new();
            for t in tiers {
                *by.entry(tier_key(t)).or_default() += 1;
                *total.entry(tier_key(t)).or_default() += 1;
            }
            json!({ "layer": l, "experts": tiers.len(), "by_tier": by })
        })
        .collect();
    json!({ "layers": per_layer, "total": total })
}

/// The routing profile's state for a model: whether the daemon keeps one, what
/// its file holds, and how many forward steps the running engine has counted
/// (`None` when it counts nothing: llama.cpp, or no routed experts).
async fn routing_profile_state(st: &State, w: &Worker) -> Value {
    let path = st.0.workers.profile_path(&w.model_path);
    let enabled = path.is_some();
    let saved = match path {
        Some(p) => tokio::task::spawn_blocking(move || {
            let modified = std::fs::metadata(&p)
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs());
            aie_worker::profile::load(&p).ok().map(|pr| {
                json!({
                    "steps": pr.steps,
                    "halflife": pr.halflife,
                    "n_layer": pr.n_layer,
                    "n_expert": pr.n_expert,
                    "modified": modified,
                })
            })
        })
        .await
        .ok()
        .flatten(),
        None => None,
    };
    let reply = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        w.client()
            .routing_profile(aie_proto::worker::RoutingProfileRequest {}),
    )
    .await;
    let live = reply
        .ok()
        .and_then(Result::ok)
        .and_then(|r| {
            serde_json::from_str::<aie_plan::candle::RoutingProfile>(&r.into_inner().profile_json)
                .ok()
        })
        .map(|p| p.steps);
    json!({ "enabled": enabled, "saved": saved, "live_steps": live })
}

/// How many GPUs an intent mentions (the daemon has no CUDA to ask).
fn intent_gpus(i: &Intent) -> u32 {
    let gpu = |t: &Tier| {
        if let Tier::Gpu(g) = t {
            Some(g + 1)
        } else {
            None
        }
    };
    i.layers
        .iter()
        .chain(i.subsystems.values().flatten())
        .filter_map(|s| gpu(&s.tier))
        .chain(
            [i.embeddings, i.output]
                .into_iter()
                .flatten()
                .filter_map(|t| gpu(&t)),
        )
        .max()
        .unwrap_or(0)
}

/// What a tier or location looks like in the verified report (`Where` as JSON).
fn where_text(w: &Value) -> String {
    if let Some(t) = w.get("Tier") {
        return match serde_json::from_value::<Tier>(t.clone()) {
            Ok(t) => match t {
                Tier::Gpu(i) => format!("GPU {i}"),
                Tier::Ram => "RAM".into(),
                Tier::Disk => "the model file (disk tier)".into(),
            },
            Err(_) => t.to_string(),
        };
    }
    if let Some(b) = w.get("Buffer").and_then(Value::as_str) {
        return format!("a {b} buffer");
    }
    "host memory, seen only via copies".into()
}

/// The weights verify found somewhere other than planned, grouped by
/// subsystem and planned tier: `{subsystem, planned, actual, tensors, bytes}`.
fn misplaced_detail(a: &Anatomy, plan: &Plan, report: &Value) -> Vec<Value> {
    let Some(weights) = report.get("weights").and_then(Value::as_object) else {
        return vec![];
    };
    let mut groups: BTreeMap<(String, String, String), (u64, u64)> = BTreeMap::new();
    for part in &a.parts {
        let (Some(planned), Some(actual)) = (plan.tensors.get(&part.name), weights.get(&part.name))
        else {
            continue;
        };
        // as `Where::is`: seen only through copies is the file mapping
        let on_disk = actual.as_str() == Some("HostViaCopy") && *planned == Tier::Disk;
        if on_disk
            || actual
                .get("Tier")
                .and_then(|t| serde_json::from_value::<Tier>(t.clone()).ok())
                == Some(*planned)
        {
            continue;
        }
        let e = groups
            .entry((
                part.subsystem.label().into(),
                tier_key(planned),
                where_text(actual),
            ))
            .or_default();
        e.0 += 1;
        e.1 += part.bytes;
    }
    groups
        .into_iter()
        .map(|((sub, planned, actual), (n, b))| {
            json!({ "subsystem": sub, "planned": planned, "actual": actual, "tensors": n, "bytes": b })
        })
        .collect()
}

pub async fn get_placement(
    st: State,
    Query(q): Query<ModelQuery>,
) -> Result<Json<Value>, ApiError> {
    let r = st.0.resolve(&q.model)?;
    let bundle = crate::speech::bundle(&r)?;
    let speech = bundle.is_some();
    let saved = st.0.saved_intent(&r.name)?;
    let a = match st.0.workers.get(&r.name).await.filter(|_| speech) {
        Some(w) => worker_anatomy(&w)?,
        None => anatomy(&r.path, r.codec.as_deref(), speech_on_gpu(saved.as_ref()))?,
    };
    let subsystems: BTreeMap<String, u64> = a
        .subsystem_bytes()
        .into_iter()
        .map(|(s, b)| (s.label().to_string(), b))
        .collect();
    let mut out = json!({
        "model": r.name,
        "anatomy": {
            "architecture": a.architecture,
            "supported": speech || a.is_supported(),
            // a speech model: one piece, in RAM or on one GPU
            "speech": speech,
            "task": bundle.map(|b| b.task()),
            "layers": a.layers,
            "moe": a.moe,
            "kv": a.kv,
            "recurrent": a.recurrent,
            "bytes": a.total_bytes(),
            "subsystems": subsystems,
            // "other" tensors outside any layer: the planner leaves them in
            // the model file (disk tier); the rest follow their layer
            "other_outside_layers": other_outside_layers(&a),
            // what "other" holds, so an unfamiliar architecture explains itself
            "other_parts": other_parts(&a),
        },
        "intent": st.0.saved_intent(&r.name)?,
        "loaded": Value::Null,
    });
    // A saved placement that isn't loaded: where it would put each subsystem.
    if let Some(i) = saved
        && st.0.workers.get(&r.name).await.is_none()
        && let Some(plan) = if speech {
            aie_worker::speech::placement_tier(&i)
                .ok()
                .map(|t| aie_worker::speech::plan(t, i.host_node))
        } else {
            let i = st.0.effective_intent(&r.path, i);
            crate::plan_intent(&a, &i, intent_gpus(&i)).ok()
        }
    {
        out["intended"] = json!(planned_by_subsystem(&a, &plan));
        out["intended_expert_tiers"] = expert_tier_counts(&a, &plan);
    }
    if let Some(w) = st.0.workers.get(&r.name).await {
        let plan: Option<Plan> = serde_json::from_str(&w.status.plan_json).ok();
        let report: Option<Value> = serde_json::from_str(&w.status.placement_json).ok();
        // per-subsystem bytes per tier, as planned
        let by_sub = plan
            .as_ref()
            .map(|p| planned_by_subsystem(&a, p))
            .unwrap_or_default();
        // The expert cache follows the layer split; users can't place it.
        let expert_cache: Vec<Value> = plan
            .as_ref()
            .map(|p| {
                aie_plan::fit::expert_cache_split(&a, p)
                    .into_iter()
                    .map(|(gpu, bytes)| json!({ "gpu": gpu, "bytes": bytes }))
                    .collect()
            })
            .unwrap_or_default();
        let stats = live_stats(&w).await;
        let expert_tiers = plan
            .as_ref()
            .map_or(Value::Null, |p| expert_tier_counts(&a, p));
        let routing_profile = routing_profile_state(&st, &w).await;
        out["loaded"] = json!({
            "description": w.status.description,
            "n_ctx": w.n_ctx,
            // the engine, why (only where the engine chose) and candle's KV
            // pool in token positions
            "backend": w.status.backend,
            "backend_reason": reason(&w.status),
            "kv_tokens": w.status.kv_tokens,
            "misplaced": w.status.misplaced,
            // automatic placement: `plan` is what was measured, so nothing
            // can be misplaced; `unmeasured` weights keep llama.cpp's
            // predicted tier
            "plan_measured": w.status.plan_measured,
            "unmeasured": w.status.unmeasured,
            "load_ms": w.status.load_ms,
            "warnings": w.status.warnings,
            "measured": serde_json::from_str::<Value>(&w.status.memory_json).unwrap_or(Value::Null),
            "planned": by_sub,
            // weights verify found elsewhere than planned, by subsystem
            "misplaced_detail": match (&plan, &report) {
                (Some(p), Some(r)) if !w.status.plan_measured => misplaced_detail(&a, p, r),
                _ => vec![],
            },
            "expert_cache": expert_cache,
            // per layer, how many routed experts are on each tier
            "expert_tiers": expert_tiers,
            // the candle engine's usage profile: kept in a file, and counted live
            "routing_profile": routing_profile,
            // which socket the host side is pinned to, and where it really is
            "host": stats["host"].clone(),
            "stats": stats,
            "plan": plan,
            "verified": report,
        });
    }
    Ok(Json(out))
}

#[derive(Deserialize)]
pub struct PutReq {
    model: String,
    intent: Option<Intent>,
    #[serde(default)]
    reload: bool,
}

/// Plan an intent against its model now so obvious mistakes fail here, not at
/// load.
pub(crate) fn check_intent(
    d: &crate::Daemon,
    res: &crate::Resolved,
    i: &Intent,
) -> Result<(), ApiError> {
    // The GPU count isn't known in the daemon (no CUDA here), so allow as
    // many GPUs as the intent mentions.
    let gpus = intent_gpus(i);
    let i = &d.effective_intent(&res.path, i.clone());
    if crate::speech::bundle(res)?.is_some() {
        aie_worker::speech::usable_tier(i)
            .map_err(|e| ApiError::bad_request(format!("{}: {e}", res.name)))?;
    } else {
        let a = anatomy(&res.path, None, false)?;
        crate::plan_intent(&a, i, gpus).map_err(|e| ApiError::bad_request(e.to_string()))?;
    }
    i.copies.check(gpus).map_err(ApiError::bad_request)?;
    // The socket must exist here (the daemon reads the same sysfs the workers do).
    let topo = aie_worker::numa::Topology::read(std::path::Path::new("/"));
    aie_worker::numa::choose(&topo, i.host_node, None, |_| None).map_err(ApiError::bad_request)?;
    Ok(())
}

pub async fn put_placement(st: State, Body(r): Body<PutReq>) -> Result<Json<Value>, ApiError> {
    let res = st.0.resolve(&r.model)?;
    // not during a preset switch, which may just have loaded the model
    let _one = match r.reload {
        true => Some(st.0.presets.switch.lock().await),
        false => None,
    };
    if r.reload {
        st.0.refuse_preset_placement(&res.name)?;
    }
    if let Some(i) = &r.intent {
        check_intent(&st.0, &res, i)?;
    }
    st.0.save_intent(&res.name, r.intent.as_ref())?;
    let unloaded = if r.reload {
        st.0.workers.unload(&res.name).await
    } else {
        false
    };
    Ok(Json(
        json!({ "model": res.name, "saved": r.intent.is_some(), "unloaded": unloaded }),
    ))
}

/// One model's pending placement: an intent, or `null` for automatic.
#[derive(Deserialize)]
pub struct Edit {
    model: String,
    #[serde(default)]
    intent: Option<Intent>,
}

#[derive(Deserialize)]
pub struct EditsReq {
    edits: Vec<Edit>,
}

/// An edit made ready to check and apply.
struct Prepared {
    name: String,
    intent: Option<Intent>,
    spec: Option<crate::workers::LoadSpec>,
    need: Result<crate::apply::Need, String>,
    planned: Value,
    loaded: Option<crate::apply::Usage>,
}

async fn prepare(st: &State, edits: Vec<Edit>) -> Vec<Prepared> {
    let one = |e: Edit| async move {
        let mut p = Prepared {
            name: e.model.clone(),
            intent: e.intent.clone(),
            spec: None,
            need: Err(String::new()),
            planned: Value::Null,
            loaded: None,
        };
        let r = match st.0.resolve(&e.model) {
            Ok(r) => r,
            Err(err) => {
                p.need = Err(err.1);
                return p;
            }
        };
        p.name = r.name.clone();
        let bundle = match crate::speech::bundle(&r) {
            Ok(b) => b,
            Err(err) => {
                p.need = Err(err.1);
                return p;
            }
        };
        let a = match anatomy(
            &r.path,
            r.codec.as_deref(),
            speech_on_gpu(e.intent.as_ref()),
        ) {
            Ok(a) => a,
            Err(err) => {
                p.need = Err(err.1);
                return p;
            }
        };
        // what unloading it frees: every copy's memory, as measured
        let running = st.0.workers.copies(&r.name).await;
        if !running.is_empty() {
            p.loaded = Some(held_by(&st.0, &running).await);
        }
        let w = running.first();
        st.0.embedders.load(&r.path).await;
        // checked and dry-run as it would load; saved as it was sent
        let intent = e.intent.clone().map(|i| st.0.effective_intent(&r.path, i));
        if let Some(i) = &intent {
            // a speech model's placement is checked by `speech_spec` below
            if bundle.is_none()
                && let Err(err) = crate::plan_intent(&a, i, intent_gpus(i))
            {
                p.need = Err(err.to_string());
                return p;
            }
            if let Err(err) = i.copies.check(intent_gpus(i)) {
                p.need = Err(err);
                return p;
            }
            let topo = aie_worker::numa::Topology::read(std::path::Path::new("/"));
            if let Err(err) = aie_worker::numa::choose(&topo, i.host_node, None, |_| None) {
                p.need = Err(err);
                return p;
            }
        }
        let spec = match bundle {
            Some(bundle) => match st.0.speech_spec(&r, bundle, intent) {
                Ok(spec) => spec,
                Err(err) => {
                    p.need = Err(err.1);
                    return p;
                }
            },
            None => {
                let n_ctx = match &intent {
                    Some(i) => u32::try_from(i.n_ctx).unwrap_or(u32::MAX),
                    None => w.map_or(st.0.cfg.n_ctx, |w| w.n_ctx),
                };
                let n_ctx = match st.0.embedders.get(&r.path) {
                    Some(m) => {
                        if let Some(why) = &m.unsupported {
                            p.need = Err(format!("{}: {why}", r.name));
                            return p;
                        }
                        m.cap(n_ctx)
                    }
                    None => n_ctx,
                };
                let placement = st.0.placement_for(&r.path, intent, n_ctx);
                crate::workers::LoadSpec {
                    name: r.name.clone(),
                    path: r.path.clone(),
                    vision: r.vision.clone(),
                    placement,
                    n_ctx,
                    sharing: st.0.sharing(&r),
                    bundle: None,
                    codec: None,
                    generation: None,
                }
            }
        };
        match st
            .0
            .workers
            .dry_run(&spec, p.loaded.as_ref().unwrap_or(&Default::default()))
            .await
        {
            Ok(d) => {
                p.planned = json!(planned_by_subsystem(&a, &d.plan));
                p.need = Ok(crate::apply::usage(&a, &d.plan, &d.measured, d.backend));
                p.spec = Some(spec);
            }
            Err(err) => p.need = Err(err),
        }
        p
    };
    futures_util::future::join_all(edits.into_iter().map(one)).await
}

/// What these copies hold on each device, as measured.
pub(crate) async fn held_by(
    d: &crate::Daemon,
    copies: &[std::sync::Arc<Worker>],
) -> crate::apply::Usage {
    let (usage, _) = d.workers.measure(copies).await;
    let mut total = Default::default();
    for u in &usage {
        crate::apply::add_held(&mut total, u);
    }
    total
}

/// The GPUs and RAM a joint check counts against, as they are now.
pub(crate) async fn devices(
    worker_exe: &std::path::Path,
) -> Result<Vec<crate::apply::Device>, ApiError> {
    let mut probe = probe(worker_exe, true).await?;
    let gpus = tokio::task::spawn_blocking(crate::usage::read_gpus)
        .await
        .ok()
        .flatten();
    crate::usage::overlay(&mut probe, gpus.as_deref());
    let cuda_context = aie_plan::fit::Overheads::default().cuda_context;
    let mut devices: Vec<crate::apply::Device> = probe["devices"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|d| d["gpu"].as_bool() == Some(true))
        .map(|d| {
            let total = d["total"].as_u64().unwrap_or(0);
            let mut free = d["free"].as_u64().unwrap_or(0);
            // Without NVML, `free` is what the probe saw with a CUDA context
            // of its own open: give that back, since the check counts one.
            if d["source"] != crate::usage::MEASURED && free > 0 {
                free = (free + cuda_context).min(total.max(free));
            }
            crate::apply::Device {
                name: d["name"].as_str().unwrap_or_default().to_string(),
                total,
                free,
            }
        })
        .collect();
    devices.push(crate::apply::Device {
        name: crate::apply::RAM.into(),
        total: probe["ram"]["total"].as_u64().unwrap_or(0),
        free: probe["ram"]["available"].as_u64().unwrap_or(0),
    });
    Ok(devices)
}

async fn check_prepared(
    st: &State,
    prepared: &[Prepared],
) -> Result<crate::apply::Check, ApiError> {
    let devices = devices(&st.0.cfg.worker_exe).await?;
    let edits: Vec<_> = prepared
        .iter()
        .map(|p| (p.name.clone(), p.need.clone()))
        .collect();
    let loaded: Vec<_> = prepared
        .iter()
        .filter_map(|p| Some((p.name.clone(), p.loaded.clone()?)))
        .collect();
    Ok(crate::apply::check(&devices, &edits, &loaded))
}

fn check_json(prepared: &[Prepared], c: &crate::apply::Check) -> Value {
    let models: serde_json::Map<String, Value> = prepared
        .iter()
        .map(|p| {
            (
                p.name.clone(),
                json!({
                    "planned": p.planned,
                    "need": p.need.as_ref().ok().map(|n| &n.all),
                    "error": p.need.as_ref().err(),
                }),
            )
        })
        .collect();
    json!({
        "fits": c.fits,
        "devices": c.devices,
        "problems": c.problems,
        "warnings": c.warnings,
        "models": models,
    })
}

/// Check pending placements for several models together, without changing
/// anything: what each would put where, and whether they fit side by side.
pub async fn check_edits(st: State, Body(r): Body<EditsReq>) -> Result<Json<Value>, ApiError> {
    let prepared = prepare(&st, r.edits).await;
    let c = check_prepared(&st, &prepared).await?;
    Ok(Json(check_json(&prepared, &c)))
}

/// Apply pending placements for several models at once. They're checked
/// together first; if they don't fit, nothing changes. Otherwise every edited
/// model is saved, the loaded ones are unloaded, and each is loaded with its
/// new placement and verified. A model that still fails to load goes back to
/// its previous placement (and is loaded again if it was loaded).
pub async fn apply_edits(st: State, Body(r): Body<EditsReq>) -> Result<Json<Value>, ApiError> {
    // one at a time, and never beside a preset switch
    let _one = st.0.presets.switch.lock().await;
    for e in &r.edits {
        if let Ok(res) = st.0.resolve(&e.model) {
            st.0.refuse_preset_placement(&res.name)?;
        }
    }
    let prepared = prepare(&st, r.edits).await;
    let c = check_prepared(&st, &prepared).await?;
    let check = check_json(&prepared, &c);
    if !c.fits {
        return Ok(Json(
            json!({ "applied": false, "check": check, "results": [] }),
        ));
    }
    // Save all, then free everything the edits replace, then load each.
    let mut previous = Vec::new();
    for p in &prepared {
        previous.push(st.0.saved_intent(&p.name)?);
        st.0.save_intent(&p.name, p.intent.as_ref())?;
    }
    let mut was_loaded = Vec::new();
    for p in &prepared {
        was_loaded.push(st.0.workers.unload(&p.name).await);
    }
    let mut results = Vec::new();
    for ((p, prev), loaded) in prepared.iter().zip(previous).zip(was_loaded) {
        let spec = p.spec.as_ref().expect("checked edits have a spec");
        let keep = Some(st.0.cfg.keep_alive);
        match st.0.workers.lease(spec, keep).await {
            Ok(lease) => {
                results.push(json!({
                    "model": p.name, "ok": true,
                    "misplaced": lease.status.misplaced,
                    "warnings": lease.status.warnings,
                }));
            }
            Err(err) => {
                // Back to what it was, so a failed apply doesn't strand the model.
                st.0.save_intent(&p.name, prev.as_ref())?;
                let restored = if loaded {
                    let r = st.0.resolve(&p.name)?;
                    let spec = st.0.load_spec(&r, Some(spec.n_ctx))?;
                    st.0.workers.lease(&spec, keep).await.is_ok()
                } else {
                    false
                };
                results.push(json!({
                    "model": p.name, "ok": false, "error": err,
                    "restored": prev.is_some() || loaded,
                    "reloaded_previous": restored,
                }));
            }
        }
    }
    Ok(Json(
        json!({ "applied": true, "check": check, "results": results }),
    ))
}

/// Free bytes and size of the filesystem holding `path`.
fn disk(path: &std::path::Path) -> Option<(u64, u64)> {
    let d = aie_sys::disk_space(path).ok()?;
    Some((d.free, d.total))
}

/// The machine, read anew when `fresh`, else at most 5 s old.
pub(crate) async fn probe(exe: &std::path::Path, fresh: bool) -> Result<Value, ApiError> {
    static CACHE: std::sync::Mutex<Option<(std::time::Instant, Value)>> =
        std::sync::Mutex::new(None);
    if !fresh
        && let Some((t, v)) = CACHE.lock().unwrap().as_ref()
        && t.elapsed() < std::time::Duration::from_secs(5)
    {
        return Ok(v.clone());
    }
    let out = tokio::process::Command::new(exe)
        .arg("probe")
        .output()
        .await
        .map_err(|e| ApiError::internal(format!("probe: {e}")))?;
    if !out.status.success() {
        return Err(ApiError::internal(format!(
            "probe failed: {}",
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    let v: Value = serde_json::from_slice(&out.stdout)
        .map_err(|e| ApiError::internal(format!("probe output: {e}")))?;
    *CACHE.lock().unwrap() = Some((std::time::Instant::now(), v.clone()));
    Ok(v)
}

/// The machine for the placement view: devices with free memory, RAM per
/// NUMA node, the store's disk, and what each loaded model planned where.
pub async fn machine(st: State) -> Result<Json<Value>, ApiError> {
    let mut v = probe(&st.0.cfg.worker_exe, false).await?;
    let disks: Vec<Value> =
        st.0.stores
            .roots()
            .map(|p| {
                let (free, total) = disk(p).unwrap_or((0, 0));
                // the socket its block device hangs off; null when unknown
                let node = aie_worker::numa::path_node(std::path::Path::new("/"), p);
                json!({ "path": p, "total": total, "free": free, "numa_node": node })
            })
            .collect();
    v["disk"] = disks[0].clone();
    v["disks"] = json!(disks);
    let workers = st.0.workers.list().await;
    // measured for every copy, also those the list below has to skip
    let (usage, gpus) = st.0.workers.measure(&workers).await;
    crate::usage::overlay(&mut v, gpus.as_deref());
    for d in v["devices"].as_array_mut().into_iter().flatten() {
        if d["gpu"] != true {
            continue;
        }
        let mine: u64 = usage
            .iter()
            .flat_map(|u| &u.devices)
            .filter(|u| d["name"] == u.name.as_str())
            .map(|u| u.bytes)
            .sum();
        d["used_by_models"] = json!(mine);
        d["used_by_others"] = json!(d["used"].as_u64().unwrap_or(0).saturating_sub(mine));
    }
    v["ram"]["used_by_models"] = json!(usage.iter().map(|u| u.ram).sum::<u64>());
    let estimated = usage
        .iter()
        .any(|u| u.host.source == crate::usage::ESTIMATED);
    v["ram"]["source"] = json!(if estimated {
        crate::usage::ESTIMATED
    } else {
        crate::usage::MEASURED
    });
    let mut models = Vec::new();
    for (w, usage) in workers.into_iter().zip(usage) {
        let Ok(plan) = serde_json::from_str::<Plan>(&w.status.plan_json) else {
            continue;
        };
        // a copy limited to some GPUs numbers them from 0; show the daemon's numbers
        let plan = w.host_plan(plan);
        let Ok(a) = worker_anatomy(&w) else {
            continue;
        };
        let mut memory =
            serde_json::from_str::<Value>(&w.status.memory_json).unwrap_or(Value::Null);
        for d in memory.as_array_mut().into_iter().flatten() {
            if d["kind"] == "device"
                && let Some(n) = d["name"].as_str()
            {
                d["name"] = json!(w.host_device(n));
            }
        }
        let by: BTreeMap<String, u64> = plan
            .bytes_by_tier(&a)
            .iter()
            .map(|(t, b)| (tier_key(t), *b))
            .collect();
        // the store (disk) the model's file lives on: its disk tier
        let store =
            st.0.stores
                .roots()
                .find(|r| w.model_path.starts_with(r))
                .map(|r| r.display().to_string());
        // the live host report: socket, affinity, RAM tier per node
        let host = live_stats(&w).await["host"].clone();
        models.push(json!({
            "model": w.name,
            "copy": w.copy,
            "usage": usage,
            "bytes_by_tier": by,
            "planned": planned_by_subsystem(&a, &plan),
            // what the live context allocated per device and on the host
            "memory": memory,
            "n_ctx": w.n_ctx,
            "misplaced": w.status.misplaced,
            "store": store,
            "host": host,
        }));
    }
    v["models"] = json!(models);
    // RAM over the last minute (latest, min, max), for the fuzzy RAM bar.
    v["memory"] = st.0.memory.snapshot();
    Ok(Json(v))
}

#[cfg(test)]
mod tests {
    use super::*;
    use aie_anatomy::{Part, Subsystem};

    fn anatomy() -> Anatomy {
        let part = |name: &str, subsystem, bytes| Part {
            name: name.into(),
            subsystem,
            layer: None,
            ty: aie_gguf::GgmlType::F32,
            bytes,
        };
        Anatomy {
            architecture: "t".into(),
            layers: 1,
            embedding_len: None,
            context_train: None,
            moe: None,
            kv: None,
            kv_heads_by_layer: vec![],
            recurrent: None,
            indexer_kv_len: 0,
            parts: vec![
                part("a", Subsystem::Attention, 10),
                part("b", Subsystem::Attention, 20),
                part("c", Subsystem::DenseFfn, 40),
            ],
        }
    }

    #[test]
    fn other_is_listed_by_tensor_name_across_layers() {
        let mut a = anatomy();
        let part = |name: &str, layer, bytes| Part {
            name: name.into(),
            subsystem: Subsystem::Other,
            layer,
            ty: aie_gguf::GgmlType::F32,
            bytes,
        };
        a.parts.extend([
            part("blk.0.altup_proj.weight", Some(0), 5),
            part("blk.1.altup_proj.weight", Some(1), 5),
            part("rope_freqs.weight", None, 3),
            part("blk.1.laurel_l.weight", Some(1), 20),
        ]);
        assert_eq!(
            json!(other_parts(&a)),
            json!([
                { "name": "blk.*.laurel_l.weight", "tensors": 1, "bytes": 20, "in_layers": true },
                { "name": "blk.*.altup_proj.weight", "tensors": 2, "bytes": 10, "in_layers": true },
                { "name": "rope_freqs.weight", "tensors": 1, "bytes": 3, "in_layers": false },
            ])
        );
        assert_eq!(other_outside_layers(&a), 3);
    }

    #[test]
    fn per_expert_splits_land_on_their_tiers() {
        let part = |name: &str, sub, layer, bytes| Part {
            name: name.into(),
            subsystem: sub,
            layer,
            ty: aie_gguf::GgmlType::F32,
            bytes,
        };
        let a = Anatomy {
            parts: vec![
                part("att", Subsystem::Attention, Some(0), 10),
                part("exps0", Subsystem::RoutedExperts, Some(0), 40),
                part("exps1", Subsystem::RoutedExperts, Some(1), 100),
            ],
            ..anatomy()
        };
        let plan = |split: Vec<(u32, Vec<Tier>)>| Plan {
            layer_home: vec![Tier::Gpu(0), Tier::Gpu(0)],
            tensors: [
                ("att".to_string(), Tier::Gpu(0)),
                ("exps0".to_string(), Tier::Ram),
                ("exps1".to_string(), Tier::Ram),
            ]
            .into(),
            n_ctx: 1,
            expert_cache_bytes: 0,
            expert_ram_cache_bytes: 0,
            allow_repack: false,
            host_node: None,
            expert_tiers: split.into_iter().collect(),
        };
        let (g0, g1, r, d) = (Tier::Gpu(0), Tier::Gpu(1), Tier::Ram, Tier::Disk);
        // layer 0 over RAM/disk, layer 1 over GPU0/GPU1/RAM/RAM (4 experts)
        let p = plan(vec![(0, vec![r, d, r, d]), (1, vec![g0, g1, r, r])]);
        let sub = planned_by_subsystem(&a, &p);
        assert_eq!(sub["attention"]["gpu0"], 10);
        assert_eq!(
            sub["routed experts"],
            BTreeMap::from([
                ("gpu0".to_string(), 25),
                ("gpu1".to_string(), 25),
                ("ram".to_string(), 20 + 50),
                ("disk".to_string(), 20),
            ])
        );
        // by subsystem and by tier agree and add up to the total
        let tiers: BTreeMap<String, u64> = p
            .bytes_by_tier(&a)
            .iter()
            .map(|(t, b)| (tier_key(t), *b))
            .collect();
        let mut summed: BTreeMap<String, u64> = BTreeMap::new();
        for (k, b) in sub.values().flatten() {
            *summed.entry(k.clone()).or_default() += b;
        }
        assert_eq!(summed, tiers);
        assert_eq!(summed.values().sum::<u64>(), 150);
    }

    #[test]
    fn expert_tier_counts_per_layer_follow_the_plan() {
        let part = |name: &str, layer, bytes| Part {
            name: name.into(),
            subsystem: Subsystem::RoutedExperts,
            layer: Some(layer),
            ty: aie_gguf::GgmlType::F32,
            bytes,
        };
        let a = Anatomy {
            moe: Some(aie_anatomy::MoeShape {
                experts: 4,
                experts_used: 2,
            }),
            parts: vec![part("e0", 0, 40), part("e1", 1, 40), part("e2", 2, 40)],
            ..anatomy()
        };
        let (g0, r, d) = (Tier::Gpu(0), Tier::Ram, Tier::Disk);
        let p = Plan {
            layer_home: vec![g0, r, r],
            tensors: [
                ("e0".to_string(), g0),
                ("e1".to_string(), r),
                ("e2".to_string(), Tier::Disk),
            ]
            .into(),
            n_ctx: 1,
            expert_cache_bytes: 0,
            expert_ram_cache_bytes: 0,
            allow_repack: false,
            host_node: None,
            expert_tiers: [(1, vec![r, r, d, d])].into(),
        };
        let v = expert_tier_counts(&a, &p);
        assert_eq!(v["layers"][0]["by_tier"], json!({ "gpu0": 4 }));
        assert_eq!(v["layers"][1]["by_tier"], json!({ "ram": 2, "disk": 2 }));
        assert_eq!(v["layers"][2]["by_tier"], json!({ "disk": 4 }));
        assert_eq!(v["layers"][1]["layer"], 1);
        assert_eq!(v["total"], json!({ "gpu0": 4, "ram": 2, "disk": 6 }));
        // a dense model has none
        assert_eq!(
            expert_tier_counts(&anatomy(), &p),
            json!({ "layers": [], "total": {} })
        );
    }

    #[test]
    fn misplaced_weights_are_grouped_by_subsystem_and_where_they_are() {
        let a = anatomy();
        let plan = Plan {
            layer_home: vec![Tier::Gpu(0)],
            tensors: [
                ("a".to_string(), Tier::Gpu(0)),
                ("b".to_string(), Tier::Gpu(0)),
                ("c".to_string(), Tier::Ram),
            ]
            .into(),
            n_ctx: 1,
            expert_cache_bytes: 0,
            expert_ram_cache_bytes: 0,
            allow_repack: false,
            host_node: None,
            expert_tiers: Default::default(),
        };
        let report = json!({ "weights": {
            "a": { "Tier": { "Gpu": 0 } },
            "b": { "Buffer": "CUDA_Host" },
            "c": "HostViaCopy",
        }});
        let d = misplaced_detail(&a, &plan, &report);
        assert_eq!(d.len(), 2, "{d:?}");
        assert_eq!(d[0]["subsystem"], "attention");
        assert_eq!(d[0]["planned"], "gpu0");
        assert_eq!(d[0]["actual"], "a CUDA_Host buffer");
        assert_eq!(
            (d[0]["tensors"].as_u64(), d[0]["bytes"].as_u64()),
            (Some(1), Some(20))
        );
        assert_eq!(d[1]["subsystem"], "dense ffn");
        assert_eq!(d[1]["actual"], "host memory, seen only via copies");
        // all where planned: nothing to report
        let ok = json!({ "weights": { "a": { "Tier": { "Gpu": 0 } }, "b": { "Tier": { "Gpu": 0 } }, "c": { "Tier": "Ram" } }});
        assert!(misplaced_detail(&a, &plan, &ok).is_empty());
        // a disk-tier weight read only through a copy is where planned
        let mut on_disk = plan.clone();
        on_disk.tensors.insert("c".into(), Tier::Disk);
        assert_eq!(misplaced_detail(&a, &on_disk, &report).len(), 1);
    }
}
