//! Placement edits for several models, checked and applied together.
//!
//! The UI collects edits for any number of models and applies them at once.
//! They're checked as one: what all the edited models would need on each
//! device, against what will be free once the edited models that are loaded
//! now have been unloaded (what they measurably hold). If it doesn't fit,
//! nothing changes. Needs come from the engine's dry run (the same numbers
//! each load checks against) plus a CUDA context per GPU, so a check that
//! passes here shouldn't fail at load for lack of memory, unless something
//! else took memory in between. Only the firm need refuses; what is merely
//! estimated (candle's scratch, its expert cache) warns
//! ([`aie_plan::fit::verdict`]).

use aie_anatomy::Anatomy;
use aie_plan::fit::{Verdict, verdict};
use aie_plan::{Backend, Plan, Tier};
use aie_worker::Measured;
use serde::Serialize;
use std::collections::BTreeMap;

/// The RAM device's key in the maps below (GPUs use llama.cpp's names, `CUDA0`).
pub const RAM: &str = "RAM";

/// One device that placements compete for.
#[derive(Clone, Debug, PartialEq)]
pub struct Device {
    pub name: String,
    pub total: u64,
    /// Free right now (RAM: available, i.e. including cache that can be dropped).
    pub free: u64,
}

/// Bytes a model holds (or would hold) per device.
pub type Usage = BTreeMap<String, u64>;

/// What a model would need per device.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Need {
    /// Everything but the CUDA context.
    pub all: Usage,
    /// The part of `all` that may never be needed ([`Measured::soft`]).
    pub soft: Usage,
}

/// What a model with this plan uses per device: on GPUs, the dry run's
/// breakdown (weights, KV cache and scratch); in RAM, the weights plus the
/// host's KV cache and scratch. The disk tier isn't counted: it's the mapped
/// file, which the kernel can always drop. The RAM weights are what `engine`
/// will hold: candle's (and speech's) host row says it, which can be more than
/// the file's sizes; llama.cpp's host row counts mapped files, so the plan's
/// figure is taken.
pub fn usage(a: &Anatomy, plan: &Plan, measured: &[Measured], engine: Backend) -> Need {
    let mut n = Need::default();
    let add = |u: &mut Usage, name: &str, bytes: u64| *u.entry(name.into()).or_default() += bytes;
    for m in measured {
        match m.kind.as_str() {
            "device" if m.total > 0 => {
                add(&mut n.all, &m.name, m.need());
                add(&mut n.soft, &m.name, m.soft);
            }
            "host" => {
                add(&mut n.all, RAM, m.context + m.compute);
                add(&mut n.soft, RAM, m.soft);
                if engine == Backend::Candle {
                    add(&mut n.all, RAM, m.model);
                }
            }
            _ => {}
        }
    }
    if engine == Backend::Llama {
        let ram_weights = plan.bytes_by_tier(a).get(&Tier::Ram).copied().unwrap_or(0);
        add(&mut n.all, RAM, ram_weights);
    }
    n.all.retain(|_, b| *b > 0);
    n.soft.retain(|_, b| *b > 0);
    n
}

/// Add what a loaded copy holds, as measured, to what unloading frees.
pub fn add_held(total: &mut Usage, u: &crate::usage::Usage) {
    for d in &u.devices {
        *total.entry(d.name.clone()).or_default() += d.bytes;
    }
    *total.entry(RAM.into()).or_default() += u.ram;
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DeviceCheck {
    pub name: String,
    pub total: u64,
    /// Free now.
    pub free: u64,
    /// Freed by unloading the edited models that are loaded now.
    pub reclaimed: u64,
    /// `free + reclaimed`, capped at the total.
    pub available: u64,
    /// What the edited models need here, in all.
    pub need: u64,
    pub by_model: BTreeMap<String, u64>,
    /// The CUDA context within each model's `by_model` figure.
    pub runtime: BTreeMap<String, u64>,
    /// Whether the firm part of `need` fits.
    pub fits: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Check {
    pub fits: bool,
    pub devices: Vec<DeviceCheck>,
    /// Plain-language reasons it doesn't fit, or models that couldn't be planned.
    pub problems: Vec<String>,
    /// What fits but may run short later.
    pub warnings: Vec<String>,
}

fn gib(b: u64) -> String {
    if b >= 1 << 30 {
        format!("{:.1} GiB", b as f64 / (1u64 << 30) as f64)
    } else {
        format!("{} MiB", b >> 20)
    }
}

/// `CUDA1` -> `GPU 1`, as the UI names devices.
fn label(name: &str) -> String {
    match name.strip_prefix("CUDA") {
        Some(n) if n.parse::<u32>().is_ok() => format!("GPU {n}"),
        _ => name.to_string(),
    }
}

/// Check the edited models' needs together.
///
/// - `devices`: the machine now (GPUs and RAM).
/// - `edits`: each edited model's need, or why it couldn't be planned.
/// - `loaded`: what the edited models that are loaded now use; it's freed
///   when they're unloaded to apply the edits.
pub fn check(
    devices: &[Device],
    edits: &[(String, Result<Need, String>)],
    loaded: &[(String, Usage)],
) -> Check {
    let mut problems = Vec::new();
    for (model, r) in edits {
        if let Err(e) = r {
            problems.push(format!("{model}: {e}"));
        }
    }
    let cuda_context = aie_plan::fit::Overheads::default().cuda_context;
    let mut warnings = Vec::new();
    let mut out = Vec::new();
    for d in devices {
        let reclaimed: u64 = loaded.iter().filter_map(|(_, u)| u.get(&d.name)).sum();
        let available = (d.free + reclaimed).min(d.total.max(d.free));
        let mut by_model = BTreeMap::new();
        let mut runtime = BTreeMap::new();
        let mut firm_by_model = BTreeMap::new();
        for (m, r) in edits {
            let Some((n, &bytes)) = r.as_ref().ok().and_then(|n| Some((n, n.all.get(&d.name)?)))
            else {
                continue;
            };
            let context = if d.name == RAM { 0 } else { cuda_context };
            if context > 0 {
                runtime.insert(m.clone(), context);
            }
            let soft = n.soft.get(&d.name).copied().unwrap_or(0);
            by_model.insert(m.clone(), bytes + context);
            firm_by_model.insert(m.clone(), bytes.saturating_sub(soft) + context);
        }
        let need: u64 = by_model.values().sum();
        let firm: u64 = firm_by_model.values().sum();
        // a device that doesn't say what it has can't refuse anything
        let known = (d.total > 0).then_some(available);
        let verdict = verdict(firm, need - firm, known);
        let fits = verdict != Verdict::Refused;
        let who = |by: &BTreeMap<String, u64>| {
            let who: Vec<String> = by.iter().map(|(m, b)| format!("{m} {}", gib(*b))).collect();
            who.join(", ")
        };
        if !fits {
            problems.push(format!(
                "{} would need {} but only {} will be free ({})",
                label(&d.name),
                gib(firm),
                gib(available),
                who(&firm_by_model)
            ));
        }
        if verdict == Verdict::Tight {
            let what = if d.name == RAM {
                "may run out of memory later"
            } else {
                "may run out of GPU memory while serving requests"
            };
            warnings.push(format!(
                "{what}: {} could need {} and {} will be free ({})",
                label(&d.name),
                gib(need),
                gib(available),
                who(&by_model)
            ));
        }
        out.push(DeviceCheck {
            name: d.name.clone(),
            total: d.total,
            free: d.free,
            reclaimed,
            available,
            need,
            by_model,
            runtime,
            fits,
        });
    }
    // A plan that uses a device this machine doesn't have.
    for (model, r) in edits {
        if let Ok(u) = r {
            for name in u.all.keys() {
                if !devices.iter().any(|d| &d.name == name) {
                    problems.push(format!(
                        "{model}: {} doesn't exist on this machine",
                        label(name)
                    ));
                }
            }
        }
    }
    Check {
        fits: problems.is_empty(),
        devices: out,
        problems,
        warnings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: u64 = 1 << 30;

    fn dev(name: &str, total: u64, free: u64) -> Device {
        Device {
            name: name.into(),
            total,
            free,
        }
    }
    fn u(pairs: &[(&str, u64)]) -> Usage {
        pairs.iter().map(|(k, v)| (k.to_string(), *v)).collect()
    }
    fn n(pairs: &[(&str, u64)], soft: &[(&str, u64)]) -> Need {
        Need {
            all: u(pairs),
            soft: u(soft),
        }
    }
    const CONTEXT: u64 = 300 << 20;

    #[test]
    fn edits_are_checked_together() {
        let devices = [dev("CUDA0", 32 * G, 20 * G), dev(RAM, 64 * G, 40 * G)];
        // Each fits alone; together they don't.
        let edits = [
            ("a".to_string(), Ok(n(&[("CUDA0", 12 * G)], &[]))),
            ("b".to_string(), Ok(n(&[("CUDA0", 12 * G), (RAM, G)], &[]))),
        ];
        let c = check(&devices, &edits, &[]);
        assert!(!c.fits);
        assert_eq!(c.devices[0].need, 24 * G + 2 * CONTEXT);
        assert_eq!(c.devices[0].runtime.values().sum::<u64>(), 2 * CONTEXT);
        assert!(c.devices[1].runtime.is_empty());
        assert!(!c.devices[0].fits && c.devices[1].fits);
        assert_eq!(
            c.problems,
            ["GPU 0 would need 24.6 GiB but only 20.0 GiB will be free (a 12.3 GiB, b 12.3 GiB)"]
        );
    }

    #[test]
    fn memory_of_models_being_reloaded_counts_as_free() {
        let devices = [dev("CUDA0", 32 * G, 4 * G)];
        // a holds 20 GiB now and moves to a 22 GiB plan: 4 free + 20 reclaimed.
        let edits = [("a".to_string(), Ok(n(&[("CUDA0", 22 * G)], &[])))];
        let loaded = [("a".to_string(), u(&[("CUDA0", 20 * G)]))];
        let c = check(&devices, &edits, &loaded);
        assert!(c.fits, "{:?}", c.problems);
        assert_eq!(
            (c.devices[0].reclaimed, c.devices[0].available),
            (20 * G, 24 * G)
        );
    }

    #[test]
    fn only_the_firm_need_refuses_and_the_estimate_warns() {
        let devices = [dev("CUDA0", 32 * G, 10 * G), dev("CUDA1", 32 * G, 10 * G)];
        let edit = |scratch| {
            let need = n(
                &[("CUDA0", 8 * G + scratch), ("CUDA1", G)],
                &[("CUDA0", scratch)],
            );
            [("a".to_string(), Ok(need))]
        };
        let c = check(&devices, &edit(G), &[]);
        assert!(c.fits && c.warnings.is_empty(), "{c:?}");
        let c = check(&devices, &edit(3 * G), &[]);
        assert!(c.fits && c.devices[0].fits, "{c:?}");
        assert_eq!(
            c.warnings,
            [
                "may run out of GPU memory while serving requests: GPU 0 could need 11.3 GiB and 10.0 GiB will be free (a 11.3 GiB)"
            ]
        );
        // the context counts towards the firm need, once per GPU used
        let tight = [dev("CUDA0", 32 * G, 8 * G), dev("CUDA1", 32 * G, G)];
        let c = check(&tight, &edit(0), &[]);
        assert_eq!(c.problems.len(), 2, "{c:?}");
        // a device with unknown memory never refuses
        let unknown = [dev("CUDA0", 0, 0), dev("CUDA1", 0, 0)];
        assert!(check(&unknown, &edit(G), &[]).fits);
    }

    #[test]
    fn a_reload_gets_back_what_was_measured() {
        let part = |name: &str, bytes| crate::usage::DeviceUsage {
            name: name.into(),
            bytes,
            source: crate::usage::MEASURED,
            weights: 0,
            context: 0,
            compute: 0,
            other: bytes,
            in_other: Vec::new(),
        };
        let copy = crate::usage::Usage {
            gpu: 7,
            ram: 3,
            source: crate::usage::MEASURED,
            devices: vec![part("CUDA0", 7)],
            host: crate::usage::HostUsage {
                bytes: 3,
                source: crate::usage::MEASURED,
                weights: 0,
                context: 0,
                compute: 0,
                other: 3,
                mapped_files: 100,
                swapped: 0,
            },
        };
        let mut held = Usage::new();
        add_held(&mut held, &copy);
        add_held(&mut held, &copy);
        assert_eq!(held, u(&[("CUDA0", 14), (RAM, 6)]));
    }

    #[test]
    fn unplannable_models_and_missing_devices_are_problems() {
        let devices = [dev("CUDA0", 32 * G, 30 * G)];
        let edits = [
            (
                "a".to_string(),
                Err("core layers can't go on disk".to_string()),
            ),
            ("b".to_string(), Ok(n(&[("CUDA1", G)], &[]))),
        ];
        let c = check(&devices, &edits, &[]);
        assert!(!c.fits);
        assert_eq!(
            c.problems,
            [
                "a: core layers can't go on disk",
                "b: GPU 1 doesn't exist on this machine"
            ]
        );
    }

    #[test]
    fn usage_counts_gpus_from_the_dry_run_and_ram_from_the_plan_and_host() {
        let part = |name: &str, layer: Option<u32>, bytes: u64| aie_anatomy::Part {
            name: name.into(),
            subsystem: aie_anatomy::Subsystem::Attention,
            layer,
            ty: aie_gguf::GgmlType::F32,
            bytes,
        };
        let a = Anatomy {
            architecture: "qwen3".into(),
            layers: 2,
            embedding_len: None,
            context_train: None,
            moe: None,
            kv: None,
            kv_heads_by_layer: vec![],
            recurrent: None,
            indexer_kv_len: 0,
            parts: vec![
                part("blk.0.attn_q.weight", Some(0), 100),
                part("blk.1.attn_q.weight", Some(1), 50),
            ],
        };
        let plan = Plan {
            layer_home: vec![Tier::Gpu(0), Tier::Ram],
            tensors: [
                ("blk.0.attn_q.weight".to_string(), Tier::Gpu(0)),
                ("blk.1.attn_q.weight".to_string(), Tier::Ram),
            ]
            .into(),
            n_ctx: 512,
            expert_cache_bytes: 0,
            expert_ram_cache_bytes: 0,
            allow_repack: false,
            host_node: None,
            expert_tiers: Default::default(),
        };
        let m =
            |name: &str, kind: &str, total: u64, model: u64, context: u64, compute: u64| Measured {
                name: name.into(),
                kind: kind.into(),
                total,
                free: total,
                model,
                context,
                compute,
                context_estimated: false,
                compute_estimated: false,
                soft: 0,
            };
        let measured = [
            m("CUDA0", "device", 1000, 100, 20, 30),
            m("Host", "host", 0, 999, 7, 3),
            m("CPU_Mapped", "buffer_type", 0, 50, 0, 0),
        ];
        assert_eq!(
            usage(&a, &plan, &measured, Backend::Llama),
            n(&[("CUDA0", 150), (RAM, 60)], &[])
        );
        // candle's host row says what its weights take, not the plan
        assert_eq!(
            usage(&a, &plan, &measured, Backend::Candle),
            n(&[("CUDA0", 150), (RAM, 1009)], &[])
        );
        // what is soft comes from the rows, whatever is shown as estimated
        let mut scratch = m("CUDA0", "device", 1000, 100, 20, 30);
        scratch.compute_estimated = true;
        scratch.soft = 25;
        let mut speech = m("CUDA1", "device", 1000, 100, 0, 30);
        speech.compute_estimated = true;
        let mut host = m("Host", "host", 0, 5, 7, 3);
        host.soft = 4;
        assert_eq!(
            usage(&a, &plan, &[scratch, speech, host], Backend::Candle),
            n(
                &[("CUDA0", 150), ("CUDA1", 130), (RAM, 15)],
                &[("CUDA0", 25), (RAM, 4)]
            )
        );
    }
}
