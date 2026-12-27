//! Compile a [`Plan`] for the candle engine.
//!
//! llama.cpp takes a plan as a layer split plus override rules ([`crate::llama`]).
//! The candle engine wants something simpler: **a place for every tensor**,
//! and a home place for every layer (where its hidden state is computed and
//! its KV cache lives). [`compile`] produces that [`Map`], and refuses what
//! the engine cannot do, so a bad plan is an error here with a reason the
//! user can act on, not a surprise halfway through loading a 100 GB model.
//!
//! `aie-candle` does not depend on this crate (it has no idea what a plan
//! is); the worker turns a [`Map`] into the engine's own `Placement`.
//!
//! What it checks:
//! - only the routed experts (`ffn_*_exps`) may be on [`Tier::Disk`] (phase
//!   4a): the engine reads the selected experts from the file at each step.
//!   Every other tensor is read into memory the engine owns. A layer's three
//!   expert stacks are on disk together, and its router stays in RAM;
//! - every GPU named exists;
//! - every tensor of a layer is on the layer's home. The engine runs a layer
//!   on one device, so attention, norms and the dense feed-forward cannot be
//!   elsewhere. The one exception is *hybrid* MoE (phase 2c-3): a layer homed
//!   on a GPU may keep its router and its three expert stacks in RAM (like
//!   llama.cpp's `-ot exps=CPU`). They must all be on the same tier, and
//!   that tier must be RAM; experts on another GPU are refused;
//! - a layer's experts may be split one by one between GPUs, RAM and disk
//!   ([`Plan::expert_tiers`], phase 4e). Its stacks are RAM; the experts on a
//!   GPU are copied into a compact stack there, whatever the layer's home.

mod hints;

pub use hints::{Hints, PROFILE_VERSION, RoutingProfile};

use crate::{Plan, Tier};
use aie_anatomy::{Anatomy, Subsystem};
use std::collections::BTreeMap;
use std::fmt;

/// Where the candle engine puts every tensor of a model. Every tier here is
/// [`Tier::Ram`] or [`Tier::Gpu`], except the routed-expert stacks, which may
/// be [`Tier::Disk`]: [`compile`] lets no other tensor through on disk.
#[derive(Clone, Debug, PartialEq)]
pub struct Map {
    /// The tier of every tensor, by name.
    pub tensors: BTreeMap<String, Tier>,
    /// The home of each layer (index = layer).
    pub layer_home: Vec<Tier>,
    /// The embedding matrix. Defaults to RAM: a lookup of a few rows per
    /// token is cheap on the CPU and the matrix is big.
    pub embeddings: Tier,
    /// The output norm and projection. Defaults to the last layer's home,
    /// so the final hidden state does not have to travel.
    pub output: Tier,
    /// The layers whose routed experts are split between GPUs, RAM and disk,
    /// with the tier of each expert (see [`compile`]). Such a layer's
    /// `ffn_*_exps` entries in `tensors` are RAM (where its resident
    /// experts are; the GPU ones are copied into compact stacks on their
    /// GPUs).
    pub expert_tiers: BTreeMap<u32, Vec<Tier>>,
}

impl Map {
    /// The experts of `layer` that stay in the file, ascending, when the
    /// layer is split per expert; empty otherwise.
    pub fn cold_experts(&self, layer: u32) -> Vec<usize> {
        self.expert_tiers.get(&layer).map_or_else(Vec::new, |t| {
            (0..t.len()).filter(|&e| t[e] == Tier::Disk).collect()
        })
    }

    /// The experts of `layer` that live on a GPU, with the GPU's index, when
    /// the layer is split per expert; empty otherwise.
    pub fn gpu_experts(&self, layer: u32) -> BTreeMap<usize, u32> {
        self.expert_tiers
            .get(&layer)
            .map_or_else(BTreeMap::new, |t| {
                t.iter()
                    .enumerate()
                    .filter_map(|(e, t)| match t {
                        Tier::Gpu(i) => Some((e, *i)),
                        _ => None,
                    })
                    .collect()
            })
    }

    /// The GPUs this map uses, in index order, each once.
    pub fn gpus(&self) -> Vec<u32> {
        let mut v: Vec<u32> = self
            .tensors
            .values()
            .chain(&self.layer_home)
            .chain(self.expert_tiers.values().flatten())
            .filter_map(|t| match t {
                Tier::Gpu(i) => Some(*i),
                _ => None,
            })
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    }
}

/// Why a plan cannot run on the candle engine.
#[derive(Clone, Debug, PartialEq)]
pub enum CompileError {
    /// A tensor (or a layer) is on disk, and is not a routed-experts stack.
    Disk(String),
    /// A tier names a GPU the machine does not have.
    NoSuchGpu { what: String, index: u32, gpus: u32 },
    /// A layer's router and expert stacks are not all on one tier (hybrid
    /// placement moves them together).
    SplitExperts {
        tensor: String,
        layer: u32,
        tier: Tier,
        others: Tier,
    },
    /// The plan has no tier for a tensor, or no home for a layer.
    Missing(String),
    /// A per-expert placement the engine cannot run (the reason is the text).
    ExpertTiers(String),
    /// A tensor is not where its layer runs.
    SplitLayer {
        tensor: String,
        layer: u32,
        tier: Tier,
        home: Tier,
        /// The tensor is a router or an expert matrix, whose placement has
        /// its own rules (see the module docs).
        hybrid: bool,
    },
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CompileError::Disk(what) => write!(
                f,
                "{what} is placed on disk: the candle backend can only stream routed experts \
                 (ffn_*_exps) from disk; everything else must be in RAM or on a GPU"
            ),
            CompileError::NoSuchGpu { what, index, gpus } => {
                write!(f, "{what} is on GPU {index}, but this machine has {gpus}")
            }
            CompileError::Missing(what) => write!(f, "the plan has no placement for {what}"),
            CompileError::ExpertTiers(why) => write!(f, "per-expert placement: {why}"),
            CompileError::SplitExperts {
                tensor,
                layer,
                tier,
                others,
            } => write!(
                f,
                "{tensor} is on {tier} but the rest of layer {layer}'s router and experts are on \
                 {others}: they must all share one tier"
            ),
            CompileError::SplitLayer {
                tensor,
                layer,
                tier,
                home,
                hybrid: true,
            } => write!(
                f,
                "{tensor} is on {tier} but layer {layer} runs on {home}: a router and experts \
                 can only be away from their layer in RAM, with the layer on a GPU \
                 (hybrid placement)"
            ),
            CompileError::SplitLayer {
                tensor,
                layer,
                tier,
                home,
                hybrid: false,
            } => write!(
                f,
                "{tensor} is on {tier} but layer {layer} runs on {home}: the candle backend \
                 runs a layer on one device, so its tensors must be placed with it"
            ),
        }
    }
}

impl std::error::Error for CompileError {}

/// Turn `plan` into a per-tensor [`Map`] for a machine with `gpus` GPUs.
pub fn compile(a: &Anatomy, plan: &Plan, gpus: u32) -> Result<Map, CompileError> {
    // One check for every tier we are about to accept.
    let in_machine = |t: Tier, what: &dyn Fn() -> String| match t {
        Tier::Gpu(index) if index >= gpus => Err(CompileError::NoSuchGpu {
            what: what(),
            index,
            gpus,
        }),
        t => Ok(t),
    };
    // Disk is only for routed experts (`in_machine` is the check for those).
    let usable = |t: Tier, what: &dyn Fn() -> String| match t {
        Tier::Disk => Err(CompileError::Disk(what())),
        t => in_machine(t, what),
    };

    if plan.layer_home.len() != a.layers as usize {
        return Err(CompileError::Missing(format!(
            "layers (it has homes for {} of {})",
            plan.layer_home.len(),
            a.layers
        )));
    }
    let layer_home = plan
        .layer_home
        .iter()
        .enumerate()
        .map(|(l, t)| usable(*t, &|| format!("layer {l}")))
        .collect::<Result<Vec<_>, _>>()?;

    let mut tensors = BTreeMap::new();
    let (mut embeddings, mut output) = (None, None);
    for p in &a.parts {
        let planned = *plan
            .tensors
            .get(&p.name)
            .ok_or_else(|| CompileError::Missing(format!("tensor {}", p.name)))?;
        let tier = match (p.layer, p.subsystem) {
            (Some(l), s) => {
                let streamed = s == Subsystem::RoutedExperts && planned == Tier::Disk;
                let tier = if streamed {
                    Tier::Disk
                } else {
                    usable(planned, &|| format!("tensor {}", p.name))?
                };
                let home = layer_home[l as usize];
                let moe = matches!(s, Subsystem::Router | Subsystem::RoutedExperts);
                // Hybrid MoE: a router or experts in RAM under a GPU home is
                // fine, once the whole group is seen to be in RAM together.
                let hybrid_ok = moe && tier == Tier::Ram && matches!(home, Tier::Gpu(_));
                if tier != home && !hybrid_ok && !streamed {
                    return Err(CompileError::SplitLayer {
                        tensor: p.name.clone(),
                        layer: l,
                        tier,
                        home,
                        hybrid: moe,
                    });
                }
                tier
            }
            (None, Subsystem::Embeddings) => {
                let t = usable(planned, &|| format!("tensor {}", p.name))?;
                embeddings.get_or_insert(t);
                t
            }
            (None, Subsystem::OutputHead) => {
                let t = usable(planned, &|| format!("tensor {}", p.name))?;
                output.get_or_insert(t);
                t
            }
            // Small tables outside the layers (`rope_freqs.weight`): the
            // engine reads them into host memory whatever the plan says, and
            // the planner gives them no tier of their own (it says disk).
            (None, _) => Tier::Ram,
        };
        tensors.insert(p.name.clone(), tier);
    }
    // A layer's router and experts move together: all on the home, or all in
    // RAM. (Shared-expert tensors are not part of the engine's models; if an
    // architecture gets them, they are a `SplitLayer` until supported.)
    // Streamed experts are computed in RAM, so the router joins them there.
    let mut group: BTreeMap<u32, (&str, Tier)> = BTreeMap::new();
    let mut stacks: BTreeMap<u32, (&str, Tier)> = BTreeMap::new();
    for p in &a.parts {
        if let (Some(l), Subsystem::Router | Subsystem::RoutedExperts) = (p.layer, p.subsystem) {
            let raw = tensors[&p.name];
            if p.subsystem == Subsystem::RoutedExperts {
                // the three stacks of a layer are on disk together or not at all
                let (_, first) = *stacks.entry(l).or_insert((p.name.as_str(), raw));
                if (raw == Tier::Disk) != (first == Tier::Disk) {
                    return Err(CompileError::SplitExperts {
                        tensor: p.name.clone(),
                        layer: l,
                        tier: raw,
                        others: first,
                    });
                }
            }
            let tier = if raw == Tier::Disk { Tier::Ram } else { raw };
            let (_, first) = *group.entry(l).or_insert((p.name.as_str(), tier));
            if tier != first {
                return Err(CompileError::SplitExperts {
                    tensor: p.name.clone(),
                    layer: l,
                    tier,
                    others: first,
                });
            }
        }
    }
    // The output head's parts share one place; a plan that splits them
    // would need the final norm and the projection on different devices.
    if let Some(o) = output {
        let split = a
            .parts
            .iter()
            .filter(|p| p.layer.is_none() && p.subsystem == Subsystem::OutputHead)
            .find(|p| tensors[&p.name] != o);
        if let Some(p) = split {
            return Err(CompileError::SplitLayer {
                tensor: p.name.clone(),
                layer: a.layers.saturating_sub(1),
                tier: tensors[&p.name],
                home: o,
                hybrid: false,
            });
        }
    }
    // Per-expert placement: RAM and disk inside a layer, on the stacks' tier.
    for (&l, tiers) in &plan.expert_tiers {
        let stacks: Vec<&str> = a
            .parts
            .iter()
            .filter(|p| p.layer == Some(l) && p.subsystem == Subsystem::RoutedExperts)
            .map(|p| p.name.as_str())
            .collect();
        let experts = a.moe.map_or(0, |m| m.experts as usize);
        if stacks.is_empty() {
            return Err(CompileError::ExpertTiers(format!(
                "layer {l} is split per expert but has no routed experts"
            )));
        }
        if tiers.len() != experts {
            return Err(CompileError::ExpertTiers(format!(
                "layer {l} lists {} experts, the model has {experts}",
                tiers.len()
            )));
        }
        // an expert on a GPU is copied into that GPU's compact stack of the
        // layer's hot experts (phase 4e), wherever the layer itself runs
        for (e, t) in tiers.iter().enumerate() {
            in_machine(*t, &|| format!("expert {e} of layer {l}"))?;
        }
        if let Some(name) = stacks.iter().find(|n| tensors[**n] != Tier::Ram) {
            return Err(CompileError::ExpertTiers(format!(
                "layer {l} is split per expert, so {name} must be in RAM (where its resident \
                 experts are), not {}",
                tensors[*name]
            )));
        }
    }
    Ok(Map {
        expert_tiers: plan.expert_tiers.clone(),
        tensors,
        embeddings: embeddings.unwrap_or(Tier::Ram),
        output: output.unwrap_or_else(|| layer_home.last().copied().unwrap_or(Tier::Ram)),
        layer_home,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{Amount, Engine, Intent, Share, plan};
    use aie_gguf::{GgmlType, Gguf, write::Writer};

    /// The anatomy of a tiny model with `layers` layers (header only, so
    /// no weights are written). `moe` gives it experts and a router.
    pub(crate) fn anatomy(layers: u32, moe: bool, tied: bool) -> Anatomy {
        let arch = if moe { "qwen3moe" } else { "qwen3" };
        let k = |s: &str| format!("{arch}.{s}");
        let mut w = Writer::new()
            .str("general.architecture", arch)
            .u32(k("block_count"), layers)
            .u32(k("embedding_length"), 64)
            .u32(k("attention.head_count"), 4)
            .u32(k("attention.head_count_kv"), 2)
            .u32(k("attention.key_length"), 16)
            .u32(k("context_length"), 512);
        if moe {
            w = w.u32(k("expert_count"), 4).u32(k("expert_used_count"), 2);
        }
        let f = GgmlType::F32;
        w = w
            .tensor("token_embd.weight", f, &[64, 100])
            .tensor("output_norm.weight", f, &[64])
            .tensor("rope_freqs.weight", f, &[8]);
        if !tied {
            w = w.tensor("output.weight", f, &[64, 100]);
        }
        for l in 0..layers {
            let p = |s: &str| format!("blk.{l}.{s}");
            for n in ["attn_q", "attn_k", "attn_v", "attn_output"] {
                w = w.tensor(p(&format!("{n}.weight")), f, &[64, 64]);
            }
            for n in ["attn_norm", "ffn_norm", "attn_q_norm", "attn_k_norm"] {
                w = w.tensor(p(&format!("{n}.weight")), f, &[64]);
            }
            if moe {
                w = w.tensor(p("ffn_gate_inp.weight"), f, &[64, 4]);
                for n in ["gate", "up", "down"] {
                    w = w.tensor(p(&format!("ffn_{n}_exps.weight")), f, &[64, 32, 4]);
                }
            } else {
                for n in ["gate", "up", "down"] {
                    w = w.tensor(p(&format!("ffn_{n}.weight")), f, &[64, 96]);
                }
            }
        }
        // tests run side by side: every file needs a name of its own
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("aie-plan-candle-{}-{n}.gguf", std::process::id()));
        w.write_header_file(&path).unwrap();
        let g = Gguf::open_header(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        Anatomy::from_gguf(&g).unwrap()
    }

    /// Planned from an intent with the layers split over RAM and GPUs.
    fn planned(a: &Anatomy, layers: Vec<Share>, gpus: u32) -> Plan {
        let mut i = Intent::all_on(Tier::Ram, 128).resolved(Engine::Llama);
        i.layers = layers;
        i.embeddings = Some(Tier::Ram);
        // unset, the planner puts the output head with the last GPU layer,
        // or on disk when there is none (the worker fills the RAM case in)
        let on_gpu = i.layers.iter().any(|s| matches!(s.tier, Tier::Gpu(_)));
        i.output = (!on_gpu).then_some(Tier::Ram);
        plan(a, &i, gpus).unwrap()
    }

    #[test]
    fn all_ram_compiles_with_everything_in_ram() {
        let a = anatomy(3, false, false);
        let p = planned(&a, vec![Share::all(Tier::Ram)], 0);
        let m = compile(&a, &p, 0).unwrap();
        assert!(m.tensors.values().all(|t| *t == Tier::Ram));
        assert_eq!(m.tensors.len(), a.parts.len());
        assert_eq!((m.embeddings, m.output), (Tier::Ram, Tier::Ram));
        assert!(m.gpus().is_empty());
    }

    #[test]
    fn layers_on_two_gpus_keep_their_tensors_and_the_output_follows_the_last() {
        let a = anatomy(4, false, true);
        let p = planned(
            &a,
            vec![
                Share::new(Tier::Ram, Amount::Fraction(0.25)),
                Share::new(Tier::Gpu(0), Amount::Fraction(0.25)),
                Share::all(Tier::Gpu(1)),
            ],
            2,
        );
        let m = compile(&a, &p, 2).unwrap();
        assert_eq!(
            m.layer_home,
            [Tier::Ram, Tier::Gpu(0), Tier::Gpu(1), Tier::Gpu(1)]
        );
        for (name, t) in &m.tensors {
            if let Some(l) = name.strip_prefix("blk.").and_then(|r| r.split('.').next()) {
                assert_eq!(*t, m.layer_home[l.parse::<usize>().unwrap()], "{name}");
            }
        }
        // the embeddings were asked for in RAM; the output head defaults to
        // the last layer's home, and a tied model has only the final norm
        assert_eq!(m.embeddings, Tier::Ram);
        assert_eq!(m.output, Tier::Gpu(1));
        assert_eq!(m.tensors["output_norm.weight"], Tier::Gpu(1));
        // rope_freqs lives in host memory, whatever the planner wrote for it
        assert_eq!(m.tensors["rope_freqs.weight"], Tier::Ram);
        assert_eq!(m.gpus(), [0, 1]);
    }

    #[test]
    fn disk_is_refused_wherever_it_is() {
        let a = anatomy(2, false, false);
        let mut p = planned(&a, vec![Share::all(Tier::Ram)], 0);
        p.tensors.insert("token_embd.weight".into(), Tier::Disk);
        let e = compile(&a, &p, 0).unwrap_err().to_string();
        assert!(
            e.contains("token_embd.weight") && e.contains("only stream routed experts"),
            "{e}"
        );
        // the planner itself leaves unset embeddings on disk
        let mut i = Intent::all_on(Tier::Ram, 128).resolved(Engine::Llama);
        i.embeddings = None;
        let p = plan(&a, &i, 0).unwrap();
        assert!(matches!(compile(&a, &p, 0), Err(CompileError::Disk(_))));
        // and a layer home on disk
        let mut p = planned(&a, vec![Share::all(Tier::Ram)], 0);
        p.layer_home[1] = Tier::Disk;
        let e = compile(&a, &p, 0).unwrap_err().to_string();
        assert!(e.contains("layer 1") && e.contains("disk"), "{e}");
    }

    /// An intent with the routed experts on disk (router and the rest in RAM).
    fn experts_on_disk(a: &Anatomy, experts: Vec<Share>) -> Plan {
        let mut i = Intent::all_on(Tier::Ram, 128).resolved(Engine::Llama);
        i.embeddings = Some(Tier::Ram);
        i.output = Some(Tier::Ram);
        i.subsystems.insert(Subsystem::RoutedExperts, experts);
        // the worker puts the router with the experts' RAM; here, in RAM
        i.subsystems
            .insert(Subsystem::Router, vec![Share::all(Tier::Ram)]);
        plan(a, &i, 0).unwrap()
    }

    #[test]
    fn routed_experts_may_be_on_disk_and_nothing_else() {
        let a = anatomy(2, true, false);
        let p = experts_on_disk(&a, vec![Share::all(Tier::Disk)]);
        let m = compile(&a, &p, 0).unwrap();
        for l in 0..2 {
            for n in ["gate", "up", "down"] {
                assert_eq!(
                    m.tensors[&format!("blk.{l}.ffn_{n}_exps.weight")],
                    Tier::Disk
                );
            }
            assert_eq!(
                m.tensors[&format!("blk.{l}.ffn_gate_inp.weight")],
                Tier::Ram
            );
            assert_eq!(m.tensors[&format!("blk.{l}.attn_q.weight")], Tier::Ram);
        }
        // part of the layers: the others stay in RAM
        let p = experts_on_disk(
            &a,
            vec![
                Share::new(Tier::Disk, Amount::Fraction(0.5)),
                Share::all(Tier::Ram),
            ],
        );
        let m = compile(&a, &p, 0).unwrap();
        let disk = m.tensors.values().filter(|t| **t == Tier::Disk).count();
        assert_eq!(disk, 3);
        // any other tensor on disk is refused, and the message says why
        for name in [
            "blk.0.attn_q.weight",
            "blk.1.ffn_norm.weight",
            "blk.0.ffn_gate_inp.weight",
        ] {
            let mut q = experts_on_disk(&a, vec![Share::all(Tier::Disk)]);
            q.tensors.insert(name.into(), Tier::Disk);
            let e = compile(&a, &q, 0).unwrap_err();
            assert!(matches!(e, CompileError::Disk(_)), "{name}: {e}");
            let e = e.to_string();
            assert!(
                e.contains(name) && e.contains("only stream routed experts"),
                "{e}"
            );
        }
        // a stack in RAM next to stacks on disk
        let mut q = experts_on_disk(&a, vec![Share::all(Tier::Disk)]);
        q.tensors
            .insert("blk.0.ffn_up_exps.weight".into(), Tier::Ram);
        assert!(matches!(
            compile(&a, &q, 0),
            Err(CompileError::SplitExperts { .. })
        ));
    }

    #[test]
    fn experts_on_disk_under_a_gpu_home_compile_with_the_router_in_ram() {
        let a = anatomy(2, true, false);
        let mut p = planned(&a, vec![Share::all(Tier::Gpu(0))], 1);
        for n in MOE_NAMES {
            p.tensors.insert(format!("blk.1.{n}"), Tier::Ram);
        }
        for n in &MOE_NAMES[1..] {
            p.tensors.insert(format!("blk.1.{n}"), Tier::Disk);
        }
        let m = compile(&a, &p, 1).unwrap();
        assert_eq!(m.tensors["blk.1.ffn_down_exps.weight"], Tier::Disk);
        assert_eq!(m.tensors["blk.1.ffn_gate_inp.weight"], Tier::Ram);
        // a router on the GPU next to experts on disk is not allowed
        p.tensors
            .insert("blk.1.ffn_gate_inp.weight".into(), Tier::Gpu(0));
        assert!(compile(&a, &p, 1).is_err());
    }

    #[test]
    fn a_gpu_past_the_machine_is_refused() {
        let a = anatomy(2, false, false);
        let p = planned(&a, vec![Share::all(Tier::Gpu(1))], 2);
        let e = compile(&a, &p, 1).unwrap_err();
        assert!(
            matches!(
                e,
                CompileError::NoSuchGpu {
                    index: 1,
                    gpus: 1,
                    ..
                }
            ),
            "{e}"
        );
        assert!(compile(&a, &p, 2).is_ok());
    }

    #[test]
    fn a_tensor_away_from_its_layer_is_refused() {
        let a = anatomy(2, false, false);
        let mut p = planned(&a, vec![Share::all(Tier::Gpu(0))], 1);
        p.tensors.insert("blk.1.attn_q.weight".into(), Tier::Ram);
        let e = compile(&a, &p, 1).unwrap_err().to_string();
        assert!(
            e.contains("blk.1.attn_q.weight") && e.contains("runs a layer on one device"),
            "{e}"
        );
    }

    const MOE_NAMES: [&str; 4] = [
        "ffn_gate_inp.weight",
        "ffn_gate_exps.weight",
        "ffn_up_exps.weight",
        "ffn_down_exps.weight",
    ];

    #[test]
    fn experts_and_router_in_ram_under_a_gpu_home_compile() {
        let a = anatomy(2, true, false);
        let mut p = planned(&a, vec![Share::all(Tier::Gpu(0))], 1);
        assert!(compile(&a, &p, 1).is_ok());
        for n in MOE_NAMES {
            p.tensors.insert(format!("blk.1.{n}"), Tier::Ram);
        }
        let m = compile(&a, &p, 1).unwrap();
        // layer 1 is hybrid, layer 0 is not; attention stays on the GPU
        assert_eq!(m.layer_home, [Tier::Gpu(0), Tier::Gpu(0)]);
        assert_eq!(m.tensors["blk.1.ffn_up_exps.weight"], Tier::Ram);
        assert_eq!(m.tensors["blk.1.attn_q.weight"], Tier::Gpu(0));
        assert_eq!(m.tensors["blk.0.ffn_up_exps.weight"], Tier::Gpu(0));
    }

    #[test]
    fn a_router_or_expert_stack_alone_in_ram_is_refused() {
        let a = anatomy(2, true, false);
        let p = planned(&a, vec![Share::all(Tier::Gpu(0))], 1);
        for name in MOE_NAMES {
            let mut q = p.clone();
            q.tensors.insert(format!("blk.0.{name}"), Tier::Ram);
            let e = compile(&a, &q, 1).unwrap_err().to_string();
            // the error names whichever of the group the check reached second
            assert!(
                e.contains("blk.0.ffn_") && e.contains("must all share one tier"),
                "{name}: {e}"
            );
        }
    }

    #[test]
    fn experts_on_another_gpu_or_under_a_ram_home_are_refused() {
        let a = anatomy(2, true, false);
        let p = planned(&a, vec![Share::all(Tier::Gpu(0))], 2);
        let mut q = p.clone();
        for n in MOE_NAMES {
            q.tensors.insert(format!("blk.0.{n}"), Tier::Gpu(1));
        }
        let e = compile(&a, &q, 2).unwrap_err().to_string();
        assert!(e.contains("only be away from their layer in RAM"), "{e}");
        // a RAM layer with its experts on a GPU
        let mut p = planned(&a, vec![Share::all(Tier::Ram)], 1);
        for n in MOE_NAMES {
            p.tensors.insert(format!("blk.0.{n}"), Tier::Gpu(0));
        }
        let e = compile(&a, &p, 1).unwrap_err().to_string();
        assert!(e.contains("only be away from their layer in RAM"), "{e}");
        // missing placements are still errors
        let mut p = planned(&a, vec![Share::all(Tier::Gpu(0))], 1);
        p.tensors.remove("blk.0.ffn_up_exps.weight");
        assert!(matches!(compile(&a, &p, 1), Err(CompileError::Missing(_))));
    }

    #[test]
    fn a_split_output_head_is_refused() {
        let a = anatomy(2, false, false);
        let mut p = planned(&a, vec![Share::all(Tier::Ram)], 1);
        p.tensors.insert("output.weight".into(), Tier::Gpu(0));
        assert!(compile(&a, &p, 1).is_err());
    }

    /// An intent for the candle engine with the routed experts split
    /// `ram` : rest-on-disk.
    fn split_intent(ram: Amount) -> Intent {
        let mut i = Intent::all_on(Tier::Ram, 128).resolved(Engine::Llama);
        i.backend = crate::Backend::Candle;
        i.embeddings = Some(Tier::Ram);
        i.output = Some(Tier::Ram);
        i.subsystems.insert(
            Subsystem::RoutedExperts,
            vec![Share::new(Tier::Ram, ram), Share::all(Tier::Disk)],
        );
        i.subsystems
            .insert(Subsystem::Router, vec![Share::all(Tier::Ram)]);
        i
    }

    #[test]
    fn splits_inside_a_layer_add_up_and_stay_within_one_expert_of_the_request() {
        let a = anatomy(3, true, false);
        let total: u64 = a.parts_of(Subsystem::RoutedExperts).map(|p| p.bytes).sum();
        let per_expert = total / 12;
        for tenths in 0..=20u32 {
            let f = f64::from(tenths) / 20.0;
            let p = plan(&a, &split_intent(Amount::Fraction(f)), 0).unwrap();
            let by = p.subsystem_by_tier(&a, Subsystem::RoutedExperts);
            let (ram, disk) = (
                by.get(&Tier::Ram).copied().unwrap_or(0),
                by.get(&Tier::Disk).copied().unwrap_or(0),
            );
            assert_eq!(ram + disk, total, "{f}: the shares add up");
            let want = (f * 12.0).round() as u64;
            assert_eq!(
                ram,
                want * per_expert,
                "{f}: within one expert of the request"
            );
            // the lowest experts are resident, layers fill in order, and
            // only mixed layers are listed
            let mut seen_cold = false;
            for l in 0..3u32 {
                let tiers = p.expert_tiers.get(&l);
                let on = a
                    .parts_of(Subsystem::RoutedExperts)
                    .filter(|x| x.layer == Some(l))
                    .map(|x| p.tensors[&x.name])
                    .collect::<Vec<_>>();
                if let Some(t) = tiers {
                    assert!(t.contains(&Tier::Ram) && t.contains(&Tier::Disk), "{t:?}");
                    assert!(t.windows(2).all(|w| w[0] <= w[1]), "RAM first: {t:?}");
                    assert!(on.iter().all(|t| *t == Tier::Ram));
                    assert!(!seen_cold, "a mixed layer comes before all-disk ones");
                    seen_cold = true;
                } else if seen_cold {
                    assert!(on.iter().all(|t| *t == Tier::Disk), "{f} layer {l}");
                }
            }
            // and it compiles, with the stacks of a mixed layer in RAM
            let m = compile(&a, &p, 0).unwrap();
            assert_eq!(m.expert_tiers, p.expert_tiers);
            let mut cold = 0;
            for l in 0..3 {
                cold += m.cold_experts(l).len() as u64;
            }
            assert_eq!(cold * per_expert, disk - disk_whole_layers(&p, &a));
        }
    }

    /// Bytes of the experts on disk in layers that are all on disk.
    fn disk_whole_layers(p: &Plan, a: &Anatomy) -> u64 {
        a.parts_of(Subsystem::RoutedExperts)
            .filter(|x| !p.expert_tiers.contains_key(&x.layer.unwrap()))
            .filter(|x| p.tensors[&x.name] == Tier::Disk)
            .map(|x| x.bytes)
            .sum()
    }

    #[test]
    fn shares_that_fit_whole_layers_and_other_backends_plan_as_before() {
        let a = anatomy(4, true, false);
        // half of the experts = two whole layers: no per-expert split
        let p = plan(&a, &split_intent(Amount::Fraction(0.5)), 0).unwrap();
        assert!(p.expert_tiers.is_empty());
        let m = compile(&a, &p, 0).unwrap();
        assert_eq!(m.tensors["blk.0.ffn_up_exps.weight"], Tier::Ram);
        assert_eq!(m.tensors["blk.3.ffn_up_exps.weight"], Tier::Disk);
        // llama.cpp's plan of a share that does not fit is still whole layers
        let mut llama = split_intent(Amount::Fraction(0.6));
        llama.backend = crate::Backend::Llama;
        assert!(plan(&a, &llama, 0).unwrap().expert_tiers.is_empty());
        // a GPU share that does not fit whole layers is split per expert
        // (phase 4e), see `gpu_shares_split_experts_across_gpus_ram_and_disk`
        let mut gpu = split_intent(Amount::Fraction(0.6));
        gpu.subsystems.insert(
            Subsystem::RoutedExperts,
            vec![
                Share::new(Tier::Gpu(0), Amount::Fraction(0.6)),
                Share::all(Tier::Ram),
            ],
        );
        gpu.layers = vec![Share::all(Tier::Gpu(0))];
        let p = plan(&a, &gpu, 1).unwrap();
        assert!(!p.expert_tiers.is_empty());
        assert!(compile(&a, &p, 1).is_ok());
        // a share by bytes
        let per_expert = a.bytes_per_expert(0).unwrap();
        let p = plan(&a, &split_intent(Amount::Bytes(5 * per_expert)), 0).unwrap();
        let by = p.subsystem_by_tier(&a, Subsystem::RoutedExperts);
        assert_eq!(by[&Tier::Ram], 5 * per_expert);
        // too much is still an error
        assert!(plan(&a, &split_intent(Amount::Fraction(1.5)), 0).is_err());
    }

    #[test]
    fn huge_byte_shares_do_not_overflow_or_index_out_of_range() {
        let a = anatomy(3, true, false);
        for b in [u64::MAX, u64::MAX / 2, 1 << 62] {
            // must come back as a plan or an error, never a panic
            let _ = plan(&a, &split_intent(Amount::Bytes(b)), 0);
            let mut i = split_intent(Amount::Bytes(b));
            i.subsystems.insert(
                Subsystem::RoutedExperts,
                vec![
                    Share::new(Tier::Ram, Amount::Bytes(b)),
                    Share::new(Tier::Disk, Amount::Bytes(b)),
                ],
            );
            let _ = plan(&a, &i, 0);
        }
    }

    #[test]
    fn a_plan_with_a_split_layer_round_trips_and_fits_by_expert() {
        let a = anatomy(3, true, false);
        let p = plan(&a, &split_intent(Amount::Fraction(0.6)), 0).unwrap();
        // 7 of 12 experts: layer 0, and three experts of layer 1
        assert_eq!(p.expert_tiers.len(), 1);
        assert_eq!(
            p.expert_tiers[&1],
            [Tier::Ram, Tier::Ram, Tier::Ram, Tier::Disk]
        );
        let back: Plan = serde_json::from_str(&serde_json::to_string(&p).unwrap()).unwrap();
        assert_eq!(back, p);
        let m = compile(&a, &back, 0).unwrap();
        assert_eq!(m.cold_experts(1), [3]);
        assert!(m.cold_experts(0).is_empty());
        // the fit check counts disk bytes from the split
        let by = p.bytes_by_tier(&a);
        let cap = |free| crate::fit::Capacity {
            name: "RAM".into(),
            total: free,
            free,
        };
        let machine = crate::fit::Machine {
            gpus: vec![],
            ram: cap(1 << 40),
        };
        let r = crate::fit::check(&a, &p, &machine, &Default::default());
        assert_eq!(r.disk_bytes, by[&Tier::Disk]);
        let per_expert = a.bytes_per_expert(0).unwrap();
        // (small tables outside the layers are on disk too, as planned)
        let exps = p.subsystem_by_tier(&a, Subsystem::RoutedExperts);
        assert_eq!(exps[&Tier::Disk], 5 * per_expert);
        let all: u64 = a.parts.iter().map(|p| p.bytes).sum();
        assert_eq!(by.values().sum::<u64>(), all);
    }

    /// An intent with `gpu` of the experts on GPU 0, `ram` in RAM, the rest
    /// on disk, the layers on RAM.
    fn gpu_split_intent(gpu: Amount, ram: Amount) -> Intent {
        let mut i = split_intent(ram);
        i.subsystems.insert(
            Subsystem::RoutedExperts,
            vec![
                Share::new(Tier::Gpu(0), gpu),
                Share::new(Tier::Ram, ram),
                Share::all(Tier::Disk),
            ],
        );
        i
    }

    #[test]
    fn gpu_shares_split_experts_across_gpus_ram_and_disk() {
        let a = anatomy(3, true, false);
        let per_expert = a.bytes_per_expert(0).unwrap();
        // 12 experts: 5 on the GPU, 4 in RAM, 3 on disk, layers on RAM
        let i = gpu_split_intent(Amount::Bytes(5 * per_expert), Amount::Bytes(4 * per_expert));
        let p = plan(&a, &i, 1).unwrap();
        let by = p.subsystem_by_tier(&a, Subsystem::RoutedExperts);
        assert_eq!(by[&Tier::Gpu(0)], 5 * per_expert);
        assert_eq!(by[&Tier::Ram], 4 * per_expert);
        assert_eq!(by[&Tier::Disk], 3 * per_expert);
        let m = compile(&a, &p, 1).unwrap();
        let on_gpu: usize = (0..3).map(|l| m.gpu_experts(l).len()).sum();
        let cold: usize = (0..3).map(|l| m.cold_experts(l).len()).sum();
        assert_eq!((on_gpu, cold), (5, 3));
        // layer 0 is all on the GPU although it runs in RAM: it stays a
        // split layer whose stacks are RAM
        assert_eq!(m.gpu_experts(0).len(), 4);
        assert_eq!(m.tensors["blk.0.ffn_up_exps.weight"], Tier::Ram);
        // the fit check counts them on the GPU's row
        let bytes = p.bytes_by_tier(&a);
        assert!(bytes[&Tier::Gpu(0)] >= 5 * per_expert);
        // the machine needs that GPU
        assert!(matches!(
            compile(&a, &p, 0),
            Err(CompileError::NoSuchGpu { .. })
        ));
        // a GPU layer on its own GPU stays whole (old plans do not change)
        let mut whole = Intent::all_on(Tier::Gpu(0), 128);
        whole.backend = crate::Backend::Candle;
        whole.embeddings = Some(Tier::Ram);
        whole.output = Some(Tier::Gpu(0));
        let p = plan(&a, &whole, 1).unwrap();
        assert!(p.expert_tiers.is_empty());
        assert!(compile(&a, &p, 1).is_ok());
    }

    #[test]
    fn invalid_per_expert_placements_are_refused_with_a_reason() {
        let a = anatomy(2, true, false);
        let good = plan(&a, &split_intent(Amount::Fraction(0.6)), 0).unwrap();
        assert!(compile(&a, &good, 0).is_ok());
        let refused = |p: &Plan, gpus: u32| match compile(&a, p, gpus) {
            Err(CompileError::ExpertTiers(why)) => why,
            other => panic!("{other:?}"),
        };
        // an expert on a GPU is fine when the machine has it
        let mut p = good.clone();
        p.expert_tiers.get_mut(&1).unwrap()[0] = Tier::Gpu(0);
        let m = compile(&a, &p, 1).unwrap();
        assert_eq!(m.gpu_experts(1), BTreeMap::from([(0, 0)]));
        assert_eq!(m.cold_experts(1), [1, 2, 3]);
        assert_eq!(m.gpus(), [0]);
        assert!(matches!(
            compile(&a, &p, 0),
            Err(CompileError::NoSuchGpu { index: 0, .. })
        ));
        // the wrong number of experts
        let mut p = good.clone();
        p.expert_tiers.get_mut(&1).unwrap().pop();
        assert!(refused(&p, 0).contains("lists 3 experts"));
        // a layer that does not exist
        let mut p = good.clone();
        p.expert_tiers.insert(9, vec![Tier::Ram; 4]);
        assert!(refused(&p, 0).contains("layer 9"));
        // one stack of a split layer on disk: the stacks must stay together
        let mut p = good.clone();
        p.tensors
            .insert("blk.1.ffn_up_exps.weight".into(), Tier::Disk);
        assert!(matches!(
            compile(&a, &p, 0),
            Err(CompileError::SplitExperts { .. })
        ));
        // all of them on disk, and experts listed
        for n in ["gate", "up", "down"] {
            p.tensors
                .insert(format!("blk.1.ffn_{n}_exps.weight"), Tier::Disk);
        }
        assert!(refused(&p, 0).contains("must be in RAM"));
    }

    /// A profile for the tiny model (4 experts per layer) with these counts.
    fn profile_of(a: &Anatomy, counts: Vec<Vec<f32>>) -> RoutingProfile {
        RoutingProfile {
            version: PROFILE_VERSION,
            n_layer: a.layers,
            n_expert: 4,
            halflife: 100,
            steps: 1,
            counts,
        }
    }

    fn hot(a: &Anatomy, counts: Vec<Vec<f32>>) -> Hints {
        Hints::from_profile(profile_of(a, counts), a).unwrap()
    }

    /// The (layer, expert) pairs a plan keeps in RAM.
    fn resident(p: &Plan, a: &Anatomy) -> Vec<(u32, usize)> {
        let mut v = Vec::new();
        for l in 0..a.layers {
            let ram_stack = p.tensors[&format!("blk.{l}.ffn_up_exps.weight")] == Tier::Ram;
            match p.expert_tiers.get(&l) {
                Some(t) => v.extend((0..t.len()).filter(|&e| t[e] == Tier::Ram).map(|e| (l, e))),
                None if ram_stack => v.extend((0..4).map(|e| (l, e))),
                None => {}
            }
        }
        v
    }

    #[test]
    fn the_planner_keeps_the_most_used_experts_in_ram() {
        let a = anatomy(3, true, false);
        let counts = vec![
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.0, 0.0, 9.0, 8.0],
            vec![5.0, 0.0, 0.0, 7.0],
        ];
        let intent = split_intent(Amount::Fraction(0.5)); // 6 of 12
        let hints = hot(&a, counts);
        let p = plan_with_hints_for_test(&a, &intent, &hints);
        let mut got = resident(&p, &a);
        got.sort();
        // 9, 8, 7, 5, then 1 and the lowest-numbered of the zeros
        assert_eq!(got, [(0, 0), (0, 1), (1, 2), (1, 3), (2, 0), (2, 3)]);
        // same bytes as without hints, and it compiles with the cold ones named
        let plain = plan(&a, &intent, 0).unwrap();
        assert_eq!(p.bytes_by_tier(&a), plain.bytes_by_tier(&a));
        let m = compile(&a, &p, 0).unwrap();
        assert_eq!(m.cold_experts(0), [2, 3]);
        assert_eq!(m.cold_experts(1), [0, 1]);
        assert_eq!(m.cold_experts(2), [1, 2]);
        // with no hints it is the lowest numbers, as in 4c
        assert_eq!(
            resident(&plain, &a).len(),
            resident(&p, &a).len(),
            "the same number of experts"
        );
        assert_eq!(resident(&plain, &a)[..4], [(0, 0), (0, 1), (0, 2), (0, 3)]);
    }

    #[test]
    fn a_layer_whose_routing_was_not_counted_is_not_ranked_coldest() {
        let a = anatomy(3, true, false);
        // layer 0 ran in a fused GPU kernel: an empty row, not zeros
        let counts = vec![vec![], vec![0.5; 4], vec![4.0; 4]];
        let h = hot(&a, counts);
        let p = plan_with_hints_for_test(&a, &split_intent(Amount::Fraction(0.5)), &h);
        let mut got = resident(&p, &a);
        got.sort();
        // layer 2 is hottest, then the unknown layer (at the average, 2.25),
        // and the cold counted layer 1 goes to disk
        assert_eq!(got, [(0, 0), (0, 1), (2, 0), (2, 1), (2, 2), (2, 3)]);
    }

    fn plan_with_hints_for_test(a: &Anatomy, i: &Intent, h: &Hints) -> Plan {
        crate::plan_with_hints(a, i, 0, h).unwrap()
    }

    #[test]
    fn hints_that_say_nothing_change_nothing_and_counts_stay_exact() {
        let a = anatomy(3, true, false);
        let flat = hot(&a, vec![vec![2.0; 4]; 3]);
        for tenths in 0..=20u32 {
            let intent = split_intent(Amount::Fraction(f64::from(tenths) / 20.0));
            let plain = plan(&a, &intent, 0).unwrap();
            let p = plan_with_hints_for_test(&a, &intent, &flat);
            assert_eq!(p, plain, "{tenths}/20");
            // lopsided counts move experts around but not their number
            let lop = hot(
                &a,
                (0..3)
                    .map(|l| (0..4).map(|e| ((l * 4 + e) % 5) as f32).collect())
                    .collect(),
            );
            let q = plan_with_hints_for_test(&a, &intent, &lop);
            assert_eq!(q.bytes_by_tier(&a), plain.bytes_by_tier(&a), "{tenths}/20");
            assert_eq!(resident(&q, &a).len(), resident(&plain, &a).len());
            compile(&a, &q, 0).unwrap();
        }
    }

    #[test]
    fn a_profile_for_another_model_gives_no_hints() {
        let a = anatomy(3, true, false);
        let mut p = profile_of(&a, vec![vec![1.0; 4]; 3]);
        p.n_layer = 5;
        assert!(Hints::from_profile(p, &a).unwrap_err().contains("5 layers"));
        let mut p = profile_of(&a, vec![vec![1.0; 4]; 3]);
        p.counts[1].pop();
        assert!(Hints::from_profile(p, &a).is_err());
        // a model without experts takes none
        let dense = anatomy(3, false, false);
        let p = profile_of(&dense, vec![vec![]; 3]);
        assert!(Hints::from_profile(p, &dense).is_err());
    }
}
