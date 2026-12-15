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
//!   that tier must be RAM; experts on another GPU are refused.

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
}

impl Map {
    /// The GPUs this map uses, in index order, each once.
    pub fn gpus(&self) -> Vec<u32> {
        let mut v: Vec<u32> = self
            .tensors
            .values()
            .chain(&self.layer_home)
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
    Ok(Map {
        tensors,
        embeddings: embeddings.unwrap_or(Tier::Ram),
        output: output.unwrap_or_else(|| layer_home.last().copied().unwrap_or(Tier::Ram)),
        layer_home,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Amount, Intent, Share, plan};
    use aie_gguf::{GgmlType, Gguf, write::Writer};

    /// The anatomy of a tiny model with `layers` layers (header only, so
    /// no weights are written). `moe` gives it experts and a router.
    fn anatomy(layers: u32, moe: bool, tied: bool) -> Anatomy {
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
        let mut i = Intent::all_on(Tier::Ram, 128);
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
        let mut i = Intent::all_on(Tier::Ram, 128);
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
        let mut i = Intent::all_on(Tier::Ram, 128);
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
}
