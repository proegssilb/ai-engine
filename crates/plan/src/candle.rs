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
//! - no tensor is on [`Tier::Disk`]: the engine reads every weight into
//!   memory it owns (until the disk tier arrives in phase 4);
//! - every GPU named exists;
//! - every tensor of a layer is on the layer's home. The engine runs a layer
//!   on one device, so attention, norms and the dense feed-forward cannot be
//!   elsewhere. The router and the experts will be allowed to differ (hybrid
//!   CPU/GPU MoE, phase 2c-3), but are refused until then.

use crate::{Plan, Tier};
use aie_anatomy::{Anatomy, Subsystem};
use std::collections::BTreeMap;
use std::fmt;

/// Where the candle engine puts every tensor of a model. Every tier here is
/// [`Tier::Ram`] or [`Tier::Gpu`]: [`compile`] never lets disk through.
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
    /// A tensor (or a layer) is on disk.
    Disk(String),
    /// A tier names a GPU the machine does not have.
    NoSuchGpu { what: String, index: u32, gpus: u32 },
    /// The plan has no tier for a tensor, or no home for a layer.
    Missing(String),
    /// A tensor is not where its layer runs.
    SplitLayer {
        tensor: String,
        layer: u32,
        tier: Tier,
        home: Tier,
        /// The tensor is a router or an expert matrix, which will be
        /// allowed away from the layer's home in a later phase.
        hybrid: bool,
    },
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CompileError::Disk(what) => write!(
                f,
                "{what} is placed on disk: the candle backend can't serve from disk until phase 4"
            ),
            CompileError::NoSuchGpu { what, index, gpus } => {
                write!(f, "{what} is on GPU {index}, but this machine has {gpus}")
            }
            CompileError::Missing(what) => write!(f, "the plan has no placement for {what}"),
            CompileError::SplitLayer {
                tensor,
                layer,
                tier,
                home,
                hybrid: true,
            } => write!(
                f,
                "{tensor} is on {tier} but layer {layer} runs on {home}: experts and routers \
                 away from their layer are not supported yet (hybrid placement, phase 2c-3)"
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
    let usable = |t: Tier, what: &dyn Fn() -> String| match t {
        Tier::Disk => Err(CompileError::Disk(what())),
        Tier::Gpu(index) if index >= gpus => Err(CompileError::NoSuchGpu {
            what: what(),
            index,
            gpus,
        }),
        t => Ok(t),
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
                let tier = usable(planned, &|| format!("tensor {}", p.name))?;
                let home = layer_home[l as usize];
                if tier != home {
                    return Err(CompileError::SplitLayer {
                        tensor: p.name.clone(),
                        layer: l,
                        tier,
                        home,
                        hybrid: matches!(s, Subsystem::Router | Subsystem::RoutedExperts),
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
            e.contains("token_embd.weight") && e.contains("can't serve from disk until phase 4"),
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

    #[test]
    fn experts_and_routers_away_from_their_layer_are_not_yet() {
        let a = anatomy(2, true, false);
        let mut p = planned(&a, vec![Share::all(Tier::Gpu(0))], 1);
        assert!(compile(&a, &p, 1).is_ok());
        for name in ["blk.0.ffn_gate_exps.weight", "blk.1.ffn_gate_inp.weight"] {
            let mut q = p.clone();
            q.tensors.insert(name.into(), Tier::Ram);
            let e = compile(&a, &q, 1).unwrap_err().to_string();
            assert!(e.contains(name) && e.contains("not supported yet"), "{e}");
        }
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
