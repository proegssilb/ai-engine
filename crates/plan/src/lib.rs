//! Placement planning, from what users say to what llama.cpp needs.
//!
//! 1. [`Intent`]: per subsystem, a share of it per tier ("experts: 10% GPU 1,
//!    80% RAM, rest on disk"), as in decision D6.
//! 2. [`plan()`] turns shares into a concrete [`Plan`]: a home device for each
//!    layer (where its attention and KV cache live) and a tier for every
//!    tensor. Shares become whole layers, so they're approximate.
//! 3. [`fit::check`] says whether the plan fits each device, and why not.
//! 4. [`llama::compile`] turns the plan into llama.cpp settings: layer split,
//!    and grouped override rules for whatever doesn't follow its layer.
//!    [`llama::resolve`] predicts what llama.cpp will do with those settings,
//!    so the compiler can be checked without loading a model.

#![forbid(unsafe_code)]

pub mod auto;
pub mod candle;
pub mod fit;
pub mod llama;
mod planner;

pub use planner::{PlanError, plan, plan_with_hints};

use aie_anatomy::Subsystem;
use std::collections::BTreeMap;
use std::fmt;

/// Where bytes can live.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum Tier {
    /// A GPU, by index (`CUDA0` = 0).
    Gpu(u32),
    /// Host RAM we own: the Rust buffer (pinned, mlocked).
    Ram,
    /// The model file, memory-mapped: may be dropped from RAM and re-read.
    Disk,
}

impl fmt::Display for Tier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Tier::Gpu(i) => write!(f, "GPU {i}"),
            Tier::Ram => f.write_str("RAM"),
            Tier::Disk => f.write_str("disk"),
        }
    }
}

/// How much of a subsystem goes to a tier.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum Amount {
    /// A share of the subsystem's bytes, 0.0–1.0.
    Fraction(f64),
    /// About this many bytes.
    Bytes(u64),
    /// Whatever the other shares leave.
    Rest,
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Share {
    pub tier: Tier,
    pub amount: Amount,
}

impl Share {
    pub fn new(tier: Tier, amount: Amount) -> Self {
        Share { tier, amount }
    }
    pub fn all(tier: Tier) -> Self {
        Share {
            tier,
            amount: Amount::Rest,
        }
    }
}

/// What the user asked for.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Intent {
    /// Context length the KV cache is sized for.
    pub n_ctx: u64,
    /// Where layers live: their attention, norms, router and KV cache, and any
    /// per-layer subsystem without its own shares. Tiers must be GPUs or RAM.
    pub layers: Vec<Share>,
    /// Per-layer subsystems placed independently of their layer, e.g. routed
    /// experts or a dense model's FFN.
    pub subsystems: BTreeMap<Subsystem, Vec<Share>>,
    /// Embeddings' tier; `None` = llama.cpp's choice (the mapped file).
    pub embeddings: Option<Tier>,
    /// Output head's tier; `None` = llama.cpp's choice (with the last layer).
    pub output: Option<Tier>,
    /// GPU memory for llama.cpp's expert cache, split across GPUs like the layers.
    pub expert_cache_bytes: u64,
    /// Host RAM for candle's hot-expert cache (experts streamed from disk).
    /// llama.cpp ignores it.
    #[serde(default)]
    pub expert_ram_cache_bytes: u64,
    /// Let llama.cpp repack CPU weights. Faster CPU kernels, but repacked
    /// weights leave the tier they were placed in (decision D4).
    pub allow_repack: bool,
    /// The NUMA node (socket) for everything on the host side: RAM-tier
    /// memory, CPU threads, host-side buffers. `None` = automatic: the node
    /// of the GPU hosting the model's layers. Never split across nodes.
    #[serde(default)]
    pub host_node: Option<u32>,
    /// How many copies of the model to serve at once, each placed as above
    /// in a worker of its own (#17). Absent = one.
    #[serde(default, skip_serializing_if = "Copies::is_one")]
    pub copies: Copies,
    /// Which engine runs the model. Absent = [`Backend::Auto`], which has
    /// to be resolved before the intent can be planned
    /// ([`Intent::resolved`]).
    #[serde(default, skip_serializing_if = "Backend::is_auto")]
    pub backend: Backend,
}

/// The engine a user asked for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    /// No choice: candle where candle supports the model, llama.cpp
    /// otherwise. This crate does not know which models those are, so the
    /// caller decides and says so with [`Intent::resolved`]; [`plan()`]
    /// refuses an unresolved intent.
    #[default]
    Auto,
    Llama,
    /// The pure-Rust engine.
    Candle,
}

impl Backend {
    /// For `skip_serializing_if`: no choice is not written.
    pub fn is_auto(&self) -> bool {
        *self == Backend::Auto
    }
}

/// An engine that can actually run a model: what [`Backend::Auto`] is
/// resolved to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Engine {
    Llama,
    Candle,
}

impl From<Engine> for Backend {
    fn from(e: Engine) -> Backend {
        match e {
            Engine::Llama => Backend::Llama,
            Engine::Candle => Backend::Candle,
        }
    }
}

/// Copies of one model, for serving requests side by side.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Copies {
    /// How many; 0 and 1 both mean one.
    #[serde(default)]
    pub count: u32,
    /// The GPUs each copy may use, by copy: `[[0], [1]]` puts copy 0 on
    /// GPU 0 and copy 1 on GPU 1 (one copy per GPU). GPUs are numbered as
    /// the daemon sees them, so under `CUDA_VISIBLE_DEVICES=2,3` GPU 0 is
    /// device 2. Inside a copy, the
    /// intent's GPU numbers count its own GPUs, so `Gpu(0)` is the first
    /// one listed. A copy without an entry sees every GPU, so copies can
    /// also each be split across the same GPUs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gpus: Vec<Vec<u32>>,
}

/// The most copies a placement may ask for. Each copy is a whole model in a
/// process of its own, so a typo like 1000 would otherwise start workers
/// until memory runs out.
pub const MAX_COPIES: u32 = 16;

impl Copies {
    pub fn count(&self) -> u32 {
        self.count.max(1)
    }

    pub fn is_one(&self) -> bool {
        self.count() == 1 && self.gpus.is_empty()
    }

    /// The GPUs copy `k` may use; `None` = all of them.
    pub fn gpus_of(&self, k: u32) -> Option<&[u32]> {
        self.gpus.get(k as usize).map(Vec::as_slice)
    }

    /// Check against an intent that uses GPUs `0..used`.
    pub fn check(&self, used: u32) -> Result<(), String> {
        if self.count > MAX_COPIES {
            return Err(format!(
                "copies.count is {}; at most {MAX_COPIES} copies are allowed",
                self.count
            ));
        }
        if self.gpus.len() > self.count() as usize {
            return Err(format!(
                "copies.gpus lists {} copies but count is {}",
                self.gpus.len(),
                self.count()
            ));
        }
        for (k, g) in self.gpus.iter().enumerate() {
            if (g.len() as u32) < used {
                return Err(format!(
                    "copy {k} is given {} GPU(s) but the placement uses {used}",
                    g.len()
                ));
            }
            let mut seen = g.clone();
            seen.sort_unstable();
            seen.dedup();
            if seen.len() != g.len() {
                return Err(format!("copy {k} lists a GPU twice"));
            }
        }
        Ok(())
    }
}

impl Intent {
    /// Everything in one tier, for `n_ctx` tokens of context.
    pub fn all_on(tier: Tier, n_ctx: u64) -> Intent {
        Intent {
            n_ctx,
            layers: vec![Share::all(tier)],
            subsystems: BTreeMap::new(),
            embeddings: None,
            output: None,
            expert_cache_bytes: 0,
            expert_ram_cache_bytes: 0,
            allow_repack: false,
            host_node: None,
            copies: Copies::default(),
            backend: Backend::Auto,
        }
    }

    /// This intent with [`Backend::Auto`] settled as `auto`. A backend the
    /// user chose is kept.
    pub fn resolved(mut self, auto: Engine) -> Intent {
        if self.backend == Backend::Auto {
            self.backend = auto.into();
        }
        self
    }
}

/// A concrete placement.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Plan {
    /// Home of each layer (index = layer): GPU or RAM.
    pub layer_home: Vec<Tier>,
    /// Tier of every tensor, by name.
    pub tensors: BTreeMap<String, Tier>,
    pub n_ctx: u64,
    pub expert_cache_bytes: u64,
    #[serde(default)]
    pub expert_ram_cache_bytes: u64,
    pub allow_repack: bool,
    /// The user's choice of NUMA node for the host side; `None` = automatic
    /// (the worker resolves it and reports the node it used).
    #[serde(default)]
    pub host_node: Option<u32>,
    /// Layers whose routed experts are placed one by one (candle backend,
    /// phase 4c): the tier of every expert of the layer, by expert number.
    /// Only layers with a mixed placement are listed; for those, the layer's
    /// `ffn_*_exps` entries in `tensors` say where the layer's *resident*
    /// experts are (RAM), and this says which of them are not. A layer that
    /// is not listed has all its experts where `tensors` puts its stacks.
    /// Absent in plans saved before this field existed, which load as
    /// before.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub expert_tiers: BTreeMap<u32, Vec<Tier>>,
}

impl Plan {
    /// The bytes of one part of the model per tier: all on its tensor's tier,
    /// except the routed experts of a layer in [`Plan::expert_tiers`], whose
    /// bytes are split by expert. The shares add up to `p.bytes` (a remainder
    /// that does not divide by the expert count stays with the tensor's tier).
    pub fn part_bytes(&self, p: &aie_anatomy::Part) -> Vec<(Tier, u64)> {
        let Some(&tensor) = self.tensors.get(&p.name) else {
            return Vec::new();
        };
        let per_expert = match (p.subsystem, p.layer) {
            (Subsystem::RoutedExperts, Some(l)) => self.expert_tiers.get(&l),
            _ => None,
        };
        let Some(tiers) = per_expert.filter(|t| !t.is_empty()) else {
            return vec![(tensor, p.bytes)];
        };
        let each = p.bytes / tiers.len() as u64;
        let mut out: BTreeMap<Tier, u64> = BTreeMap::new();
        for t in tiers {
            *out.entry(*t).or_insert(0) += each;
        }
        *out.entry(tensor).or_insert(0) += p.bytes - each * tiers.len() as u64;
        out.into_iter().collect()
    }

    /// Bytes per tier, from an anatomy's tensor sizes.
    pub fn bytes_by_tier(&self, a: &aie_anatomy::Anatomy) -> BTreeMap<Tier, u64> {
        let mut m = BTreeMap::new();
        for p in &a.parts {
            for (t, b) in self.part_bytes(p) {
                *m.entry(t).or_insert(0) += b;
            }
        }
        m
    }

    /// Bytes of one subsystem per tier.
    pub fn subsystem_by_tier(&self, a: &aie_anatomy::Anatomy, s: Subsystem) -> BTreeMap<Tier, u64> {
        let mut m = BTreeMap::new();
        for p in a.parts_of(s) {
            for (t, b) in self.part_bytes(p) {
                *m.entry(t).or_insert(0) += b;
            }
        }
        m
    }

    /// Number of layers homed on each tier.
    pub fn layer_counts(&self) -> BTreeMap<Tier, u32> {
        let mut m = BTreeMap::new();
        for t in &self.layer_home {
            *m.entry(*t).or_insert(0) += 1;
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saved_intents_without_host_node_still_load() {
        let mut v = serde_json::to_value(Intent::all_on(Tier::Ram, 4096)).unwrap();
        v.as_object_mut().unwrap().remove("host_node");
        let i: Intent = serde_json::from_value(v).unwrap();
        assert_eq!(i.host_node, None);
        let mut i = Intent::all_on(Tier::Ram, 4096);
        i.host_node = Some(1);
        let back: Intent = serde_json::from_str(&serde_json::to_string(&i).unwrap()).unwrap();
        assert_eq!(back.host_node, Some(1));
    }
}

#[cfg(test)]
mod backend_tests {
    use super::*;

    #[test]
    fn plans_without_expert_tiers_load_and_save_unchanged() {
        let plan = Plan {
            layer_home: vec![Tier::Ram],
            tensors: [("a".to_string(), Tier::Ram)].into(),
            n_ctx: 8,
            expert_cache_bytes: 0,
            expert_ram_cache_bytes: 0,
            allow_repack: false,
            host_node: None,
            expert_tiers: BTreeMap::new(),
        };
        let text = serde_json::to_string(&plan).unwrap();
        assert!(!text.contains("expert_tiers"));
        let back: Plan = serde_json::from_str(&text).unwrap();
        assert_eq!(back, plan);
        let mut split = plan.clone();
        split
            .expert_tiers
            .insert(3, vec![Tier::Ram, Tier::Disk, Tier::Disk]);
        let text = serde_json::to_string(&split).unwrap();
        assert!(
            text.contains(r#""expert_tiers":{"3":["Ram","Disk","Disk"]}"#),
            "{text}"
        );
        assert_eq!(serde_json::from_str::<Plan>(&text).unwrap(), split);
    }

    #[test]
    fn saved_intents_and_plans_without_expert_ram_cache_load_as_zero() {
        let mut i = Intent::all_on(Tier::Ram, 512);
        i.expert_ram_cache_bytes = 7;
        let mut v = serde_json::to_value(&i).unwrap();
        assert_eq!(v["expert_ram_cache_bytes"], 7);
        v.as_object_mut().unwrap().remove("expert_ram_cache_bytes");
        let old: Intent = serde_json::from_value(v).unwrap();
        assert_eq!(old.expert_ram_cache_bytes, 0);
        // the GPU budget of llama.cpp is a separate field
        i.expert_cache_bytes = 9;
        let back: Intent = serde_json::from_str(&serde_json::to_string(&i).unwrap()).unwrap();
        assert_eq!(
            (back.expert_cache_bytes, back.expert_ram_cache_bytes),
            (9, 7)
        );
    }

    #[test]
    fn old_intents_load_as_auto_and_auto_is_not_written() {
        let i = Intent::all_on(Tier::Ram, 512);
        assert_eq!(i.backend, Backend::Auto);
        let text = serde_json::to_string(&i).unwrap();
        assert!(!text.contains("backend"));
        let back: Intent = serde_json::from_str(&text).unwrap();
        assert_eq!(back, i);
    }

    #[test]
    fn every_backend_round_trips() {
        for (backend, written) in [
            (Backend::Auto, None),
            (Backend::Llama, Some("llama")),
            (Backend::Candle, Some("candle")),
        ] {
            let mut i = Intent::all_on(Tier::Ram, 512);
            i.backend = backend;
            let v = serde_json::to_value(&i).unwrap();
            assert_eq!(v.get("backend").and_then(|b| b.as_str()), written);
            let back: Intent = serde_json::from_value(v).unwrap();
            assert_eq!(back, i);
        }
        // "auto" written out is read too
        let mut v = serde_json::to_value(Intent::all_on(Tier::Ram, 512)).unwrap();
        v["backend"] = "auto".into();
        let i: Intent = serde_json::from_value(v).unwrap();
        assert_eq!(i.backend, Backend::Auto);
    }

    #[test]
    fn resolving_settles_auto_and_keeps_a_choice() {
        let i = Intent::all_on(Tier::Ram, 512);
        assert_eq!(i.clone().resolved(Engine::Candle).backend, Backend::Candle);
        let llama = i.resolved(Engine::Llama);
        assert_eq!(llama.backend, Backend::Llama);
        assert_eq!(llama.resolved(Engine::Candle).backend, Backend::Llama);
    }
}

#[cfg(test)]
mod copies_tests {
    use super::*;

    #[test]
    fn copies_are_checked_against_the_gpus_the_placement_uses() {
        let one = Copies::default();
        assert!(one.is_one() && one.count() == 1 && one.check(2).is_ok());
        let per_gpu = Copies {
            count: 2,
            gpus: vec![vec![0], vec![1]],
        };
        assert!(per_gpu.check(1).is_ok());
        assert_eq!(per_gpu.gpus_of(1), Some(&[1][..]));
        // the placement uses two GPUs, but each copy has one
        assert!(per_gpu.check(2).is_err());
        // more GPU lists than copies
        let too_many = Copies {
            count: 1,
            gpus: vec![vec![0], vec![1]],
        };
        assert!(too_many.check(1).is_err());
        let twice = Copies {
            count: 1,
            gpus: vec![vec![0, 0]],
        };
        assert!(twice.check(1).is_err());
        // without GPU lists every copy sees all GPUs
        let shared = Copies {
            count: 2,
            gpus: vec![],
        };
        assert_eq!(shared.gpus_of(0), None);
        assert!(shared.check(2).is_ok());
        let limit = |count| {
            Copies {
                count,
                gpus: vec![],
            }
            .check(0)
        };
        assert!(limit(MAX_COPIES).is_ok());
        assert!(limit(MAX_COPIES + 1).is_err());
    }

    #[test]
    fn an_intent_without_copies_reads_and_writes_as_before() {
        let i = Intent::all_on(Tier::Ram, 512);
        let text = serde_json::to_string(&i).unwrap();
        assert!(!text.contains("copies"));
        let back: Intent = serde_json::from_str(&text).unwrap();
        assert_eq!(back.copies.count(), 1);
    }
}
