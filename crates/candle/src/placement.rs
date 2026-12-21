//! Where the model's tensors live: [`Place`], [`Placement`] and [`Devices`].
//!
//! Three small pieces, kept apart on purpose:
//!
//! - [`Place`] is a *name* for a device ("the CPU", "CUDA device 1"). It is
//!   cheap to copy, compare and use as a map key, and it exists even in a
//!   build without CUDA, so plans and memory accounting can talk about GPUs
//!   without owning one.
//! - [`Placement`] says which `Place` each tensor goes to, and which place
//!   each layer *runs* on (its home).
//! - [`Devices`] turns a `Place` into candle's `Device`, creating each device
//!   once. [`Devices::all_cpu`] is a stand-in that maps every place to the
//!   CPU, so tests can run code written for several devices (moving
//!   activations between layers, a table of rotations per device) with no GPU.

use candle_core::{Device, DeviceLocation, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::{Arc, Mutex};

/// A device a tensor can live on, by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Place {
    Cpu,
    /// CUDA device `n`, numbered as the daemon sees them.
    Cuda(usize),
}

impl Place {
    /// The place of a candle device; `None` for kinds this engine has no
    /// place for (Metal).
    pub fn of_device(device: &Device) -> Option<Place> {
        match device.location() {
            DeviceLocation::Cpu => Some(Place::Cpu),
            DeviceLocation::Cuda { gpu_id } => Some(Place::Cuda(gpu_id)),
            _ => None,
        }
    }
}

impl fmt::Display for Place {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Place::Cpu => f.write_str("CPU"),
            Place::Cuda(n) => write!(f, "CUDA{n}"),
        }
    }
}

/// A place for every tensor, and a home for every layer.
///
/// A layer's *home* is where its hidden state is computed and its KV cache
/// lives. Every weight of the layer must be on its home (the engine runs a
/// layer on one device), with one exception: the MoE router and experts may
/// be in RAM while the layer's home is a GPU (*hybrid* placement, like
/// llama.cpp's `-ot exps=CPU`); see [`Placement::experts_place`]. The
/// tensors outside the layers (embeddings, output norm and head) may be
/// anywhere: the hidden state is moved to them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement {
    /// The place of tensors by name. A name that is missing is looked up by
    /// its layer (`blk.7.…` goes to layer 7's home), else it is on `default`.
    pub by_tensor: BTreeMap<String, Place>,
    /// Where anything not listed goes.
    pub default: Place,
    /// The home of each layer; empty means every layer is on `default`.
    pub layer_home: Vec<Place>,
    /// Routed-expert stacks (`blk.N.ffn_{gate,up,down}_exps.weight`) that
    /// stay in the GGUF file and are read when a token selects them. Their
    /// [`Place`] is the CPU (where they are computed); no other tensor may be
    /// listed.
    pub on_disk: BTreeSet<String>,
    /// Per layer, the experts that stay in the GGUF file while the rest of
    /// that layer's experts are read into memory (phase 4c: some experts of
    /// a layer resident, the others cold). A layer is either here or has its
    /// stacks in [`Placement::on_disk`], not both. The ids must be below the
    /// model's expert count (checked when loading, which knows it). The
    /// experts run on the CPU, like streamed ones. An empty set is the same
    /// as no entry.
    pub cold_experts: BTreeMap<usize, BTreeSet<usize>>,
    /// Per layer, the experts that live on a GPU (phase 4e) while the rest of
    /// the layer's experts are in memory or cold: the place of each (a
    /// [`Place::Cuda`]). The layer's router and the stacks' own places stay
    /// on the CPU, where the MoE block runs; the GPU experts are copied into
    /// a compact stack on their device when loading and computed there. A
    /// layer may also list cold experts, which are not listed here too. An
    /// empty map is the same as no entry.
    pub gpu_experts: BTreeMap<usize, BTreeMap<usize, Place>>,
}

impl Placement {
    /// Everything on one place.
    pub fn single(place: Place) -> Placement {
        Placement {
            by_tensor: BTreeMap::new(),
            default: place,
            layer_home: Vec::new(),
            on_disk: BTreeSet::new(),
            cold_experts: BTreeMap::new(),
            gpu_experts: BTreeMap::new(),
        }
    }

    /// The experts of layer `il` that live on a GPU, with their places
    /// (`None` when the layer has none).
    pub fn gpu_experts_of(&self, il: usize) -> Option<&BTreeMap<usize, Place>> {
        self.gpu_experts.get(&il).filter(|m| !m.is_empty())
    }

    /// The experts of layer `il` that stay in the file when only some do
    /// (`None` when the layer has no per-expert split).
    pub fn cold_experts_of(&self, il: usize) -> Option<&BTreeSet<usize>> {
        self.cold_experts.get(&il).filter(|s| !s.is_empty())
    }

    /// Whether the tensor `name` stays on disk (see [`Placement::on_disk`]).
    pub fn is_disk(&self, name: &str) -> bool {
        self.on_disk.contains(name)
    }

    /// The home of layer `il`.
    pub fn home(&self, il: usize) -> Place {
        self.layer_home.get(il).copied().unwrap_or(self.default)
    }

    /// The place of the tensor called `name`.
    pub fn of(&self, name: &str) -> Place {
        if let Some(p) = self.by_tensor.get(name) {
            return *p;
        }
        match layer_of(name) {
            Some(il) => self.home(il),
            None => self.default,
        }
    }

    /// Where the MoE block of layer `il` runs: the place of its router and
    /// expert tensors. It is the layer's home, or the CPU when the home is a
    /// GPU (a *hybrid* layer; [`Placement::check`] allows nothing else).
    pub fn experts_place(&self, il: usize) -> Place {
        self.of(&format!("blk.{il}.ffn_gate_exps.weight"))
    }

    /// The one place everything is on, if there is just one. Only then can
    /// the upstream model code run, which knows a single device.
    pub fn single_place(&self) -> Option<Place> {
        let mut places = self
            .by_tensor
            .values()
            .chain(&self.layer_home)
            .chain(std::iter::once(&self.default));
        places.all(|p| *p == self.default).then_some(self.default)
    }

    /// Check the placement against a model of `n_layer` layers whose tensors
    /// are called `names`: one home per layer, and every tensor of a layer
    /// on its home.
    pub fn check<'a>(
        &self,
        names: impl IntoIterator<Item = &'a str>,
        n_layer: usize,
    ) -> std::result::Result<(), String> {
        self.check_with_mtp(names, n_layer, 0)
    }

    /// [`check`](Self::check) for a model with `n_mtp` multi-token-prediction
    /// blocks after its `n_layer` trunk layers. The plan crates number layers
    /// over every block, so a planned placement has homes for the MTP blocks
    /// too; they are accepted here and ignored (the engine does not load
    /// those blocks).
    pub fn check_with_mtp<'a>(
        &self,
        names: impl IntoIterator<Item = &'a str>,
        n_layer: usize,
        n_mtp: usize,
    ) -> std::result::Result<(), String> {
        let homes = self.layer_home.len();
        if homes != 0 && homes != n_layer && homes != n_layer + n_mtp {
            return Err(format!(
                "the placement has homes for {homes} layers but the model has {n_layer}{}",
                if n_mtp > 0 {
                    format!(" (and {n_mtp} MTP blocks)")
                } else {
                    String::new()
                }
            ));
        }
        let names: Vec<&str> = names.into_iter().collect();
        for name in &self.on_disk {
            let exps = is_moe_tensor(name) && name.contains("_exps.");
            if !exps {
                return Err(format!(
                    "tensor {name:?} is placed on disk: only the routed experts \
                     (ffn_*_exps) can be streamed from disk"
                ));
            }
            if self.of(name) != Place::Cpu {
                return Err(format!(
                    "tensor {name:?} is on disk but placed on {}: streamed experts run on the CPU",
                    self.of(name)
                ));
            }
            let il = layer_of(name).unwrap_or(0);
            for kind in ["gate", "up", "down"] {
                let other = format!("blk.{il}.ffn_{kind}_exps.weight");
                if names.contains(&other.as_str()) && !self.is_disk(&other) {
                    return Err(format!(
                        "tensor {name:?} is on disk but {other:?} is not: a layer's expert \
                         stacks must all be on disk or all in memory"
                    ));
                }
            }
        }
        for (il, cold) in self.cold_experts.iter().filter(|(_, s)| !s.is_empty()) {
            if *il >= n_layer {
                return Err(format!(
                    "experts of layer {il} are cold but the model has {n_layer} layers"
                ));
            }
            let first = format!("blk.{il}.ffn_gate_exps.weight");
            if !names.contains(&first.as_str()) {
                return Err(format!(
                    "experts of layer {il} are cold but the layer has no routed experts"
                ));
            }
            for kind in ["gate", "up", "down"] {
                let stack = format!("blk.{il}.ffn_{kind}_exps.weight");
                if self.is_disk(&stack) {
                    return Err(format!(
                        "layer {il} has its experts on disk and {} of them cold: a layer is \
                         split per expert or on disk whole, not both",
                        cold.len()
                    ));
                }
                if self.of(&stack) != Place::Cpu {
                    return Err(format!(
                        "layer {il} has cold experts but {stack:?} is placed on {}: experts \
                         split between memory and disk run on the CPU",
                        self.of(&stack)
                    ));
                }
            }
        }
        for (il, gpu) in self.gpu_experts.iter().filter(|(_, m)| !m.is_empty()) {
            if *il >= n_layer {
                return Err(format!(
                    "experts of layer {il} are on a GPU but the model has {n_layer} layers"
                ));
            }
            let first = format!("blk.{il}.ffn_gate_exps.weight");
            if !names.contains(&first.as_str()) {
                return Err(format!(
                    "experts of layer {il} are on a GPU but the layer has no routed experts"
                ));
            }
            if let Some((e, p)) = gpu.iter().find(|(_, p)| **p == Place::Cpu) {
                return Err(format!(
                    "expert {e} of layer {il} is a GPU expert placed on {p}"
                ));
            }
            if let Some(e) = self
                .cold_experts
                .get(il)
                .and_then(|cold| gpu.keys().find(|e| cold.contains(e)))
            {
                return Err(format!(
                    "expert {e} of layer {il} is both on a GPU and cold (on disk)"
                ));
            }
            for kind in ["gate", "up", "down"] {
                let stack = format!("blk.{il}.ffn_{kind}_exps.weight");
                if self.is_disk(&stack) {
                    return Err(format!(
                        "layer {il} has its experts on disk and {} of them on a GPU: a layer \
                         is split per expert or on disk whole, not both",
                        gpu.len()
                    ));
                }
                if self.of(&stack) != Place::Cpu {
                    return Err(format!(
                        "layer {il} has GPU experts but {stack:?} is placed on {}: the experts \
                         that are not on a GPU run on the CPU",
                        self.of(&stack)
                    ));
                }
            }
        }
        for name in names.iter().copied() {
            if let Some(il) = layer_of(name).filter(|il| *il < n_layer) {
                let (at, home) = (self.of(name), self.home(il));
                if is_moe_tensor(name) {
                    // The router and the experts of a layer move together,
                    // and may only leave a GPU home for RAM.
                    let first = self.experts_place(il);
                    if at != first {
                        return Err(format!(
                            "tensor {name:?} is placed on {at} but the other experts of layer \
                             {il} are on {first}: a layer's router and experts must share a place"
                        ));
                    }
                    if at != home && at != Place::Cpu {
                        return Err(format!(
                            "tensor {name:?} is placed on {at} but layer {il} runs on {home}: \
                             experts may only be away from their layer in RAM"
                        ));
                    }
                } else if at != home {
                    return Err(format!(
                        "tensor {name:?} is placed on {at} but layer {il} runs on {home}: \
                         a layer's tensors must all be on its home"
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Whether `name` is a MoE router or stacked-experts tensor of a layer.
fn is_moe_tensor(name: &str) -> bool {
    matches!(
        name.split_once('.').and_then(|(_, r)| r.split_once('.')),
        Some((
            _,
            "ffn_gate_inp.weight"
                | "ffn_gate_exps.weight"
                | "ffn_up_exps.weight"
                | "ffn_down_exps.weight"
        ))
    )
}

/// The layer number in `blk.<n>.…`.
fn layer_of(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

/// Candle devices by place, each created once and shared.
///
/// Cloning gives another handle to the same set of devices.
#[derive(Clone, Debug)]
pub struct Devices(Arc<Inner>);

#[derive(Debug)]
struct Inner {
    /// Every place is the CPU (see [`Devices::all_cpu`]).
    stand_in: bool,
    made: Mutex<BTreeMap<Place, Device>>,
}

impl Devices {
    /// The real devices: the CPU, and CUDA devices created when first asked
    /// for (which fails in a build without the `cuda` feature, or without
    /// that GPU).
    pub fn new() -> Devices {
        Devices(Arc::new(Inner {
            stand_in: false,
            made: Mutex::new(BTreeMap::new()),
        }))
    }

    /// A stand-in for tests: every place, `Cuda(n)` included, is the CPU
    /// device. A model "placed on two GPUs" then runs all of its multi-device
    /// code (a hidden state moved at layer boundaries, a rotation table per
    /// place, a KV cache per place) on the CPU, so CI can test it.
    pub fn all_cpu() -> Devices {
        Devices(Arc::new(Inner {
            stand_in: true,
            made: Mutex::new(BTreeMap::new()),
        }))
    }

    /// Use `device` for `place` instead of creating one (for a caller that
    /// already holds the device).
    pub fn insert(&self, place: Place, device: Device) {
        self.lock().insert(place, device);
    }

    /// The device of `place`.
    pub fn get(&self, place: Place) -> Result<Device> {
        if self.0.stand_in {
            return Ok(Device::Cpu);
        }
        let mut made = self.lock();
        if let Some(d) = made.get(&place) {
            return Ok(d.clone());
        }
        let d = match place {
            Place::Cpu => Device::Cpu,
            // without the `cuda` feature this is an error saying so
            Place::Cuda(n) => Device::new_cuda(n)?,
        };
        made.insert(place, d.clone());
        Ok(d)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<Place, Device>> {
        // a panic elsewhere can't leave the map half-written
        self.0.made.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl Default for Devices {
    fn default() -> Self {
        Devices::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensors_follow_their_name_then_their_layer_then_the_default() {
        let mut p = Placement::single(Place::Cpu);
        p.layer_home = vec![Place::Cpu, Place::Cuda(0), Place::Cuda(1)];
        p.by_tensor
            .insert("token_embd.weight".into(), Place::Cuda(1));
        assert_eq!(p.of("token_embd.weight"), Place::Cuda(1));
        assert_eq!(p.of("blk.1.attn_q.weight"), Place::Cuda(0));
        assert_eq!(p.of("blk.2.ffn_norm.weight"), Place::Cuda(1));
        assert_eq!(p.of("output_norm.weight"), Place::Cpu);
        assert_eq!(p.single_place(), None);
        assert_eq!(
            Placement::single(Place::Cuda(3)).single_place(),
            Some(Place::Cuda(3))
        );
        // a listed tensor away from the default makes it more than one place
        let mut q = Placement::single(Place::Cpu);
        q.by_tensor.insert("output.weight".into(), Place::Cuda(0));
        assert_eq!(q.single_place(), None);
    }

    #[test]
    fn a_layer_must_keep_its_tensors_together() {
        let mut p = Placement::single(Place::Cpu);
        p.layer_home = vec![Place::Cuda(0), Place::Cuda(1)];
        let names = [
            "blk.0.attn_q.weight",
            "blk.1.attn_q.weight",
            "output.weight",
        ];
        assert!(p.check(names, 2).is_ok());
        p.by_tensor
            .insert("blk.1.ffn_down.weight".into(), Place::Cpu);
        let e = p.check(["blk.1.ffn_down.weight"], 2).unwrap_err();
        assert!(e.contains("layer 1") && e.contains("CUDA1"), "{e}");
        // homes for the wrong number of layers
        assert!(p.check(names, 3).is_err());
    }

    #[test]
    fn experts_may_leave_a_gpu_home_for_ram_and_only_together() {
        let mut p = Placement::single(Place::Cpu);
        p.layer_home = vec![Place::Cuda(0), Place::Cuda(1)];
        let moe = [
            "blk.0.ffn_gate_inp.weight",
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight",
        ];
        for n in moe {
            p.by_tensor.insert(n.into(), Place::Cpu);
        }
        assert!(p.check(moe, 2).is_ok());
        assert_eq!(p.experts_place(0), Place::Cpu);
        // one stack left behind
        p.by_tensor
            .insert("blk.0.ffn_up_exps.weight".into(), Place::Cuda(0));
        let e = p.check(moe, 2).unwrap_err();
        assert!(e.contains("share a place"), "{e}");
        // all on another GPU
        for n in moe {
            p.by_tensor.insert(n.into(), Place::Cuda(1));
        }
        let e = p.check(moe, 2).unwrap_err();
        assert!(e.contains("only be away from their layer in RAM"), "{e}");
    }

    #[test]
    fn the_stand_in_maps_every_place_to_the_cpu() {
        let d = Devices::all_cpu();
        assert!(d.get(Place::Cuda(7)).unwrap().is_cpu());
        // the real table makes the CPU, and says why a GPU is missing
        let real = Devices::new();
        assert!(real.get(Place::Cpu).unwrap().is_cpu());
        #[cfg(not(feature = "cuda"))]
        assert!(real.get(Place::Cuda(0)).is_err());
    }
}

#[cfg(test)]
mod disk_tests {
    use super::*;

    #[test]
    fn only_whole_expert_stacks_can_be_on_disk() {
        let names = [
            "blk.0.attn_q.weight",
            "blk.0.ffn_gate_inp.weight",
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight",
        ];
        let mut p = Placement::single(Place::Cpu);
        for n in &names[2..] {
            p.on_disk.insert((*n).into());
        }
        assert!(p.check(names, 1).is_ok());
        // a stack left in memory
        p.on_disk.remove("blk.0.ffn_down_exps.weight");
        let e = p.check(names, 1).unwrap_err();
        assert!(e.contains("on disk or all in memory"), "{e}");
        // not an expert stack
        let mut q = Placement::single(Place::Cpu);
        q.on_disk.insert("blk.0.attn_q.weight".into());
        let e = q.check(names, 1).unwrap_err();
        assert!(e.contains("only the routed experts"), "{e}");
        q.on_disk.clear();
        q.on_disk.insert("blk.0.ffn_gate_inp.weight".into());
        assert!(q.check(names, 1).is_err());
    }
}
