//! Does a plan fit the machine?
//!
//! Weights, KV cache and expert cache are computed exactly from the anatomy.
//! The rest ([`Overheads`]) are estimates from the GPU spike, to be replaced by
//! llama.cpp's dry run (`no_alloc`) before a plan is applied (architecture.md).
//! The disk tier never counts against RAM: mapped pages can always be dropped.

use crate::{Plan, Tier};
use aie_anatomy::{Anatomy, Subsystem};
use std::fmt;

const MIB: u64 = 1 << 20;

/// Memory available on one device.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Capacity {
    pub name: String,
    pub total: u64,
    /// Free right now, before this model loads.
    pub free: u64,
}

/// The machine, as far as placement cares.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Machine {
    /// GPUs by index (`CUDA0` first).
    pub gpus: Vec<Capacity>,
    pub ram: Capacity,
}

/// Memory llama.cpp needs besides weights, KV cache and expert cache.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Overheads {
    /// CUDA context on each GPU the worker uses (280 MiB measured on a V100,
    /// plus a little margin).
    pub cuda_context: u64,
    /// Compute (scratch) buffer per GPU in use. Measured 80-360 MiB for a
    /// 512-token batch on Qwen3-30B-A3B.
    pub gpu_compute: u64,
    /// Extra scratch on GPU 0 when host weights are offloaded for big batches.
    /// Measured ~140 MiB.
    pub op_offload: u64,
    /// Host compute buffer.
    pub cpu_compute: u64,
    /// Bytes per KV-cache element (2 = f16, llama.cpp's default).
    pub kv_elem_bytes: u64,
}

impl Default for Overheads {
    fn default() -> Self {
        Overheads {
            cuda_context: 300 * MIB,
            gpu_compute: 512 * MIB,
            op_offload: 192 * MIB,
            cpu_compute: 256 * MIB,
            kv_elem_bytes: 2,
        }
    }
}

/// Starts every message that refuses a load for lack of memory.
pub const DOESNT_FIT: &str = "this placement doesn't fit";

/// Whether a load can be allowed on a device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Fits,
    /// The firm need fits, but not with the estimated part on top: allowed,
    /// with a warning.
    Tight,
    Refused,
}

/// Only the `firm` need (weights, KV cache and state, and the CUDA context
/// where `free` doesn't already lack it) can refuse a load: `estimated`
/// figures (candle's scratch overstates it, and a cache fills only with use)
/// would refuse models that run. `free` is `None` where it isn't known, which
/// never refuses.
pub fn verdict(firm: u64, estimated: u64, free: Option<u64>) -> Verdict {
    match free {
        Some(free) if firm > free => Verdict::Refused,
        Some(free) if firm.saturating_add(estimated) > free => Verdict::Tight,
        _ => Verdict::Fits,
    }
}

/// What a plan needs on one device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Need {
    pub weights: u64,
    pub kv_cache: u64,
    /// A hybrid model's recurrent state (one sequence), kept apart from the
    /// KV cache it would otherwise look like.
    #[serde(default)]
    pub recurrent_state: u64,
    pub expert_cache: u64,
    pub overhead: u64,
}

impl Need {
    pub fn total(&self) -> u64 {
        self.weights + self.kv_cache + self.recurrent_state + self.expert_cache + self.overhead
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DeviceFit {
    pub tier: Tier,
    pub name: String,
    pub need: Need,
    pub free: u64,
}

impl DeviceFit {
    pub fn fits(&self) -> bool {
        self.need.total() <= self.free
    }
}

/// Per-device needs. Devices the plan doesn't touch are left out.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Report {
    pub devices: Vec<DeviceFit>,
    /// Bytes on the disk tier (mapped, evictable; not counted against RAM).
    pub disk_bytes: u64,
}

impl Report {
    pub fn fits(&self) -> bool {
        self.devices.iter().all(DeviceFit::fits)
    }
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let m = |b: u64| b as f64 / MIB as f64;
        for d in &self.devices {
            let state = if d.need.recurrent_state > 0 {
                format!(", recurrent state {:.0}", m(d.need.recurrent_state))
            } else {
                String::new()
            };
            writeln!(
                f,
                "{:<8} {:>9.0} MiB needed of {:>9.0} free (weights {:.0}, KV {:.0}{state}, expert cache {:.0}, overhead {:.0}){}",
                d.name,
                m(d.need.total()),
                m(d.free),
                m(d.need.weights),
                m(d.need.kv_cache),
                m(d.need.expert_cache),
                m(d.need.overhead),
                if d.fits() { "" } else { "  DOES NOT FIT" }
            )?;
        }
        write!(
            f,
            "disk     {:>9.0} MiB mapped (may be dropped from RAM)",
            m(self.disk_bytes)
        )
    }
}

/// Work out what the plan needs on each device.
pub fn check(a: &Anatomy, plan: &Plan, machine: &Machine, o: &Overheads) -> Report {
    let n_gpus = machine.gpus.len();
    let mut gpu = vec![Need::default(); n_gpus];
    let mut gpu_used = vec![false; n_gpus];
    let mut ram = Need {
        overhead: o.cpu_compute,
        ..Need::default()
    };
    let mut disk = 0u64;

    let mut add = |tier: Tier, bytes: u64, f: fn(&mut Need) -> &mut u64| match tier {
        Tier::Gpu(i) => {
            if let Some(n) = gpu.get_mut(i as usize) {
                *f(n) += bytes;
                gpu_used[i as usize] = true;
            }
        }
        Tier::Ram => *f(&mut ram) += bytes,
        Tier::Disk => disk += bytes,
    };

    let mut host_weights = false;
    for p in &a.parts {
        let t = plan.tensors.get(&p.name).copied().unwrap_or(Tier::Disk);
        host_weights |= p.layer.is_some() && !matches!(t, Tier::Gpu(_));
        if plan.tensors.contains_key(&p.name) {
            // experts placed one by one count where each one is
            for (tier, bytes) in plan.part_bytes(p) {
                add(tier, bytes, |n| &mut n.weights);
            }
        } else {
            add(t, p.bytes, |n| &mut n.weights);
        }
    }

    // KV cache lives with each layer's home; a RAM-homed layer keeps it in
    // RAM. Only layers with attention K/V have one: a hybrid model's other
    // layers keep a small fixed-size recurrent state instead (one sequence).
    for (l, &home) in plan.layer_home.iter().enumerate() {
        let l = l as u32;
        add(home, a.kv_bytes(l, plan.n_ctx, o.kv_elem_bytes), |n| {
            &mut n.kv_cache
        });
        add(home, a.recurrent_bytes(l), |n| &mut n.recurrent_state);
    }

    // llama.cpp's expert cache (see `expert_cache_split`).
    for (i, bytes) in expert_cache_split(a, plan) {
        add(Tier::Gpu(i), bytes, |n| &mut n.expert_cache);
    }

    for (i, n) in gpu.iter_mut().enumerate() {
        if gpu_used[i] {
            n.overhead += o.cuda_context + o.gpu_compute;
        }
    }
    if host_weights && n_gpus > 0 {
        // the scheduler offloads big batches to the first GPU
        gpu[0].overhead += o.op_offload;
        if !gpu_used[0] {
            gpu[0].overhead += o.cuda_context;
            gpu_used[0] = true;
        }
    }

    let mut devices: Vec<DeviceFit> = (0..n_gpus)
        .filter(|&i| gpu_used[i])
        .map(|i| DeviceFit {
            tier: Tier::Gpu(i as u32),
            name: machine.gpus[i].name.clone(),
            need: gpu[i],
            free: machine.gpus[i].free,
        })
        .collect();
    devices.push(DeviceFit {
        tier: Tier::Ram,
        name: machine.ram.name.clone(),
        need: ram,
        free: machine.ram.free,
    });
    Report {
        devices,
        disk_bytes: disk,
    }
}

/// Where the expert cache goes: `(gpu, bytes)` for each GPU that holds layers.
/// llama.cpp only uses the cache if some layer has all its routed experts in
/// host memory, and divides it between the GPUs like the layers, so users
/// can't place it: it follows the layer split. Empty when it isn't in use.
pub fn expert_cache_split(a: &Anatomy, plan: &Plan) -> Vec<(u32, u64)> {
    if plan.expert_cache_bytes == 0 || !expert_cache_active(a, plan) {
        return Vec::new();
    }
    let homes: Vec<u32> = plan
        .layer_home
        .iter()
        .filter_map(|t| if let Tier::Gpu(i) = t { Some(*i) } else { None })
        .collect();
    let mut gpus = homes.clone();
    gpus.sort_unstable();
    gpus.dedup();
    gpus.into_iter()
        .map(|i| {
            let share = homes.iter().filter(|&&h| h == i).count() as u64;
            (i, plan.expert_cache_bytes * share / homes.len() as u64)
        })
        .collect()
}

/// Whether llama.cpp will enable the expert cache: some layer must have all of
/// its routed experts in host memory (RAM or the mapped file).
pub fn expert_cache_active(a: &Anatomy, plan: &Plan) -> bool {
    (0..a.layers).any(|l| {
        let mut parts = a
            .parts_of(Subsystem::RoutedExperts)
            .filter(|p| p.layer == Some(l))
            .peekable();
        parts.peek().is_some()
            && parts.all(|p| !matches!(plan.tensors.get(&p.name), Some(Tier::Gpu(_))))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_firm_need_refuses() {
        assert_eq!(verdict(10, 5, Some(15)), Verdict::Fits);
        assert_eq!(verdict(10, 6, Some(15)), Verdict::Tight);
        assert_eq!(verdict(16, 0, Some(15)), Verdict::Refused);
        assert_eq!(verdict(u64::MAX, u64::MAX, None), Verdict::Fits);
    }
}
