//! What each loaded model copy really holds, measured from outside its
//! process: GPU memory as NVML (nvidia-smi's source) counts it for the
//! worker's pid, host memory as the kernel counts it in `/proc/<pid>/status`.
//! The worker's own rows only say what the bytes are for, and stand in
//! ("estimated") where nothing can be measured.

use crate::workers::Worker;
use aie_worker::Measured;
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

pub const MEASURED: &str = "measured";
pub const ESTIMATED: &str = "estimated";

/// One GPU as NVML sees it, as plain data so the logic needs no GPU.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuReading {
    /// Normalised (see [`bus_id`]).
    pub bus_id: String,
    pub total: u64,
    /// As nvidia-smi shows it: the driver's reserved memory isn't in it.
    pub used: u64,
    pub free: u64,
    /// Bytes per process; `None` where NVML can't tell.
    pub procs: BTreeMap<u32, Option<u64>>,
}

/// NVML writes `00000000:C1:00.0`, ggml `0000:c1:00.0`.
pub fn bus_id(s: &str) -> String {
    let s = s.trim().to_ascii_lowercase();
    match s.split_once(':') {
        Some((domain, rest)) => match u32::from_str_radix(domain, 16) {
            Ok(d) => format!("{d:04x}:{rest}"),
            Err(_) => s,
        },
        None => s,
    }
}

/// How long a failed NVML init stands before it is tried again.
const RETRY: Duration = Duration::from_secs(10);

/// A value kept for good once made; a failure is only kept for [`RETRY`].
/// At boot the daemon can be up before the GPU driver is.
struct Retried<T> {
    ready: OnceLock<T>,
    failed: Mutex<Option<Instant>>,
}

impl<T> Retried<T> {
    const fn new() -> Self {
        Retried {
            ready: OnceLock::new(),
            failed: Mutex::new(None),
        }
    }

    fn get(&self, now: Instant, init: impl FnOnce() -> Option<T>) -> Option<&T> {
        if let Some(v) = self.ready.get() {
            return Some(v);
        }
        // held while trying, so only one caller tries
        let mut failed = self.failed.lock().unwrap();
        if let Some(v) = self.ready.get() {
            return Some(v);
        }
        if failed.is_some_and(|t| now.duration_since(t) < RETRY) {
            return None;
        }
        match init() {
            Some(v) => Some(self.ready.get_or_init(|| v)),
            None => {
                *failed = Some(now);
                None
            }
        }
    }
}

/// Every GPU's numbers, or `None` without NVML. Blocking.
pub fn read_gpus() -> Option<Vec<GpuReading>> {
    use nvml_wrapper::Nvml;
    use nvml_wrapper::enums::device::UsedGpuMemory;

    static NVML: Retried<Nvml> = Retried::new();
    let nvml = NVML.get(Instant::now(), || {
        // the crate's default name only exists with the dev packages
        Nvml::builder()
            .lib_path(OsStr::new("libnvidia-ml.so.1"))
            .init()
            .or_else(|_| Nvml::init())
            .ok()
    })?;
    let count = nvml.device_count().ok()?;
    let mut out = Vec::new();
    for i in 0..count {
        // a GPU that can't be read is left out: its models are estimated
        let Ok(d) = nvml.device_by_index(i) else {
            continue;
        };
        let (Ok(pci), Ok(mem)) = (d.pci_info(), d.memory_info()) else {
            continue;
        };
        let list = |l: Vec<nvml_wrapper::struct_wrappers::device::ProcessInfo>| {
            let mut by = BTreeMap::<u32, Option<u64>>::new();
            for p in l {
                let bytes = match p.used_gpu_memory {
                    UsedGpuMemory::Used(b) => Some(b),
                    UsedGpuMemory::Unavailable => None,
                };
                // several entries for a pid (MIG instances) add up
                by.entry(p.pid)
                    .and_modify(|v| *v = v.zip(bytes).map(|(a, b)| a + b))
                    .or_insert(bytes);
            }
            by
        };
        let mut procs = d.running_compute_processes().map(list).unwrap_or_default();
        for (pid, b) in d.running_graphics_processes().map(list).unwrap_or_default() {
            procs.entry(pid).or_insert(b);
        }
        out.push(GpuReading {
            bus_id: bus_id(&pci.bus_id),
            total: mem.total,
            used: mem.used,
            free: mem.free,
            procs,
        });
    }
    Some(out)
}

/// The memory lines of `/proc/<pid>/status`, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProcStatus {
    pub anon: u64,
    pub shmem: u64,
    pub hugetlb: u64,
    /// Mapped files: page cache the system can drop.
    pub file: u64,
    pub swap: u64,
}

impl ProcStatus {
    /// The process's own memory.
    pub fn own(&self) -> u64 {
        self.anon + self.shmem + self.hugetlb
    }
}

/// `None` without `RssAnon`, as for a process that has exited.
pub fn parse_proc_status(text: &str) -> Option<ProcStatus> {
    let mut s = ProcStatus::default();
    let mut anon = false;
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let key = it.next().unwrap_or("");
        let slot = match key {
            "RssAnon:" => &mut s.anon,
            "RssShmem:" => &mut s.shmem,
            "HugetlbPages:" => &mut s.hugetlb,
            "RssFile:" => &mut s.file,
            "VmSwap:" => &mut s.swap,
            _ => continue,
        };
        anon |= key == "RssAnon:";
        *slot = it.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0) * 1024;
    }
    anon.then_some(s)
}

/// [`parse_proc_status`] of `pid` under `root` (`/`; a fake tree in tests).
pub fn read_proc(root: &Path, pid: u32) -> Option<ProcStatus> {
    let path = root.join(format!("proc/{pid}/status"));
    parse_proc_status(&std::fs::read_to_string(path).ok()?)
}

/// What bytes are for. The rest of a total is `other`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Parts {
    pub weights: u64,
    pub context: u64,
    pub compute: u64,
}

impl Parts {
    pub fn sum(&self) -> u64 {
        self.weights + self.context + self.compute
    }

    /// No more than `bytes` in all, in this order: measured can be below what
    /// was reserved (Linux counts pages once touched).
    pub fn clamp(&self, bytes: u64) -> Parts {
        let weights = self.weights.min(bytes);
        let context = self.context.min(bytes - weights);
        let compute = self.compute.min(bytes - weights - context);
        Parts {
            weights,
            context,
            compute,
        }
    }
}

/// The host parts. The worker's host report names them; its host row can't
/// (llama.cpp's counts mapped files as weights, candle's hides the vision
/// weights under `compute`), so without a report the weights stay unnamed.
pub fn host_parts(rows: &[Measured], report: &Value) -> Parts {
    let n = |v: &Value| v.as_u64().unwrap_or(0);
    let tier: u64 = report["ram_tier_by_node"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(_, v)| n(v))
        .sum();
    let a = &report["allocated"];
    if a.is_object() {
        return Parts {
            weights: tier + n(&a["weights"]),
            context: n(&a["kv_cache"]),
            compute: n(&a["compute"]),
        };
    }
    let host = rows.iter().filter(|r| r.kind == "host");
    Parts {
        weights: tier,
        context: host.clone().map(|r| r.context).sum(),
        compute: host.map(|r| r.compute).sum(),
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DeviceUsage {
    pub name: String,
    pub bytes: u64,
    pub source: &'static str,
    pub weights: u64,
    pub context: u64,
    pub compute: u64,
    pub other: u64,
    /// Parts the engine can only guess at (`context`, `compute`): they are
    /// 0 here, and what the process holds of them is within `other`.
    pub in_other: Vec<&'static str>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct HostUsage {
    pub bytes: u64,
    pub source: &'static str,
    pub weights: u64,
    pub context: u64,
    pub compute: u64,
    pub other: u64,
    pub mapped_files: u64,
    pub swapped: u64,
}

/// One model copy's memory (the API's `usage` object).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Usage {
    pub gpu: u64,
    pub ram: u64,
    pub source: &'static str,
    pub devices: Vec<DeviceUsage>,
    pub host: HostUsage,
}

/// Daemon device name (`CUDA0`) to PCI bus id.
pub type PciMap = BTreeMap<String, String>;

/// The bus ids in `ai-engine probe`'s output.
pub fn pci_map(probe: &Value) -> PciMap {
    probe["devices"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|d| {
            Some((
                d["name"].as_str()?.to_string(),
                bus_id(d["pci_bus_id"].as_str()?),
            ))
        })
        .collect()
}

/// By bus id. NVML's order isn't CUDA's, so the index only counts when there
/// is no bus id and only one GPU it could be.
fn find_gpu(gpus: &[GpuReading], bus: Option<&str>) -> Option<usize> {
    match bus {
        Some(b) => gpus.iter().position(|g| g.bus_id == b),
        None => (gpus.len() == 1).then_some(0),
    }
}

fn device(name: String, bytes: u64, parts: Parts, source: &'static str) -> DeviceUsage {
    let p = parts.clamp(bytes);
    DeviceUsage {
        name,
        bytes,
        source,
        weights: p.weights,
        context: p.context,
        compute: p.compute,
        other: bytes - p.sum(),
        in_other: Vec::new(),
    }
}

/// A measured GPU. A guess (candle's scratch) isn't shown as if it were
/// measured: it would swallow the CUDA context and look exact.
fn measured(name: String, bytes: u64, mut parts: Parts, guessed: (bool, bool)) -> DeviceUsage {
    let mut in_other = Vec::new();
    if guessed.0 && parts.context > 0 {
        parts.context = 0;
        in_other.push("context");
    }
    if guessed.1 && parts.compute > 0 {
        parts.compute = 0;
        in_other.push("compute");
    }
    DeviceUsage {
        in_other,
        ..device(name, bytes, parts, MEASURED)
    }
}

/// One copy's usage. `rows` are the worker's, with GPUs numbered as the
/// daemon numbers them; `ram` is [`host_parts`].
pub fn build(
    rows: &[Measured],
    ram: Parts,
    gpus: Option<&[GpuReading]>,
    pci: &PciMap,
    pid: Option<u32>,
    proc: Option<ProcStatus>,
) -> Usage {
    let mut by_name = BTreeMap::<&str, (Parts, (bool, bool))>::new();
    for r in rows.iter().filter(|r| r.kind == "device") {
        let (p, guessed) = by_name.entry(&r.name).or_default();
        guessed.0 |= r.context_estimated;
        guessed.1 |= r.compute_estimated;
        p.weights += r.model;
        p.context += r.context;
        p.compute += r.compute;
    }
    let cuda_context = aie_plan::fit::Overheads::default().cuda_context;
    let listed = |g: &GpuReading| pid.and_then(|p| g.procs.get(&p).copied());
    let mut devices = Vec::new();
    let mut matched = BTreeSet::new();
    let mut unmatched = false;
    for (name, (parts, guessed)) in by_name {
        let at = gpus.and_then(|g| find_gpu(g, pci.get(name).map(String::as_str)));
        match at {
            Some(i) => {
                matched.insert(i);
            }
            None => unmatched = true,
        }
        match at.and_then(|i| listed(&gpus?[i])) {
            Some(Some(bytes)) => devices.push(measured(name.into(), bytes, parts, guessed)),
            // not listed, and nothing to hold: really nothing
            None if parts.sum() == 0 => {}
            _ => devices.push(device(
                name.into(),
                parts.sum() + cuda_context,
                parts,
                ESTIMATED,
            )),
        }
    }
    // memory on a GPU the worker reports no row for (a bare CUDA context)
    for (i, g) in gpus.unwrap_or_default().iter().enumerate() {
        if matched.contains(&i) {
            continue;
        }
        let Some(bytes) = listed(g) else { continue };
        let name = match pci.iter().find(|(_, b)| **b == g.bus_id) {
            Some((n, _)) => n.clone(),
            // it may be one of the rows that found no GPU: don't count twice
            None if unmatched => continue,
            None => format!("GPU {}", g.bus_id),
        };
        let (bytes, source) = match bytes {
            Some(b) => (b, MEASURED),
            None => (cuda_context, ESTIMATED),
        };
        devices.push(device(name, bytes, Parts::default(), source));
    }
    let (bytes, source) = match proc {
        Some(p) => (p.own(), MEASURED),
        None => (ram.sum(), ESTIMATED),
    };
    let p = ram.clamp(bytes);
    let host = HostUsage {
        bytes,
        source,
        weights: p.weights,
        context: p.context,
        compute: p.compute,
        other: bytes - p.sum(),
        mapped_files: proc.map_or(0, |p| p.file),
        swapped: proc.map_or(0, |p| p.swap),
    };
    let estimated = source == ESTIMATED || devices.iter().any(|d| d.source == ESTIMATED);
    Usage {
        gpu: devices.iter().map(|d| d.bytes).sum(),
        ram: bytes,
        source: if estimated { ESTIMATED } else { MEASURED },
        devices,
        host,
    }
}

/// Put NVML's numbers on the probe's GPUs, and say where each GPU's are from.
pub fn overlay(probe: &mut Value, gpus: Option<&[GpuReading]>) {
    let Some(devices) = probe["devices"].as_array_mut() else {
        return;
    };
    let count = devices.iter().filter(|d| d["gpu"] == true).count();
    for d in devices.iter_mut().filter(|d| d["gpu"] == true) {
        let bus = d["pci_bus_id"].as_str().map(bus_id);
        let found = gpus.and_then(|g| {
            // without a bus id, one of several probed GPUs can't be told apart
            if bus.is_none() && count != 1 {
                return None;
            }
            find_gpu(g, bus.as_deref()).map(|i| &g[i])
        });
        match found {
            Some(g) => {
                d["total"] = json!(g.total);
                d["free"] = json!(g.free);
                d["used"] = json!(g.used);
                d["source"] = json!(MEASURED);
            }
            None => {
                let n = |k: &str| d[k].as_u64().unwrap_or(0);
                d["used"] = json!(n("total").saturating_sub(n("free")));
                d["source"] = json!(ESTIMATED);
            }
        }
    }
}

/// The probe's bus ids, kept for good once read: they don't change.
static PCI: OnceLock<PciMap> = OnceLock::new();

/// Read the bus ids, if NVML is there to use them and they aren't known yet.
/// A probe opens a CUDA context on every GPU, which could fail a load that is
/// under way: call this only while none can be.
pub(crate) async fn fill_pci(worker_exe: &Path) {
    if PCI.get().is_some()
        || tokio::task::spawn_blocking(read_gpus)
            .await
            .ok()
            .flatten()
            .is_none()
    {
        return;
    }
    let Ok(v) = crate::api::aie::probe(worker_exe).await else {
        return;
    };
    let map = pci_map(&v);
    if !map.is_empty() {
        let _ = PCI.set(map);
    }
}

struct Loaded {
    rows: Vec<Measured>,
    ram: Parts,
    pid: Option<u32>,
}

/// A worker's memory rows, with GPUs numbered as the daemon numbers them.
fn host_rows(w: &Worker) -> Vec<Measured> {
    let mut rows: Vec<Measured> = serde_json::from_str(&w.status.memory_json).unwrap_or_default();
    for r in rows.iter_mut().filter(|r| r.kind == "device") {
        r.name = w.host_device(&r.name);
    }
    rows
}

/// One line comparing what a model was predicted to hold with what it was
/// measured to, per device. `None` when nothing could be measured.
///
/// `ram` is the most the engine may use of host memory. The kernel counts a
/// page once it is touched, so a fresh model measures far below it (its KV
/// cache is still empty): said as such, not as a difference.
fn ready_line(name: &str, rows: &[Measured], ram: u64, u: &Usage) -> Option<String> {
    let cuda_context = aie_plan::fit::Overheads::default().cuda_context;
    let one = |device: &str, predicted: u64, measured: u64| {
        let (p, m) = (predicted >> 20, measured >> 20);
        format!(
            "{device} predicted {p} MiB, measured {m} MiB ({:+} MiB)",
            m as i64 - p as i64
        )
    };
    let mut parts = Vec::new();
    for d in u.devices.iter().filter(|d| d.source == MEASURED) {
        let mine = rows
            .iter()
            .filter(|r| r.kind == "device" && r.name == d.name);
        let predicted = mine.map(Measured::need).sum::<u64>() + cuda_context;
        parts.push(one(&d.name, predicted, d.bytes));
    }
    if u.host.source == MEASURED {
        parts.push(format!(
            "RAM up to {} MiB, {} MiB in use so far",
            ram >> 20,
            u.host.bytes >> 20
        ));
    }
    (!parts.is_empty()).then(|| format!("{name}: ready; memory: {}", parts.join("; ")))
}

/// Log how a model that just became ready compares with its prediction.
/// `own_rows`: the host row counts only the worker's own memory (candle and
/// speech; llama.cpp's has mapped files in it).
pub async fn log_ready(w: Arc<Worker>, own_rows: bool) {
    let rows = host_rows(&w);
    let ram = if own_rows {
        let host = rows.iter().filter(|r| r.kind == "host");
        host.map(Measured::need).sum()
    } else {
        let report = serde_json::from_str(&w.status.host_json).unwrap_or(Value::Null);
        host_parts(&rows, &report).sum()
    };
    let (usage, _) = measure(std::slice::from_ref(&w)).await;
    if let Some(line) = usage
        .first()
        .and_then(|u| ready_line(&w.name, &rows, ram, u))
    {
        eprintln!("{line}");
    }
}

/// Measure every worker given: each one's usage, in order, and the GPUs as
/// read for it. Starts no probe (see [`fill_pci`]): until the bus ids are
/// known, several GPUs can't be told apart and are estimated.
pub async fn measure(workers: &[Arc<Worker>]) -> (Vec<Usage>, Option<Vec<GpuReading>>) {
    let mut loaded = Vec::new();
    for w in workers {
        let rows = host_rows(w);
        let report = serde_json::from_str(&w.status.host_json).unwrap_or(Value::Null);
        loaded.push(Loaded {
            ram: host_parts(&rows, &report),
            rows,
            pid: w.pid().await,
        });
    }
    let gpus = tokio::task::spawn_blocking(read_gpus).await.ok().flatten();
    let pci = PCI.get().cloned().unwrap_or_default();
    let usage = loaded
        .into_iter()
        .map(|l| {
            let proc = l.pid.and_then(|p| read_proc(Path::new("/"), p));
            build(&l.rows, l.ram, gpus.as_deref(), &pci, l.pid, proc)
        })
        .collect();
    (usage, gpus)
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: u64 = 1 << 30;

    fn row(name: &str, model: u64, context: u64, compute: u64) -> Measured {
        Measured {
            name: name.into(),
            kind: "device".into(),
            total: 16 * G,
            free: 0,
            model,
            context,
            compute,
            context_estimated: false,
            compute_estimated: false,
            soft: 0,
        }
    }

    fn gpu(bus: &str, procs: &[(u32, Option<u64>)]) -> GpuReading {
        GpuReading {
            bus_id: bus_id(bus),
            total: 16 * G,
            used: G,
            free: 15 * G,
            procs: procs.iter().copied().collect(),
        }
    }

    /// CUDA0 is at c1, CUDA1 at 3b; NVML lists them the other way round.
    fn pci() -> PciMap {
        pci_map(&json!({ "devices": [
            { "name": "CUDA0", "pci_bus_id": "0000:c1:00.0" },
            { "name": "CUDA1", "pci_bus_id": "0000:3b:00.0" },
            { "name": "CPU", "pci_bus_id": null },
        ]}))
    }

    fn ram_status(own: u64) -> Option<ProcStatus> {
        Some(ProcStatus {
            anon: own,
            file: 7,
            swap: 3,
            ..Default::default()
        })
    }

    fn adds_up(u: &Usage) {
        for d in &u.devices {
            assert_eq!(d.weights + d.context + d.compute + d.other, d.bytes);
        }
        let h = &u.host;
        assert_eq!(h.weights + h.context + h.compute + h.other, h.bytes);
        assert_eq!(
            (h.bytes, u.gpu),
            (u.ram, u.devices.iter().map(|d| d.bytes).sum())
        );
    }

    #[test]
    fn a_failed_init_is_tried_again_later_and_success_is_kept() {
        let cell = Retried::<u32>::new();
        let t = Instant::now();
        assert_eq!(cell.get(t, || None), None);
        // too soon: not even tried
        assert_eq!(cell.get(t + RETRY / 2, || unreachable!()), None);
        assert_eq!(cell.get(t + RETRY, || Some(1)), Some(&1));
        assert_eq!(cell.get(t + RETRY * 2, || unreachable!()), Some(&1));
    }

    #[test]
    fn bus_ids_are_written_one_way() {
        assert_eq!(bus_id("00000000:C1:00.0"), "0000:c1:00.0");
        assert_eq!(bus_id("0000:c1:00.0"), "0000:c1:00.0");
    }

    #[test]
    fn gpus_are_matched_by_bus_id_not_order() {
        let gpus = [
            gpu("00000000:3B:00.0", &[(5, Some(2 * G))]),
            gpu("00000000:C1:00.0", &[(5, Some(4 * G))]),
        ];
        let rows = [row("CUDA0", 3 * G, 0, 0), row("CUDA1", G, 0, 0)];
        let u = build(
            &rows,
            Parts::default(),
            Some(&gpus),
            &pci(),
            Some(5),
            ram_status(G),
        );
        let bytes: Vec<_> = u
            .devices
            .iter()
            .map(|d| (d.name.as_str(), d.bytes))
            .collect();
        assert_eq!(bytes, [("CUDA0", 4 * G), ("CUDA1", 2 * G)]);
        assert_eq!((u.gpu, u.ram, u.source), (6 * G, G, MEASURED));
        assert_eq!((u.host.mapped_files, u.host.swapped), (7, 3));
        adds_up(&u);
        // without bus ids two GPUs can't be told apart
        let u = build(
            &rows,
            Parts::default(),
            Some(&gpus),
            &PciMap::new(),
            Some(5),
            None,
        );
        assert!(u.devices.iter().all(|d| d.source == ESTIMATED), "{u:?}");
        assert_eq!(u.devices.len(), 2);
        // one GPU can
        let one = &gpus[1..];
        let u = build(
            &rows[..1],
            Parts::default(),
            Some(one),
            &PciMap::new(),
            Some(5),
            None,
        );
        assert_eq!((u.gpu, u.devices[0].source), (4 * G, MEASURED));
    }

    #[test]
    fn estimated_without_nvml_or_when_the_pid_is_not_listed() {
        let rows = [row("CUDA0", 3 * G, G, 5)];
        let context = aie_plan::fit::Overheads::default().cuda_context;
        let unlisted = [gpu("0000:c1:00.0", &[(9, Some(G))])];
        let cant_tell = [gpu("0000:c1:00.0", &[(5, None)])];
        let ram = Parts {
            weights: 10,
            context: 20,
            compute: 30,
        };
        for gpus in [None, Some(&unlisted[..]), Some(&cant_tell[..])] {
            let u = build(&rows, ram, gpus, &pci(), Some(5), None);
            assert_eq!(u.gpu, 4 * G + 5 + context);
            assert_eq!(u.devices[0].other, context);
            assert_eq!((u.ram, u.source, u.host.source), (60, ESTIMATED, ESTIMATED));
            adds_up(&u);
        }
        // no GPU rows and not listed: it holds no GPU memory, and that is measured
        let none = [row("CUDA0", 0, 0, 0)];
        let u = build(
            &none,
            ram,
            Some(&unlisted),
            &pci(),
            Some(5),
            ram_status(100),
        );
        assert_eq!((u.gpu, u.devices.len(), u.source), (0, 0, MEASURED));
    }

    #[test]
    fn parts_never_exceed_what_was_measured() {
        let ram = Parts {
            weights: 100,
            context: 50,
            compute: 50,
        };
        let gpus = [gpu("0000:c1:00.0", &[(5, Some(10))])];
        let u = build(
            &[row("CUDA0", 7, 7, 7)],
            ram,
            Some(&gpus),
            &pci(),
            Some(5),
            ram_status(120),
        );
        let d = &u.devices[0];
        assert_eq!((d.weights, d.context, d.compute, d.other), (7, 3, 0, 0));
        let h = &u.host;
        assert_eq!((h.weights, h.context, h.compute, h.other), (100, 20, 0, 0));
        adds_up(&u);
    }

    #[test]
    fn guessed_parts_are_not_shown_as_measured() {
        // Qwen3-0.6B on candle, 4096 context, in MiB: 594 of scratch was a guess
        let mut r = row("CUDA0", 446, 1792, 594);
        r.compute_estimated = true;
        let gpus = [gpu("0000:c1:00.0", &[(5, Some(2774))])];
        let go = |r: &Measured, gpus| {
            let rows = std::slice::from_ref(r);
            build(rows, Parts::default(), gpus, &pci(), Some(5), ram_status(1))
        };
        let u = go(&r, Some(&gpus[..]));
        let d = &u.devices[0];
        assert_eq!((d.weights, d.context, d.compute), (446, 1792, 0));
        assert_eq!((d.other, &d.in_other[..]), (536, &["compute"][..]));
        adds_up(&u);
        // an embedding model's KV pool isn't there until a request needs it
        r.context_estimated = true;
        let u = go(&r, Some(&gpus[..]));
        assert_eq!(u.devices[0].other, 2774 - 446);
        assert_eq!(u.devices[0].in_other, ["context", "compute"]);
        // with nothing measured, the guess is all there is
        let u = go(&r, None);
        assert_eq!(
            (u.devices[0].compute, u.devices[0].in_other.len()),
            (594, 0)
        );
    }

    #[test]
    fn a_gpu_without_a_row_is_still_reported() {
        let gpus = [
            gpu("0000:3b:00.0", &[(5, Some(300))]),
            gpu("0000:c1:00.0", &[]),
        ];
        let u = build(
            &[],
            Parts::default(),
            Some(&gpus),
            &pci(),
            Some(5),
            ram_status(1),
        );
        assert_eq!(u.gpu, 300);
        let d = &u.devices[0];
        assert_eq!(
            (d.name.as_str(), d.other, d.source),
            ("CUDA1", 300, MEASURED)
        );
    }

    #[test]
    fn two_copies_are_told_apart_by_pid() {
        let gpus = [gpu("0000:c1:00.0", &[(5, Some(100)), (6, Some(200))])];
        let rows = [row("CUDA0", 50, 0, 0)];
        let gpu_of = |pid| {
            build(
                &rows,
                Parts::default(),
                Some(&gpus),
                &pci(),
                Some(pid),
                None,
            )
            .gpu
        };
        assert_eq!((gpu_of(5), gpu_of(6)), (100, 200));
    }

    #[test]
    fn proc_status_is_parsed() {
        let text = "Name:\tx\nVmRSS:\t 99 kB\nRssAnon:\t 10 kB\nRssFile:\t 20 kB\nRssShmem:\t 3 kB\nHugetlbPages:\t 2048 kB\nVmSwap:\t 1 kB\n";
        let s = parse_proc_status(text).unwrap();
        assert_eq!(s.own(), (10 + 3 + 2048) * 1024);
        assert_eq!((s.file, s.swap), (20 * 1024, 1024));
        // a zombie has no memory lines
        assert_eq!(parse_proc_status("Name:\tx\nState:\tZ\n"), None);
    }

    #[test]
    fn reads_this_process() {
        let s = read_proc(Path::new("/"), std::process::id()).unwrap();
        assert!(s.anon > 0 && s.file > 0, "{s:?}");
    }

    #[test]
    fn host_parts_come_from_the_report() {
        let mut host = row("Host", 1000, 20, 30);
        host.kind = "host".into();
        let rows = [host];
        let p = host_parts(&rows, &Value::Null);
        assert_eq!((p.weights, p.context, p.compute), (0, 20, 30));
        let report = json!({ "ram_tier_by_node": { "0": 5, "1": 6 },
            "allocated": { "weights": 100, "kv_cache": 2, "compute": 3 } });
        let p = host_parts(&rows, &report);
        assert_eq!((p.weights, p.context, p.compute), (111, 2, 3));
    }

    #[test]
    fn the_ready_line_compares_what_was_measured() {
        const M: u64 = 1 << 20;
        let rows = [row("CUDA0", 1000 * M, 200 * M, 100 * M)];
        let gpus = [gpu("0000:c1:00.0", &[(5, Some(1500 * M))])];
        let ram = Parts {
            weights: 10 * M,
            ..Default::default()
        };
        let u = build(&rows, ram, Some(&gpus), &pci(), Some(5), ram_status(8 * M));
        assert_eq!(
            ready_line("m", &rows, 10 * M, &u).unwrap(),
            "m: ready; memory: CUDA0 predicted 1600 MiB, measured 1500 MiB (-100 MiB); \
             RAM up to 10 MiB, 8 MiB in use so far"
        );
        // nothing measured, nothing to compare
        let u = build(&rows, ram, None, &pci(), Some(5), None);
        assert_eq!(ready_line("m", &rows, 0, &u), None);
    }

    #[test]
    fn nvml_is_laid_over_the_probe() {
        let mut v = json!({ "devices": [
            { "name": "CUDA0", "gpu": true, "pci_bus_id": "0000:c1:00.0", "total": 1, "free": 1 },
            { "name": "CUDA1", "gpu": true, "pci_bus_id": "0000:3b:00.0", "total": 10, "free": 4 },
            { "name": "CPU", "gpu": false, "total": 9, "free": 9 },
        ]});
        overlay(&mut v, Some(&[gpu("00000000:C1:00.0", &[])]));
        let d = &v["devices"];
        assert_eq!(
            (
                &d[0]["total"],
                &d[0]["used"],
                &d[0]["free"],
                &d[0]["source"]
            ),
            (&json!(16 * G), &json!(G), &json!(15 * G), &json!(MEASURED))
        );
        assert_eq!(
            (&d[1]["used"], &d[1]["source"]),
            (&json!(6), &json!(ESTIMATED))
        );
        assert!(d[2].get("used").is_none());
    }
}
