//! What this process can ask a GPU, without any unsafe code: how many there
//! are and how much memory each has.
//!
//! Both go through candle's own CUDA types, which re-export the safe half of
//! `cudarc` (the CUDA driver wrapper candle is built on). In a build without
//! the `cuda` feature there is no driver to ask, so there are no GPUs.
//!
//! [`device_count`] only asks the driver. [`mem_info`] makes candle open a CUDA
//! device on that GPU (a context of a few hundred MiB, a stream and the
//! cuBLAS/cuRAND handles), dropped again when it returns; so call it once per
//! GPU a model uses (the worker does, at a dry run and at a load), not in a
//! loop over every visible GPU or per status request.

use crate::owned_util::{GRAPHS_CAPTURED, GRAPHS_EVICTED, GRAPHS_LIVE};
use std::sync::OnceLock;
use std::sync::atomic::Ordering;
use std::time::Duration;

/// Whether this build can run on a GPU (the `cuda` feature).
pub const BUILT_WITH_CUDA: bool = cfg!(feature = "cuda");

/// How many CUDA devices the driver reports; 0 without the `cuda` feature or
/// when the driver cannot be reached.
pub fn device_count() -> usize {
    #[cfg(feature = "cuda")]
    {
        use candle_core::cuda_backend::cudarc::driver::CudaContext;
        CudaContext::device_count().map_or(0, |n| usize::try_from(n).unwrap_or(0))
    }
    #[cfg(not(feature = "cuda"))]
    {
        0
    }
}

/// `(free, total)` bytes of memory on CUDA device `ordinal`, as the driver
/// reports them now; `None` without the `cuda` feature, or when there is no
/// such device.
pub fn mem_info(ordinal: usize) -> Option<(u64, u64)> {
    #[cfg(feature = "cuda")]
    {
        let device = candle_core::Device::new_cuda(ordinal).ok()?;
        // candle's device -> its stream -> the driver context the stream runs in
        let stream = device.as_cuda_device().ok()?.cuda_stream();
        let (free, total) = stream.context().mem_get_info().ok()?;
        Some((free as u64, total as u64))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = ordinal;
        None
    }
}

/// How often to log GPU memory: `AIE_GPU_MEM_LOG=<seconds>`; `None` when
/// unset, 0 or not a number.
pub fn memory_log_interval() -> Option<Duration> {
    static EVERY: OnceLock<Option<Duration>> = OnceLock::new();
    *EVERY.get_or_init(|| parse_interval(std::env::var("AIE_GPU_MEM_LOG").ok().as_deref()))
}

fn parse_interval(v: Option<&str>) -> Option<Duration> {
    v.and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&s| s > 0)
        .map(Duration::from_secs)
}

/// One line about GPU `ordinal`'s memory: the driver's numbers, the memory
/// pool's, and the owned decode path's graphs. `None` without such a GPU.
/// Unlike [`mem_info`] it opens no stream, so it is fine to call in a loop.
pub fn memory_report(ordinal: usize) -> Option<String> {
    let m = aie_kernels::gpu_memory(ordinal)?;
    let load = |c: &std::sync::atomic::AtomicU64| c.load(Ordering::Relaxed);
    let graphs = [
        load(&GRAPHS_LIVE),
        load(&GRAPHS_CAPTURED),
        load(&GRAPHS_EVICTED),
    ];
    Some(format_report(ordinal, &m, graphs))
}

fn format_report(ordinal: usize, m: &aie_kernels::GpuMemory, graphs: [u64; 3]) -> String {
    let mib = |b: u64| b >> 20;
    let used = m.total.saturating_sub(m.free);
    let pool = match m.pool {
        Some(p) => format!(
            "pool reserved {} (high {}), used {} (high {}), release threshold {}; outside the pool {}",
            mib(p.reserved),
            mib(p.reserved_high),
            mib(p.used),
            mib(p.used_high),
            mib(p.release_threshold),
            mib(used.saturating_sub(p.reserved)),
        ),
        None => "no memory pool".into(),
    };
    let [live, captured, evicted] = graphs;
    format!(
        "GPU {ordinal}, MiB: used {} of {}; {pool}; graphs {live} kept, {captured} captured, {evicted} evicted",
        mib(used),
        mib(m.total),
    )
}

#[cfg(test)]
mod tests {
    #[test]
    #[cfg(not(feature = "cuda"))]
    fn there_are_no_gpus_without_cuda() {
        assert_eq!(super::device_count(), 0);
        assert_eq!(super::mem_info(0), None);
    }

    #[test]
    fn the_log_interval_is_a_positive_number_of_seconds() {
        let secs = |s| Some(std::time::Duration::from_secs(s));
        assert_eq!(super::parse_interval(Some(" 30 ")), secs(30));
        assert_eq!(super::parse_interval(Some("0")), None);
        assert_eq!(super::parse_interval(Some("yes")), None);
        assert_eq!(super::parse_interval(None), None);
    }

    #[test]
    fn the_report_splits_pool_from_the_rest() {
        let pool = aie_kernels::PoolStats {
            reserved: 300 << 20,
            used: 100 << 20,
            ..Default::default()
        };
        let m = aie_kernels::GpuMemory {
            free: 200 << 20,
            total: 1000 << 20,
            pool: Some(pool),
        };
        let line = super::format_report(0, &m, [3, 5, 2]);
        assert!(line.contains("used 800 of 1000"), "{line}");
        assert!(line.contains("pool reserved 300"), "{line}");
        assert!(line.contains("outside the pool 500"), "{line}");
        assert!(line.contains("graphs 3 kept"), "{line}");
    }

    /// Only where a GPU exists; with the feature but no GPU there is
    /// nothing to check.
    #[test]
    #[cfg(feature = "cuda")]
    fn a_gpu_reports_free_below_total() {
        for i in 0..super::device_count() {
            let (free, total) = super::mem_info(i).expect("device in range");
            assert!(0 < free && free <= total, "GPU {i}: {free} of {total}");
        }
    }
}
