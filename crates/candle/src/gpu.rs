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

#[cfg(feature = "cuda")]
use crate::owned_util::{GRAPHS_CAPTURED, GRAPHS_EVICTED, GRAPHS_LIVE};
use std::sync::OnceLock;
#[cfg(feature = "cuda")]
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

/// What a placement is chosen by, about one GPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gpu {
    /// As [`mem_info`] reports it, so with a context open on the GPU.
    pub free: u64,
    pub total: u64,
    /// As [`pci_address`] writes it.
    pub pci_address: Option<String>,
    /// [`aie_kernels::flash_attention_device`].
    pub flash_attention: bool,
}

/// [`mem_info`] and [`pci_address`] of CUDA device `ordinal` from one context,
/// released again before this returns: a GPU that a layout then leaves unused
/// keeps none of this process's memory.
pub fn probe(ordinal: usize) -> Option<Gpu> {
    #[cfg(feature = "cuda")]
    {
        let device = candle_core::Device::new_cuda(ordinal).ok()?;
        let stream = device.as_cuda_device().ok()?.cuda_stream();
        let ctx = stream.context();
        let (free, total) = ctx.mem_get_info().ok()?;
        Some(Gpu {
            free: free as u64,
            total: total as u64,
            pci_address: pci_of(ctx),
            flash_attention: aie_kernels::flash_attention_device(&device),
        })
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = ordinal;
        None
    }
}

#[cfg(feature = "cuda")]
fn pci_of(ctx: &candle_core::cuda_backend::cudarc::driver::CudaContext) -> Option<String> {
    use candle_core::cuda_backend::cudarc::driver::sys::CUdevice_attribute;
    let domain = ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID);
    let bus = ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PCI_BUS_ID);
    let device = ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID);
    Some(format_pci(domain.ok()?, bus.ok()?, device.ok()?))
}

/// The PCI address of CUDA device `ordinal`, as Linux names it in sysfs
/// (`0000:c1:00.0`); `None` without the `cuda` feature, or when there is no
/// such device. It opens a context on the GPU, like [`mem_info`] but with no
/// stream, so ask only about a GPU the model uses.
pub fn pci_address(ordinal: usize) -> Option<String> {
    #[cfg(feature = "cuda")]
    {
        use candle_core::cuda_backend::cudarc::driver::CudaContext;
        pci_of(&*CudaContext::new(ordinal).ok()?)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = ordinal;
        None
    }
}

/// CUDA reports no PCI function; a GPU's is 0.
#[cfg(any(feature = "cuda", test))]
fn format_pci(domain: i32, bus: i32, device: i32) -> String {
    format!("{domain:04x}:{bus:02x}:{device:02x}.0")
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

/// One line about GPU `ordinal`'s memory: the driver's free and total bytes,
/// and the owned decode path's CUDA graphs. `None` without the `cuda`
/// feature, or when there is no such device. Unlike [`mem_info`] it opens no
/// stream (a second one would turn on cudarc's cross-stream event waits), so
/// it is fine to call in a loop.
///
/// The counters of the memory pool candle allocates from (reserved, used) are
/// not here: cudarc has only `unsafe` calls for them.
pub fn memory_report(ordinal: usize) -> Option<String> {
    #[cfg(feature = "cuda")]
    {
        use candle_core::cuda_backend::cudarc::driver::CudaContext;
        let ctx = CudaContext::new(ordinal).ok()?;
        let (free, total) = ctx.mem_get_info().ok()?;
        let load = |c: &std::sync::atomic::AtomicU64| c.load(Ordering::Relaxed);
        let graphs = [
            load(&GRAPHS_LIVE),
            load(&GRAPHS_CAPTURED),
            load(&GRAPHS_EVICTED),
        ];
        Some(format_report(ordinal, free as u64, total as u64, graphs))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = ordinal;
        None
    }
}

#[cfg(any(feature = "cuda", test))]
fn format_report(ordinal: usize, free: u64, total: u64, graphs: [u64; 3]) -> String {
    let [live, captured, evicted] = graphs;
    format!(
        "GPU {ordinal}: {} MiB free of {}; graphs {live} kept, {captured} captured, {evicted} evicted",
        free >> 20,
        total >> 20,
    )
}

#[cfg(test)]
mod tests {
    #[test]
    fn pci_addresses_are_written_as_in_sysfs() {
        assert_eq!(super::format_pci(0, 0xc1, 0), "0000:c1:00.0");
        assert_eq!(super::format_pci(0x10000, 1, 31), "10000:01:1f.0");
    }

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
    fn the_report_line() {
        assert_eq!(
            super::format_report(0, 200 << 20, 1000 << 20, [3, 5, 2]),
            "GPU 0: 200 MiB free of 1000; graphs 3 kept, 5 captured, 2 evicted"
        );
    }

    /// Only where a GPU exists; with the feature but no GPU there is
    /// nothing to check.
    #[test]
    #[cfg(feature = "cuda")]
    fn a_gpu_reports_free_below_total() {
        for i in 0..super::device_count() {
            let (free, total) = super::mem_info(i).expect("device in range");
            assert!(0 < free && free <= total, "GPU {i}: {free} of {total}");
            let pci = super::pci_address(i).expect("device in range");
            let sysfs = std::path::Path::new("/sys/bus/pci/devices").join(&pci);
            assert!(sysfs.exists(), "GPU {i}: no {}", sysfs.display());
        }
    }
}
