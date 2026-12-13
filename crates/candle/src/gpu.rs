//! What this process can ask a GPU, without any unsafe code: how many there
//! are and how much memory each has.
//!
//! Both go through candle's own CUDA types, which re-export the safe half of
//! `cudarc` (the CUDA driver wrapper candle is built on). In a build without
//! the `cuda` feature there is no driver to ask, so there are no GPUs.
//!
//! Note that asking about a GPU makes candle open a CUDA context on it (a few
//! hundred MiB of GPU memory, which the process would need anyway to use it).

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

#[cfg(test)]
mod tests {
    #[test]
    #[cfg(not(feature = "cuda"))]
    fn there_are_no_gpus_without_cuda() {
        assert_eq!(super::device_count(), 0);
        assert_eq!(super::mem_info(0), None);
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
