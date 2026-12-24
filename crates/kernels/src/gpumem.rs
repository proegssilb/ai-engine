//! What a GPU's memory is doing: the driver's free and total bytes, and the
//! numbers of the memory pool candle allocates from.
//!
//! candle allocates with `cuMemAllocAsync`, so a freed buffer goes back to
//! the device's memory pool, not necessarily to the driver. `reserved - used`
//! is what the pool holds and does not use; what is used on the GPU beyond
//! `reserved` is everything else (contexts, modules, CUDA graphs, other
//! processes).
// the pool counters are driver calls cudarc wraps as `unsafe` only
#![allow(unsafe_code)]

/// The counters of a device's current memory pool, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolStats {
    pub reserved: u64,
    pub reserved_high: u64,
    pub used: u64,
    pub used_high: u64,
    /// How much freed memory the pool may keep through a synchronization.
    pub release_threshold: u64,
}

/// One GPU's memory now.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuMemory {
    pub free: u64,
    pub total: u64,
    /// `None` on a GPU without memory pools.
    pub pool: Option<PoolStats>,
}

/// The memory of CUDA device `ordinal`; `None` without the `cuda` feature, or
/// when there is no such device. Makes no stream (a second stream would turn
/// on cudarc's cross-stream event waits).
pub fn gpu_memory(ordinal: usize) -> Option<GpuMemory> {
    #[cfg(feature = "cuda")]
    {
        use candle_core::cuda::cudarc::driver::{CudaContext, result, sys};
        let ctx = CudaContext::new(ordinal).ok()?;
        // binds the context to this thread, for the calls below too
        let (free, total) = ctx.mem_get_info().ok()?;
        let device = result::device::get(i32::try_from(ordinal).ok()?).ok()?;
        // SAFETY: `device` was returned by `device::get`.
        let pool = unsafe { result::device::get_mem_pool(device) }.ok();
        let pool = pool.and_then(|pool| {
            use sys::CUmemPool_attribute_enum as A;
            let read = |attr| {
                let mut value = 0u64;
                // SAFETY: `pool` is the device's own pool, which lives as
                // long as the device; every attribute read here is a
                // `cuuint64_t`, which `value` is.
                unsafe { result::mem_pool::get_attribute(pool, attr, (&raw mut value).cast()) }
                    .ok()
                    .map(|()| value)
            };
            Some(PoolStats {
                reserved: read(A::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)?,
                reserved_high: read(A::CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH)?,
                used: read(A::CU_MEMPOOL_ATTR_USED_MEM_CURRENT)?,
                used_high: read(A::CU_MEMPOOL_ATTR_USED_MEM_HIGH)?,
                release_threshold: read(A::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD)?,
            })
        });
        Some(GpuMemory {
            free: free as u64,
            total: total as u64,
            pool,
        })
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = ordinal;
        None
    }
}
