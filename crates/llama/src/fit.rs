//! Automatic placement: llama.cpp's own fit (`common_fit_params`, the code
//! behind `--fit`), through the C++ shim. Its result is ordinary llama.cpp
//! settings, which `aie_plan::llama::resolve` turns into a plan to show and
//! verify like any other (features.md: auto-place is llama.cpp's choice).

use crate::model::gpu_device;
use crate::{Error, init, sys};
use aie_plan::llama::{BufDest, Override, Settings};
use std::ffi::{CStr, CString};
use std::path::Path;

unsafe extern "C" {
    fn aie_fit(
        model_path: *const libc::c_char,
        mparams: *mut sys::llama_model_params,
        cparams: *mut sys::llama_context_params,
        tensor_split: *mut f32,
        overrides: *mut sys::llama_model_tensor_buft_override,
        margins: *mut usize,
        n_ctx_min: u32,
    ) -> i32;
    fn aie_measure(
        model_path: *const libc::c_char,
        mparams: *const sys::llama_model_params,
        cparams: *const sys::llama_context_params,
        rows: *mut MemRow,
        max_rows: i32,
    ) -> i32;
    fn aie_ctx_breakdown(ctx: *const sys::llama_context, rows: *mut MemRow, max_rows: i32) -> i32;
}

// Must match `aie_mem_row` in shim/fit.cpp, which asserts the same size.
const _: () = assert!(std::mem::size_of::<MemRow>() == 176);

#[repr(C)]
#[derive(Clone, Copy)]
struct MemRow {
    name: [libc::c_char; 128],
    kind: i32,
    total: u64,
    free: u64,
    model: u64,
    context: u64,
    compute: u64,
}

/// One row of llama.cpp's dry-run memory breakdown.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Measured {
    /// Device name (`CUDA0`), `Host`, or a buffer type name.
    pub name: String,
    /// "device", "host" or "buffer_type".
    pub kind: String,
    /// Device memory (0 unless a device).
    pub total: u64,
    pub free: u64,
    /// Weights, KV cache/state, and compute scratch llama.cpp would allocate here.
    pub model: u64,
    pub context: u64,
    pub compute: u64,
    /// The figure is a guess, or is only allocated once used: what the device
    /// holds of it now isn't known.
    #[serde(default)]
    pub context_estimated: bool,
    #[serde(default)]
    pub compute_estimated: bool,
    /// The bytes of [`need`](Self::need) that may never be needed: a check
    /// only warns about them.
    #[serde(default)]
    pub soft: u64,
}

impl Measured {
    pub fn need(&self) -> u64 {
        self.model + self.context + self.compute
    }
}

/// llama.cpp's dry run (`no_alloc`): what each device would hold with these
/// load options and context, without allocating anything. The authoritative
/// check before applying a plan (architecture.md: memory estimation).
pub fn measure(
    path: &Path,
    load: &crate::LoadOptions,
    ctx: &crate::ContextParams,
) -> Result<Vec<Measured>, Error> {
    let c_path = crate::model::c_path(path).map_err(|e| Error::Fit(e.to_string()))?;
    let params = crate::model::ModelParams::new(load)?;
    let cp = ctx.raw();
    let mut rows = vec![
        MemRow {
            name: [0; 128],
            kind: 0,
            total: 0,
            free: 0,
            model: 0,
            context: 0,
            compute: 0
        };
        64
    ];
    // The dry run swaps the global logger: nothing else may run llama.cpp meanwhile.
    let _log = crate::log_write();
    // SAFETY: `c_path` is a NUL-terminated string and `params.mp`/`cp` live locals (whose
    // pointer fields point at vectors owned by `params`) that outlive the call; `rows` has
    // `rows.len()` writable entries and the shim writes at most that many. LLAMA_LOG is held
    // for writing, so no other llama.cpp call logs while the dry run swaps the logger.
    let n = unsafe {
        aie_measure(
            c_path.as_ptr(),
            &params.mp,
            &cp,
            rows.as_mut_ptr(),
            rows.len() as i32,
        )
    };
    if n < 0 {
        return Err(Error::Fit(format!(
            "llama.cpp's dry run failed: {}",
            crate::log::tail(6)
        )));
    }
    Ok(convert(&rows[..n as usize]))
}

fn convert(rows: &[MemRow]) -> Vec<Measured> {
    rows.iter()
        .map(|r| Measured {
            // SAFETY: The shim fills `name` with snprintf into the fixed 128-byte array, so it
            // is always NUL-terminated within bounds.
            name: unsafe { CStr::from_ptr(r.name.as_ptr()) }
                .to_string_lossy()
                .into_owned(),
            kind: match r.kind {
                0 => "device",
                1 => "host",
                _ => "buffer_type",
            }
            .into(),
            total: r.total,
            free: r.free,
            model: r.model,
            context: r.context,
            compute: r.compute,
            context_estimated: false,
            compute_estimated: false,
            soft: 0,
        })
        .collect()
}

/// What a live context really allocated, per device and on the host: the
/// same rows as [`measure`], but read from the allocated buffers.
///
/// # Safety
///
/// `ctx` must be a live llama_context for the duration of the call.
pub(crate) unsafe fn breakdown(ctx: *const sys::llama_context) -> Vec<Measured> {
    let mut rows = vec![
        MemRow {
            name: [0; 128],
            kind: 0,
            total: 0,
            free: 0,
            model: 0,
            context: 0,
            compute: 0
        };
        64
    ];
    // SAFETY: `ctx` is live (this function's contract); `rows` has `rows.len()` writable
    // entries and the shim writes at most that many.
    let n = unsafe { aie_ctx_breakdown(ctx, rows.as_mut_ptr(), rows.len() as i32) };
    if n < 0 {
        return Vec::new();
    }
    convert(&rows[..n as usize])
}

/// What llama.cpp's fit chose.
#[derive(Clone, Debug, PartialEq)]
pub struct Fitted {
    pub settings: Settings,
}

/// Fit a model to the memory free right now on each GPU, leaving `margin`
/// bytes per device. `n_ctx` 0 lets the fit pick the context (down to
/// `n_ctx_min`). Host memory is treated as unlimited, as llama.cpp does.
pub fn fit(path: &Path, n_ctx: u32, n_ctx_min: u32, margin: u64) -> Result<Fitted, Error> {
    init();
    let c_path = CString::new(
        path.to_str()
            .ok_or_else(|| Error::Fit("path is not UTF-8".into()))?,
    )
    .map_err(|_| Error::Fit("path contains NUL".into()))?;
    // SAFETY: Returns a constant; no preconditions.
    let max_dev = unsafe { sys::llama_max_devices() };
    // SAFETY: Returns a constant; no preconditions.
    let max_tbo = unsafe { sys::llama_max_tensor_buft_overrides() };
    let mut split = vec![0f32; max_dev];
    let mut tbo = vec![
        sys::llama_model_tensor_buft_override {
            pattern: std::ptr::null(),
            buft: std::ptr::null_mut()
        };
        max_tbo
    ];
    let mut margins = vec![margin as usize; max_dev];
    // The fit writes `split` and reads `margins` by the real GPU count.
    crate::check_device_count()?;
    // SAFETY: Returns a struct by value; no pointers or preconditions.
    let mut mp = unsafe { sys::llama_model_default_params() };
    // SAFETY: Returns a struct by value; no pointers or preconditions.
    let mut cp = unsafe { sys::llama_context_default_params() };
    cp.n_ctx = n_ctx;

    // The fit swaps the global logger: nothing else may run llama.cpp meanwhile.
    let _log = crate::log_write();
    // SAFETY: `c_path` is NUL-terminated; `mp`, `cp` are live locals. `split` and `margins`
    // have max_dev entries and the GPU count was checked to be at most max_dev above, which
    // is what the fit indexes them by; `tbo` has max_tbo slots and the fit guards every write
    // with `itbo + 1 >= ntbo`. LLAMA_LOG is held for writing (the fit swaps the logger).
    let status = unsafe {
        aie_fit(
            c_path.as_ptr(),
            &mut mp,
            &mut cp,
            split.as_mut_ptr(),
            tbo.as_mut_ptr(),
            margins.as_mut_ptr(),
            n_ctx_min,
        )
    };
    match status {
        0 => {}
        1 => {
            return Err(Error::Fit(
                "llama.cpp found no placement that fits the free GPU memory".into(),
            ));
        }
        _ => {
            return Err(Error::Fit(format!(
                "llama.cpp's fit failed: {}",
                crate::log::tail(6)
            )));
        }
    }

    let gpus: Vec<sys::ggml_backend_buffer_type_t> = (0..)
        .map_while(gpu_device)
        // SAFETY: `d` comes from `gpu_device`, a device registered with ggml for the life of
        // the process.
        .map(|d| unsafe { sys::ggml_backend_dev_buffer_type(d) })
        .collect();
    // SAFETY: Returns a static buffer type; no preconditions.
    let cpu = unsafe { sys::ggml_backend_cpu_buffer_type() };
    let mut overrides = Vec::new();
    let tbo_ptr = if mp.tensor_buft_overrides.is_null() {
        tbo.as_ptr()
    } else {
        mp.tensor_buft_overrides
    };
    for i in 0..max_tbo {
        // SAFETY: `tbo_ptr` is either our `tbo` array (max_tbo entries) or the array the fit
        // pointed `mp.tensor_buft_overrides` at, which is that same array; `i < max_tbo`, and
        // the loop stops at the null terminator.
        let o = unsafe { *tbo_ptr.add(i) };
        if o.pattern.is_null() {
            break;
        }
        let dest = if o.buft == cpu {
            BufDest::Cpu
        } else if let Some(g) = gpus.iter().position(|b| *b == o.buft) {
            BufDest::Device(g as u32)
        } else {
            // SAFETY: `o.buft` is a buffer type the fit chose (non-null, registered for the
            // process); its name is a NUL-terminated static string.
            let name = unsafe { CStr::from_ptr(sys::ggml_backend_buft_name(o.buft)) }
                .to_string_lossy()
                .into_owned();
            return Err(Error::Fit(format!(
                "fit chose buffer type {name}, which placement can't express"
            )));
        };
        overrides.push(Override {
            // SAFETY: `o.pattern` is non-null (checked above) and points at a NUL-terminated
            // string in the fit's function-static storage, written once per layer and never
            // changed or freed afterwards (common/fit.cpp: `if (patterns[il].empty())`).
            pattern: unsafe { CStr::from_ptr(o.pattern) }
                .to_string_lossy()
                .into_owned(),
            dest,
        });
    }

    let split_src: &[f32] = if mp.tensor_split.is_null() {
        &split
    } else {
        // SAFETY: `mp.tensor_split` is non-null here and points at our `split` array (max_dev
        // floats), which the fit was given and which is still alive.
        unsafe { std::slice::from_raw_parts(mp.tensor_split, max_dev) }
    };
    let n_gpus = gpus.len();
    Ok(Fitted {
        settings: Settings {
            n_gpu_layers: mp.n_gpu_layers,
            tensor_split: split_src[..n_gpus].to_vec(),
            overrides,
            n_ctx: u64::from(cp.n_ctx),
            moe_cache_size: 0,
            use_mmap: true,
            op_offload: true,
            use_extra_bufts: false,
            no_host: false,
        },
    })
}
