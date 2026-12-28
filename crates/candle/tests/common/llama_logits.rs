//! llama.cpp's logits on the CPU, step by step. `aie_llama` only hands out
//! sampled tokens, so this calls llama.cpp through its bindings (test code
//! only). The settings it varies change the order llama.cpp sums in, not the
//! model, so runs that differ in them show how far llama.cpp is from itself.
#![allow(unsafe_code)]

use super::common::argmax;
use aie_backend::Token;
use aie_llama::sys;
use std::ffi::CString;
use std::path::Path;
use std::ptr::NonNull;

/// The context settings a run may vary.
#[derive(Clone, Copy)]
pub struct Settings {
    /// Tokens per decode call and per micro-batch.
    pub n_batch: u32,
    /// `false` turns flash attention off; `true` leaves it to llama.cpp.
    pub flash_attn: bool,
    /// Keys and values are cached in f32, not f16. (Flash attention casts
    /// them to f16 all the same, so this shows only with it off.)
    pub f32_cache: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            n_batch: 512,
            flash_attn: true,
            f32_cache: false,
        }
    }
}

/// A model loaded for the CPU, with or without weight repacking.
pub struct Llama(NonNull<sys::llama_model>);

impl Drop for Llama {
    fn drop(&mut self) {
        // SAFETY: the model `load` created, freed only here; its contexts
        // don't outlive `run`, which borrows it.
        unsafe { sys::llama_model_free(self.0.as_ptr()) }
    }
}

struct Context(NonNull<sys::llama_context>);

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: the context `run` created, freed only here.
        unsafe { sys::llama_free(self.0.as_ptr()) }
    }
}

impl Llama {
    pub fn load(path: &Path, repack: bool) -> Llama {
        aie_llama::init();
        let c = CString::new(path.to_str().expect("a UTF-8 path")).expect("no NUL in the path");
        // SAFETY: the parameters are returned by value and hold no pointers
        // we set; `c` is NUL-terminated and alive for the call.
        let model = unsafe {
            let mut mp = sys::llama_model_default_params();
            mp.n_gpu_layers = 0;
            mp.use_extra_bufts = repack;
            mp.load_mode = sys::llama_load_mode_LLAMA_LOAD_MODE_MMAP;
            sys::llama_model_load_from_file(c.as_ptr(), mp)
        };
        Llama(
            NonNull::new(model)
                .unwrap_or_else(|| panic!("llama.cpp can't load {}", path.display())),
        )
    }

    /// The tokens fed or generated, and the logits each was predicted from
    /// (`logits[i]` comes before `tokens[i]`), in a fresh context. With
    /// `forced`, those tokens are fed one at a time after the prompt;
    /// without, up to `n` are generated greedily, stopping before an end of
    /// text token.
    pub fn run(
        &self,
        settings: Settings,
        prompt: &[Token],
        forced: Option<&[Token]>,
        n: usize,
    ) -> (Vec<Token>, Vec<Vec<f32>>) {
        self.run_watched(settings, prompt, forced, n, None)
    }

    /// The last prompt token's row of the scaled embedding and of each
    /// layer's output (`l_out`), by llama.cpp's eval callback. The prompt
    /// is decoded in one batch, whatever `settings` say.
    #[allow(dead_code)] // not every test binary looks at layers
    pub fn layers(&self, settings: Settings, prompt: &[Token]) -> Vec<Vec<f32>> {
        let mut rows = Vec::new();
        let settings = Settings {
            n_batch: settings.n_batch.max(prompt.len() as u32),
            ..settings
        };
        self.run_watched(settings, prompt, Some(&[]), 0, Some(&mut rows));
        rows
    }

    fn run_watched(
        &self,
        settings: Settings,
        prompt: &[Token],
        forced: Option<&[Token]>,
        n: usize,
        watch: Option<&mut Vec<Vec<f32>>>,
    ) -> (Vec<Token>, Vec<Vec<f32>>) {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get() as i32);
        // SAFETY: the model is live (`&self`); the parameters are by value.
        let ctx = unsafe {
            let mut cp = sys::llama_context_default_params();
            cp.n_ctx = 1024.max(prompt.len() as u32 + 256);
            cp.n_batch = settings.n_batch;
            cp.n_ubatch = settings.n_batch;
            cp.n_threads = threads;
            cp.n_threads_batch = threads;
            cp.offload_kqv = false;
            cp.op_offload = false;
            if settings.f32_cache {
                cp.type_k = sys::ggml_type_GGML_TYPE_F32;
                cp.type_v = sys::ggml_type_GGML_TYPE_F32;
            }
            if !settings.flash_attn {
                cp.flash_attn_type = sys::llama_flash_attn_type_LLAMA_FLASH_ATTN_TYPE_DISABLED;
            }
            if let Some(rows) = watch {
                cp.cb_eval = Some(keep_last_row);
                cp.cb_eval_user_data = std::ptr::from_mut(rows).cast();
            }
            sys::llama_init_from_model(self.0.as_ptr(), cp)
        };
        let ctx = Context(NonNull::new(ctx).expect("llama.cpp context"));
        // SAFETY: the vocabulary belongs to the live model.
        let (vocab, n_vocab) = unsafe {
            let vocab = sys::llama_model_get_vocab(self.0.as_ptr());
            (vocab, sys::llama_vocab_n_tokens(vocab) as usize)
        };
        let decode = |tokens: &[Token]| -> Vec<f32> {
            let mut buf = tokens.to_vec();
            for chunk in buf.chunks_mut(settings.n_batch as usize) {
                // SAFETY: the context is live; the batch borrows `chunk`,
                // which outlives the decode and is at most n_batch long.
                let r = unsafe {
                    let batch = sys::llama_batch_get_one(chunk.as_mut_ptr(), chunk.len() as i32);
                    sys::llama_decode(ctx.0.as_ptr(), batch)
                };
                assert_eq!(r, 0, "llama_decode failed");
            }
            // SAFETY: the last decode asked for the last token's logits, and
            // they are `n_vocab` floats, valid until the next decode (copied
            // here).
            unsafe {
                let p = sys::llama_get_logits_ith(ctx.0.as_ptr(), -1);
                assert!(!p.is_null(), "llama.cpp gave no logits");
                std::slice::from_raw_parts(p, n_vocab).to_vec()
            }
        };

        let n = forced.map_or(n, <[Token]>::len);
        let (mut tokens, mut logits) = (Vec::new(), Vec::new());
        let mut next = decode(prompt);
        while tokens.len() < n {
            let t = match forced {
                Some(f) => f[tokens.len()],
                None => {
                    let t = argmax(&next) as Token;
                    // SAFETY: `vocab` belongs to the live model.
                    if unsafe { sys::llama_vocab_is_eog(vocab, t) } {
                        break;
                    }
                    t
                }
            };
            tokens.push(t);
            crate::common::assert_finite("llama.cpp's logits", &next);
            logits.push(next);
            if tokens.len() == n {
                break;
            }
            next = decode(&[t]);
        }
        (tokens, logits)
    }
}

/// How far `ours` is from `theirs`: the largest difference, and the RMS of
/// the differences, each relative to the same figure of `theirs`.
#[allow(dead_code)] // not every test binary looks at layers
pub fn relative(ours: &[f32], theirs: &[f32]) -> (f32, f32) {
    assert_eq!(ours.len(), theirs.len());
    let pairs = || ours.iter().zip(theirs).map(|(a, b)| (a - b, *b));
    let (max, top) = pairs().fold((0f32, 0f32), |(m, t), (d, b)| {
        (m.max(d.abs()), t.max(b.abs()))
    });
    let (diff, all) = pairs().fold((0f64, 0f64), |(d2, b2), (d, b)| {
        (d2 + f64::from(d * d), b2 + f64::from(b * b))
    });
    (max / top, (diff / all).sqrt() as f32)
}

/// ggml's eval callback: keeps the last column of the tensors `layers` wants.
///
/// # Safety
///
/// `t` is a live tensor of the graph, `rows` the `Vec` that `run_watched`
/// borrows for as long as its context lives.
unsafe extern "C-unwind" fn keep_last_row(
    t: *mut sys::ggml_tensor,
    ask: bool,
    rows: *mut std::ffi::c_void,
) -> bool {
    // SAFETY: as for this function; a tensor's name is NUL-terminated.
    let name = unsafe { std::ffi::CStr::from_ptr((*t).name.as_ptr()) }.to_bytes();
    let wanted = name == b"inp_scaled" || name.starts_with(b"l_out-");
    if ask || !wanted {
        return !ask || wanted;
    }
    // SAFETY: the tensor has been computed; its f32 rows are contiguous, and
    // the read is of its last one.
    unsafe {
        assert!((*t).type_ == sys::ggml_type_GGML_TYPE_F32);
        let mut row = vec![0f32; (*t).ne[0] as usize];
        let at = ((*t).ne[1] as usize - 1) * (*t).nb[1];
        sys::ggml_backend_tensor_get(t, row.as_mut_ptr().cast(), at, row.len() * 4);
        (*rows.cast::<Vec<Vec<f32>>>()).push(row);
    }
    true
}
