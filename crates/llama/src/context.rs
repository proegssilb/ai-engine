//! Inference contexts and generation.

use crate::model::Model;
use crate::{Error, Token, sys};
pub use aie_backend::{Generation, Sampling, Stop, Utf8Stream};
use std::ptr::NonNull;
use std::sync::Arc;
use std::time::Instant;

/// Context settings.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ContextParams {
    pub n_ctx: u32,
    /// Tokens per decode call (and per micro-batch).
    pub n_batch: u32,
    pub threads: i32,
    /// llama.cpp's GPU expert cache, bytes; 0 = off.
    pub moe_cache_bytes: u64,
    /// Let the scheduler run big batches of host weights on GPU 0 (D4: on by default).
    pub op_offload: bool,
    /// `None` = llama.cpp decides.
    pub flash_attn: Option<bool>,
    /// Requests the candle engine runs at once (continuous batching); 0 =
    /// one at a time, queued in the worker. llama.cpp ignores it.
    #[serde(default)]
    pub max_batch: usize,
    /// Token positions of KV cache the candle batcher shares between its
    /// requests; 0 = `n_ctx * max_batch`. llama.cpp ignores it.
    #[serde(default)]
    pub kv_tokens: u64,
}

impl Default for ContextParams {
    fn default() -> Self {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get() as i32)
            .unwrap_or(4);
        ContextParams {
            n_ctx: 4096,
            n_batch: 512,
            threads,
            moe_cache_bytes: 0,
            op_offload: true,
            flash_attn: None,
            max_batch: 0,
            kv_tokens: 0,
        }
    }
}

impl ContextParams {
    /// llama.cpp's context parameters (shared by contexts and the dry run).
    pub(crate) fn raw(&self) -> sys::llama_context_params {
        // SAFETY: Returns a struct by value; no pointers or preconditions.
        let mut cp = unsafe { sys::llama_context_default_params() };
        cp.n_ctx = self.n_ctx;
        cp.n_batch = self.n_batch;
        cp.n_ubatch = self.n_batch;
        cp.n_threads = self.threads;
        cp.n_threads_batch = self.threads;
        cp.moe_cache_size = self.moe_cache_bytes as usize;
        cp.op_offload = self.op_offload;
        cp.flash_attn_type = match self.flash_attn {
            Some(true) => sys::llama_flash_attn_type_LLAMA_FLASH_ATTN_TYPE_ENABLED,
            Some(false) => sys::llama_flash_attn_type_LLAMA_FLASH_ATTN_TYPE_DISABLED,
            None => sys::llama_flash_attn_type_LLAMA_FLASH_ATTN_TYPE_AUTO,
        };
        cp
    }
}

struct Sampler(NonNull<sys::llama_sampler>);

impl Sampler {
    // `s.banned` is ignored: only Gemma 4 requests set it, and this backend
    // doesn't run that model here.
    fn new(s: &Sampling) -> Sampler {
        // SAFETY: Each sampler is created by its llama.cpp init function and immediately handed
        // to the chain, which takes ownership; the chain pointer is checked non-null below and
        // freed once in Sampler's Drop.
        unsafe {
            let chain = sys::llama_sampler_chain_init(sys::llama_sampler_chain_default_params());
            if s.temperature <= 0.0 {
                sys::llama_sampler_chain_add(chain, sys::llama_sampler_init_greedy());
            } else {
                if s.top_k > 0 {
                    sys::llama_sampler_chain_add(chain, sys::llama_sampler_init_top_k(s.top_k));
                }
                if s.top_p < 1.0 {
                    sys::llama_sampler_chain_add(chain, sys::llama_sampler_init_top_p(s.top_p, 1));
                }
                if s.min_p > 0.0 {
                    sys::llama_sampler_chain_add(chain, sys::llama_sampler_init_min_p(s.min_p, 1));
                }
                sys::llama_sampler_chain_add(chain, sys::llama_sampler_init_temp(s.temperature));
                sys::llama_sampler_chain_add(chain, sys::llama_sampler_init_dist(s.seed));
            }
            Sampler(NonNull::new(chain).expect("sampler chain"))
        }
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        // SAFETY: `self.0` is the chain created in `Sampler::new`, owned by this value and
        // freed only here.
        unsafe { sys::llama_sampler_free(self.0.as_ptr()) }
    }
}

/// An inference context: KV cache and scratch for one conversation at a time.
pub struct Context {
    ptr: NonNull<sys::llama_context>,
    model: Arc<Model>,
    /// The tokens in the KV cache, in order from position 0 (#18): the next
    /// prompt that starts the same reuses them instead of decoding again.
    cached: Vec<Token>,
}

// A context may move between threads but isn't shared.
// SAFETY: A llama_context is used by one thread at a time (Context is Send but not Sync, and
// every call takes `&self`/`&mut self`); llama.cpp has no thread affinity for contexts. The
// model it uses is kept alive by the Arc<Model> field.
unsafe impl Send for Context {}

impl Context {
    pub fn new(model: Arc<Model>, p: ContextParams) -> Result<Context, Error> {
        // SAFETY: no callback.
        unsafe { Self::with_eval_callback(model, p, None) }
    }

    /// # Safety
    ///
    /// `cb`, if given, must be sound to call from ggml's scheduler with any
    /// tensor of the graph and a null user-data pointer, for as long as the
    /// context lives.
    pub(crate) unsafe fn with_eval_callback(
        model: Arc<Model>,
        p: ContextParams,
        cb: sys::ggml_backend_sched_eval_callback,
    ) -> Result<Context, Error> {
        let _log = crate::log_read();
        // SAFETY: `model.raw()` is a live model (held by the Arc we store in the Context, so it
        // outlives the context); `cp` is passed by value; `cb` is None or sound to call (this
        // function's contract).
        let ptr = unsafe {
            let mut cp = p.raw();
            cp.cb_eval = cb;
            sys::llama_init_from_model(model.raw(), cp)
        };
        let ptr = NonNull::new(ptr).ok_or_else(|| Error::Context(crate::log::tail(8)))?;
        Ok(Context {
            ptr,
            model,
            cached: Vec::new(),
        })
    }

    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }

    /// What this context really allocated, per device and on the host.
    pub fn memory_breakdown(&self) -> Vec<crate::fit::Measured> {
        let _log = crate::log_read();
        // SAFETY: `self.ptr` is the live context this value owns, kept alive by `&self`.
        unsafe { crate::fit::breakdown(self.ptr.as_ptr()) }
    }

    pub fn n_ctx(&self) -> u32 {
        // SAFETY: `self.ptr` is the llama_context this value owns, created non-null in `new`
        // and freed only in Drop.
        unsafe { sys::llama_n_ctx(self.ptr.as_ptr()) }
    }

    /// Forget the conversation (clear the KV cache).
    pub fn clear(&mut self) {
        let _log = crate::log_read();
        self.clear_holding_log();
    }

    /// [`Context::clear`] for callers that already hold the log lock for
    /// reading: a thread mustn't take it twice (a waiting writer would
    /// deadlock it).
    fn clear_holding_log(&mut self) {
        // SAFETY: `self.ptr` is the llama_context this value owns, created non-null in `new`
        // and freed only in Drop. The memory handle belongs to the context.
        unsafe { sys::llama_memory_clear(sys::llama_get_memory(self.ptr.as_ptr()), true) }
        self.cached.clear();
    }

    /// Keep the first `n` cached tokens and drop the rest. False (and the
    /// cache cleared) when the model's memory can't be cut there, e.g.
    /// recurrent state, or a sliding window that has already let go of the
    /// start.
    fn keep(&mut self, n: usize) -> bool {
        if n == 0 || n > self.cached.len() {
            self.clear();
            return n == 0;
        }
        let log = crate::log_read();
        // SAFETY: `self.ptr` is the llama_context this value owns, created non-null in `new`
        // and freed only in Drop. The memory handle belongs to the context. Both calls take
        // plain integers (sequence 0, positions from `n` on, which fits i32 as n <= n_ctx).
        let (cut, first) = unsafe {
            let mem = sys::llama_get_memory(self.ptr.as_ptr());
            let cut = sys::llama_memory_seq_rm(mem, 0, n as i32, -1);
            (cut, sys::llama_memory_seq_pos_min(mem, 0))
        };
        if !cut || first != 0 {
            self.clear_holding_log();
            return false;
        }
        drop(log);
        self.cached.truncate(n);
        true
    }

    /// Feed tokens, in batches of the context's batch size.
    pub fn decode(&mut self, tokens: &[Token]) -> Result<(), Error> {
        let _log = crate::log_read();
        // llama.cpp clamps n_batch to n_ctx and asserts each batch fits, so
        // chunk by its effective value, not the one we asked for.
        // SAFETY: `self.ptr` is the llama_context this value owns (freed only in Drop).
        let n_batch = unsafe { sys::llama_n_batch(self.ptr.as_ptr()) }.max(1);
        let mut buf = tokens.to_vec();
        for chunk in buf.chunks_mut(n_batch as usize) {
            // SAFETY: `self.ptr` is the llama_context this value owns, created non-null in
            // `new` and freed only in Drop. `chunk` is a live, mutable slice of `chunk.len()`
            // tokens (at most n_batch, so i32 can't overflow); llama_batch_get_one only borrows
            // it for the duration of llama_decode.
            let r = unsafe {
                sys::llama_decode(
                    self.ptr.as_ptr(),
                    sys::llama_batch_get_one(chunk.as_mut_ptr(), chunk.len() as i32),
                )
            };
            if r != 0 {
                // what's in the cache now isn't known: start over next time
                self.clear_holding_log();
                return Err(Error::Decode(match r {
                    1 => "no room in the KV cache (context full)".into(),
                    2 => "aborted".into(),
                    r => format!("llama_decode returned {r}: {}", crate::log::tail(4)),
                }));
            }
            self.cached.extend_from_slice(chunk);
        }
        Ok(())
    }

    /// Generate for `prompt`. The longest start it shares with what's in
    /// the cache is reused rather than decoded again (#18); the rest is a
    /// fresh conversation. `on_token` gets each token and returns false to
    /// stop.
    pub fn generate(
        &mut self,
        prompt: &[Token],
        max_tokens: usize,
        sampling: &Sampling,
        mut on_token: impl FnMut(Token) -> bool,
    ) -> Result<Generation, Error> {
        if prompt.is_empty() {
            return Err(Error::Decode("empty prompt".into()));
        }
        if prompt.len() >= self.n_ctx() as usize {
            return Err(Error::Decode(format!(
                "prompt is {} tokens, context is {}",
                prompt.len(),
                self.n_ctx()
            )));
        }
        // at least the last prompt token is decoded, for its logits
        let shared = self
            .cached
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count()
            .min(prompt.len() - 1);
        let reused = if self.keep(shared) { shared } else { 0 };
        let sampler = Sampler::new(sampling);
        let t0 = Instant::now();
        self.decode(&prompt[reused..])?;
        // After decode returns: it takes the same lock, and a thread mustn't
        // hold a read lock twice (a waiting writer would deadlock it).
        let _log = crate::log_read();
        // SAFETY: `self.ptr` is the llama_context this value owns, created non-null in `new`
        // and freed only in Drop.
        unsafe { sys::llama_synchronize(self.ptr.as_ptr()) };
        let prefill = t0.elapsed();

        let t1 = Instant::now();
        let mut out = Vec::new();
        let mut stop = Stop::Length;
        let mut pos = prompt.len();
        while out.len() < max_tokens {
            let mut t =
                // SAFETY: `self.ptr` is the llama_context this value owns, created non-null in
                // `new` and freed only in Drop. The sampler chain is live (owned by `sampler`),
                // and the prompt was decoded above, so the last position has logits (an empty
                // prompt is rejected at the top).
                unsafe { sys::llama_sampler_sample(sampler.0.as_ptr(), self.ptr.as_ptr(), -1) };
            if self.model.is_eog(t) {
                stop = Stop::EndOfText;
                break;
            }
            out.push(t);
            if !on_token(t) {
                stop = Stop::Caller;
                break;
            }
            if out.len() == max_tokens {
                break;
            }
            if pos + 1 >= self.n_ctx() as usize {
                stop = Stop::ContextFull;
                break;
            }
            // SAFETY: `self.ptr` is the llama_context this value owns, created non-null in
            // `new` and freed only in Drop. `t` is a local token that outlives the call; the
            // batch only borrows it.
            let r = unsafe {
                sys::llama_decode(self.ptr.as_ptr(), sys::llama_batch_get_one(&mut t, 1))
            };
            if r != 0 {
                self.clear_holding_log();
                return Err(Error::Decode(format!("llama_decode returned {r}")));
            }
            self.cached.push(t);
            pos += 1;
        }
        Ok(Generation {
            prompt_tokens: prompt.len(),
            reused_tokens: reused,
            tokens: out,
            stop,
            prefill,
            decode: t1.elapsed(),
        })
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        let _log = crate::log_read();
        // SAFETY: `self.ptr` is the llama_context this value owns, created non-null in `new`
        // and freed only in Drop. This is the only place it is freed; the Arc<Model> field is
        // dropped after, so the model outlives the context.
        unsafe { sys::llama_free(self.ptr.as_ptr()) }
    }
}
