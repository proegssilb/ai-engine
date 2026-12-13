//! A GGUF inference engine on candle, in safe Rust, running on the CPU.
//!
//! It implements [`aie_backend::Model`] and [`aie_backend::Session`] for
//! four architectures: `qwen3`, `qwen3moe`, `llama` and `gemma3`. The model
//! code is ours (candle supplies tensors and quantized matrix products), and
//! every choice of math follows llama.cpp's graph for the architecture, so
//! the same file gives the same text in both engines.
//!
//! ```no_run
//! # use aie_backend::{Model as _, Sampling, Session as _};
//! let model = aie_candle::Model::load(std::path::Path::new("model.gguf"), None)?;
//! let mut session = model.new_session(4096);
//! let prompt = model.tokenize("The capital of France is", true)?;
//! let out = session.generate(&prompt, 32, &Sampling::greedy(), &mut |_| true)?;
//! # Ok::<(), aie_backend::Error>(())
//! ```

#![forbid(unsafe_code)]

mod config;
mod kv;
mod ops;
mod sampler;
mod weights;

use aie_backend::{Error, Generation, Result, Sampling, Stop, Token};
use aie_tokenizer::Tokenizer;
use candle_core::Device;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

pub use config::{Arch, Config};
pub use sampler::Sampler;

/// The longest run of prompt tokens given to the model in one forward pass.
/// A longer prompt is cut into pieces of this size, which bounds the
/// attention scores held at once; the result is the same.
const PREFILL_CHUNK: usize = 512;

fn err(e: impl std::fmt::Display) -> Error {
    Error(e.to_string())
}

/// A loaded model: weights and vocabulary, shared by all sessions.
pub struct Model {
    weights: weights::Weights,
    tokenizer: Tokenizer,
    /// Our own thread pool when a thread count was asked for.
    pool: Option<rayon::ThreadPool>,
}

impl Model {
    /// Load a GGUF file onto the CPU. `threads` is how many threads the
    /// matrix products use; `None` leaves it to rayon (one per core).
    pub fn load(path: &Path, threads: Option<usize>) -> Result<Arc<Model>> {
        let header = aie_gguf::Gguf::open(path).map_err(err)?;
        let cfg = Config::from_gguf(&header).map_err(Error)?;
        let tokenizer = Tokenizer::from_gguf(&header)?;
        let weights = weights::Weights::load(path, &header, cfg, &Device::Cpu)
            .map_err(|e| Error(format!("{}: {e}", path.display())))?;
        if tokenizer.n_vocab() > weights.n_vocab() {
            return Err(Error(format!(
                "the vocabulary has {} tokens but the embedding matrix {} rows",
                tokenizer.n_vocab(),
                weights.n_vocab()
            )));
        }
        let pool = match threads {
            Some(n) => Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(n.max(1))
                    .build()
                    .map_err(err)?,
            ),
            None => None,
        };
        Ok(Arc::new(Model {
            weights,
            tokenizer,
            pool,
        }))
    }

    /// An empty session with room for `n_ctx` tokens.
    pub fn new_session(self: &Arc<Self>, n_ctx: u32) -> Session {
        Session {
            model: self.clone(),
            n_ctx,
            caches: Vec::new(),
            cached: Vec::new(),
        }
    }

    pub fn config(&self) -> &Config {
        &self.weights.cfg
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Whether `t` ends generation.
    pub fn is_eog(&self, t: Token) -> bool {
        self.tokenizer.is_eog(t)
    }

    /// Feed `tokens` to `session` after whatever it holds, and return the
    /// logits for the token after the last one (one value per vocabulary
    /// entry). For tests and tools; [`Session::generate`] is the normal way
    /// in. The tokens join the session's cache.
    pub fn forward_logits(&self, session: &mut Session, tokens: &[Token]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(Error("no tokens".into()));
        }
        if session.cached.len() + tokens.len() > session.n_ctx as usize {
            return Err(Error("the context is full".into()));
        }
        self.forward_chunks(session, tokens, true)?
            .ok_or_else(|| Error("no logits".into()))
    }

    /// Run `f` on our thread pool, if we have one.
    fn run<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        match &self.pool {
            Some(pool) => pool.install(f),
            None => f(),
        }
    }

    /// Run `tokens` through the model in pieces of [`PREFILL_CHUNK`], adding
    /// them to the session's cache. Logits come back for the last one when
    /// asked. If anything fails, the session is cleared: what its cache
    /// holds is no longer known.
    fn forward_chunks(
        &self,
        session: &mut Session,
        tokens: &[Token],
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let mut ids = Vec::with_capacity(tokens.len());
        for &t in tokens {
            match u32::try_from(t) {
                Ok(id) if (id as usize) < self.tokenizer.n_vocab() => ids.push(id),
                _ => return Err(Error(format!("token {t} is outside the vocabulary"))),
            }
        }
        let mut logits = None;
        let max_len = session.n_ctx as usize;
        for (i, chunk) in ids.chunks(PREFILL_CHUNK).enumerate() {
            let last = (i + 1) * PREFILL_CHUNK >= ids.len();
            let caches = &mut session.caches;
            let r = self.run(|| {
                self.weights
                    .forward(caches, chunk, max_len, want_logits && last)
            });
            match r {
                Ok(l) => logits = l.or(logits),
                Err(e) => {
                    session.keep(0);
                    return Err(err(e));
                }
            }
            let from = i * PREFILL_CHUNK;
            session
                .cached
                .extend_from_slice(&tokens[from..from + chunk.len()]);
        }
        // The embedding matrix may have padding rows past the vocabulary
        // (llama.cpp sizes the logits to the vocabulary): drop their logits.
        Ok(logits.map(|mut l: Vec<f32>| {
            l.truncate(self.tokenizer.n_vocab());
            l
        }))
    }
}

impl aie_backend::Model for Model {
    fn tokenize(&self, text: &str, special: bool) -> Result<Vec<Token>> {
        self.tokenizer.tokenize(text, special)
    }

    fn piece(&self, token: Token, special: bool) -> Vec<u8> {
        self.tokenizer.piece(token, special)
    }
}

/// One conversation's KV cache and generation state.
pub struct Session {
    model: Arc<Model>,
    n_ctx: u32,
    /// One cache per layer; empty until the first forward pass.
    caches: Vec<kv::LayerCache>,
    /// The tokens whose keys and values are in `caches`, in order from
    /// position 0: the next prompt that starts the same reuses them.
    cached: Vec<Token>,
}

impl Session {
    /// How many tokens are in the cache.
    pub fn cached_len(&self) -> usize {
        self.cached.len()
    }

    /// Keep the first `n` cached tokens and drop the rest.
    fn keep(&mut self, n: usize) {
        self.cached.truncate(n);
        for c in &mut self.caches {
            c.truncate(n);
        }
    }
}

impl aie_backend::Session for Session {
    fn n_ctx(&self) -> u32 {
        self.n_ctx
    }

    fn clear(&mut self) {
        self.keep(0);
    }

    fn generate(
        &mut self,
        prompt: &[Token],
        max_tokens: usize,
        sampling: &Sampling,
        on_token: &mut dyn FnMut(Token) -> bool,
    ) -> Result<Generation> {
        let n_ctx = self.n_ctx as usize;
        if prompt.is_empty() {
            return Err(Error("empty prompt".into()));
        }
        if prompt.len() >= n_ctx {
            return Err(Error(format!(
                "prompt is {} tokens, context is {n_ctx}",
                prompt.len()
            )));
        }
        // The longest start the prompt shares with the cache is kept; at
        // least the last prompt token is run again, for its logits.
        let reused = self
            .cached
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count()
            .min(prompt.len() - 1);
        self.keep(reused);

        let model = self.model.clone();
        let mut sampler = Sampler::new(sampling);
        let t0 = Instant::now();
        let mut logits = model
            .forward_chunks(self, &prompt[reused..], true)?
            .ok_or_else(|| Error("no logits".into()))?;
        let prefill = t0.elapsed();

        let t1 = Instant::now();
        let mut out = Vec::new();
        let mut stop = Stop::Length;
        let mut pos = prompt.len();
        while out.len() < max_tokens {
            let t = sampler.sample(&logits);
            if model.is_eog(t) {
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
            if pos + 1 >= n_ctx {
                stop = Stop::ContextFull;
                break;
            }
            logits = model
                .forward_chunks(self, &[t], true)?
                .ok_or_else(|| Error("no logits".into()))?;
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
