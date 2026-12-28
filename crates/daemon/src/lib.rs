//! The daemon: model store, worker lifecycle, and the HTTP APIs
//! (OpenAI-compatible under `/v1`, ollama-compatible under `/api`, and
//! placement under `/api/aie`). It never initialises CUDA itself: planning
//! against devices and llama.cpp's fit run in the workers.

#![forbid(unsafe_code)]

pub mod api;
pub mod apply;
pub mod config;
pub mod embeddings;
pub mod memory;
pub mod presets;
pub mod sampling;
pub mod speech;
pub mod stores;
pub mod usage;
pub mod workers;

pub use aie_sys::rfc3339;
pub use config::Config;
use embeddings::EmbeddingModel;

use aie_plan::Intent;
use aie_proto::worker::{
    EmbedInput, EmbedRequest, GenerateEvent, GenerateRequest, TokenizeRequest,
    generate_event::Event, generate_request::Input,
};
use aie_store::ModelRef;
use aie_worker::Placement;
use futures_util::{Stream, StreamExt};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Weak};
use std::time::Duration;
use workers::{Lease, LoadSpec, Manager, Worker};

/// Shared daemon state.
pub struct Daemon {
    pub cfg: Config,
    pub stores: stores::Stores,
    pub hub: aie_store::hf::Hub,
    pub workers: Arc<Manager>,
    /// Host memory over the last minute, for the machine view's RAM bar.
    pub memory: memory::Sampler,
    /// One pull at a time (the store serialises per blob).
    pub pulling: tokio::sync::Mutex<()>,
    /// A verify holds `pulling`.
    pub verifying: std::sync::atomic::AtomicBool,
    /// Each model's own sampling defaults.
    pub defaults: sampling::Cache,
    /// Which models are embedding models.
    pub embedders: embeddings::Cache,
    /// What audio uploads may take.
    pub audio: speech::Limits,
    /// The active preset and the switching between presets.
    pub presets: presets::Presets,
    /// For tasks that outlive the request that started them.
    me: Weak<Daemon>,
}

/// An API error: HTTP status, message, and a machine-readable code for the
/// errors clients act on (OpenAI's `error.code`).
#[derive(Debug)]
pub struct ApiError(pub u16, pub String, pub Option<&'static str>);

/// The code OpenAI (and llama-server, vLLM) give a prompt that doesn't fit
/// the context. Agent clients key on it to compact the conversation and retry.
pub const CONTEXT_LENGTH_EXCEEDED: &str = "context_length_exceeded";

impl ApiError {
    pub fn not_found(m: impl Into<String>) -> Self {
        ApiError(404, m.into(), None)
    }
    pub fn bad_request(m: impl Into<String>) -> Self {
        ApiError(400, m.into(), None)
    }
    pub fn conflict(m: impl Into<String>) -> Self {
        ApiError(409, m.into(), None)
    }
    pub fn internal(m: impl Into<String>) -> Self {
        ApiError(500, m.into(), None)
    }
    /// Why a model didn't load: 507 (Insufficient Storage) where it doesn't
    /// fit the memory there is, else 500.
    pub fn load(m: impl Into<String>) -> Self {
        let m = m.into();
        let code = if m.contains(aie_plan::fit::DOESNT_FIT) {
            507
        } else {
            500
        };
        ApiError(code, m, None)
    }
    pub fn context_length_exceeded(m: impl Into<String>) -> Self {
        ApiError(400, m.into(), Some(CONTEXT_LENGTH_EXCEEDED))
    }

    /// A worker's gRPC error. tonic answers `OutOfRange` for a message over
    /// its size limit; otherwise the worker does so for a prompt
    /// longer than the context, and `InvalidArgument` for a request it can't
    /// render or tokenize; both are the client's to fix. Anything else is
    /// the server's.
    pub fn from_worker(s: &tonic::Status) -> Self {
        let m = s.message().to_string();
        match s.code() {
            // tonic's wording, both ways: bytes, not the context's tokens
            tonic::Code::OutOfRange if m.contains("message length too large") => {
                ApiError(413, format!("request too large: {m}"), None)
            }
            tonic::Code::OutOfRange => ApiError::context_length_exceeded(m),
            tonic::Code::InvalidArgument => ApiError::bad_request(m),
            _ => ApiError::internal(m),
        }
    }
}

/// A model resolved against the store.
#[derive(Clone, Debug)]
pub struct Resolved {
    /// Canonical name, e.g. `hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0`, or the file path.
    pub name: String,
    pub path: PathBuf,
    pub manifest: Option<aie_store::Manifest>,
    /// The model's vision file, if it has one.
    pub vision: Option<PathBuf>,
    /// The folder of its audio codec, which makes a GGUF a speech model.
    pub codec: Option<PathBuf>,
}

/// How a request wants its inputs embedded.
pub struct EmbedOptions {
    pub n_ctx: Option<u32>,
    /// As [`GenOptions::keep_alive`].
    pub keep_alive: Option<Duration>,
}

/// The embeddings of a request's inputs.
pub struct Embedded {
    /// The model's canonical name.
    pub name: String,
    /// One per input, in the inputs' order, as the model pooled them: not
    /// normalized.
    pub vectors: Vec<Vec<f32>>,
    /// Tokens read, over all inputs.
    pub prompt_tokens: u64,
    /// How long it took to have the model loaded.
    pub load: Duration,
}

/// A generation that has begun.
pub struct Started {
    /// The model's canonical name.
    pub name: String,
    /// The prompt's length in tokens.
    pub prompt_tokens: u32,
}

/// How a request wants to generate.
pub struct GenOptions {
    /// The chat's recordings, base64 files in the order the request's
    /// `{"type": "audio"}` parts stand.
    pub audio: Vec<String>,
    /// What the request set; the rest comes from the model ([`sampling`]).
    pub sampling: sampling::Requested,
    pub max_tokens: u32,
    /// `None` = the model's stop list; `Some(vec![])` = no stop strings.
    pub stop: Option<Vec<String>>,
    pub n_ctx: Option<u32>,
    /// `None` = stay loaded; `Some(0)` = unload right after.
    pub keep_alive: Option<Duration>,
    /// The client's session: its requests go back to the copy of the model
    /// that holds its cache (#18).
    pub session: Option<String>,
    /// Structured output: the JSON Schema the answer must match, as JSON
    /// text, already checked.
    pub json_schema: Option<String>,
    /// The request's own cap on thinking tokens; without one, config.toml's
    /// `thinking_token_budget`. Chats only.
    pub thinking_budget: Option<u32>,
    /// The cap must be followed: refused where it can't be, not ignored.
    pub thinking_budget_required: bool,
}

impl Daemon {
    pub fn new(cfg: Config) -> Result<Arc<Daemon>, String> {
        let hub = aie_store::hf::Hub::public().map_err(|e| e.to_string())?;
        Daemon::with_hub(cfg, hub)
    }

    /// [`Daemon::new`] pulling from `hub`.
    fn with_hub(cfg: Config, hub: aie_store::hf::Hub) -> Result<Arc<Daemon>, String> {
        let stores = stores::Stores::open(&cfg.stores)?;
        std::fs::create_dir_all(cfg.home.join("placements")).map_err(|e| e.to_string())?;
        Ok(Arc::new_cyclic(|me| Daemon {
            me: me.clone(),
            presets: Default::default(),
            workers: Manager::new(cfg.clone()),
            memory: memory::Sampler::default(),
            cfg,
            stores,
            hub,
            pulling: tokio::sync::Mutex::new(()),
            verifying: Default::default(),
            defaults: Default::default(),
            embedders: Default::default(),
            audio: Default::default(),
        }))
    }

    /// Find a pulled model by the name a client used. A tagless `hf.co/o/r`
    /// picks the only pulled tag, or Q4_K_M among several.
    pub fn resolve(&self, name: &str) -> Result<Resolved, ApiError> {
        let r = ModelRef::parse(name).map_err(|e| ApiError::bad_request(e.to_string()))?;
        match r {
            ModelRef::Local(p) => {
                if !p.exists() {
                    return Err(ApiError::not_found(format!(
                        "{} doesn't exist",
                        p.display()
                    )));
                }
                Ok(Resolved {
                    name: p.display().to_string(),
                    // a model folder has no vision file of its own
                    vision: match p.is_dir() {
                        true => None,
                        false => aie_store::vision_beside(&p),
                    },
                    path: p,
                    manifest: None,
                    codec: None,
                })
            }
            r @ (ModelRef::Oci(_) | ModelRef::Added(_)) => {
                let m = self
                    .stores
                    .get(&r)
                    .map_err(|e| ApiError::internal(e.to_string()))?
                    .ok_or_else(|| {
                        ApiError::not_found(format!("model {name} not found; pull it first"))
                    })?;
                Ok(Resolved {
                    name: m.manifest.name.clone(),
                    path: m.path,
                    vision: m.vision,
                    codec: m.codec,
                    manifest: Some(m.manifest),
                })
            }
            ModelRef::Hf(h) => {
                let found = if h.tag.is_some() {
                    self.stores
                        .get(&ModelRef::Hf(h.clone()))
                        .map_err(|e| ApiError::internal(e.to_string()))?
                } else {
                    let all = self
                        .stores
                        .list()
                        .map_err(|e| ApiError::internal(e.to_string()))?;
                    let mut same: Vec<_> = all
                        .into_iter()
                        .filter(|m| matches!(&m.manifest.source, aie_store::Source::Hf { repo, .. } if repo.eq_ignore_ascii_case(&h.repo)))
                        .collect();
                    if same.len() > 1 {
                        let def = same.iter().position(|m| {
                            m.manifest.name.to_ascii_uppercase().ends_with(":Q4_K_M")
                        });
                        match def {
                            Some(i) => Some(same.swap_remove(i)),
                            None => {
                                let names: Vec<String> =
                                    same.iter().map(|m| m.manifest.name.clone()).collect();
                                return Err(ApiError::bad_request(format!(
                                    "{name} is ambiguous; pulled: {}",
                                    names.join(", ")
                                )));
                            }
                        }
                    } else {
                        same.pop()
                    }
                };
                let m = found.ok_or_else(|| {
                    ApiError::not_found(format!("model {name} not found; pull it first"))
                })?;
                Ok(Resolved {
                    name: m.manifest.name.clone(),
                    path: m.path,
                    vision: m.vision,
                    codec: m.codec,
                    manifest: Some(m.manifest),
                })
            }
        }
    }

    /// config.toml's `model_defaults` for a model. A tagless `hf.co/o/r`
    /// covers every quantization of that repo; any other name is the model a
    /// request would get by it. The closer name wins: the repo's settings
    /// first, then another spelling's, then the full name's.
    pub fn configured(&self, r: &Resolved) -> BTreeMap<String, Value> {
        let hf = |name: &str| match ModelRef::parse(name) {
            Ok(ModelRef::Hf(h)) => Some(h),
            _ => None,
        };
        let repo = hf(&r.name).map(|h| h.repo);
        let (mut wide, mut near) = (BTreeMap::new(), BTreeMap::new());
        for (name, settings) in &self.cfg.model_defaults {
            if *name == r.name {
                continue;
            }
            if let Some(h) = hf(name).filter(|h| h.tag.is_none()) {
                if repo
                    .as_ref()
                    .is_some_and(|r| r.eq_ignore_ascii_case(&h.repo))
                {
                    wide.extend(settings.clone());
                }
            } else if self.resolve(name).is_ok_and(|m| m.name == r.name) {
                near.extend(settings.clone());
            }
        }
        wide.extend(near);
        if let Some(exact) = self.cfg.model_defaults.get(&r.name) {
            wide.extend(exact.clone());
        }
        wide
    }

    /// What config.toml's `model_defaults` say about sharing time between
    /// prompts and replies.
    pub fn sharing(&self, r: &Resolved) -> workers::Sharing {
        sampling::sharing(&self.configured(r))
    }

    fn placement_path(&self, name: &str) -> PathBuf {
        let safe: String = name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '.' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        self.cfg
            .home
            .join("placements")
            .join(format!("{safe}.json"))
    }

    /// The saved placement intent for a model, if any.
    pub fn saved_intent(&self, name: &str) -> Result<Option<Intent>, ApiError> {
        let p = self.placement_path(name);
        if !p.exists() {
            return Ok(None);
        }
        let text = std::fs::read_to_string(&p).map_err(|e| ApiError::internal(e.to_string()))?;
        serde_json::from_str(&text)
            .map(Some)
            .map_err(|e| ApiError::internal(format!("{}: {e}", p.display())))
    }

    /// Save (or with `None`, forget) a model's placement intent. Applies at next load.
    pub fn save_intent(&self, name: &str, intent: Option<&Intent>) -> Result<(), ApiError> {
        let p = self.placement_path(name);
        match intent {
            Some(i) => std::fs::write(&p, serde_json::to_vec_pretty(i).unwrap())
                .map_err(|e| ApiError::internal(e.to_string())),
            None => match std::fs::remove_file(&p) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                    Err(ApiError::internal(e.to_string()))
                }
                _ => Ok(()),
            },
        }
    }

    /// A placement intent as this model would be loaded with it: an
    /// embedding model always runs on the candle backend (one that asks for
    /// llama.cpp is moved there), with no more
    /// context than it was trained for. What llama.cpp would accept there and
    /// candle refuses is moved: the embeddings off a GPU or the disk into
    /// RAM, and anything else on disk back with its layers (only routed
    /// experts are streamed from there).
    pub fn effective_intent(&self, path: &std::path::Path, mut intent: Intent) -> Intent {
        use aie_plan::Tier;
        let Some(model) = self.embedders.get(path) else {
            return intent;
        };
        if intent.backend == aie_plan::Backend::Llama {
            intent.backend = aie_plan::Backend::Candle;
        }
        if let Some(t) = model.n_ctx_train {
            intent.n_ctx = intent.n_ctx.min(t.into());
        }
        if matches!(intent.embeddings, Some(Tier::Gpu(_) | Tier::Disk)) {
            intent.embeddings = Some(Tier::Ram);
        }
        if intent.output == Some(Tier::Disk) {
            intent.output = None;
        }
        intent.subsystems.retain(|s, shares| {
            *s == aie_anatomy::Subsystem::RoutedExperts
                || shares.iter().all(|x| x.tier != Tier::Disk)
        });
        intent
    }

    /// Where a model loads with `intent`, or with none saved: wherever the
    /// worker decides (candle, or llama.cpp's own fit), and for an embedding
    /// model, everything in RAM.
    pub fn placement_for(
        &self,
        path: &std::path::Path,
        intent: Option<Intent>,
        n_ctx: u32,
    ) -> Placement {
        let intent = intent.or_else(|| {
            let ram = aie_plan::Tier::Ram;
            self.embedders.get(path).map(|_| Intent {
                embeddings: Some(ram),
                output: Some(ram),
                ..Intent::all_on(ram, u64::from(n_ctx))
            })
        });
        match intent {
            Some(intent) => Placement::Intent {
                intent: self.effective_intent(path, intent),
            },
            None => Placement::Auto {
                n_ctx_min: 512.min(n_ctx),
                margin: 512 << 20,
            },
        }
    }

    /// The load spec for a model: saved intent, else automatic placement (an
    /// embedding model: see [`Daemon::placement_for`]).
    pub fn load_spec(&self, r: &Resolved, n_ctx: Option<u32>) -> Result<LoadSpec, ApiError> {
        self.spec_with(r, n_ctx, self.saved_intent(&r.name)?)
    }

    /// [`Daemon::load_spec`] with `saved` in place of the saved placement.
    pub(crate) fn spec_with(
        &self,
        r: &Resolved,
        n_ctx: Option<u32>,
        saved: Option<Intent>,
    ) -> Result<LoadSpec, ApiError> {
        // The request's context wins; else the one saved with the placement
        // (set in the UI); else the config's default.
        if let Some(bundle) = speech::bundle(r)? {
            // no context to size
            return self.speech_spec(r, bundle, saved);
        }
        let n_ctx = n_ctx
            .or_else(|| {
                saved
                    .as_ref()
                    .and_then(|i| u32::try_from(i.n_ctx).ok())
                    .filter(|n| *n > 0)
            })
            .unwrap_or(self.cfg.n_ctx);
        let n_ctx = match self.embedders.get(&r.path) {
            // refused before a worker is asked for: a load that fails makes
            // room first, by unloading idle models
            Some(EmbeddingModel {
                unsupported: Some(why),
                ..
            }) => return Err(ApiError::bad_request(format!("{}: {why}", r.name))),
            // or the worker's smaller context would look too small every time
            Some(m) => m.cap(n_ctx),
            None => n_ctx,
        };
        let saved = saved.map(|mut intent| {
            intent.n_ctx = u64::from(n_ctx);
            intent
        });
        let placement = self.placement_for(&r.path, saved, n_ctx);
        Ok(LoadSpec {
            name: r.name.clone(),
            path: r.path.clone(),
            vision: r.vision.clone(),
            placement,
            n_ctx,
            sharing: self.sharing(r),
            bundle: None,
            codec: None,
            generation: None,
        })
    }

    /// Embedding and speech models have no text to generate: said before
    /// one is loaded.
    async fn refuse_non_llm(&self, r: &Resolved) -> Result<(), ApiError> {
        if let Some(bundle) = speech::bundle(r)? {
            return Err(speech::no_text(&r.name, bundle));
        }
        if self.embedders.load(&r.path).await.is_some() {
            return Err(ApiError::bad_request(format!(
                "{} is an embedding model: it can't generate text",
                r.name
            )));
        }
        Ok(())
    }

    /// Load (if needed) and count the tokens of the prompt a chat request
    /// renders to.
    pub async fn count_tokens(
        &self,
        model: &str,
        chat_json: String,
        session: Option<&str>,
    ) -> Result<usize, ApiError> {
        let r = self.resolve(model)?;
        self.refuse_non_llm(&r).await?;
        let lease = self
            .lease(&r, None, Some(self.cfg.keep_alive), session)
            .await?;
        let reply = lease
            .client()
            .tokenize(TokenizeRequest {
                text: String::new(),
                chat_json: Some(chat_json),
            })
            .await
            .map_err(|s| ApiError::from_worker(&s))?;
        Ok(reply.into_inner().tokens.len())
    }

    /// Load (if needed) and stream a generation. The worker stays leased
    /// until the stream is dropped.
    pub async fn generate(
        &self,
        model: &str,
        input: Input,
        o: GenOptions,
    ) -> Result<
        (
            Started,
            impl Stream<Item = Result<GenerateEvent, ApiError>> + Send + 'static,
        ),
        ApiError,
    > {
        let r = self.resolve(model)?;
        self.refuse_non_llm(&r).await?;
        let mut defaults = self.defaults.get(&r).await;
        defaults.config = self.configured(&r);
        let sampling = defaults.apply(&o.sampling);
        let (thinking_budget, thinking_budget_requested) = thinking_budget(&input, &o, &defaults);
        // an omitted stop list takes the model's; an explicit [] means none
        let stop = o.stop.unwrap_or_else(|| defaults.stop());
        let clips =
            speech::decode_clips(&self.audio, o.audio, api::clips::MAX_CLIP_SECONDS).await?;
        let lease_one = async || {
            self.lease(&r, o.n_ctx, o.keep_alive, o.session.as_deref())
                .await
        };
        let mut lease = lease_one().await?;
        let req = GenerateRequest {
            input: Some(input),
            sampling: Some(sampling),
            max_tokens: o.max_tokens,
            stop,
            cache_key: match o.session.as_deref() {
                Some(s) => Some(self.workers.cache_key(&r.name, s)),
                None if self.cfg.anonymous_cache => None,
                // a fresh random key: matches no other request's
                None => Some(std::hash::BuildHasher::hash_one(
                    &std::hash::RandomState::new(),
                    (),
                )),
            },
            // with the prompt cache off, nobody could continue this
            // request's cache: the engine need not keep it
            no_retain: o.session.is_none() && !self.cfg.anonymous_cache,
            json_schema: o.json_schema,
            thinking_budget,
            thinking_budget_requested,
            audio: clips.samples,
        };
        // the samples count against the audio budget until the reply ends
        let audio_held = clips.held;
        let unload_after = o.keep_alive == Some(Duration::ZERO);
        let mut answer = lease.client().generate(req.clone()).await;
        if let Err(s) = &answer
            && workers::is_ending(&lease, s).await
        {
            // The worker was on its way out when it got the request (another
            // one ended it a moment ago), and nothing of a reply has been
            // sent: ask a fresh worker, once.
            // released first: a preset switch may be waiting for it, and
            // the next lease for that switch
            drop(lease);
            lease = lease_one().await?;
            answer = lease.client().generate(req).await;
        }
        let (prompt_tokens, stream) = match answer {
            Ok(s) => {
                let prompt_tokens = s
                    .metadata()
                    .get(aie_proto::PROMPT_TOKENS)
                    .and_then(|v| v.to_str().ok()?.parse().ok())
                    .unwrap_or(0);
                (prompt_tokens, s.into_inner())
            }
            Err(s) => {
                // Refused before streaming (e.g. the prompt doesn't fit):
                // release the worker as the stream's end would have,
                // unloading it if the request asked for keep_alive 0.
                Held::new(lease, &self.workers, unload_after)
                    .release_and_wait()
                    .await;
                return Err(ApiError::from_worker(&s));
            }
        };
        let guarded = LeasedStream {
            inner: stream,
            answered: false,
            failed: false,
            held: Held::new(lease, &self.workers, unload_after),
        };
        Ok((
            Started {
                name: r.name,
                prompt_tokens,
            },
            guarded.map(move |item| {
                let _ = &audio_held;
                item.map_err(|s| ApiError::from_worker(&s))
            }),
        ))
    }

    /// Load (if needed) an embedding model and embed `inputs`; with none,
    /// only load it (or with keep_alive 0, unload it). Dropping the future
    /// cancels what is left and releases the worker.
    pub async fn embed(
        &self,
        model: &str,
        inputs: Vec<EmbedInput>,
        truncate: bool,
        o: EmbedOptions,
    ) -> Result<Embedded, ApiError> {
        let t0 = std::time::Instant::now();
        let r = self.resolve(model)?;
        if let Some(bundle) = speech::bundle(&r)? {
            return Err(speech::no_text(&r.name, bundle));
        }
        if self.embedders.load(&r.path).await.is_none() {
            return Err(ApiError::bad_request(format!(
                "{} isn't an embedding model: use one whose GGUF names a pooling type",
                r.name
            )));
        }
        let unload_after = o.keep_alive == Some(Duration::ZERO);
        let mut out = Embedded {
            name: r.name.clone(),
            vectors: Vec::with_capacity(inputs.len()),
            prompt_tokens: 0,
            load: Duration::ZERO,
        };
        if inputs.is_empty() && unload_after {
            self.workers.unload(&r.name).await;
            return Ok(out);
        }
        let lease_one = async || self.lease(&r, o.n_ctx, o.keep_alive, None).await;
        let mut lease = lease_one().await?;
        out.load = t0.elapsed();
        if inputs.is_empty() {
            return Ok(out);
        }
        let wanted = inputs.len();
        let req = EmbedRequest { inputs, truncate };
        let mut retried = false;
        loop {
            // released when the future is dropped, too
            let held = Held::new(lease, &self.workers, unload_after);
            let answer = collect_embeddings(held.client(), req.clone(), &mut out).await;
            if let Err(s) = &answer
                && !retried
                && held.is_ending(s).await
            {
                // as in `generate`: nothing has been answered yet
                retried = true;
                drop(held);
                out.vectors.clear();
                out.prompt_tokens = 0;
                lease = lease_one().await?;
                continue;
            }
            held.release_and_wait().await;
            return match answer {
                Ok(()) if out.vectors.len() == wanted => Ok(out),
                Ok(()) => Err(ApiError::internal(EMBED_CUT_OFF)),
                // the connection broke (see `LeasedStream`)
                Err(s) if std::error::Error::source(&s).is_some() => {
                    Err(ApiError::internal(EMBED_CUT_OFF))
                }
                Err(s) => Err(ApiError::from_worker(&s)),
            };
        }
    }
}

/// One Embed call, its vectors and token counts gathered into `out`.
async fn collect_embeddings(
    mut client: aie_proto::worker::worker_client::WorkerClient<tonic::transport::Channel>,
    req: EmbedRequest,
    out: &mut Embedded,
) -> Result<(), tonic::Status> {
    let mut stream = client.embed(req).await?.into_inner();
    while let Some(e) = stream.message().await? {
        out.prompt_tokens += u64::from(e.prompt_tokens);
        out.vectors.push(e.values);
    }
    Ok(())
}

/// A request's hold on a worker: released when dropped.
#[derive(Default)]
struct Held {
    lease: Option<Lease>,
    /// keep_alive 0: unload this copy once it's idle. Only this copy: the
    /// model's others may be serving requests of their own.
    on_end: Option<(Arc<Manager>, Arc<Worker>)>,
}

impl Held {
    fn new(lease: Lease, workers: &Arc<Manager>, unload_after: bool) -> Held {
        Held {
            on_end: unload_after.then(|| (workers.clone(), lease.0.clone())),
            lease: Some(lease),
        }
    }

    fn client(&self) -> aie_proto::worker::worker_client::WorkerClient<tonic::transport::Channel> {
        self.lease.as_ref().expect("still held").0.client()
    }

    /// See [`workers::is_ending`].
    async fn is_ending(&self, s: &tonic::Status) -> bool {
        match &self.lease {
            Some(l) => workers::is_ending(&l.0, s).await,
            None => false,
        }
    }

    /// Release the worker, and unload it if the request asked (keep_alive 0).
    /// The unload runs on its own task, so it finishes whoever stops waiting.
    fn release(&mut self) -> Option<tokio::task::JoinHandle<()>> {
        self.lease = None;
        let (m, w) = self.on_end.take()?;
        let rt = tokio::runtime::Handle::try_current().ok()?;
        Some(rt.spawn(async move {
            m.unload_if_idle(&w).await;
        }))
    }

    async fn release_and_wait(mut self) {
        if let Some(unload) = self.release() {
            let _ = unload.await;
        }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        self.release();
    }
}

/// A request's cap on thinking tokens, and whether it must be followed: its
/// own, else config.toml's. A raw prompt's reply isn't read for reasoning,
/// so has none.
fn thinking_budget(
    input: &Input,
    o: &GenOptions,
    defaults: &sampling::ModelDefaults,
) -> (Option<u32>, bool) {
    match (input, o.thinking_budget) {
        (Input::Prompt(_), _) => (None, false),
        (_, Some(n)) => (Some(n), o.thinking_budget_required),
        (_, None) => (defaults.thinking_budget(), false),
    }
}

/// The error for a reply whose worker went away.
const CUT_OFF: &str = "the model process stopped before the reply was finished; try again";

/// The error for embeddings whose worker went away.
const EMBED_CUT_OFF: &str = "the model process stopped before every input was embedded; try again";

/// A worker's event stream that keeps the worker leased until it ends. One
/// that ends with neither `Done` nor an error gets an error, so that no API
/// passes a cut-off reply for a whole one. Nothing follows an error.
///
/// Non-streaming handlers stop reading at the final event and drop the stream
/// rather than draining it; [`Held`] releases the worker then too.
struct LeasedStream<S> {
    inner: S,
    /// `Done` or an error has been passed on.
    answered: bool,
    /// An error has been: the stream is over (tonic can give a lost
    /// connection's error twice).
    failed: bool,
    held: Held,
}

impl<S> Stream for LeasedStream<S>
where
    S: Stream<Item = Result<GenerateEvent, tonic::Status>> + Unpin,
{
    type Item = Result<GenerateEvent, tonic::Status>;
    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        if self.failed {
            self.held.release();
            return std::task::Poll::Ready(None);
        }
        let mut r = std::pin::Pin::new(&mut self.inner).poll_next(cx);
        if let std::task::Poll::Ready(Some(Err(s))) = &mut r
            && std::error::Error::source(s).is_some()
        {
            // the connection broke; how (`h2 protocol error: ...`) says
            // nothing to a client
            *s = tonic::Status::internal(CUT_OFF);
        }
        match &r {
            std::task::Poll::Ready(Some(Ok(e))) => {
                self.answered |= matches!(e.event, Some(Event::Done(_)));
            }
            std::task::Poll::Ready(Some(Err(_))) => {
                self.answered = true;
                self.failed = true;
            }
            std::task::Poll::Ready(None) => {
                self.held.release();
                if !std::mem::replace(&mut self.answered, true) {
                    return std::task::Poll::Ready(Some(Err(tonic::Status::internal(CUT_OFF))));
                }
            }
            std::task::Poll::Pending => {}
        }
        r
    }
}

/// Serve until Ctrl-C / SIGTERM, then stop every worker.
pub async fn serve(cfg: Config) -> Result<(), String> {
    let listen = cfg.listen;
    if let Some(m) = cfg.management_listen
        && config::overlap(listen, m)
    {
        return Err(format!(
            "management_listen ({m}) overlaps listen ({listen}): use another port, or leave it unset to serve everything on one address"
        ));
    }
    let d = Daemon::new(cfg)?;
    let reaper = d.workers.clone();
    let sampler = d.clone();
    tokio::spawn(async move {
        loop {
            sampler.memory.sample(&sampler.workers).await;
            tokio::time::sleep(memory::INTERVAL).await;
        }
    });
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_secs(5)).await;
            reaper.reap().await;
        }
    });
    // Bind both before serving either, so a taken port fails at start.
    let listener = tokio::net::TcpListener::bind(listen)
        .await
        .map_err(|e| format!("{listen}: {e}"))?;
    let management = match d.cfg.management_listen {
        Some(addr) => Some((
            addr,
            tokio::net::TcpListener::bind(addr)
                .await
                .map_err(|e| format!("management_listen {addr}: {e}"))?,
        )),
        None => None,
    };
    eprintln!(
        "workers start {}",
        if d.workers.swap_free_scope() {
            "with swap forbidden (systemd user scope)"
        } else {
            "normally (RAM tier relies on mlock or no swap)"
        }
    );
    eprintln!(
        "ai-engine listening on http://{listen} (store: {})",
        d.cfg
            .stores
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );
    if let Some((addr, _)) = &management {
        eprintln!(
            "management and web UI on http://{addr}/ui/; http://{listen} serves inference only"
        );
    }
    // the preset that was active, loaded again in the background
    if let Some(name) = d.last_preset() {
        let d = d.clone();
        tokio::spawn(async move { d.reactivate_preset(name).await });
    }
    // One signal stops both servers; so does either one failing.
    let stop = Arc::new(tokio::sync::watch::channel(false).0);
    let on_signal = stop.clone();
    tokio::spawn(async move {
        shutdown_signal().await;
        on_signal.send_replace(true);
    });
    let workers = d.workers.clone();
    let result = match management {
        None => run(listener, api::router(d), &stop).await,
        Some((_, mgmt)) => {
            let (a, b) = tokio::join!(
                run(listener, api::inference_router(d.clone()), &stop),
                run(mgmt, api::management_router(d), &stop),
            );
            a.and(b)
        }
    };
    workers.shutdown().await;
    result
}

/// Ctrl-C or SIGTERM. If neither can be watched the daemon runs until
/// killed, rather than stopping as soon as it starts.
async fn shutdown_signal() {
    let ctrl_c = async {
        if let Err(e) = tokio::signal::ctrl_c().await {
            eprintln!("can't watch for Ctrl-C: {e}");
            std::future::pending::<()>().await;
        }
    };
    let term = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut t) => {
                t.recv().await;
            }
            Err(e) => {
                eprintln!("can't watch for SIGTERM: {e}");
                std::future::pending::<()>().await;
            }
        }
    };
    tokio::select! {
        _ = ctrl_c => {}
        _ = term => {}
    }
}

/// Serve one address until `stop` turns true. A server that fails sets it,
/// so the other drains gracefully too rather than being cut off.
async fn run(
    listener: tokio::net::TcpListener,
    app: axum::Router,
    stop: &tokio::sync::watch::Sender<bool>,
) -> Result<(), String> {
    let mut rx = stop.subscribe();
    let r = axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            let _ = rx.wait_for(|s| *s).await;
        })
        .await
        .map_err(|e| e.to_string());
    stop.send_replace(true);
    r
}

/// [`aie_plan::plan`] for an intent as saved: with no engine chosen (the
/// worker chooses, at load), it must be one that either engine could plan.
pub(crate) fn plan_intent(
    anatomy: &aie_anatomy::Anatomy,
    intent: &Intent,
    gpus: u32,
) -> Result<aie_plan::Plan, aie_plan::PlanError> {
    use aie_plan::Engine::{Candle, Llama};
    let as_llama = aie_plan::plan(anatomy, &intent.clone().resolved(Llama), gpus);
    as_llama
        .or_else(|e| aie_plan::plan(anatomy, &intent.clone().resolved(Candle), gpus).map_err(|_| e))
}

#[cfg(test)]
mod tests {
    use super::*;
    use aie_proto::worker::Done;

    async fn events(
        items: Vec<Result<GenerateEvent, tonic::Status>>,
    ) -> Vec<Result<GenerateEvent, tonic::Status>> {
        LeasedStream {
            inner: futures_util::stream::iter(items),
            answered: false,
            failed: false,
            held: Held::default(),
        }
        .collect()
        .await
    }

    /// A stream that stops with neither `Done` nor an error gets an error.
    #[tokio::test]
    async fn a_cut_off_stream_ends_with_an_error() {
        let text = GenerateEvent {
            event: Some(Event::Text("hi".into())),
        };
        let done = GenerateEvent {
            event: Some(Event::Done(Done::default())),
        };
        for cut in [vec![], vec![Ok(text.clone())]] {
            let n = cut.len();
            let got = events(cut).await;
            assert_eq!(got.len(), n + 1);
            let e = got[n].as_ref().expect_err("an error at the end");
            assert!(e.message().contains("stopped before"), "{e}");
        }
        assert_eq!(events(vec![Ok(text.clone()), Ok(done)]).await.len(), 2);
        let boom = || Err(tonic::Status::internal("boom"));
        assert_eq!(events(vec![Ok(text), boom(), boom()]).await.len(), 2);
    }

    #[test]
    fn a_requests_thinking_budget_beats_the_configured_one() {
        use super::{GenOptions, Input, thinking_budget};
        let of = |input: &Input, asked, required, config: Option<u64>| {
            let o = GenOptions {
                audio: Vec::new(),
                sampling: Default::default(),
                max_tokens: 0,
                stop: None,
                n_ctx: None,
                keep_alive: None,
                session: None,
                json_schema: None,
                thinking_budget: asked,
                thinking_budget_required: required,
            };
            let mut defaults = crate::sampling::ModelDefaults::default();
            if let Some(n) = config {
                let key = "thinking_token_budget".to_string();
                defaults.config.insert(key, n.into());
            }
            thinking_budget(input, &o, &defaults)
        };
        let chat = Input::ChatJson(String::new());
        assert_eq!(of(&chat, None, true, None), (None, false));
        assert_eq!(of(&chat, None, true, Some(100)), (Some(100), false));
        assert_eq!(of(&chat, Some(5), true, Some(100)), (Some(5), true));
        assert_eq!(of(&chat, Some(500), false, Some(0)), (Some(500), false));
        assert_eq!(of(&chat, Some(0), true, Some(100)), (Some(0), true));
        // never a raw prompt
        let raw = Input::Prompt(String::new());
        assert_eq!(of(&raw, Some(5), true, Some(100)), (None, false));
    }

    #[test]
    fn a_tagless_repo_covers_every_quantization() {
        use super::{BTreeMap, Config, Daemon, Resolved, Value};
        let home = std::env::temp_dir().join(format!("aie-tagless-{}", std::process::id()));
        let set = |k: &str, v: i64| (k.to_string(), Value::from(v));
        let mut cfg = Config::new(home.clone());
        cfg.model_defaults = BTreeMap::from([
            (
                "hf.co/o/R".to_string(),
                BTreeMap::from([set("top_k", 1), set("seed", 2)]),
            ),
            (
                "hf.co/o/r:Q8_0".to_string(),
                BTreeMap::from([set("top_k", 3)]),
            ),
        ]);
        let d = Daemon::new(cfg).unwrap();
        let of = |name: &str| {
            d.configured(&Resolved {
                name: name.into(),
                path: "/x".into(),
                manifest: None,
                codec: None,
                vision: None,
            })
        };
        // whatever else is pulled, and nothing pulled here
        assert_eq!(
            of("hf.co/o/r:Q4_K_M"),
            BTreeMap::from([set("top_k", 1), set("seed", 2)])
        );
        // the tagged entry wins, key by key
        assert_eq!(
            of("hf.co/o/r:Q8_0"),
            BTreeMap::from([set("top_k", 3), set("seed", 2)])
        );
        assert!(of("hf.co/o/other:Q8_0").is_empty());
        std::fs::remove_dir_all(&home).ok();
    }

    #[tokio::test]
    async fn model_defaults_match_names_as_requests_do() {
        use super::{BTreeMap, Config, Daemon, Value};
        let home = std::env::temp_dir().join(format!("aie-configured-{}", std::process::id()));
        std::fs::remove_dir_all(&home).ok();
        std::fs::create_dir_all(&home).unwrap();
        let file = home.join("m.gguf");
        aie_gguf::write::Writer::new()
            .str("general.architecture", "llama")
            .write_file(&file)
            .unwrap();
        let mut cfg = Config::new(home.join("aie"));
        let added = aie_store::Store::open(&cfg.stores[0])
            .unwrap()
            .add(
                &file,
                &aie_store::LocalRef::new("m", None).unwrap(),
                aie_store::AddMode::Copy,
                &mut |_| {},
            )
            .await
            .unwrap();
        let set = |k: &str, v: i64| BTreeMap::from([(k.to_string(), Value::from(v))]);
        cfg.model_defaults = BTreeMap::from([
            // the tag left out, as a request may
            ("local/m".to_string(), set("top_k", 1)),
            ("local/other".to_string(), set("seed", 2)),
        ]);
        let d = Daemon::new(cfg.clone()).unwrap();
        let r = d.resolve("local/m:latest").unwrap();
        assert_eq!(r.name, added.manifest.name);
        assert_eq!(d.configured(&r), set("top_k", 1));
        // the full name wins
        cfg.model_defaults
            .insert("local/m:latest".to_string(), set("top_k", 3));
        let d = Daemon::new(cfg.clone()).unwrap();
        assert_eq!(d.configured(&r), set("top_k", 3));
        // what applies at load goes with the load
        let default = d.load_spec(&r, None).unwrap().sharing;
        assert_eq!(default, super::workers::Sharing::default());
        cfg.model_defaults.insert(
            "local/m:latest".to_string(),
            BTreeMap::from([
                ("reply_share".to_string(), Value::from(0.5)),
                ("shared_chunk_tokens".to_string(), Value::from(256)),
            ]),
        );
        let d = Daemon::new(cfg).unwrap();
        let sharing = d.load_spec(&r, None).unwrap().sharing;
        assert_eq!(
            (sharing.reply_share, sharing.chunk_tokens),
            (Some(0.5), Some(256))
        );
        std::fs::remove_dir_all(&home).ok();
    }
}
