//! Worker lifecycle: one process per loaded model (D3), or per copy of it
//! when its placement asks for several (#17). Load = spawn the product
//! binary as `worker`; unload = stop it, which returns all its memory.

use crate::config::Config;
use aie_proto::worker::worker_client::WorkerClient;
use aie_proto::worker::{StatusReply, StatusRequest};
use aie_worker::Placement;
use std::collections::{HashMap, HashSet};
use std::hash::BuildHasher;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant, SystemTime};
use tokio::process::{Child, Command};
use tokio::sync::{Mutex, MutexGuard, watch};
use tonic::transport::Channel;

/// A running worker.
pub struct Worker {
    /// The model reference it serves, as users name it.
    pub name: String,
    /// Which copy of the model this is; 0 for the first or only one.
    pub copy: u32,
    /// The GPUs this copy was limited to, numbered as the daemon sees them;
    /// `None` = every GPU, numbered as the daemon sees them already.
    pub gpus: Option<Vec<u32>>,
    /// The placement it was loaded with, to keep a model's copies alike.
    placement: String,
    pub model_path: PathBuf,
    /// See [`LoadSpec::codec`].
    pub codec: Option<PathBuf>,
    pub status: StatusReply,
    pub loaded_at: SystemTime,
    pub n_ctx: u32,
    socket: PathBuf,
    /// Its stdout and stderr, and its process id when it started.
    log_path: PathBuf,
    pid_at_start: Option<u32>,
    /// Set once its exit by itself has been reported.
    reported: AtomicBool,
    child: Mutex<Child>,
    client: WorkerClient<Channel>,
    last_used: StdMutex<Instant>,
    /// `None` = stay loaded.
    keep_alive: StdMutex<Option<Duration>>,
    active: AtomicUsize,
    /// Set (under `Manager::claims`) once it's chosen for unloading: no new
    /// request may claim it after that.
    retired: AtomicBool,
    /// Its files have been replaced since it loaded: it goes once idle.
    outdated: AtomicBool,
}

impl Worker {
    pub fn client(&self) -> WorkerClient<Channel> {
        self.client.clone()
    }

    /// The worker process's id, while it runs.
    pub async fn pid(&self) -> Option<u32> {
        self.child.lock().await.id()
    }

    /// When an idle worker will be unloaded, if ever.
    pub fn expires_at(&self) -> Option<SystemTime> {
        let ka = (*self.keep_alive.lock().unwrap())?;
        let idle = self.last_used.lock().unwrap().elapsed();
        Some(SystemTime::now() + ka.saturating_sub(idle))
    }

    /// The daemon's number for the worker's GPU `k` (the worker numbers its
    /// GPUs from 0 when its copy is limited to some).
    pub fn host_gpu(&self, k: u32) -> u32 {
        match &self.gpus {
            Some(g) => g.get(k as usize).copied().unwrap_or(k),
            None => k,
        }
    }

    /// A device name from the worker (`CUDA0`) as the daemon numbers it.
    pub fn host_device(&self, name: &str) -> String {
        let digits = name.len() - name.trim_end_matches(|c: char| c.is_ascii_digit()).len();
        let (prefix, n) = name.split_at(name.len() - digits);
        match n.parse::<u32>() {
            Ok(k) if !prefix.is_empty() => format!("{prefix}{}", self.host_gpu(k)),
            _ => name.to_string(),
        }
    }

    /// The worker's plan with GPUs numbered as the daemon sees them.
    pub fn host_plan(&self, mut plan: aie_plan::Plan) -> aie_plan::Plan {
        let map = |t: &mut aie_plan::Tier| {
            if let aie_plan::Tier::Gpu(k) = t {
                *k = self.host_gpu(*k);
            }
        };
        plan.layer_home.iter_mut().for_each(map);
        plan.tensors.values_mut().for_each(map);
        plan.expert_tiers.values_mut().flatten().for_each(map);
        plan
    }

    pub fn is_busy(&self) -> bool {
        self.running() > 0
    }

    /// Requests running at once: what the worker said it can batch (llama.cpp
    /// and a candle worker with `max_batch` 1 or 0 say 1; one that never
    /// answered Status says nothing, which counts as 1).
    pub fn capacity(&self) -> usize {
        (self.status.max_batch as usize).max(1)
    }

    /// Requests claimed for this copy, running or waiting.
    pub fn running(&self) -> usize {
        self.active.load(Ordering::SeqCst)
    }

    /// Requests running now: claimed ones, up to what the copy runs at once.
    pub fn active(&self) -> usize {
        self.running().min(self.capacity())
    }

    /// Whether every place is taken: another request would have to wait.
    pub fn is_full(&self) -> bool {
        self.running() >= self.capacity()
    }

    /// Requests waiting their turn: those past what the copy runs at once.
    /// They go in the order they arrive (#19).
    pub fn queued(&self) -> usize {
        self.running().saturating_sub(self.capacity())
    }
}

/// Holds a worker busy for the length of a request; on drop it's marked used.
/// Made only from a worker already claimed for the request.
pub struct Lease(pub Arc<Worker>);

impl Drop for Lease {
    fn drop(&mut self) {
        *self.0.last_used.lock().unwrap() = Instant::now();
        self.0.active.fetch_sub(1, Ordering::SeqCst);
    }
}

impl std::ops::Deref for Lease {
    type Target = Worker;
    fn deref(&self) -> &Worker {
        &self.0
    }
}

/// What to load.
#[derive(Clone, Debug)]
pub struct LoadSpec {
    pub name: String,
    pub path: PathBuf,
    /// The model's vision file, if it has one.
    pub vision: Option<PathBuf>,
    pub placement: Placement,
    pub n_ctx: u32,
    pub sharing: Sharing,
    /// Set for a speech model.
    pub bundle: Option<aie_worker::Bundle>,
    /// The folder of a GGUF speech model's codec.
    pub codec: Option<PathBuf>,
    /// The presets' generation the spec was made in: a load that was queued
    /// while a preset switch began is [`LoadError::Stale`]. `None`: not checked.
    pub generation: Option<u64>,
}

/// Why no copy of a model could be had.
#[derive(Debug, PartialEq)]
pub enum LoadError {
    /// A preset switch began after the spec was made: decide again.
    Stale,
    Failed(String),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadError::Stale => f.write_str("a preset switch began meanwhile; try again"),
            LoadError::Failed(e) => f.write_str(e),
        }
    }
}

/// How a candle model shares its time while it reads one request's prompt and
/// writes another's reply: `reply_share` and `shared_chunk_tokens` of its
/// `model_defaults`. `None`: the engine's default.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sharing {
    /// The part of the time the replies get to themselves.
    pub reply_share: Option<f32>,
    /// The most prompt tokens in one step meanwhile.
    pub chunk_tokens: Option<usize>,
}

impl LoadSpec {
    /// The copies the placement asks for (one for automatic placement).
    pub fn copies(&self) -> aie_plan::Copies {
        match &self.placement {
            Placement::Intent { intent } => intent.copies.clone(),
            _ => aie_plan::Copies::default(),
        }
    }

    /// The engine asked for; [`aie_plan::Backend::Auto`] is decided by the
    /// worker.
    pub fn backend(&self) -> aie_plan::Backend {
        match &self.placement {
            Placement::Intent { intent } => intent.backend,
            Placement::Auto { .. } => aie_plan::Backend::Auto,
            Placement::Planned { .. } => aie_plan::Backend::Llama,
        }
    }
}

/// Environment for a worker that may run `backend`, candle on `threads`
/// threads.
///
/// candle sizes its thread pool from `RAYON_NUM_THREADS` and `CANDLE_NUM_THREADS`
/// and reads them once per process, and without `CANDLE_NUM_THREADS` it asks
/// the OS for the CPU count on every matrix product. Setting both when the
/// worker starts is the only safe way to pin and cache the count (the worker
/// forbids unsafe code, and `std::env::set_var` is unsafe). llama.cpp
/// needs neither and reads neither, so a worker that has yet to decide
/// ([`aie_plan::Backend::Auto`]) gets them too.
pub fn candle_env(backend: aie_plan::Backend, threads: usize) -> Vec<(&'static str, String)> {
    match backend {
        aie_plan::Backend::Llama => Vec::new(),
        aie_plan::Backend::Candle | aie_plan::Backend::Auto => vec![
            ("RAYON_NUM_THREADS", threads.to_string()),
            ("CANDLE_NUM_THREADS", threads.to_string()),
        ],
    }
}

/// The CPUs of the socket a worker pins to, at most `available`. The worker
/// chooses the socket after it has its environment, so without one asked for
/// this is the smallest (sockets are usually alike).
fn socket_threads(
    topo: &aie_worker::numa::Topology,
    requested: Option<u32>,
    available: usize,
) -> usize {
    topo.sockets()
        .into_iter()
        .filter(|n| requested.is_none_or(|r| n.id == r))
        .map(|n| n.cpus.len())
        .filter(|&cpus| cpus > 0)
        .min()
        .map_or(available, |cpus| cpus.min(available))
}

/// The configured count, else `available`, but no more than a text-to-speech
/// model's family takes ([`aie_speech::Talker::cpu_threads`]).
fn candle_threads(configured: i32, bundle: Option<aie_worker::Bundle>, available: usize) -> usize {
    let most = match bundle {
        Some(aie_worker::Bundle::Speak(family)) => family.cpu_threads(),
        _ => None,
    };
    match usize::try_from(configured) {
        Ok(n) if n > 0 => n,
        _ => most.map_or(available, |most| available.min(most)),
    }
}

/// Sessions remembered at once; past this the map starts over.
const MAX_SESSIONS: usize = 4096;

pub struct Manager {
    cfg: Config,
    /// Each model's running copies.
    workers: Mutex<HashMap<String, Vec<Arc<Worker>>>>,
    /// Loads happen one at a time: each needs to see the memory the previous one took.
    loading: Mutex<()>,
    /// Choosing a copy for a request and choosing one to unload both happen
    /// under this, so neither sees the other half done.
    claims: StdMutex<()>,
    seq: AtomicU64,
    /// Counts preset switches (see [`LoadSpec::generation`]).
    generation: watch::Sender<u64>,
    /// Models the active preset keeps loaded: neither keep-alive nor making
    /// room unloads them.
    held: StdMutex<HashSet<String>>,
    /// Which copy each (model, session) last used (#18).
    /// Which copy each client session last used, by a hash of model and session.
    sessions: StdMutex<HashMap<u64, u32>>,
    session_hash: std::hash::RandomState,
    /// Start workers in a systemd user scope with swap forbidden: holds the
    /// RAM tier without root, mlock or a driver (spikes/memory, phase C).
    swap_free_scope: bool,
    /// When each copy's routing profile was last saved (see
    /// [`Manager::save_profile`]).
    profile_saved: StdMutex<HashMap<(String, u32), Instant>>,
}

/// How long a save at unload waits for the worker, per copy (copies run together).
const UNLOAD_SAVE_LIMIT: Duration = Duration::from_secs(1);
/// The same for the periodic save.
const TICK_SAVE_LIMIT: Duration = Duration::from_secs(2);

/// How often a running candle worker's routing profile is saved.
const PROFILE_EVERY: Duration = Duration::from_secs(60);

/// What names a model's routing profile: its blob's digest when the file is
/// in a store (a store path is a link to `blobs/sha256/<digest>`), else a
/// hash of its real path. A split model is named by its first file.
pub fn profile_key(model: &Path) -> String {
    use sha2::{Digest, Sha256};
    let real = std::fs::canonicalize(model).unwrap_or_else(|_| model.to_path_buf());
    let name = real.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let in_blobs = real
        .parent()
        .and_then(|p| p.file_name())
        .is_some_and(|d| d == "sha256");
    if in_blobs && name.len() == 64 && name.bytes().all(|b| b.is_ascii_hexdigit()) {
        return name.to_ascii_lowercase();
    }
    let hash = Sha256::digest(real.as_os_str().as_encoded_bytes());
    let hex: String = hash.iter().take(16).map(|b| format!("{b:02x}")).collect();
    format!("path-{hex}")
}

/// Can workers be started with swap forbidden from here? Only outside a
/// system service (the unit handles that) and with a systemd user manager
/// that controls memory; one trial run decides.
fn swap_free_scope_available() -> bool {
    let cg = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    if cg.contains("/system.slice/") {
        return false;
    }
    std::process::Command::new("systemd-run")
        .args([
            "--user",
            "--scope",
            "-q",
            "--collect",
            "-p",
            "MemorySwapMax=0",
            "true",
        ])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn sanitize(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

impl Manager {
    pub fn new(cfg: Config) -> Arc<Manager> {
        let swap_free_scope = cfg.forbid_worker_swap && swap_free_scope_available();
        Arc::new(Manager {
            cfg,
            workers: Mutex::new(HashMap::new()),
            loading: Mutex::new(()),
            claims: StdMutex::new(()),
            seq: AtomicU64::new(0),
            generation: watch::Sender::new(0),
            held: StdMutex::new(HashSet::new()),
            sessions: StdMutex::new(HashMap::new()),
            session_hash: std::hash::RandomState::new(),
            swap_free_scope,
            profile_saved: StdMutex::new(HashMap::new()),
        })
    }

    /// Where a model's routing profile lives (`<home>/profiles/<key>.json`),
    /// `None` when profiles are switched off.
    pub fn profile_path(&self, model: &Path) -> Option<PathBuf> {
        self.cfg.routing_profiles.then(|| {
            self.cfg
                .home
                .join("profiles")
                .join(format!("{}.json", profile_key(model)))
        })
    }

    /// Ask a worker for its routing profile and keep it in the model's file.
    /// Best effort: a worker that is gone, slow, or has nothing to say
    /// (llama.cpp, no routed experts, nothing routed yet) leaves the file as
    /// it was. The worker started from the file's counts, so what it sends
    /// already includes them.
    /// `limit` bounds the worker's answer: a hung worker costs that long, no more.
    pub async fn save_profile(&self, w: &Worker, limit: Duration) {
        let Some(path) = self.profile_path(&w.model_path) else {
            return;
        };
        self.profile_saved
            .lock()
            .unwrap()
            .insert((w.name.clone(), w.copy), Instant::now());
        let mut client = w.client();
        let reply = tokio::time::timeout(
            limit,
            client.routing_profile(aie_proto::worker::RoutingProfileRequest {}),
        )
        .await;
        let Ok(Ok(reply)) = reply else {
            return;
        };
        let Ok(profile) = serde_json::from_str::<aie_plan::candle::RoutingProfile>(
            &reply.into_inner().profile_json,
        ) else {
            return;
        };
        if profile.steps == 0 {
            return;
        }
        let name = w.name.clone();
        let saved =
            tokio::task::spawn_blocking(move || aie_worker::profile::save(&path, &profile)).await;
        if let Ok(Err(e)) = saved {
            eprintln!("routing profile of {name}: {e}");
        }
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    /// Whether workers start with swap forbidden (systemd user scope).
    pub fn swap_free_scope(&self) -> bool {
        self.swap_free_scope
    }

    /// A worker for the model, loading it if needed. `keep_alive` (`None` =
    /// forever) applies from the end of the request.
    pub async fn lease(
        &self,
        spec: &LoadSpec,
        keep_alive: Option<Duration>,
    ) -> Result<Lease, String> {
        self.lease_for(spec, keep_alive, None)
            .await
            .map_err(|e| e.to_string())
    }

    /// A client session's key for `model`, as sent to the worker so that
    /// only that session's requests reuse each other's cache. The session
    /// id is the client's own string, so it works like a shared secret: two
    /// clients that send the same id share a cache. The per-daemon random
    /// seed only keeps the key itself unpredictable.
    pub fn cache_key(&self, model: &str, session: &str) -> u64 {
        self.session_hash.hash_one((model, session))
    }

    /// [`Manager::lease`] for a client session: it goes back to the copy
    /// that served it last, whose cache most likely holds its conversation
    /// (#18), even if that copy is busy. A new session, or one whose copy
    /// is gone, gets a copy as any request does. Best effort: sessions that
    /// share a copy also share its one cache, so alternating between them
    /// re-reads each one's prompt.
    pub async fn lease_for(
        &self,
        spec: &LoadSpec,
        keep_alive: Option<Duration>,
        session: Option<&str>,
    ) -> Result<Lease, LoadError> {
        // only a hash is kept, so long session ids cost no memory here
        let key = session.map(|s| self.cache_key(&spec.name, s));
        let held = key.and_then(|k| self.sessions.lock().unwrap().get(&k).copied());
        let mut w = match held {
            Some(copy) => self.claim_copy(spec, copy).await,
            None => None,
        };
        if w.is_none()
            && held.is_some()
            && let Some(k) = key
        {
            // its copy is gone: forget it, so it binds to a new one below
            let mut m = self.sessions.lock().unwrap();
            if m.get(&k) == held.as_ref() {
                m.remove(&k);
            }
        }
        if w.is_none() {
            let got = self.get_or_load(spec).await?;
            // The first request of a session to get here binds it; one that
            // raced it (same new session, another copy) moves to that copy.
            let bound = key.map(|k| {
                let mut m = self.sessions.lock().unwrap();
                // a bound on memory; sessions forgotten just pick a copy afresh
                if m.len() >= MAX_SESSIONS && !m.contains_key(&k) {
                    m.clear();
                }
                *m.entry(k).or_insert(got.copy)
            });
            w = match bound {
                Some(copy) if copy != got.copy => match self.claim_copy(spec, copy).await {
                    Some(other) => {
                        got.active.fetch_sub(1, Ordering::SeqCst);
                        Some(other)
                    }
                    None => Some(got),
                },
                _ => Some(got),
            };
        }
        let w = w.expect("a copy was claimed above");
        Ok(lend(w, keep_alive))
    }

    /// A running copy with at least `n_ctx` of context, for a request that
    /// may not load one (a preset switch is under way). It queues where every
    /// copy is full.
    pub async fn claim_running(
        &self,
        name: &str,
        n_ctx: u32,
        keep_alive: Option<Duration>,
        session: Option<&str>,
    ) -> Option<Lease> {
        let mut live = self.open(name).await;
        live.retain(|w| w.n_ctx >= n_ctx);
        let held = session
            .map(|s| self.cache_key(name, s))
            .and_then(|k| self.sessions.lock().unwrap().get(&k).copied());
        let own = held.and_then(|c| live.iter().find(|w| w.copy == c));
        let w = match own {
            Some(w) => self.claim(std::slice::from_ref(w), 1),
            None => None,
        };
        let w = w.or_else(|| self.claim(&live, 1))?;
        Some(lend(w, keep_alive))
    }

    /// A model's running copies that aren't being unloaded.
    pub async fn open(&self, name: &str) -> Vec<Arc<Worker>> {
        let mut live = self.copies(name).await;
        live.retain(|w| !w.retired.load(Ordering::SeqCst));
        live
    }

    pub fn generation(&self) -> u64 {
        *self.generation.borrow()
    }

    /// Make every load that is queued now [`LoadError::Stale`].
    pub fn new_generation(&self) {
        self.generation.send_modify(|n| *n += 1);
    }

    /// Keep these models loaded, and no others.
    pub fn hold(&self, names: HashSet<String>) {
        *self.held.lock().unwrap() = names;
    }

    /// Whether the active preset keeps this model loaded.
    pub fn holds(&self, name: &str) -> bool {
        self.held.lock().unwrap().contains(name)
    }

    /// Stop keeping any model: each has its ordinary keep-alive from now.
    pub async fn release_held(&self) {
        let names = std::mem::take(&mut *self.held.lock().unwrap());
        for w in self.list().await {
            if names.contains(&w.name) {
                *w.last_used.lock().unwrap() = Instant::now();
                // or a `keep_alive: 0` seen while held would unload it at once
                let mut keep = w.keep_alive.lock().unwrap();
                if *keep == Some(Duration::ZERO) {
                    *keep = Some(self.cfg.keep_alive);
                }
            }
        }
    }

    /// Keep any load from starting while the guard lives.
    pub(crate) async fn hold_loading(&self) -> MutexGuard<'_, ()> {
        let guard = self.loading.lock().await;
        // while nothing is loading, which a probe could starve
        crate::usage::fill_pci(&self.cfg.worker_exe).await;
        guard
    }

    /// Start a first copy beside whatever of the model runs now, for a preset
    /// switch, which holds [`Manager::hold_loading`].
    pub(crate) async fn load_beside(&self, spec: &LoadSpec) -> Result<(), String> {
        let w = self.spawn(spec, 0).await?;
        drop(lend(w, Some(self.cfg.keep_alive)));
        Ok(())
    }

    /// Unload these copies: no request may claim one from now, those already
    /// claimed for one get `limit` to finish.
    pub(crate) async fn retire_and_stop(&self, ws: &[Arc<Worker>], limit: Duration) {
        {
            let _c = self.claims.lock().unwrap();
            for w in ws {
                w.retired.store(true, Ordering::SeqCst);
            }
        }
        futures_util::future::join_all(ws.iter().map(|w| async move {
            let until = Instant::now() + limit;
            while w.is_busy() && Instant::now() < until {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            // past the limit its requests get the usual cut-off error
            self.unload_one(w).await;
        }))
        .await;
    }

    /// A model's running copies, forgetting any whose process has exited.
    async fn alive(&self, name: &str) -> Vec<Arc<Worker>> {
        let ws = self
            .workers
            .lock()
            .await
            .get(name)
            .cloned()
            .unwrap_or_default();
        let mut live = Vec::new();
        for w in ws {
            if exited(&w, &mut *w.child.lock().await) {
                self.forget(&w).await;
            } else {
                live.push(w);
            }
        }
        live
    }

    async fn forget(&self, w: &Arc<Worker>) {
        self.forget_saved(&w.name, Some(w.copy));
        let mut all = self.workers.lock().await;
        if let Some(ws) = all.get_mut(&w.name) {
            ws.retain(|x| !Arc::ptr_eq(x, w));
            if ws.is_empty() {
                all.remove(&w.name);
            }
        }
    }

    /// Drop the save-time records of a model's copy (or all its copies).
    fn forget_saved(&self, name: &str, copy: Option<u32>) {
        self.profile_saved
            .lock()
            .unwrap()
            .retain(|(n, c), _| n != name || copy.is_some_and(|k| k != *c));
    }

    /// Claim the copy a request should use: the first copy with a free place
    /// (so one copy's places fill up, and the batch shares its steps, before
    /// another copy is started), else the least busy; `None` when another
    /// copy may be started instead. Choosing
    /// and claiming are one step, so two requests arriving together can't
    /// both take the same idle copy.
    fn claim(&self, live: &[Arc<Worker>], copies: u32) -> Option<Arc<Worker>> {
        let _c = self.claims.lock().unwrap();
        let open: Vec<&Arc<Worker>> = live
            .iter()
            .filter(|w| !w.retired.load(Ordering::SeqCst) && !w.outdated.load(Ordering::SeqCst))
            .collect();
        let free = open.iter().filter(|w| !w.is_full()).min_by_key(|w| w.copy);
        let pick = match free {
            Some(w) => w,
            // every copy is full: queue on the least loaded, unless another
            // copy may be started
            None if open.len() >= copies as usize => {
                open.iter().min_by_key(|w| (w.running(), w.copy))?
            }
            None => return None,
        };
        pick.active.fetch_add(1, Ordering::SeqCst);
        Some((*pick).clone())
    }

    /// Claim copy `copy` of the model, busy or not, if it runs, can take the
    /// request's context and isn't being unloaded or outdated.
    async fn claim_copy(&self, spec: &LoadSpec, copy: u32) -> Option<Arc<Worker>> {
        let w = self
            .open(&spec.name)
            .await
            .into_iter()
            .find(|w| w.copy == copy && w.n_ctx >= spec.n_ctx)?;
        let _c = self.claims.lock().unwrap();
        if w.retired.load(Ordering::SeqCst) || w.outdated.load(Ordering::SeqCst) {
            return None;
        }
        w.active.fetch_add(1, Ordering::SeqCst);
        Some(w)
    }

    /// Mark an idle worker for unloading; false if it's serving a request
    /// (or was claimed meanwhile) or is going already.
    fn retire_if_idle(&self, w: &Worker) -> bool {
        !self.holds(&w.name) && self.retire_unused(w)
    }

    /// [`Manager::retire_if_idle`] for a model the preset holds too.
    fn retire_unused(&self, w: &Worker) -> bool {
        let _c = self.claims.lock().unwrap();
        if w.is_busy() || w.retired.load(Ordering::SeqCst) {
            return false;
        }
        w.retired.store(true, Ordering::SeqCst);
        true
    }

    /// Run `f` while no load is under way or can start; `None`, without
    /// running it, when one is.
    async fn unless_loading<T>(&self, f: impl Future<Output = T>) -> Option<T> {
        let _one = self.loading.try_lock().ok()?;
        Some(f.await)
    }

    /// [`crate::usage::measure`], reading the GPUs' bus ids first if that is
    /// safe now.
    pub async fn measure(
        &self,
        workers: &[Arc<Worker>],
    ) -> (
        Vec<crate::usage::Usage>,
        Option<Vec<crate::usage::GpuReading>>,
    ) {
        self.unless_loading(crate::usage::fill_pci(&self.cfg.worker_exe))
            .await;
        crate::usage::measure(workers).await
    }

    /// Whether a copy waits to go because its files were replaced.
    async fn has_outdated(&self, name: &str) -> bool {
        let live = self.open(name).await;
        live.iter().any(|w| w.outdated.load(Ordering::SeqCst))
    }

    /// Unload the model's outdated copies, each as soon as it is idle. Gives
    /// up when a preset switch begins.
    async fn drop_outdated(&self, spec: &LoadSpec) -> Result<(), LoadError> {
        while self.has_outdated(&spec.name).await {
            if spec.generation.is_some_and(|g| g != self.generation()) {
                return Err(LoadError::Stale);
            }
            for w in self.open(&spec.name).await {
                if w.outdated.load(Ordering::SeqCst) {
                    self.unload_outdated_if_idle(&w).await;
                }
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        Ok(())
    }

    /// A copy of the model for one request, claimed for it (see `Lease`).
    async fn get_or_load(&self, spec: &LoadSpec) -> Result<Arc<Worker>, LoadError> {
        let copies = spec.copies().count();
        // a retired copy counts for nothing: it is on its way out
        let live = self.open(&spec.name).await;
        if live.iter().all(|w| w.n_ctx >= spec.n_ctx)
            && let Some(w) = self.claim(&live, copies)
        {
            return Ok(w);
        }
        // a switch holds the lock to its end, and may have the model up long
        // before: a load that queues when one begins gives up at once
        let mut generation = self.generation.subscribe();
        // Outdated copies finish their requests and go before the model is
        // loaded anew. Waited for without the lock, so other models load.
        let _one = loop {
            self.drop_outdated(spec).await?;
            let one = tokio::select! {
                biased;
                _ = async {
                    match spec.generation {
                        Some(g) => drop(generation.wait_for(|now| *now != g).await),
                        None => std::future::pending().await,
                    }
                } => return Err(LoadError::Stale),
                one = self.loading.lock() => one,
            };
            if !self.has_outdated(&spec.name).await {
                break one;
            }
        };
        if spec.generation.is_some_and(|g| g != self.generation()) {
            return Err(LoadError::Stale);
        }
        // while nothing is loading, which a probe could starve
        crate::usage::fill_pci(&self.cfg.worker_exe).await;
        let live = self.open(&spec.name).await;
        if live.iter().any(|w| w.n_ctx < spec.n_ctx) {
            // a bigger context was asked for: reload
            self.unload(&spec.name).await;
        } else if let Some(w) = self.claim(&live, copies) {
            return Ok(w);
        }
        let live = self.open(&spec.name).await;
        let free = (0..copies).find(|k| live.iter().all(|w| w.copy != *k));
        let key = placement_key(&spec.placement);
        if !live.is_empty() {
            // Every running copy is busy. Start another only if a copy
            // number is free, it fits as things are (never by unloading
            // other models), and the running copies were loaded with this
            // same placement: a placement saved without reload applies at
            // the next reload, to every copy at once.
            if let Some(k) = free
                && live.iter().all(|w| w.placement == key)
            {
                match self.spawn(spec, k).await {
                    Ok(w) => return Ok(w),
                    Err(e) => eprintln!(
                        "{}: copy {k} didn't load, sharing a running one: {e}",
                        spec.name
                    ),
                }
            }
            if let Some(w) = self.claim(&live, u32::MAX) {
                return Ok(w);
            }
        }
        let copy = free.unwrap_or(0);
        match self.spawn(spec, copy).await {
            Ok(w) => Ok(w),
            Err(first) => {
                // Out of memory is the likeliest cause: free idle models and retry once.
                if self.unload_idle().await == 0 {
                    return Err(LoadError::Failed(first));
                }
                self.spawn(spec, copy).await.map_err(|e| {
                    LoadError::Failed(format!(
                        "{e}\n(retried after unloading idle models; first attempt: {first})"
                    ))
                })
            }
        }
    }

    /// The threads of a candle worker: [`candle_threads`] of the CPUs one
    /// socket has ([`socket_threads`]).
    fn candle_threads(&self, spec: &LoadSpec) -> usize {
        let requested = match &spec.placement {
            Placement::Intent { intent } => intent.host_node,
            Placement::Planned { plan, .. } => plan.host_node,
            Placement::Auto { .. } => None,
        };
        let available = socket_threads(
            &aie_worker::numa::Topology::read(Path::new("/")),
            requested,
            std::thread::available_parallelism().map_or(1, |n| n.get()),
        );
        candle_threads(self.cfg.threads, spec.bundle, available)
    }

    fn worker_config(&self, spec: &LoadSpec) -> aie_worker::Config {
        // A speech model or a pinned candle one gets the number that goes to
        // its environment (see [`candle_env`]), so they can't disagree. With
        // the engine still open, 0 lets llama.cpp pick its own per socket.
        let threads = match spec.backend() {
            aie_plan::Backend::Candle => self.candle_threads(spec) as i32,
            _ if spec.bundle.is_some() => self.candle_threads(spec) as i32,
            aie_plan::Backend::Llama | aie_plan::Backend::Auto => self.cfg.threads.max(0),
        };
        aie_worker::Config {
            bundle: spec.bundle,
            codec: spec.codec.clone(),
            reclaim: Default::default(),
            model: spec.path.clone(),
            placement: spec.placement.clone(),
            pin: aie_llama_pin_defaults(),
            context: aie_worker::ContextParams {
                n_ctx: spec.n_ctx,
                n_batch: self.cfg.n_batch,
                // 0 = one thread per CPU of the socket the worker pins to
                threads,
                // llama.cpp ignores both: it runs one request at a time
                max_batch: self.cfg.max_batch,
                kv_tokens: self.cfg.kv_tokens,
                ..Default::default()
            },
            candle: aie_worker::CandleSettings {
                drop_page_cache: self.cfg.candle_drop_page_cache,
                prefill_chunk_tokens: self.cfg.prefill_chunk_tokens,
                shared_chunk_tokens: spec
                    .sharing
                    .chunk_tokens
                    .unwrap_or(aie_worker::DEFAULT_SHARED_CHUNK),
                reply_share: spec
                    .sharing
                    .reply_share
                    .unwrap_or(aie_worker::DEFAULT_REPLY_SHARE),
                // the worker reads it when it plans; a missing or unfitting
                // file is ignored there
                routing_profile: match spec.bundle {
                    None => self.profile_path(&spec.path),
                    Some(_) => None,
                },
                vision: spec.vision.clone(),
                max_image_tokens: self.cfg.max_image_tokens,
                model_name: spec.name.clone(),
                no_pictures: false,
                fixed_pool: self.cfg.fixed_pool,
            },
        }
    }

    /// What loading `spec` would need, from llama.cpp's dry run in a short-lived
    /// process (the daemon doesn't link a GPU backend's state). Loads nothing.
    /// `reclaim`: memory per device that will be free by the time it loads
    /// (what the model's loaded copies hold), counted as free by its check.
    pub async fn dry_run(
        &self,
        spec: &LoadSpec,
        reclaim: &std::collections::BTreeMap<String, u64>,
    ) -> Result<aie_worker::DryRun, String> {
        let run = self.cfg.home.join("run");
        tokio::fs::create_dir_all(&run)
            .await
            .map_err(|e| format!("{}: {e}", run.display()))?;
        let id = self.seq.fetch_add(1, Ordering::SeqCst);
        let cfg_path = run.join(format!(
            "{}-{}-dry{id}.json",
            sanitize(&spec.name),
            std::process::id()
        ));
        let mut wcfg = self.worker_config(spec);
        wcfg.reclaim = reclaim.clone();
        let json = serde_json::to_vec_pretty(&wcfg).map_err(|e| e.to_string())?;
        tokio::fs::write(&cfg_path, json)
            .await
            .map_err(|e| e.to_string())?;
        let out = Command::new(&self.cfg.worker_exe)
            .arg("dry-run")
            .arg("--config")
            .arg(&cfg_path)
            .output()
            .await;
        let _ = tokio::fs::remove_file(&cfg_path).await;
        let out = out.map_err(|e| format!("starting {}: {e}", self.cfg.worker_exe.display()))?;
        if !out.status.success() {
            return Err(error_reason(&String::from_utf8_lossy(&out.stderr)));
        }
        serde_json::from_slice(&out.stdout).map_err(|e| format!("dry run output: {e}"))
    }

    async fn spawn(&self, spec: &LoadSpec, copy: u32) -> Result<Arc<Worker>, String> {
        let run = self.cfg.home.join("run");
        let logs = self.cfg.home.join("logs");
        let sockets = socket_dir();
        for d in [&run, &logs, &sockets] {
            tokio::fs::create_dir_all(d)
                .await
                .map_err(|e| format!("{}: {e}", d.display()))?;
        }
        let id = format!(
            "{}-{}",
            std::process::id(),
            self.seq.fetch_add(1, Ordering::SeqCst)
        );
        // Unix socket paths are limited to ~108 bytes, so sockets live in a
        // short runtime directory rather than under AIE_HOME.
        let socket = sockets.join(format!("w{id}.sock"));
        if socket.as_os_str().len() >= 104 {
            return Err(format!(
                "socket path {} is too long for a Unix socket; set XDG_RUNTIME_DIR to a short directory",
                socket.display()
            ));
        }
        let cfg_path = run.join(format!("{}-{id}.json", sanitize(&spec.name)));
        // `@` never appears in a sanitized name, so a copy's log can't
        // share a path with another model's
        let log_path = if copy == 0 {
            logs.join(format!("{}.log", sanitize(&spec.name)))
        } else {
            logs.join(format!("{}@copy{copy}.log", sanitize(&spec.name)))
        };
        let wcfg = self.worker_config(spec);
        let json = serde_json::to_vec_pretty(&wcfg).map_err(|e| e.to_string())?;
        tokio::fs::write(&cfg_path, json)
            .await
            .map_err(|e| e.to_string())?;
        rotate_log(&log_path);
        let log =
            std::fs::File::create(&log_path).map_err(|e| format!("{}: {e}", log_path.display()))?;

        let mut cmd = if self.swap_free_scope {
            // `systemd-run --scope` execs the worker: same PID, own cgroup.
            let mut c = Command::new("systemd-run");
            c.args([
                "--user",
                "--scope",
                "-q",
                "--collect",
                "-p",
                "MemorySwapMax=0",
            ])
            .arg(&self.cfg.worker_exe);
            c
        } else {
            Command::new(&self.cfg.worker_exe)
        };
        let gpus = spec.copies().gpus_of(copy).map(<[u32]>::to_vec);
        if let Some(gpus) = &gpus {
            // the copy sees only its GPUs, numbered from 0 in the order
            // given; one variable per backend (CUDA, ROCm, Vulkan)
            for var in [
                "CUDA_VISIBLE_DEVICES",
                "HIP_VISIBLE_DEVICES",
                "GGML_VK_VISIBLE_DEVICES",
            ] {
                let inherited = std::env::var(var).ok();
                cmd.env(var, narrow(inherited.as_deref(), gpus)?);
            }
        }
        for (key, value) in candle_env(spec.backend(), self.candle_threads(spec)) {
            cmd.env(key, value);
        }
        let mut child = cmd
            .arg("worker")
            .arg("--config")
            .arg(&cfg_path)
            .arg("--socket")
            .arg(&socket)
            .stdout(log.try_clone().map_err(|e| e.to_string())?)
            .stderr(log)
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| format!("starting {}: {e}", self.cfg.worker_exe.display()))?;
        let pid = child.id();

        let deadline = Instant::now() + self.cfg.load_timeout;
        let (client, status) = loop {
            if let Some(code) = child.try_wait().map_err(|e| e.to_string())? {
                let why = load_failure(
                    &spec.name,
                    &code.to_string(),
                    gpus.as_deref(),
                    &tail(&log_path, 40),
                );
                // a refusal is no crash: say why instead
                if why.contains(aie_plan::fit::DOESNT_FIT) {
                    eprintln!("{} {why}", aie_sys::rfc3339(SystemTime::now()));
                } else {
                    report_exit(&spec.name, copy, pid, code, &log_path);
                }
                return Err(why);
            }
            if Instant::now() > deadline {
                let _ = child.kill().await;
                return Err(format!(
                    "loading {} timed out after {:?}",
                    spec.name, self.cfg.load_timeout
                ));
            }
            if socket.exists()
                && let Ok(mut c) = aie_worker::connect(&socket).await
                && let Ok(st) = c.status(StatusRequest {}).await
            {
                break (c, st.into_inner());
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        };
        let w = Arc::new(Worker {
            name: spec.name.clone(),
            copy,
            gpus,
            placement: placement_key(&spec.placement),
            model_path: spec.path.clone(),
            codec: spec.codec.clone(),
            n_ctx: status.n_ctx,
            status,
            loaded_at: SystemTime::now(),
            socket,
            log_path,
            pid_at_start: pid,
            reported: AtomicBool::new(false),
            child: Mutex::new(child),
            client,
            last_used: StdMutex::new(Instant::now()),
            keep_alive: StdMutex::new(Some(self.cfg.keep_alive)),
            // claimed for the request that started it
            active: AtomicUsize::new(1),
            retired: AtomicBool::new(false),
            outdated: AtomicBool::new(false),
        });
        self.workers
            .lock()
            .await
            .entry(spec.name.clone())
            .or_default()
            .push(w.clone());
        for warning in &w.status.warnings {
            eprintln!("{}: warning: {warning}", w.name);
        }
        let own_rows = spec.bundle.is_some() || spec.backend() == aie_plan::Backend::Candle;
        tokio::spawn(crate::usage::log_ready(w.clone(), own_rows));
        Ok(w)
    }

    /// Stop all of a model's copies. Returns whether any was running.
    pub async fn unload(&self, name: &str) -> bool {
        let Some(ws) = self.workers.lock().await.remove(name) else {
            return false;
        };
        // all copies at once, each bounded: a hung worker delays the stop by
        // UNLOAD_SAVE_LIMIT, not by 5 s per copy
        futures_util::future::join_all(ws.iter().map(|w| self.save_profile(w, UNLOAD_SAVE_LIMIT)))
            .await;
        self.forget_saved(name, None);
        for w in &ws {
            stop(w).await;
        }
        !ws.is_empty()
    }

    /// Stop one copy.
    async fn unload_one(&self, w: &Arc<Worker>) {
        self.forget(w).await;
        self.save_profile(w, UNLOAD_SAVE_LIMIT).await;
        // the save recorded its time again; the copy is going away
        self.forget_saved(&w.name, Some(w.copy));
        stop(w).await;
    }

    /// Unload this copy if no request is using it (keep_alive 0 at the end
    /// of a request: the model's other copies may still be serving).
    pub async fn unload_if_idle(&self, w: &Arc<Worker>) {
        if self.retire_if_idle(w) {
            self.unload_one(w).await;
        }
    }

    /// Unload this copy, held by a preset or not, so that it is read anew (a
    /// pull or repair replaced its files): now if no request is using it, else
    /// once it is idle ([`Manager::reap`]).
    pub async fn unload_outdated_if_idle(&self, w: &Arc<Worker>) {
        w.outdated.store(true, Ordering::SeqCst);
        if self.retire_unused(w) {
            self.unload_one(w).await;
        }
    }

    /// Unload every worker not serving a request. Returns how many.
    pub async fn unload_idle(&self) -> usize {
        let idle: Vec<Arc<Worker>> = self
            .list()
            .await
            .into_iter()
            .filter(|w| self.retire_if_idle(w))
            .collect();
        for w in &idle {
            self.unload_one(w).await;
        }
        idle.len()
    }

    /// Every running worker, copies of a model together.
    pub async fn list(&self) -> Vec<Arc<Worker>> {
        let mut v: Vec<Arc<Worker>> = self
            .workers
            .lock()
            .await
            .values()
            .flatten()
            .cloned()
            .collect();
        v.sort_by(|a, b| (&a.name, a.copy).cmp(&(&b.name, b.copy)));
        v
    }

    /// A model's first running copy.
    pub async fn get(&self, name: &str) -> Option<Arc<Worker>> {
        self.copies(name).await.into_iter().next()
    }

    /// A model's running copies, by copy number.
    pub async fn copies(&self, name: &str) -> Vec<Arc<Worker>> {
        let mut v = self.alive(name).await;
        v.sort_by_key(|w| w.copy);
        v
    }

    /// Unload idle workers whose keep-alive has run out; call periodically.
    pub async fn reap(&self) {
        // report a worker that died while idle now, not at the next request
        let names: Vec<String> = self.workers.lock().await.keys().cloned().collect();
        for n in names {
            self.alive(&n).await;
        }
        // keep the routing profiles of running models fresh, in case the
        // daemon or a worker dies before it can save at unload
        if self.cfg.routing_profiles {
            let mut due = Vec::new();
            for w in self.list().await {
                let is_due = {
                    let mut saved = self.profile_saved.lock().unwrap();
                    let at = saved
                        .entry((w.name.clone(), w.copy))
                        .or_insert_with(Instant::now);
                    at.elapsed() >= PROFILE_EVERY
                };
                if is_due && !w.retired.load(Ordering::SeqCst) {
                    due.push(w);
                }
            }
            // concurrently and bounded, so one hung worker can't hold up the tick
            futures_util::future::join_all(
                due.iter().map(|w| self.save_profile(w, TICK_SAVE_LIMIT)),
            )
            .await;
        }
        let expired: Vec<Arc<Worker>> = self
            .list()
            .await
            .into_iter()
            .filter(|w| {
                let expired = match *w.keep_alive.lock().unwrap() {
                    Some(ka) => w.last_used.lock().unwrap().elapsed() >= ka,
                    None => false,
                };
                (w.outdated.load(Ordering::SeqCst) && self.retire_unused(w))
                    || (expired && self.retire_if_idle(w))
            })
            .collect();
        for w in &expired {
            self.unload_one(w).await;
        }
    }

    pub async fn shutdown(&self) {
        let names: Vec<String> = self.workers.lock().await.keys().cloned().collect();
        for n in names {
            self.unload(&n).await;
        }
    }
}

/// A claimed copy lent to a request.
fn lend(w: Arc<Worker>, keep_alive: Option<Duration>) -> Lease {
    *w.keep_alive.lock().unwrap() = keep_alive;
    *w.last_used.lock().unwrap() = Instant::now();
    Lease(w)
}

impl Worker {
    pub(crate) fn is_retired(&self) -> bool {
        self.retired.load(Ordering::SeqCst)
    }

    /// Whether it is what `spec` would load. An intent's context is part of
    /// its placement: a model with more than asked for is loaded again, since
    /// the memory may be meant for another.
    pub(crate) fn serves(&self, spec: &LoadSpec) -> bool {
        !self.outdated.load(Ordering::SeqCst)
            && self.placement == placement_key(&spec.placement)
            && self.n_ctx >= spec.n_ctx
    }

    /// The placement it was loaded with.
    pub(crate) fn loaded_placement(&self) -> Option<Placement> {
        serde_json::from_str(&self.placement).ok()
    }
}

/// A placement in a comparable form.
fn placement_key(p: &Placement) -> String {
    serde_json::to_string(p).unwrap_or_default()
}

/// The `*_VISIBLE_DEVICES` value that shows a copy the GPUs `gpus`, which
/// are numbered as the daemon sees them: through the daemon's own value of
/// the variable (`inherited`) when it has one.
fn narrow(inherited: Option<&str>, gpus: &[u32]) -> Result<String, String> {
    let ids: Vec<String> = match inherited.map(str::trim).filter(|v| !v.is_empty()) {
        None => gpus.iter().map(u32::to_string).collect(),
        Some(v) => {
            let visible: Vec<&str> = v.split(',').map(str::trim).collect();
            gpus.iter()
                .map(|g| {
                    visible
                        .get(*g as usize)
                        .map(|d| d.to_string())
                        .ok_or_else(|| {
                            format!(
                                "copies.gpus names GPU {g}, but the daemon sees only {} ({v})",
                                visible.len()
                            )
                        })
                })
                .collect::<Result<_, _>>()?
        }
    };
    Ok(ids.join(","))
}

fn aie_llama_pin_defaults() -> aie_worker::PinOptions {
    aie_worker::PinOptions {
        mlock: true,
        hugepages: true,
        // CUDA registration when the worker has a GPU (driver speed-up; the
        // worker drops it otherwise). Locking is the OS-level backstop.
        cuda_register: true,
        ..Default::default()
    }
}

/// Whether the worker's process has exited. If it did so by itself, say so,
/// once ([`stop`] marks the ones it ends as reported).
fn exited(w: &Worker, child: &mut Child) -> bool {
    let Ok(Some(status)) = child.try_wait() else {
        return false;
    };
    if !w.reported.swap(true, Ordering::SeqCst) {
        report_exit(&w.name, w.copy, w.pid_at_start, status, &w.log_path);
    }
    true
}

/// Whether a request that `w` refused with `s` failed because the worker's
/// process is ending: its connection is lost, or it said that it restarts.
/// Waits for the exit, so that the next lease starts a fresh worker.
pub(crate) async fn is_ending(w: &Worker, s: &tonic::Status) -> bool {
    use std::error::Error;
    // it says so up to 5 s before it exits; a lost connection comes at the end
    let limit = if s.message().ends_with(aie_worker::RESTARTS) {
        Duration::from_secs(7)
    } else if s.source().is_some() {
        Duration::from_secs(2)
    } else {
        return false; // the worker's own answer
    };
    let until = Instant::now() + limit;
    loop {
        if exited(w, &mut *w.child.lock().await) {
            return true;
        }
        if Instant::now() >= until {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// One line on the daemon's stderr about a worker that exited by itself,
/// with what its log says about it (the next start of that copy moves the log away).
fn report_exit(
    name: &str,
    copy: u32,
    pid: Option<u32>,
    status: std::process::ExitStatus,
    log: &Path,
) {
    let pid = pid.map_or_else(|| "unknown".into(), |p| p.to_string());
    eprintln!(
        "{} worker of {name} (copy {copy}, PID {pid}) exited by itself: {status}; its log {} says: {}",
        aie_sys::rfc3339(SystemTime::now()),
        log.display(),
        last_words(&tail(log, usize::MAX)),
    );
}

/// Why the worker ended, as far as its log says and the daemon's log may
/// repeat: where threads panicked, and the engine's last words. The rest is
/// left out, as a panic's message can quote the text it choked on (a prompt).
fn last_words(log: &str) -> String {
    let words = log.lines().filter_map(|line| {
        if line.starts_with("fatal: the batching engine ") {
            return Some(line.chars().take(300).collect());
        }
        // `thread 'x' (12) panicked at src/a.rs:1:2:`, the message after it
        let at = line
            .strip_prefix("thread '")?
            .split_once(" panicked at ")?
            .1
            .strip_suffix(':')?;
        let mut parts = at.rsplitn(3, ':');
        let number = |s: Option<&str>| s.is_some_and(|s| s.parse::<u32>().is_ok());
        (number(parts.next()) && number(parts.next()) && !at.contains(' '))
            .then(|| format!("panicked at {at}"))
    });
    let mut words: Vec<String> = words.collect();
    words.dedup();
    if words.is_empty() {
        return "nothing about it".into();
    }
    words.split_off(words.len().saturating_sub(4)).join(" | ")
}

/// Earlier logs kept of a worker: `<log>.1` (the last run) to `<log>.3`.
const OLD_LOGS: u32 = 3;

/// Move a worker's log out of the way of its next start, so that what a
/// crashed one said is not lost. A failure only costs the old log.
fn rotate_log(log: &Path) {
    if !std::fs::metadata(log).is_ok_and(|m| m.len() > 0) {
        return;
    }
    let old = |n: u32| {
        let mut p = log.as_os_str().to_owned();
        if n > 0 {
            p.push(format!(".{n}"));
        }
        PathBuf::from(p)
    };
    for n in (1..=OLD_LOGS).rev() {
        match std::fs::rename(old(n - 1), old(n)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                eprintln!("rotating {}: {e}", old(n - 1).display());
            }
            _ => {}
        }
    }
}

async fn stop(w: &Worker) {
    let mut child = w.child.lock().await;
    if !exited(w, &mut child)
        && let Some(pid) = child.id()
    {
        // from here its exit is our doing, also for someone who looked the
        // worker up before it was taken off the list
        w.reported.store(true, Ordering::SeqCst);
        // SIGTERM first, then SIGKILL if it lingers.
        let _ = aie_sys::terminate(pid);
        if tokio::time::timeout(Duration::from_secs(5), child.wait())
            .await
            .is_err()
        {
            let _ = child.kill().await;
        }
    }
    let _ = std::fs::remove_file(&w.socket);
}

/// Where worker sockets go: `$XDG_RUNTIME_DIR/ai-engine` or `/tmp/aie-<uid>`.
fn socket_dir() -> PathBuf {
    match std::env::var_os("XDG_RUNTIME_DIR") {
        Some(d) if !d.is_empty() && PathBuf::from(&d).is_dir() => {
            PathBuf::from(d).join("ai-engine")
        }
        _ => PathBuf::from(format!("/tmp/aie-{}", aie_sys::uid())),
    }
}

fn tail(path: &Path, n: usize) -> String {
    let bytes = std::fs::read(path).unwrap_or_default();
    let text = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(n)..].join("\n")
}

/// What the caller of a failed load is told: the end of the worker's log, or,
/// where it was refused for lack of memory, only why.
fn load_failure(name: &str, code: &str, gpus: Option<&[u32]>, log: &str) -> String {
    let reason = error_reason(log);
    if !log.contains("error: ") || !reason.contains(aie_plan::fit::DOESNT_FIT) {
        let last: Vec<&str> = log.lines().collect();
        let last = last[last.len().saturating_sub(12)..].join("\n");
        return format!("loading {name} failed ({code}):\n{last}");
    }
    // a copy limited to some GPUs numbers them from 0
    let numbers = match gpus {
        Some(g) => {
            let g: Vec<String> = g
                .iter()
                .enumerate()
                .map(|(k, n)| format!("its GPU {k} is GPU {n}"))
                .collect();
            format!(" (this copy numbers its GPUs from 0: {})", g.join(", "))
        }
        None => String::new(),
    };
    format!("loading {name} failed: {reason}{numbers}")
}

/// The reason from a CLI's stderr, on one line: what follows its last
/// `error: `, which may span lines (the fit report). For a fit report, only
/// the devices that don't fit are kept. Callers add the model's name.
fn error_reason(stderr: &str) -> String {
    let start = stderr.rfind("error: ").map_or(0, |i| i + "error: ".len());
    let lines: Vec<String> = stderr[start..]
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|l| !l.is_empty())
        .collect();
    let short: Vec<String> = lines
        .iter()
        .filter(|l| l.ends_with("DOES NOT FIT"))
        .map(|l| l.trim_end_matches("DOES NOT FIT").trim_end().to_string())
        .collect();
    match lines.first() {
        Some(head) if !short.is_empty() => format!("{head} {}", short.join("; ")),
        _ => lines.join("; "),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn speech_synthesis_takes_four_threads_unless_told() {
        use aie_speech::{Listener::Whisper, Talker::Phonon};
        use aie_worker::Bundle::{Listen, Speak};
        assert_eq!(candle_threads(0, Some(Speak(Phonon)), 16), 4);
        assert_eq!(candle_threads(0, Some(Speak(Phonon)), 2), 2);
        assert_eq!(candle_threads(12, Some(Speak(Phonon)), 16), 12);
        assert_eq!(candle_threads(0, Some(Listen(Whisper)), 16), 16);
        assert_eq!(candle_threads(0, None, 16), 16);
    }

    #[test]
    fn a_models_profile_is_named_by_its_blob_digest_or_its_path() {
        let d = std::env::temp_dir().join(format!("aie-profkey-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let blobs = d.join("store/blobs/sha256");
        std::fs::create_dir_all(&blobs).unwrap();
        let digest = "ab".repeat(32);
        std::fs::write(blobs.join(&digest), b"x").unwrap();
        std::fs::create_dir_all(d.join("models")).unwrap();
        let link = d.join("models/m.gguf");
        std::os::unix::fs::symlink(blobs.join(&digest), &link).unwrap();
        // through a store link or directly: the digest
        assert_eq!(profile_key(&link), digest);
        assert_eq!(profile_key(&blobs.join(&digest)), digest);
        // a file elsewhere: a hash of where it is, stable, and its own
        let (a, b) = (d.join("a.gguf"), d.join("b.gguf"));
        std::fs::write(&a, b"x").unwrap();
        std::fs::write(&b, b"x").unwrap();
        let (ka, kb) = (profile_key(&a), profile_key(&b));
        assert!(ka.starts_with("path-") && ka.len() == 5 + 32, "{ka}");
        assert_eq!(profile_key(&a), ka);
        assert_ne!(ka, kb);
        // never anything that could leave the profiles directory
        assert!(!ka.contains('/') && !profile_key(Path::new("../x/..")).contains('/'));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn candle_settings_reach_the_worker_and_profiles_can_be_switched_off() {
        let home = std::env::temp_dir().join("aie-workers-test-settings");
        let mut spec = LoadSpec {
            name: "m".into(),
            path: home.join("m.gguf"),
            vision: None,
            placement: Placement::Auto {
                n_ctx_min: 512,
                margin: 0,
            },
            n_ctx: 512,
            sharing: Sharing::default(),
            bundle: None,
            codec: None,
            generation: None,
        };
        let mut cfg = Config::new(home.clone());
        let on = Manager::new(cfg.clone()).worker_config(&spec);
        assert!(on.candle.drop_page_cache);
        let want = home
            .join("profiles")
            .join(format!("{}.json", profile_key(&spec.path)));
        assert_eq!(on.candle.routing_profile, Some(want));
        cfg.candle_drop_page_cache = false;
        cfg.routing_profiles = false;
        let sharing = |c: &aie_worker::Config| (c.candle.reply_share, c.candle.shared_chunk_tokens);
        assert_eq!(sharing(&on), (1.0 / 3.0, 512));
        spec.sharing = Sharing {
            reply_share: Some(0.5),
            chunk_tokens: Some(256),
        };
        let off = Manager::new(cfg).worker_config(&spec);
        assert!(!off.candle.drop_page_cache);
        assert_eq!(off.candle.routing_profile, None);
        // and the setting survives the trip to the worker as JSON
        let back: aie_worker::Config =
            serde_json::from_str(&serde_json::to_string(&off).unwrap()).unwrap();
        assert!(!back.candle.drop_page_cache);
        assert_eq!(sharing(&back), (0.5, 256));
    }

    #[test]
    fn candle_gets_the_threads_of_one_socket() {
        use aie_worker::numa::{Node, Topology};
        let topo = |sizes: &[u32]| Topology {
            nodes: sizes
                .iter()
                .zip(0..)
                .map(|(&n, id)| Node {
                    id,
                    cpus: (0..n).collect(),
                    cpulist: String::new(),
                    total: 0,
                    free: 0,
                })
                .collect(),
        };
        assert_eq!(socket_threads(&topo(&[16, 16]), None, 32), 16);
        assert_eq!(socket_threads(&topo(&[16, 8]), Some(0), 24), 16);
        assert_eq!(socket_threads(&topo(&[16, 8]), None, 24), 8);
        // fewer may be used than the socket has
        assert_eq!(socket_threads(&topo(&[16, 16]), None, 4), 4);
        // a memory-only node, and a kernel that names no CPUs
        assert_eq!(socket_threads(&topo(&[8, 0]), None, 8), 8);
        assert_eq!(socket_threads(&topo(&[0]), None, 6), 6);
    }

    #[test]
    fn only_a_candle_worker_gets_thread_variables() {
        use aie_plan::Backend;
        assert!(candle_env(Backend::Llama, 8).is_empty());
        assert_eq!(candle_env(Backend::Auto, 8), candle_env(Backend::Candle, 8));
        let env = candle_env(Backend::Candle, 8);
        assert_eq!(
            env,
            [
                ("RAYON_NUM_THREADS", "8".to_string()),
                ("CANDLE_NUM_THREADS", "8".to_string())
            ]
        );
    }

    #[test]
    fn old_logs_are_kept_three_deep() {
        let d = std::env::temp_dir().join(format!("aie-rotate-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let log = d.join("m.log");
        rotate_log(&log); // nothing there yet
        for run in 1..=5 {
            rotate_log(&log);
            std::fs::write(&log, format!("run {run}")).unwrap();
        }
        let read = |name: &str| std::fs::read_to_string(d.join(name)).unwrap();
        assert_eq!(read("m.log"), "run 5");
        assert_eq!(read("m.log.1"), "run 4");
        assert_eq!(read("m.log.2"), "run 3");
        assert_eq!(read("m.log.3"), "run 2");
        assert!(!d.join("m.log.4").exists());
        // an empty log (a start that said nothing) pushes nothing out
        std::fs::write(&log, "").unwrap();
        rotate_log(&log);
        assert_eq!(read("m.log.1"), "run 4");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_reported_log_quotes_no_panic_message() {
        let text = "2024 secret\nnote: secret\nthread 'x' panicked at secret\n".repeat(30);
        let log = format!(
            "loaded secret\nthread 'x' (7) panicked at src/a.rs:1:2:\nbyte 1 is inside `secret\n{text}`\n\
             fatal: the batching engine failed: why\nfatal: the batching engine failed: why\n"
        );
        assert_eq!(
            last_words(&log),
            "panicked at src/a.rs:1:2 | fatal: the batching engine failed: why"
        );
        assert_eq!(last_words("loaded\n"), "nothing about it");
    }

    #[test]
    fn copy_gpus_go_through_the_daemons_own_visible_devices() {
        assert_eq!(narrow(None, &[1, 0]).unwrap(), "1,0");
        assert_eq!(narrow(Some(""), &[1]).unwrap(), "1");
        assert_eq!(narrow(Some("2,3"), &[1]).unwrap(), "3");
        assert_eq!(
            narrow(Some("GPU-a, GPU-b"), &[1, 0]).unwrap(),
            "GPU-b,GPU-a"
        );
        assert!(narrow(Some("2,3"), &[2]).is_err());
    }

    #[test]
    fn error_reasons_are_one_line_and_name_what_does_not_fit() {
        let fit = "llama log noise\nerror: this placement doesn't fit:\nRAM          15000 MiB needed of      7000 free (weights 600, KV 14000, expert cache 0, overhead 256)  DOES NOT FIT\ndisk             0 MiB mapped (may be dropped from RAM)\n";
        assert_eq!(
            super::error_reason(fit),
            "this placement doesn't fit: RAM 15000 MiB needed of 7000 free (weights 600, KV 14000, expert cache 0, overhead 256)"
        );
        assert_eq!(
            super::error_reason("error: GPU 3 doesn't exist (this machine has 0)\n"),
            "GPU 3 doesn't exist (this machine has 0)"
        );
    }

    #[tokio::test]
    async fn nothing_probes_while_a_model_loads() {
        let m = Manager::new(Config::new(std::env::temp_dir().join("aie-workers-test")));
        let load = m.loading.lock().await;
        assert_eq!(m.unless_loading(async { unreachable!() }).await, None::<()>);
        drop(load);
        assert_eq!(m.unless_loading(async { 1 }).await, Some(1));
    }

    #[test]
    fn a_refused_load_says_only_why() {
        let log =
            "warning: x\nerror: this placement doesn't fit: GPU 0 needs 9 MiB and has 1 MiB free\n";
        let e = load_failure("m", "exit status: 1", None, log);
        assert_eq!(
            e,
            "loading m failed: this placement doesn't fit: GPU 0 needs 9 MiB and has 1 MiB free"
        );
        assert_eq!(crate::ApiError::load(e).0, 507);
        let e = load_failure("m", "exit status: 1", Some(&[2]), log);
        assert!(e.ends_with("its GPU 0 is GPU 2)"), "{e}");
        let e = load_failure("m", "signal: 9", None, "a\nb");
        assert_eq!(e, "loading m failed (signal: 9):\na\nb");
        assert_eq!(crate::ApiError::load(e).0, 500);
    }

    /// A worker that is not running anything real: a child process that
    /// only sleeps (so it counts as alive), a client that never connects, and a status saying how many
    /// requests it runs at once (0 = a worker that never said, like an old
    /// one).
    async fn fake(name: &str, copy: u32, max_batch: u32, active: usize) -> Arc<Worker> {
        let child = Command::new("sleep")
            .arg("60")
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let channel = tonic::transport::Endpoint::from_static("http://127.0.0.1:1").connect_lazy();
        Arc::new(Worker {
            name: name.into(),
            copy,
            gpus: None,
            placement: String::new(),
            model_path: PathBuf::new(),
            codec: None,
            status: StatusReply {
                max_batch,
                ..Default::default()
            },
            loaded_at: SystemTime::now(),
            n_ctx: 0,
            socket: PathBuf::new(),
            log_path: PathBuf::new(),
            pid_at_start: None,
            reported: AtomicBool::new(false),
            child: Mutex::new(child),
            client: WorkerClient::new(channel),
            last_used: StdMutex::new(Instant::now()),
            keep_alive: StdMutex::new(None),
            active: AtomicUsize::new(active),
            retired: AtomicBool::new(false),
            outdated: AtomicBool::new(false),
        })
    }

    /// Put a fake copy of `spec`'s model, loaded as `spec` says, among the
    /// manager's.
    pub(crate) async fn insert_fake(m: &Manager, spec: &LoadSpec, copy: u32) -> Arc<Worker> {
        let mut w = fake(&spec.name, copy, 1, 0).await;
        let inner = Arc::get_mut(&mut w).expect("not shared yet");
        inner.n_ctx = spec.n_ctx;
        inner.placement = placement_key(&spec.placement);
        let mut all = m.workers.lock().await;
        all.entry(spec.name.clone()).or_default().push(w.clone());
        w
    }

    fn spec(name: &str, n_ctx: u32) -> LoadSpec {
        LoadSpec {
            name: name.into(),
            path: PathBuf::new(),
            vision: None,
            placement: Placement::Auto {
                n_ctx_min: 0,
                margin: 0,
            },
            n_ctx,
            sharing: Sharing::default(),
            bundle: None,
            codec: None,
            generation: None,
        }
    }

    #[tokio::test]
    async fn a_retired_copy_takes_no_new_request_while_it_drains() {
        let m = manager();
        let w = insert_fake(&m, &spec("m", 0), 0).await;
        w.active.store(1, Ordering::SeqCst);
        let lease = Lease(w.clone());
        let (m2, ws) = (m.clone(), [w.clone()]);
        let drain =
            tokio::spawn(async move { m2.retire_and_stop(&ws, Duration::from_secs(60)).await });
        tokio::time::sleep(Duration::from_millis(100)).await;
        // still serving the one it had, and no other
        assert!(!drain.is_finished());
        assert!(w.pid().await.is_some());
        assert!(m.claim_running("m", 0, None, None).await.is_none());
        assert!(m.claim_copy(&spec("m", 0), 0).await.is_none());
        drop(lease);
        drain.await.unwrap();
        assert!(m.list().await.is_empty());
    }

    #[tokio::test]
    async fn a_drain_gives_up_at_its_time_limit() {
        let m = manager();
        let w = insert_fake(&m, &spec("m", 0), 0).await;
        w.active.store(1, Ordering::SeqCst);
        let start = Instant::now();
        m.retire_and_stop(std::slice::from_ref(&w), Duration::from_millis(100))
            .await;
        assert!(start.elapsed() >= Duration::from_millis(100));
        assert!(m.list().await.is_empty());
        assert!(w.child.lock().await.try_wait().unwrap().is_some());
    }

    #[tokio::test]
    async fn a_held_model_is_unloaded_neither_by_keep_alive_nor_to_make_room() {
        let m = manager();
        let w = insert_fake(&m, &spec("m", 0), 0).await;
        *w.keep_alive.lock().unwrap() = Some(Duration::ZERO);
        m.hold(["m".to_string()].into());
        m.reap().await;
        assert_eq!(m.unload_idle().await, 0);
        m.unload_if_idle(&w).await;
        assert_eq!(m.list().await.len(), 1);
        // released: ordinary keep-alive, not the zero seen meanwhile
        m.release_held().await;
        m.reap().await;
        assert_eq!(m.list().await.len(), 1);
        assert_eq!(m.unload_idle().await, 1);
        // a pull or repair replaces even a held model's copy
        let w = insert_fake(&m, &spec("m", 0), 0).await;
        m.hold(["m".to_string()].into());
        w.active.store(1, Ordering::SeqCst);
        m.unload_outdated_if_idle(&w).await;
        assert_eq!(m.list().await.len(), 1);
        assert!(!w.serves(&spec("m", 0)));
        // once its request is done
        drop(Lease(w));
        m.reap().await;
        assert!(m.list().await.is_empty());
    }

    #[tokio::test]
    async fn a_retired_copy_with_less_context_causes_no_reload() {
        let m = manager();
        let old = insert_fake(&m, &spec("m", 100), 0).await;
        old.retired.store(true, Ordering::SeqCst);
        insert_fake(&m, &spec("m", 200), 0).await;
        let got = m.lease_for(&spec("m", 200), None, None).await.unwrap();
        assert_eq!(got.n_ctx, 200);
        assert_eq!(m.list().await.len(), 2);
    }

    #[tokio::test]
    async fn a_load_queued_when_a_switch_begins_is_stale() {
        let m = manager();
        let loading = m.loading.lock().await;
        let m2 = m.clone();
        let queued = tokio::spawn(async move {
            let mut s = spec("m", 0);
            s.generation = Some(m2.generation());
            m2.lease_for(&s, None, None).await.map(|_| ())
        });
        tokio::time::sleep(Duration::from_millis(100)).await;
        m.new_generation();
        // without waiting for the lock, which the switch keeps
        assert_eq!(queued.await.unwrap(), Err(LoadError::Stale));
        drop(loading);
    }

    fn manager() -> Arc<Manager> {
        Manager::new(Config::new(std::env::temp_dir().join("aie-workers-test")))
    }

    #[tokio::test]
    async fn a_worker_loaded_from_other_files_is_replaced_once_idle() {
        let m = manager();
        let spec = spec("m", 0);
        // serving a request when a pull replaces what it loaded from
        let old = insert_fake(&m, &spec, 0).await;
        old.active.store(1, Ordering::SeqCst);
        m.unload_outdated_if_idle(&old).await;
        assert!(m.claim_copy(&spec, 0).await.is_none());
        assert!(m.claim_running("m", 0, None, None).await.is_none());
        let wait = Duration::from_millis(200);
        let replaced = tokio::time::timeout(wait, m.drop_outdated(&spec)).await;
        assert!(replaced.is_err(), "it was busy");
        assert!(!old.is_retired());
        old.active.store(0, Ordering::SeqCst);
        m.drop_outdated(&spec).await.unwrap();
        assert!(old.is_retired());
        assert!(m.alive("m").await.is_empty());
    }

    #[tokio::test]
    async fn a_copy_runs_as_many_requests_as_its_batch_and_queues_the_rest() {
        // llama.cpp says 1; an old or silent worker counts as 1 too
        for max_batch in [0, 1] {
            let w = fake("m", 0, max_batch, 0).await;
            assert_eq!((w.capacity(), w.is_full(), w.queued()), (1, false, 0));
            w.active.store(1, Ordering::SeqCst);
            assert_eq!((w.is_full(), w.queued(), w.active()), (true, 0, 1));
            w.active.store(3, Ordering::SeqCst);
            assert_eq!((w.queued(), w.active(), w.running()), (2, 1, 3));
        }
        let w = fake("m", 0, 4, 3).await;
        assert_eq!((w.capacity(), w.is_full(), w.queued()), (4, false, 0));
        w.active.store(4, Ordering::SeqCst);
        assert!(w.is_full() && w.is_busy());
        w.active.store(6, Ordering::SeqCst);
        assert_eq!((w.queued(), w.active()), (2, 4));
    }

    #[tokio::test]
    async fn a_copys_places_fill_before_another_copy_is_started() {
        let m = manager();
        let first = fake("m", 0, 2, 0).await;
        let mut live = vec![first.clone()];
        // two places on the one copy, though two copies are allowed
        assert_eq!(m.claim(&live, 2).unwrap().copy, 0);
        assert_eq!(m.claim(&live, 2).unwrap().copy, 0);
        // full: start the second copy
        assert!(m.claim(&live, 2).is_none());
        live.push(fake("m", 1, 2, 0).await);
        assert_eq!(m.claim(&live, 2).unwrap().copy, 1);
        // the first copy has room again once a request ends
        first.active.fetch_sub(1, Ordering::SeqCst);
        assert_eq!(m.claim(&live, 2).unwrap().copy, 0);
        // all full and no more copies allowed: queue on the least loaded
        let _ = m.claim(&live, 2);
        let w = m.claim(&live, 2).unwrap();
        assert_eq!((w.copy, w.queued()), (0, 1));
    }

    #[tokio::test]
    async fn llama_copies_are_claimed_one_request_each_as_before() {
        let m = manager();
        let live = vec![fake("m", 0, 1, 0).await, fake("m", 1, 1, 0).await];
        assert_eq!(m.claim(&live, 2).unwrap().copy, 0);
        assert_eq!(m.claim(&live, 2).unwrap().copy, 1);
        // both busy: the one with fewer, lowest copy first
        assert_eq!(m.claim(&live, 2).unwrap().copy, 0);
        assert_eq!(live[0].queued(), 1);
        // one copy allowed and it is busy: the request queues behind it
        let one = vec![fake("n", 0, 1, 1).await];
        assert_eq!(m.claim(&one, 1).unwrap().queued(), 1);
        // more copies allowed: start one instead
        assert!(m.claim(&one, 2).is_none());
    }

    #[tokio::test]
    async fn a_session_stays_on_its_copy_even_when_it_is_full() {
        let m = manager();
        let full = fake("m", 1, 2, 2).await;
        m.workers
            .lock()
            .await
            .insert("m".into(), vec![fake("m", 0, 2, 0).await, full.clone()]);
        let spec = LoadSpec {
            name: "m".into(),
            path: PathBuf::new(),
            vision: None,
            placement: Placement::Auto {
                n_ctx_min: 0,
                margin: 0,
            },
            n_ctx: 0,
            sharing: Sharing::default(),
            bundle: None,
            codec: None,
            generation: None,
        };
        let got = m.claim_copy(&spec, 1).await.unwrap();
        assert_eq!((got.copy, got.queued()), (1, 1));
        assert!(m.claim_copy(&spec, 5).await.is_none());
    }
}
