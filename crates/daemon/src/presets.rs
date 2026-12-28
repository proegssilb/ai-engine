//! Presets: named sets of models, each with a placement. Activating one makes
//! the machine hold exactly that set; with `on_request`, so does a request for
//! a model only it has.
//!
//! A switch keeps what it can serving: a model that fits beside what is
//! leaving loads first, and models that move are moved one at a time.

use crate::workers::{Lease, LoadError, LoadSpec, Worker};
use crate::{ApiError, Daemon, Resolved, apply};
use aie_plan::{Intent, Plan};
use aie_worker::Placement;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};
use tokio::sync::{Mutex, OwnedMutexGuard, watch};
use tokio::task::JoinHandle;

/// One model of a preset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    pub model: String,
    /// Without one, the model's saved placement, else automatic.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intent: Option<Intent>,
    /// Only without an intent, which has its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_ctx: Option<u32>,
    /// Placed by the engine even where a placement is saved. Not with an
    /// intent.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub automatic: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Preset {
    #[serde(default)]
    pub on_request: bool,
    pub models: Vec<Entry>,
}

impl Preset {
    pub fn entry(&self, model: &str) -> Option<&Entry> {
        self.models.iter().find(|e| e.model == model)
    }
}

/// What a switch did.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct SwitchResult {
    /// The preset switched to; `None` when deactivated.
    pub preset: Option<String>,
    pub kept: Vec<String>,
    pub loaded: Vec<String>,
    pub unloaded: Vec<String>,
    pub failed: Vec<Failure>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Failure {
    pub model: String,
    pub error: String,
}

/// The activated version of a preset: editing its file changes nothing until
/// it is activated again.
#[derive(Clone, Debug)]
struct Active {
    name: String,
    preset: Arc<Preset>,
    since: Instant,
}

#[derive(Default)]
struct State {
    active: Option<Active>,
    /// The preset a switch is preparing or making: not to be deleted.
    target: Option<String>,
    /// Set once the switch has been checked and may change things.
    switching: Option<String>,
    last: Option<SwitchResult>,
}

pub struct Presets {
    /// One switch at a time, in the order asked; also held while placements
    /// are applied.
    pub(crate) switch: Arc<Mutex<()>>,
    state: StdMutex<State>,
    /// Sent to when a switch has a worker up, or starts or ends.
    changed: watch::Sender<u64>,
}

impl Default for Presets {
    fn default() -> Self {
        Presets {
            switch: Default::default(),
            state: Default::default(),
            changed: watch::Sender::new(0),
        }
    }
}

impl Presets {
    fn notify(&self) {
        self.changed.send_modify(|n| *n += 1);
    }
}

// --- storage ---

fn check_name(name: &str) -> Result<(), ApiError> {
    let ok = (1..=64).contains(&name.len())
        && !name.starts_with('.')
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b));
    if ok {
        Ok(())
    } else {
        Err(ApiError::bad_request(format!(
            "bad preset name {name:?}: 1 to 64 of A-Z a-z 0-9 . _ -, not starting with a dot"
        )))
    }
}

fn dir(home: &Path) -> PathBuf {
    home.join("presets")
}

fn file(home: &Path, name: &str) -> PathBuf {
    dir(home).join(format!("{name}.json"))
}

fn active_file(home: &Path) -> PathBuf {
    home.join("active-preset")
}

fn io(path: &Path, e: std::io::Error) -> ApiError {
    ApiError::internal(format!("{}: {e}", path.display()))
}

/// Write by way of a temporary file, so no reader sees half of it.
fn write_atomically(path: &Path, bytes: &[u8]) -> Result<(), ApiError> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let parent = path.parent().expect("a file in the daemon's home");
    std::fs::create_dir_all(parent).map_err(|e| io(parent, e))?;
    let tmp = parent.join(format!(
        ".tmp-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&tmp, bytes).map_err(|e| io(&tmp, e))?;
    std::fs::rename(&tmp, path).map_err(|e| io(path, e))
}

fn load(home: &Path, name: &str) -> Result<Preset, ApiError> {
    check_name(name)?;
    let path = file(home, name);
    let text = std::fs::read_to_string(&path).map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => ApiError::not_found(format!("no preset {name}")),
        _ => io(&path, e),
    })?;
    serde_json::from_str(&text).map_err(|e| ApiError::internal(format!("{}: {e}", path.display())))
}

fn store(home: &Path, name: &str, preset: &Preset) -> Result<(), ApiError> {
    check_name(name)?;
    let json = serde_json::to_vec_pretty(preset).map_err(|e| ApiError::internal(e.to_string()))?;
    write_atomically(&file(home, name), &json)
}

/// Every readable preset, by name.
fn all(home: &Path) -> Result<Vec<(String, Preset)>, ApiError> {
    let dir = dir(home);
    let entries = match std::fs::read_dir(&dir) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(io(&dir, e)),
    };
    let mut out = Vec::new();
    for e in entries.flatten() {
        let file = e.file_name();
        let Some(name) = file.to_str().and_then(|n| n.strip_suffix(".json")) else {
            continue;
        };
        if check_name(name).is_err() {
            continue;
        }
        match load(home, name) {
            Ok(p) => out.push((name.to_string(), p)),
            // one broken file mustn't hide the others
            Err(e) => eprintln!("preset {name}: {}", e.1),
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

// --- the route decision ---

/// The `on_request` preset to switch to for `model`: of those that have it,
/// the one sharing the most models with `current`, then the first by name.
fn choose<'a>(
    model: &str,
    presets: &'a [(String, Preset)],
    current: &HashSet<String>,
) -> Option<&'a str> {
    presets
        .iter()
        .filter(|(_, p)| p.on_request && p.entry(model).is_some())
        .max_by_key(|(name, p)| {
            let shared = p
                .models
                .iter()
                .filter(|e| current.contains(&e.model))
                .count();
            (shared, std::cmp::Reverse(name))
        })
        .map(|(name, _)| name.as_str())
}

/// How long an on-request switch still waits: it lets the active preset be up
/// `min`, so two clients taking turns can't make the machine do nothing but
/// load.
fn wait_before(up: Option<Duration>, min: Duration) -> Duration {
    up.map_or(Duration::ZERO, |up| min.saturating_sub(up))
}

// --- the order of a switch ---

/// A model a switch has to load.
#[derive(Clone, Debug)]
struct Pending {
    name: String,
    /// Placed by the engine, from what is free: it loads after the others.
    automatic: bool,
    /// Loaded now with another placement, which stops once the new one is up.
    moves: bool,
    /// It didn't load beside the old models: not tried again before they stop.
    tried: bool,
}

/// What a switch does to the machine.
trait Machine {
    /// Whether the model would load now as it was checked to.
    async fn fits_now(&self, model: &str) -> bool;
    async fn load(&self, model: &str) -> Result<(), String>;
    /// Unload what ran before the switch: no new requests, then drain, stop.
    async fn stop(&self, model: &str);
}

/// Unload `leave` and load `pending`, keeping as much serving meanwhile as
/// memory allows. A model that doesn't load is reported and the rest goes on.
async fn in_order(
    machine: &impl Machine,
    mut leave: Vec<String>,
    mut pending: Vec<Pending>,
) -> (Vec<String>, Vec<Failure>) {
    pending.sort_by_key(|p| p.automatic);
    let mut done = (Vec::new(), Vec::new());
    load_what_fits(machine, &leave, &mut pending, &mut done).await;
    futures_util::future::join_all(leave.iter().map(|m| machine.stop(m))).await;
    leave.clear();
    load_what_fits(machine, &leave, &mut pending, &mut done).await;
    while let Some(p) = pending.iter_mut().find(|p| p.moves) {
        p.moves = false;
        machine.stop(&p.name.clone()).await;
        load_what_fits(machine, &leave, &mut pending, &mut done).await;
    }
    done
}

/// Load every pending model that can load now. While something is still to be
/// stopped, only one that fits as it was checked to (else it would be placed
/// around the old models), and no automatic one.
async fn load_what_fits(
    machine: &impl Machine,
    leave: &[String],
    pending: &mut Vec<Pending>,
    (loaded, failed): &mut (Vec<String>, Vec<Failure>),
) {
    let mut i = 0;
    while i < pending.len() {
        let p = &pending[i];
        let others =
            !leave.is_empty() || pending.iter().enumerate().any(|(k, o)| k != i && o.moves);
        let now = if others {
            !p.automatic && !p.tried && machine.fits_now(&p.name).await
        } else {
            !p.moves || (!p.tried && machine.fits_now(&p.name).await)
        };
        if !now {
            i += 1;
            continue;
        }
        let last_try = !others && !p.moves;
        match machine.load(&p.name.clone()).await {
            Ok(()) => {
                let p = pending.remove(i);
                if p.moves {
                    machine.stop(&p.name).await;
                }
                loaded.push(p.name);
            }
            Err(error) if last_try => failed.push(Failure {
                model: pending.remove(i).name,
                error,
            }),
            // it may once the old models are gone, which serve until then
            Err(_) => pending[i].tried = true,
        }
        // what stopped may have made room for one passed over
        i = 0;
    }
}

// --- the switch ---

/// A model of the preset being switched to, ready to load.
struct Target {
    spec: LoadSpec,
    /// What the check's dry run planned, for those that have to load.
    expected: Option<(Plan, apply::Need)>,
}

struct Real<'a> {
    d: &'a Daemon,
    targets: HashMap<String, Target>,
    /// The copies that ran when the switch began and are not kept.
    old: HashMap<String, Vec<Arc<Worker>>>,
}

impl Real<'_> {
    /// Dry-run `spec`: its plan and what it would use per device.
    async fn dry(
        &self,
        spec: &LoadSpec,
        reclaim: &apply::Usage,
    ) -> Result<(Plan, apply::Need), String> {
        let on_gpu = match &spec.placement {
            Placement::Intent { intent } => crate::api::aie::speech_on_gpu(Some(intent)),
            _ => false,
        };
        let run = self.d.workers.dry_run(spec, reclaim).await?;
        let a =
            crate::api::aie::anatomy(&spec.path, spec.codec.as_deref(), on_gpu).map_err(|e| e.1)?;
        let need = apply::usage(&a, &run.plan, &run.measured, run.backend);
        Ok((run.plan, need))
    }
}

impl Machine for Real<'_> {
    async fn fits_now(&self, model: &str) -> bool {
        let t = &self.targets[model];
        self.dry(&t.spec, &Default::default())
            .await
            .is_ok_and(|now| Some(now) == t.expected)
    }

    async fn load(&self, model: &str) -> Result<(), String> {
        let loaded = self.d.workers.load_beside(&self.targets[model].spec).await;
        self.d.presets.notify();
        loaded
    }

    async fn stop(&self, model: &str) {
        if let Some(ws) = self.old.get(model) {
            let limit = self.d.cfg.preset_drain_timeout;
            self.d.workers.retire_and_stop(ws, limit).await;
        }
    }
}

/// Clears what a switch set, however it ends, and wakes who waits for it.
struct Switching<'a>(&'a Daemon);

impl Drop for Switching<'_> {
    fn drop(&mut self) {
        let held = {
            let mut s = self.0.presets.state.lock().unwrap();
            s.target = None;
            s.switching = None;
            names(s.active.as_ref())
        };
        self.0.workers.hold(held);
        self.0.presets.notify();
    }
}

fn names(active: Option<&Active>) -> HashSet<String> {
    active
        .into_iter()
        .flat_map(|a| a.preset.models.iter().map(|e| e.model.clone()))
        .collect()
}

/// What a switch's task ended with.
fn switched(
    done: Result<Result<SwitchResult, ApiError>, tokio::task::JoinError>,
) -> Result<SwitchResult, ApiError> {
    done.map_err(|e| ApiError::internal(format!("the preset switch failed: {e}")))?
}

impl Daemon {
    /// A copy of the model for one request, loading it (or switching preset
    /// for it) if needed.
    pub async fn lease(
        &self,
        r: &Resolved,
        n_ctx: Option<u32>,
        keep_alive: Option<Duration>,
        session: Option<&str>,
    ) -> Result<Lease, ApiError> {
        // presets not to switch to, and why the last of them was refused
        let mut refused = HashSet::new();
        let mut why = String::new();
        loop {
            // before the state is read, so no change after it is missed
            let mut changed = self.presets.changed.subscribe();
            let (active, switching, generation) = {
                let s = self.presets.state.lock().unwrap();
                (
                    s.active.clone(),
                    s.switching.is_some(),
                    self.workers.generation(),
                )
            };
            let entry = active.as_ref().and_then(|a| a.preset.entry(&r.name));
            let mut spec = match entry {
                Some(e) => self.preset_spec(r, e)?,
                None => self.load_spec(r, n_ctx)?,
            };
            // the context the request can't do with less than
            let need = match n_ctx {
                Some(n) if entry.is_some() && spec.bundle.is_none() => {
                    self.embedders.get(&r.path).map_or(n, |m| m.cap(n))
                }
                _ => spec.n_ctx,
            };
            // while a switch is under way, whatever runs will do, unless the
            // request names a context
            let floor = if n_ctx.is_some() { need } else { 0 };
            let running = async || {
                self.workers
                    .claim_running(&r.name, floor, keep_alive, session)
                    .await
            };
            if switching {
                if let Some(lease) = running().await {
                    return Ok(lease);
                }
                // the sender lives as long as `self`
                let _ = changed.changed().await;
                continue;
            }
            match (&active, entry) {
                (Some(a), Some(_)) if need > spec.n_ctx => {
                    return Err(ApiError::bad_request(format!(
                        "preset {} gives {} {} tokens of context, and {need} were asked for",
                        a.name, r.name, spec.n_ctx
                    )));
                }
                // nothing switches for a model that runs
                (_, None) if self.workers.open(&r.name).await.is_empty() => {
                    if let Some(to) = self.preset_for(r, floor, &refused).await? {
                        let turn = self.turn(&r.name);
                        tokio::pin!(turn);
                        let guard = loop {
                            tokio::select! {
                                guard = &mut turn => break guard,
                                _ = changed.changed() => {
                                    if let Some(lease) = running().await {
                                        return Ok(lease);
                                    }
                                }
                            }
                        };
                        let Some(guard) = guard else { continue };
                        if !self.workers.open(&r.name).await.is_empty() {
                            continue; // it was loaded meanwhile
                        }
                        let mut switch = self.start_switch(to.clone(), guard);
                        // served as soon as the model is up: the rest of the
                        // switch may wait long for others' replies
                        loop {
                            tokio::select! {
                                done = &mut switch => {
                                    // nothing has changed: do without it
                                    if let Err(e) = switched(done) {
                                        why = format!("\n(not switched to preset {to}: {})", e.1);
                                        eprintln!("{}: for a request{why}", r.name);
                                        refused.insert(to);
                                    }
                                    break;
                                }
                                _ = changed.changed() => {
                                    if let Some(lease) = running().await {
                                        return Ok(lease);
                                    }
                                }
                            }
                        }
                        continue;
                    }
                }
                _ => {}
            }
            spec.generation = Some(generation);
            match self.workers.lease_for(&spec, keep_alive, session).await {
                Ok(lease) => return Ok(lease),
                Err(LoadError::Stale) => continue,
                Err(LoadError::Failed(e)) => return Err(ApiError::load(e + &why)),
            }
        }
    }

    /// The `on_request` preset a request for `r` with at least `n_ctx` of
    /// context switches to, if any.
    async fn preset_for(
        &self,
        r: &Resolved,
        n_ctx: u32,
        refused: &HashSet<String>,
    ) -> Result<Option<String>, ApiError> {
        let mut presets = all(&self.cfg.home)?;
        presets.retain(|(name, p)| {
            !refused.contains(name)
                && p.entry(&r.name).is_some_and(|e| {
                    // its spec would refuse the request once it is active
                    self.preset_spec(r, e)
                        .is_ok_and(|s| s.bundle.is_some() || s.n_ctx >= n_ctx)
                })
        });
        if presets.is_empty() {
            return Ok(None);
        }
        let mut current = names(self.presets.state.lock().unwrap().active.as_ref());
        current.extend(self.workers.list().await.iter().map(|w| w.name.clone()));
        Ok(choose(&r.name, &presets, &current).map(str::to_string))
    }

    /// Wait until a request for `model` may switch preset; `None` when the
    /// active one has the model by now. The minimum uptime is waited out
    /// without the lock, so a person's switch goes first, and a request whose
    /// client leaves meanwhile switches nothing.
    async fn turn(&self, model: &str) -> Option<OwnedMutexGuard<()>> {
        loop {
            let guard = self.presets.switch.clone().lock_owned().await;
            let up = {
                let s = self.presets.state.lock().unwrap();
                match &s.active {
                    Some(a) if a.preset.entry(model).is_some() => return None,
                    active => active.as_ref().map(|a| a.since.elapsed()),
                }
            };
            let left = wait_before(up, self.cfg.preset_min_uptime);
            if left.is_zero() {
                return Some(guard);
            }
            drop(guard);
            tokio::time::sleep(left).await;
        }
    }

    /// The placement a model would load with now: the active preset's, else
    /// the saved one; `None`: automatic.
    pub(crate) fn current_intent(&self, model: &str) -> Result<Option<Intent>, ApiError> {
        let active = self.presets.state.lock().unwrap().active.clone();
        match active.as_ref().and_then(|a| a.preset.entry(model)) {
            Some(e) => self.entry_intent(model, e),
            None => self.saved_intent(model),
        }
    }

    fn entry_intent(&self, model: &str, e: &Entry) -> Result<Option<Intent>, ApiError> {
        match &e.intent {
            Some(i) => Ok(Some(i.clone())),
            None if e.automatic => Ok(None),
            None => self.saved_intent(model),
        }
    }

    /// How a preset's model loads.
    fn preset_spec(&self, r: &Resolved, e: &Entry) -> Result<LoadSpec, ApiError> {
        self.spec_with(r, e.n_ctx, self.entry_intent(&r.name, e)?)
    }

    /// Switch to the preset `to`, and wait.
    pub async fn switch_preset(&self, to: String) -> Result<SwitchResult, ApiError> {
        let guard = self.presets.switch.clone().lock_owned().await;
        switched(self.start_switch(to, guard).await)
    }

    /// The switch runs on its own task, so a client leaving doesn't stop it
    /// halfway. `guard`: of `Presets::switch`.
    fn start_switch(
        &self,
        to: String,
        guard: OwnedMutexGuard<()>,
    ) -> JoinHandle<Result<SwitchResult, ApiError>> {
        let d = self.me.upgrade().expect("the daemon is in use");
        tokio::spawn(async move { d.switch_now(to, guard).await })
    }

    async fn switch_now(
        &self,
        to: String,
        _one: OwnedMutexGuard<()>,
    ) -> Result<SwitchResult, ApiError> {
        let _guard = Switching(self);
        check_name(&to)?;
        let mut preset = {
            let mut s = self.presets.state.lock().unwrap();
            s.target = Some(to.clone());
            load(&self.cfg.home, &to)?
        };
        // before `_guard` is dropped, so queued loads find the switch over
        let _loading = self.workers.hold_loading().await;

        // 1. all of the preset, or nothing changes
        let mut targets = HashMap::new();
        let mut explicit = HashSet::new();
        for e in &mut preset.models {
            let r = self.resolve(&e.model)?;
            self.embedders.load(&r.path).await;
            let spec = self.preset_spec(&r, e)?;
            if matches!(spec.placement, Placement::Intent { .. }) {
                explicit.insert(r.name.clone());
            }
            e.model = r.name.clone();
            let t = Target {
                spec,
                expected: None,
            };
            if targets.insert(r.name.clone(), t).is_some() {
                return Err(ApiError::bad_request(format!(
                    "preset {to} names {} twice",
                    r.name
                )));
            }
        }
        // neither the reaper nor a finished request takes away what stays
        let mut held = names(self.presets.state.lock().unwrap().active.as_ref());
        held.extend(targets.keys().cloned());
        self.workers.hold(held);

        // 2. what stays, moves, leaves and comes
        let mut running: BTreeMap<String, Vec<Arc<Worker>>> = BTreeMap::new();
        for w in self.workers.list().await {
            if !running.contains_key(&w.name) {
                // without those that crashed or are being unloaded
                let open = self.workers.open(&w.name).await;
                running.insert(w.name.clone(), open);
            }
        }
        running.retain(|_, ws| !ws.is_empty());
        let mut result = SwitchResult {
            preset: Some(to.clone()),
            ..Default::default()
        };
        let mut machine = Real {
            d: self,
            targets,
            old: HashMap::new(),
        };
        let mut leave = Vec::new();
        for (name, ws) in running {
            match machine.targets.get(&name) {
                Some(t) if ws.iter().all(|w| w.serves(&t.spec)) => {
                    result.kept.push(name);
                    continue;
                }
                Some(_) => {}
                None => leave.push(name.clone()),
            }
            machine.old.insert(name, ws);
        }
        let pending: Vec<Pending> = preset
            .models
            .iter()
            .filter(|e| !result.kept.contains(&e.model))
            .map(|e| Pending {
                name: e.model.clone(),
                automatic: !explicit.contains(&e.model),
                moves: machine.old.contains_key(&e.model),
                tried: false,
            })
            .collect();

        // 3. does it fit, once what leaves and moves is gone?
        let mut loaded = Vec::new();
        let mut reclaim = apply::Usage::new();
        for (name, ws) in &machine.old {
            let held = crate::api::aie::held_by(self, ws).await;
            for (device, bytes) in &held {
                *reclaim.entry(device.clone()).or_default() += bytes;
            }
            loaded.push((name.clone(), held));
        }
        let mut needs = Vec::new();
        for p in &pending {
            let checked = machine
                .dry(&machine.targets[&p.name].spec, &reclaim)
                .await
                .map_err(|e| ApiError::load(format!("{}: {e}", p.name)))?;
            if !p.automatic {
                needs.push((p.name.clone(), Ok(checked.1.clone())));
            }
            machine
                .targets
                .get_mut(&p.name)
                .expect("a pending model is a target")
                .expected = Some(checked);
        }
        if !needs.is_empty() {
            let devices = crate::api::aie::devices(&self.cfg.worker_exe).await?;
            let check = apply::check(&devices, &needs, &loaded);
            if !check.fits {
                return Err(ApiError(
                    507,
                    format!("preset {to} doesn't fit: {}", check.problems.join("; ")),
                    None,
                ));
            }
        }

        // 4. from here queued loads decide again
        {
            let mut s = self.presets.state.lock().unwrap();
            s.switching = Some(to.clone());
            self.workers.new_generation();
        }
        self.workers.hold(machine.targets.keys().cloned().collect());
        self.presets.notify();

        // 5 and 6
        result.unloaded = leave.clone();
        (result.loaded, result.failed) = in_order(&machine, leave, pending).await;
        for f in &result.failed {
            eprintln!("preset {to}: {}: {}", f.model, f.error);
        }
        {
            let mut s = self.presets.state.lock().unwrap();
            s.active = Some(Active {
                name: to.clone(),
                preset: Arc::new(preset),
                since: Instant::now(),
            });
            s.last = Some(result.clone());
        }
        if let Err(e) = write_atomically(&active_file(&self.cfg.home), to.as_bytes()) {
            eprintln!("preset {to} is active but not remembered: {}", e.1);
        }
        Ok(result)
    }

    /// Stop holding the active preset's models; they stay loaded.
    pub async fn deactivate_preset(&self) -> Result<SwitchResult, ApiError> {
        let _one = self.presets.switch.lock().await;
        let path = active_file(&self.cfg.home);
        match std::fs::remove_file(&path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(io(&path, e)),
            _ => {}
        }
        let active = self.presets.state.lock().unwrap().active.take();
        let mut kept: Vec<String> = Vec::new();
        for name in names(active.as_ref()) {
            if !self.workers.open(&name).await.is_empty() {
                kept.push(name);
            }
        }
        kept.sort();
        self.workers.release_held().await;
        let result = SwitchResult {
            kept,
            ..Default::default()
        };
        self.presets.state.lock().unwrap().last = Some(result.clone());
        self.presets.notify();
        Ok(result)
    }

    /// The preset that was active when the daemon last ran. Requests wait
    /// from now on, until [`Daemon::reactivate_preset`] is done: call it
    /// before serving, so none gets another preset switched to first.
    pub(crate) fn last_preset(&self) -> Option<String> {
        let path = active_file(&self.cfg.home);
        let name = match std::fs::read_to_string(&path) {
            Ok(n) => n.trim().to_string(),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
            Err(e) => {
                eprintln!("{}: {e}", path.display());
                return None;
            }
        };
        self.presets.state.lock().unwrap().switching = Some(name.clone());
        Some(name)
    }

    pub(crate) async fn reactivate_preset(&self, name: String) {
        if let Err(e) = self.switch_preset(name.clone()).await {
            eprintln!("preset {name} not activated: {}", e.1);
        }
    }

    /// Refuse to change the placement of a loaded model that the active
    /// preset places itself.
    pub(crate) fn refuse_preset_placement(&self, model: &str) -> Result<(), ApiError> {
        let s = self.presets.state.lock().unwrap();
        match &s.active {
            Some(a)
                if a.preset
                    .entry(model)
                    .is_some_and(|e| e.intent.is_some() || e.automatic || e.n_ctx.is_some()) =>
            {
                Err(ApiError::conflict(format!(
                    "{model}: the active preset {} sets its placement or context; change or deactivate the preset, or save without reloading",
                    a.name
                )))
            }
            _ => Ok(()),
        }
    }

    /// What `GET /api/aie/presets` says.
    pub(crate) fn preset_status(&self) -> Result<serde_json::Value, ApiError> {
        let presets: Vec<serde_json::Value> = all(&self.cfg.home)?
            .into_iter()
            .map(|(name, p)| {
                serde_json::json!({ "name": name, "on_request": p.on_request, "models": p.models })
            })
            .collect();
        let s = self.presets.state.lock().unwrap();
        Ok(serde_json::json!({
            "active": s.active.as_ref().map(|a| &a.name),
            "switching": s.switching,
            "last": s.last,
            "presets": presets,
        }))
    }

    /// The loaded models as a preset's entries, each as it is placed.
    pub(crate) async fn loaded_entries(&self) -> Result<Vec<Entry>, ApiError> {
        if self.presets.state.lock().unwrap().switching.is_some() {
            return Err(ApiError::conflict(
                "a preset switch is under way: save what is loaded once it is done",
            ));
        }
        let mut out: Vec<Entry> = Vec::new();
        for w in self.workers.list().await {
            if w.is_retired() || out.last().is_some_and(|e| e.model == w.name) {
                continue;
            }
            let (intent, n_ctx) = match w.loaded_placement() {
                Some(Placement::Intent { intent }) => (Some(intent), None),
                _ => (None, Some(w.n_ctx).filter(|n| *n > 0)),
            };
            let automatic = intent.is_none();
            out.push(Entry {
                model: w.name.clone(),
                intent,
                n_ctx,
                automatic,
            });
        }
        Ok(out)
    }

    /// Check a preset's models and save it under their canonical names.
    pub(crate) fn save_preset(&self, name: &str, mut preset: Preset) -> Result<Preset, ApiError> {
        check_name(name)?;
        if preset.models.is_empty() {
            return Err(ApiError::bad_request("a preset needs at least one model"));
        }
        let mut seen = HashSet::new();
        for e in &mut preset.models {
            let r = self.resolve(&e.model)?;
            if e.intent.is_some() && (e.n_ctx.is_some() || e.automatic) {
                return Err(ApiError::bad_request(format!(
                    "{}: `intent` takes neither `n_ctx` nor `automatic` beside it",
                    r.name
                )));
            }
            if e.n_ctx == Some(0) {
                return Err(ApiError::bad_request(format!(
                    "{}: `n_ctx` must be over 0; leave it out for the default",
                    r.name
                )));
            }
            if let Some(i) = &e.intent {
                crate::api::aie::check_intent(self, &r, i)?;
            }
            if !seen.insert(r.name.clone()) {
                return Err(ApiError::bad_request(format!("{} is named twice", r.name)));
            }
            e.model = r.name;
        }
        store(&self.cfg.home, name, &preset)?;
        Ok(preset)
    }

    pub(crate) fn delete_preset(&self, name: &str) -> Result<(), ApiError> {
        check_name(name)?;
        // held while removing, so no switch can take it up meanwhile
        let s = self.presets.state.lock().unwrap();
        let active = s.active.as_ref().is_some_and(|a| a.name == name);
        if active || s.target.as_deref() == Some(name) {
            return Err(ApiError::conflict(format!(
                "preset {name} is active; deactivate it or activate another first"
            )));
        }
        let path = file(&self.cfg.home, name);
        std::fs::remove_file(&path).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => ApiError::not_found(format!("no preset {name}")),
            _ => io(&path, e),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Config;
    use crate::workers::tests::insert_fake;

    fn preset(on_request: bool, models: &[&str]) -> Preset {
        Preset {
            on_request,
            models: models
                .iter()
                .map(|m| Entry {
                    model: m.to_string(),
                    intent: None,
                    n_ctx: None,
                    automatic: false,
                })
                .collect(),
        }
    }

    /// A daemon whose dry runs all fail, with two model files.
    fn daemon(test: &str) -> (Arc<Daemon>, String, String) {
        let home = std::env::temp_dir().join(format!("aie-presets-{test}-{}", std::process::id()));
        std::fs::remove_dir_all(&home).ok();
        std::fs::create_dir_all(&home).unwrap();
        let model = |name: &str| {
            let path = home.join(name);
            aie_gguf::write::Writer::new()
                .str("general.architecture", "llama")
                .write_file(&path)
                .unwrap();
            path.display().to_string()
        };
        let (a, b) = (model("a.gguf"), model("b.gguf"));
        let mut cfg = Config::new(home);
        cfg.worker_exe = "false".into();
        cfg.preset_min_uptime = Duration::ZERO;
        (Daemon::new(cfg).unwrap(), a, b)
    }

    async fn run_fake(d: &Daemon, model: &str) -> Arc<Worker> {
        let spec = d.load_spec(&d.resolve(model).unwrap(), None).unwrap();
        insert_fake(&d.workers, &spec, 0).await
    }

    #[test]
    fn a_preset_is_stored_as_saved_and_bad_names_are_refused() {
        let (d, a, _) = daemon("storage");
        let mut p = preset(true, &[&a]);
        p.models[0].n_ctx = Some(100);
        assert_eq!(d.save_preset("work.1_a-B", p.clone()).unwrap(), p);
        assert_eq!(load(&d.cfg.home, "work.1_a-B").unwrap(), p);
        assert_eq!(all(&d.cfg.home).unwrap(), [("work.1_a-B".to_string(), p)]);
        let long = "a".repeat(65);
        for name in ["", ".x", "..", "a/b", "a b", long.as_str()] {
            let e = d.save_preset(name, preset(false, &[&a])).unwrap_err();
            assert_eq!(e.0, 400, "{name:?}");
        }
        let code = |p| d.save_preset("x", p).unwrap_err().0;
        assert_eq!(code(preset(false, &[])), 400);
        assert_eq!(code(preset(false, &[&a, &a])), 400);
        assert_eq!(code(preset(false, &["local/none"])), 404);
        let mut both = preset(false, &[&a]);
        both.models[0].intent = Some(Intent::all_on(aie_plan::Tier::Ram, 100));
        both.models[0].n_ctx = Some(100);
        assert_eq!(code(both), 400);
        let mut zero = preset(false, &[&a]);
        zero.models[0].n_ctx = Some(0);
        assert_eq!(code(zero), 400);
        d.delete_preset("work.1_a-B").unwrap();
        assert_eq!(d.delete_preset("work.1_a-B").unwrap_err().0, 404);
    }

    #[test]
    fn on_request_takes_the_preset_sharing_most_then_the_first_by_name() {
        let presets = [
            ("a".to_string(), preset(false, &["m", "x", "y"])),
            ("b".to_string(), preset(true, &["m"])),
            ("c".to_string(), preset(true, &["m", "x"])),
            ("d".to_string(), preset(true, &["m", "y"])),
            ("e".to_string(), preset(true, &["x", "y"])),
        ];
        let current = |m: &[&str]| m.iter().map(|s| s.to_string()).collect();
        assert_eq!(choose("m", &presets, &current(&["x", "y"])), Some("c"));
        assert_eq!(choose("m", &presets, &current(&["y"])), Some("d"));
        assert_eq!(choose("m", &presets, &current(&[])), Some("b"));
        assert_eq!(choose("z", &presets, &current(&[])), None);
    }

    #[test]
    fn an_on_request_switch_waits_out_the_min_uptime() {
        let (min, up) = (Duration::from_secs(30), Some(Duration::from_secs(10)));
        assert_eq!(wait_before(up, min), Duration::from_secs(20));
        assert_eq!(wait_before(None, min), Duration::ZERO);
        assert_eq!(wait_before(Some(min * 2), min), Duration::ZERO);
    }

    /// Two GPUs (or more), each with room for one model: a model fits where
    /// it goes when nothing else is there.
    #[derive(Default)]
    struct Gpus {
        /// Where each model goes under the new preset.
        goes: HashMap<&'static str, u32>,
        fails: HashSet<&'static str>,
        /// What runs: (model, its GPU, whether it is the old copy).
        up: StdMutex<Vec<(String, u32, bool)>>,
        events: StdMutex<Vec<String>>,
        /// The fewest models up at any time.
        least: StdMutex<usize>,
    }

    impl Gpus {
        fn new(old: &[(&str, u32)], goes: &[(&'static str, u32)]) -> Gpus {
            Gpus {
                goes: goes.iter().copied().collect(),
                up: StdMutex::new(old.iter().map(|(m, g)| (m.to_string(), *g, true)).collect()),
                least: StdMutex::new(old.len()),
                ..Default::default()
            }
        }
        fn events(&self) -> String {
            self.events.lock().unwrap().join(" ")
        }
    }

    impl Machine for Gpus {
        async fn fits_now(&self, model: &str) -> bool {
            let gpu = self.goes[model];
            !self.up.lock().unwrap().iter().any(|u| u.1 == gpu)
        }
        async fn load(&self, model: &str) -> Result<(), String> {
            self.events.lock().unwrap().push(format!("load:{model}"));
            if self.fails.contains(model) {
                return Err("no".into());
            }
            let entry = (model.to_string(), self.goes[model], false);
            self.up.lock().unwrap().push(entry);
            Ok(())
        }
        async fn stop(&self, model: &str) {
            self.events.lock().unwrap().push(format!("stop:{model}"));
            let mut up = self.up.lock().unwrap();
            up.retain(|u| !(u.0 == model && u.2));
            let mut least = self.least.lock().unwrap();
            *least = (*least).min(up.len());
        }
    }

    fn pending(name: &str, automatic: bool, moves: bool) -> Pending {
        Pending {
            name: name.into(),
            automatic,
            moves,
            tried: false,
        }
    }

    #[tokio::test]
    async fn what_fits_loads_before_anything_stops_and_the_rest_waits() {
        // "new" has a free GPU; "next" goes where "old" is
        let m = Gpus::new(&[("old", 0)], &[("new", 1), ("next", 0), ("auto", 2)]);
        let (loaded, failed) = in_order(
            &m,
            vec!["old".into()],
            vec![
                pending("auto", true, false),
                pending("next", false, false),
                pending("new", false, false),
            ],
        )
        .await;
        assert_eq!(m.events(), "load:new stop:old load:next load:auto");
        assert_eq!(loaded, ["new", "next", "auto"]);
        assert!(failed.is_empty());
    }

    #[tokio::test]
    async fn swapping_two_models_between_gpus_keeps_one_up() {
        let m = Gpus::new(&[("a", 0), ("b", 1)], &[("a", 1), ("b", 0)]);
        let moves = vec![pending("a", false, true), pending("b", false, true)];
        let (loaded, _) = in_order(&m, Vec::new(), moves).await;
        assert_eq!(m.events(), "stop:a load:b stop:b load:a");
        assert_eq!(loaded, ["b", "a"]);
        assert_eq!(*m.least.lock().unwrap(), 1);
    }

    #[tokio::test]
    async fn a_model_that_moves_stays_up_until_its_new_copy_is() {
        let m = Gpus::new(&[("a", 0)], &[("a", 1)]);
        in_order(&m, Vec::new(), vec![pending("a", false, true)]).await;
        assert_eq!(m.events(), "load:a stop:a");
        assert_eq!(*m.least.lock().unwrap(), 1);
    }

    #[tokio::test]
    async fn a_move_that_fails_beside_the_old_copy_is_tried_again_without_it() {
        let mut m = Gpus::new(&[("a", 0), ("old", 2)], &[("a", 1)]);
        m.fails.insert("a");
        let moves = vec![pending("a", false, true)];
        let (loaded, failed) = in_order(&m, vec!["old".into()], moves).await;
        assert_eq!(m.events(), "load:a stop:old stop:a load:a");
        assert_eq!((loaded.len(), failed.len()), (0, 1));
    }

    #[tokio::test]
    async fn requests_wait_for_the_last_preset_from_before_it_loads() {
        let (d, a, _) = daemon("reactivate");
        d.save_preset("p", preset(false, &[&a])).unwrap();
        write_atomically(&active_file(&d.cfg.home), b"p").unwrap();
        let name = d.last_preset().unwrap();
        let r = d.resolve(&a).unwrap();
        let d2 = d.clone();
        let asking = tokio::spawn(async move { d2.lease(&r, None, None, None).await.is_err() });
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!asking.is_finished());
        // its dry run fails: the request then finds that out for itself
        d.reactivate_preset(name).await;
        assert!(asking.await.unwrap());
        assert!(d.presets.state.lock().unwrap().switching.is_none());
    }

    #[tokio::test]
    async fn a_failed_load_is_reported_and_the_others_go_on() {
        let mut m = Gpus::new(&[], &[("a", 0), ("b", 1)]);
        m.fails.insert("a");
        let new = vec![pending("a", false, false), pending("b", false, false)];
        let (loaded, failed) = in_order(&m, Vec::new(), new).await;
        assert_eq!(loaded, ["b"]);
        assert_eq!(
            (failed[0].model.as_str(), failed[0].error.as_str()),
            ("a", "no")
        );
    }

    #[tokio::test]
    async fn a_switch_keeps_what_serves_unloads_the_rest_and_holds_until_deactivated() {
        let (d, a, b) = daemon("switch");
        run_fake(&d, &a).await;
        run_fake(&d, &b).await;
        d.save_preset("one", preset(false, &[&a])).unwrap();
        let r = d.switch_preset("one".into()).await.unwrap();
        assert_eq!((r.kept, r.unloaded), (vec![a.clone()], vec![b.clone()]));
        assert_eq!(d.preset_status().unwrap()["active"], "one");
        assert_eq!(
            std::fs::read_to_string(active_file(&d.cfg.home)).unwrap(),
            "one"
        );
        assert_eq!(d.workers.unload_idle().await, 0);
        assert_eq!(d.delete_preset("one").unwrap_err().0, 409);

        d.deactivate_preset().await.unwrap();
        assert!(d.preset_status().unwrap()["active"].is_null());
        assert!(!active_file(&d.cfg.home).exists());
        assert_eq!(d.workers.unload_idle().await, 1);
        d.delete_preset("one").unwrap();
    }

    #[tokio::test]
    async fn a_refused_switch_changes_nothing() {
        let (d, a, b) = daemon("refused");
        run_fake(&d, &a).await;
        d.save_preset("one", preset(false, &[&a])).unwrap();
        d.switch_preset("one".into()).await.unwrap();
        d.save_preset("two", preset(true, &[&b])).unwrap();
        let generation = d.workers.generation();
        // its dry run fails
        let e = d.switch_preset("two".into()).await.unwrap_err();
        assert_eq!(e.0, 500, "{}", e.1);
        // a request that asks for the switch loads the model by itself; that
        // fails here too, and says both
        let r = d.resolve(&b).unwrap();
        let e = d.lease(&r, None, None, None).await.err().unwrap();
        assert!(e.1.contains("not switched to preset two"), "{}", e.1);
        let status = d.preset_status().unwrap();
        assert_eq!(status["active"], "one");
        assert!(status["switching"].is_null());
        assert_eq!(d.workers.generation(), generation);
        assert_eq!(d.workers.list().await.len(), 1);
        assert_eq!(d.workers.unload_idle().await, 0);
    }

    #[tokio::test]
    async fn a_waiting_request_neither_holds_up_a_person_nor_switches_once_gone() {
        let (d, a, b) = daemon("turn");
        run_fake(&d, &a).await;
        d.save_preset("one", preset(false, &[&a])).unwrap();
        d.save_preset("two", preset(true, &[&b])).unwrap();
        d.switch_preset("one".into()).await.unwrap();
        let mut cfg = d.cfg.clone();
        cfg.preset_min_uptime = Duration::from_secs(3600);
        let d = {
            let new = Daemon::new(cfg).unwrap();
            let active = d.presets.state.lock().unwrap().active.clone();
            new.presets.state.lock().unwrap().active = active;
            new
        };
        run_fake(&d, &a).await;
        let d2 = d.clone();
        let asking = tokio::spawn(async move {
            let r = d2.resolve(&b).unwrap();
            d2.lease(&r, None, None, None).await.map(|_| ())
        });
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!asking.is_finished());
        let again = d.switch_preset("one".into());
        let r = tokio::time::timeout(Duration::from_secs(5), again).await;
        assert_eq!(r.expect("not held up").unwrap().kept, [a]);
        asking.abort();
        assert!(asking.await.unwrap_err().is_cancelled());
        assert!(d.presets.switch.try_lock().is_ok());
    }

    #[tokio::test]
    async fn no_switch_is_made_for_more_context_than_the_preset_gives() {
        let (d, a, _) = daemon("too-small");
        let mut p = preset(true, &[&a]);
        p.models[0].n_ctx = Some(100);
        d.save_preset("small", p).unwrap();
        let r = d.resolve(&a).unwrap();
        let none = HashSet::new();
        assert_eq!(d.preset_for(&r, 200, &none).await.unwrap(), None);
        let small = Some("small".to_string());
        assert_eq!(d.preset_for(&r, 100, &none).await.unwrap(), small);
        let refused = ["small".to_string()].into();
        assert_eq!(d.preset_for(&r, 100, &refused).await.unwrap(), None);
    }

    #[tokio::test]
    async fn an_automatic_entry_ignores_the_saved_placement() {
        let (d, a, _) = daemon("automatic");
        run_fake(&d, &a).await;
        let entries = d.loaded_entries().await.unwrap();
        assert!(entries[0].automatic);
        let saved = Intent::all_on(aie_plan::Tier::Ram, 100);
        d.save_intent(&a, Some(&saved)).unwrap();
        let r = d.resolve(&a).unwrap();
        let spec = d.preset_spec(&r, &entries[0]).unwrap();
        assert!(matches!(spec.placement, Placement::Auto { .. }));
        d.presets.state.lock().unwrap().switching = Some("x".into());
        assert_eq!(d.loaded_entries().await.unwrap_err().0, 409);
    }

    #[tokio::test]
    async fn a_request_during_a_switch_uses_what_runs_or_waits_for_its_end() {
        let (d, a, b) = daemon("waiting");
        run_fake(&d, &a).await;
        d.presets.state.lock().unwrap().switching = Some("x".into());
        let r = d.resolve(&a).unwrap();
        assert!(d.lease(&r, None, None, None).await.is_ok());
        let d2 = d.clone();
        let waiting = tokio::spawn(async move {
            let r = d2.resolve(&b).unwrap();
            d2.lease(&r, None, None, None).await.map(|l| l.name.clone())
        });
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!waiting.is_finished());
        // the switch brought it up
        let b = d.workers.config().home.join("b.gguf").display().to_string();
        run_fake(&d, &b).await;
        d.presets.notify();
        assert_eq!(waiting.await.unwrap().unwrap(), b);
    }

    #[tokio::test]
    async fn more_context_than_the_active_preset_gives_is_refused() {
        let (d, a, _) = daemon("context");
        let mut p = preset(false, &[&a]);
        p.models[0].n_ctx = Some(100);
        d.save_preset("small", p).unwrap();
        let spec = d.preset_spec(
            &d.resolve(&a).unwrap(),
            &load(&d.cfg.home, "small").unwrap().models[0],
        );
        insert_fake(&d.workers, &spec.unwrap(), 0).await;
        d.switch_preset("small".into()).await.unwrap();
        let r = d.resolve(&a).unwrap();
        let e = d.lease(&r, Some(200), None, None).await.err().unwrap();
        assert_eq!(e.0, 400);
        assert!(e.1.contains("preset small"), "{}", e.1);
        // less is served by what runs
        let got = d.lease(&r, Some(50), None, None).await.unwrap();
        assert_eq!(got.n_ctx, 100);
        assert_eq!(d.workers.list().await.len(), 1);
    }
}
