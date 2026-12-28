//! Speech models (`aie-speech`), a safetensors bundle or a GGUF with an
//! audio codec, and their `Transcribe` (speech to text) or `Speak` (text to
//! speech) call.
//!
//! The model is placed as one piece, in RAM or on one GPU. As many requests
//! compute at once as the model says (most take one); the others wait their
//! turn, in the order they arrived. A client that hangs up stops its request between two decoder
//! steps, encoder layers or audio frames.

use crate::embed::FailOnPanic;
use crate::{
    Config, DryRun, InFlight, Kind, Loaded, Placement, RESTARTS, candle_backend, exit_soon, numa,
    with_reclaimed,
};
use aie_anatomy::Anatomy;
use aie_llama::fit::Measured;
use aie_plan::{Amount, Backend, Intent, Plan, Tier};
use aie_proto::worker::{
    self as pb, speak_event, transcribe_event::Event, transcribe_request::Part,
};
use aie_speech::{
    Device, Files, Listener, Memory, Options, Segment, SpeakOptions, SpeechToText, Talker, Task,
    TextToSpeech, Transcript,
};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use tokio::sync::{Semaphore, mpsc};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::{Response, Status, Streaming};

/// The most audio in one request: 2 hours.
pub const MAX_AUDIO_SECONDS: u32 = 2 * 60 * 60;

/// The rate of the audio a `Transcribe` request carries.
pub const SAMPLE_RATE: u32 = aie_speech::SAMPLE_RATE;

/// The families of speech models a worker runs. A safetensors bundle's comes
/// from its `config.json` (`model_type`), a GGUF's from the codec beside it,
/// never from the model's name. The family's `model_type` is its serde
/// form.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "&'static str")]
pub enum Bundle {
    /// Speech to text.
    Listen(Listener),
    /// Text to speech.
    Speak(Talker),
}

impl Bundle {
    pub fn from_model_type(model_type: &str) -> Option<Bundle> {
        Listener::from_model_type(model_type)
            .map(Bundle::Listen)
            .or_else(|| Talker::from_model_type(model_type).map(Bundle::Speak))
    }

    pub fn model_type(self) -> &'static str {
        match self {
            Bundle::Listen(family) => family.model_type(),
            Bundle::Speak(family) => family.model_type(),
        }
    }

    /// Text to speech, rather than speech to text.
    pub fn speaks(self) -> bool {
        matches!(self, Bundle::Speak(_))
    }

    /// What its models do, for people.
    pub fn task(self) -> &'static str {
        task(self.speaks())
    }
}

impl TryFrom<String> for Bundle {
    type Error = String;

    fn try_from(model_type: String) -> Result<Bundle, String> {
        // no folder's `config.json` makes a model this: it takes a codec
        if model_type == Talker::Orpheus.model_type() {
            return Ok(Bundle::Speak(Talker::Orpheus));
        }
        Bundle::from_model_type(&model_type)
            .ok_or_else(|| format!("unknown speech model_type {model_type:?}"))
    }
}

impl From<Bundle> for &'static str {
    fn from(bundle: Bundle) -> &'static str {
        bundle.model_type()
    }
}

fn task(speaks: bool) -> &'static str {
    match speaks {
        true => "text to speech",
        false => "speech to text",
    }
}

/// Where a saved placement puts a speech model: all of it in RAM or on one
/// GPU. Anything else is refused, with what to change.
pub fn placement_tier(intent: &Intent) -> Result<Tier, String> {
    const HOW: &str = "a speech model is placed as one piece: put all of it in RAM or on one GPU";
    if intent.backend == Backend::Llama {
        return Err(
            "speech models run on the candle engine: set \"backend\": \"candle\" in this \
             model's placement"
                .into(),
        );
    }
    let mut tiers: Vec<Tier> = [intent.embeddings, intent.output]
        .into_iter()
        .flatten()
        .collect();
    for shares in std::iter::once(&intent.layers).chain(intent.subsystems.values()) {
        let mut covered = 0.0;
        for share in shares {
            match share.amount {
                Amount::Fraction(f) if f <= 0.0 => continue,
                Amount::Bytes(0) => continue,
                Amount::Fraction(f) => covered += f,
                Amount::Bytes(_) => {}
                Amount::Rest => covered += 1.0,
            }
            tiers.push(share.tier);
        }
        if !shares.is_empty() && covered < 0.999 {
            return Err(format!("{HOW} (a share leaves part of it unplaced)"));
        }
    }
    let Some(&first) = tiers.first() else {
        return Err(format!("{HOW} (this placement names no place)"));
    };
    if tiers.iter().any(|&t| t != first) {
        return Err(format!("{HOW} (it can't be split)"));
    }
    if first == Tier::Disk {
        return Err(format!("{HOW} (it can't be left on disk)"));
    }
    Ok(first)
}

/// [`placement_tier`], and that this build can use it: what the daemon
/// checks before it saves a placement or asks for a worker.
pub fn usable_tier(intent: &Intent) -> Result<Tier, String> {
    let tier = placement_tier(intent)?;
    if let Tier::Gpu(n) = tier {
        candle_backend::gpu_support(n.saturating_add(1), aie_candle::gpu::BUILT_WITH_CUDA)?;
    }
    Ok(tier)
}

/// The plan of a speech model on `tier`.
pub fn plan(tier: Tier, host_node: Option<u32>) -> Plan {
    Plan {
        layer_home: vec![tier],
        tensors: [(Anatomy::WHOLE.to_string(), tier)].into(),
        n_ctx: 0,
        expert_cache_bytes: 0,
        expert_ram_cache_bytes: 0,
        allow_repack: false,
        host_node,
        expert_tiers: Default::default(),
    }
}

/// What the model of `files` takes on a GPU or in RAM.
pub fn memory(files: Files, bundle: Bundle, on_gpu: bool) -> Result<Memory, String> {
    match bundle {
        Bundle::Listen(family) => family.memory(files.model, on_gpu),
        Bundle::Speak(family) => family.memory(files, on_gpu),
    }
    .map_err(|e| e.to_string())
}

/// The type a model's weights have where it runs: for a GGUF, the one most
/// of its bytes have.
fn precision(files: Files, bundle: Bundle, on_gpu: bool) -> Result<aie_gguf::GgmlType, String> {
    if files.model.is_file() {
        let shards = aie_gguf::open_shards(files.model, false).map_err(|e| e.to_string())?;
        let mut bytes = Vec::<(aie_gguf::GgmlType, u64)>::new();
        for t in shards.iter().flat_map(|s| &s.gguf.tensors) {
            match bytes.iter_mut().find(|(ty, _)| *ty == t.ty) {
                Some((_, n)) => *n += t.size,
                None => bytes.push((t.ty, t.size)),
            }
        }
        let most = bytes.into_iter().max_by_key(|&(_, n)| n);
        return most.map(|(ty, _)| ty).ok_or_else(|| "no tensors".into());
    }
    let f16 = match bundle {
        Bundle::Listen(family) => family.f16_on_gpu(),
        Bundle::Speak(family) => family.f16_on_gpu(),
    };
    Ok(match on_gpu && f16 {
        true => aie_gguf::GgmlType::F16,
        false => aie_gguf::GgmlType::F32,
    })
}

/// The model as the placement views see it: one piece, of the size it has
/// where it is.
pub fn anatomy(files: Files, bundle: Bundle, on_gpu: bool) -> Result<Anatomy, String> {
    let memory = memory(files, bundle, on_gpu)?;
    Ok(Anatomy::whole(
        bundle.model_type(),
        precision(files, bundle, on_gpu)?,
        memory.weights_bytes + memory.context_bytes,
    ))
}

/// The rows of the memory table: the host's, and the GPU's `(free, total)`
/// if the model is on one.
fn rows(memory: Memory, gpu: Option<(u32, u64, u64)>) -> Vec<Measured> {
    let host = Measured {
        name: "Host".into(),
        kind: "host".into(),
        total: 0,
        free: 0,
        model: 0,
        context: 0,
        compute: 0,
        context_estimated: false,
        compute_estimated: false,
        soft: 0,
    };
    let on_it = |row: Measured| Measured {
        model: memory.weights_bytes,
        context: memory.context_bytes,
        compute: memory.working_bytes,
        // working memory comes and goes with each request
        compute_estimated: gpu.is_some(),
        ..row
    };
    match gpu {
        Some((n, free, total)) => {
            let device = Measured {
                name: format!("CUDA{n}"),
                kind: "device".into(),
                total,
                free,
                // `prepare` refuses on it, so the daemon does too
                soft: 0,
                ..host.clone()
            };
            let beside = Measured {
                model: memory.ram_bytes,
                ..host
            };
            vec![beside, on_it(device)]
        }
        None => vec![on_it(host)],
    }
}

/// What a load and a dry run start from.
struct Prepared {
    tier: Tier,
    plan: Plan,
    memory: Memory,
    /// The GPU it goes to: its number, free and total bytes.
    gpu: Option<(u32, u64, u64)>,
    rows: Vec<Measured>,
    choice: numa::Choice,
}

fn prepare(cfg: &Config, bundle: Bundle) -> Result<Prepared, String> {
    let Placement::Intent { intent } = &cfg.placement else {
        return Err("a speech model needs a placement written as an intent".into());
    };
    let tier = usable_tier(intent)?;
    if let Tier::Gpu(n) = tier {
        let count = aie_candle::gpu::device_count();
        if n as usize >= count {
            return Err(format!("there is no GPU {n}: this machine has {count}"));
        }
    }
    let memory = memory(files(cfg), bundle, matches!(tier, Tier::Gpu(_)))?;
    // weights, caches and working memory; the audio of a request comes on top
    let need = memory.weights_bytes + memory.context_bytes + memory.working_bytes;
    // the GPUs aren't listed here: that opens CUDA on every one of them, and
    // a model in RAM must not take GPU memory
    let host = aie_plan::fit::Machine {
        gpus: Vec::new(),
        ram: crate::ram(),
    };
    let ram = with_reclaimed(host, &cfg.reclaim).ram;
    let fits_ram = |need: u64| match ram.total > 0 && need > ram.free {
        true => Err(too_big(need, "RAM", ram.free)),
        false => Ok(()),
    };
    let gpu = match tier {
        Tier::Gpu(n) => {
            let (free, total) = aie_candle::gpu::mem_info(n as usize).unwrap_or((0, 0));
            let name = format!("CUDA{n}");
            let free_then = free.saturating_add(cfg.reclaim.get(&name).copied().unwrap_or(0));
            if total > 0 && need > free_then.min(total) {
                return Err(too_big(need, &format!("GPU {n}"), free_then));
            }
            fits_ram(memory.ram_bytes)?;
            Some((n, free, total))
        }
        Tier::Ram | Tier::Disk => {
            fits_ram(need)?;
            None
        }
    };
    let rows = rows(memory, gpu);
    let topo = numa::Topology::read(Path::new("/"));
    let plan = plan(tier, intent.host_node);
    let choice = candle_backend::choose_node(&topo, &plan, aie_candle::gpu::pci_address)?;
    Ok(Prepared {
        plan,
        tier,
        memory,
        gpu,
        rows,
        choice,
    })
}

fn too_big(need: u64, on: &str, free: u64) -> String {
    format!(
        "this placement doesn't fit: the speech model needs {} MiB and {on} has {} MiB free",
        need.div_ceil(1 << 20),
        free >> 20
    )
}

pub(crate) fn dry_run(cfg: &Config, bundle: Bundle) -> Result<DryRun, String> {
    let p = prepare(cfg, bundle)?;
    Ok(DryRun {
        plan: p.plan,
        measured: p.rows,
        backend: Backend::Candle,
        backend_reason: None,
    })
}

/// Load the model. Blocking; run before serving.
pub(crate) fn load(cfg: &Config, bundle: Bundle) -> Result<Loaded, String> {
    let p = prepare(cfg, bundle)?;
    let topo = numa::Topology::read(Path::new("/"));
    let host = numa::apply_affinity(&topo, &p.choice)?;
    let threads = candle_backend::threads_for(cfg);
    let device = match p.tier {
        Tier::Gpu(n) => Device::new_cuda(n as usize).map_err(|e| e.to_string())?,
        Tier::Ram | Tier::Disk => Device::Cpu,
    };
    let t0 = Instant::now();
    let model = match bundle {
        Bundle::Listen(family) => family.load(&cfg.model, &device).map(Model::Listens),
        Bundle::Speak(family) => family.load(files(cfg), &device).map(Model::Speaks),
    }
    .map_err(|e| e.to_string())?;
    let load_ms = t0.elapsed().as_millis() as u64;
    let model_files = model_files(files(cfg))?;
    // what the engine really placed, where it can say
    let (memory, rows) = match &model {
        Model::Speaks(m) => match m.held() {
            Some(held) => (held, rows(held, p.gpu)),
            None => (p.memory, p.rows),
        },
        Model::Listens(_) => (p.memory, p.rows),
    };
    let parallel = match &model {
        Model::Speaks(m) => m.parallel().max(1),
        Model::Listens(_) => 1,
    };
    let json = |v: &dyn erased::Json| v.json();
    let precision = precision(files(cfg), bundle, matches!(p.tier, Tier::Gpu(_)))?.to_string();
    // the working memory is a guess, so it isn't named
    let in_host = || rows.iter().filter(|r| r.kind == "host");
    let host_alloc = numa::HostAlloc {
        weights: in_host().map(|r| r.model).sum(),
        kv_cache: in_host().map(|r| r.context).sum(),
        ..Default::default()
    };
    let report = numa::report(&topo, &host, threads as i32, &model_files, host_alloc);
    let warnings = match (bundle, p.tier) {
        (Bundle::Speak(Talker::Orpheus), Tier::Ram | Tier::Disk) => {
            vec![
                "Orpheus in RAM is much slower than real time (about 12 times on a Ryzen \
                 5800X): place it on a GPU, or use Phonon"
                    .to_string(),
            ]
        }
        _ => Vec::new(),
    };
    for w in &warnings {
        eprintln!("{w}");
    }
    let status = pb::StatusReply {
        warnings,
        model_path: cfg.model.display().to_string(),
        description: format!(
            "{} {}, {}",
            bundle.model_type(),
            bundle.task(),
            precision.to_uppercase()
        ),
        weight_bytes: memory.weights_bytes + memory.ram_bytes,
        placement_json: serde_json::json!({
            "weights": { Anatomy::WHOLE: aie_llama::verify::Where::Tier(p.tier) }
        })
        .to_string(),
        load_ms,
        plan_json: json(&p.plan)?,
        memory_json: json(&rows)?,
        // the daemon reads the host parts of a copy's usage from here
        host_json: json(&report)?,
        // the whole model is where the plan says, or the load failed
        plan_measured: true,
        ..Default::default()
    };
    let name = match cfg.candle.model_name.as_str() {
        "" => cfg.model.display().to_string(),
        name => name.to_string(),
    };
    Ok(Loaded {
        kind: Kind::Speech(Arc::new(Speech {
            bundle,
            model,
            name,
            turn: Arc::new(Semaphore::new(parallel)),
            places: parallel,
            failed: AtomicBool::new(false),
        })),
        in_flight: Default::default(),
        status,
        disk_ranges: Vec::new(),
        model_files,
        stats: Default::default(),
        host,
        topo,
        threads: threads as i32,
        host_alloc,
    })
}

/// Where the speech model of `cfg` has its files.
fn files(cfg: &Config) -> Files<'_> {
    Files {
        model: &cfg.model,
        codec: cfg.codec.as_deref(),
    }
}

/// The weight files the model is loaded from.
fn model_files(files: Files) -> Result<Vec<PathBuf>, String> {
    let weights = |dir: &Path| -> Result<Vec<PathBuf>, String> {
        Ok(std::fs::read_dir(dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?
            .filter_map(|e| Some(e.ok()?.path()))
            .filter(|p| {
                p.extension()
                    .is_some_and(|x| x == "safetensors" || x == "bin")
            })
            .collect())
    };
    let Some(codec) = files.codec else {
        return weights(files.model);
    };
    let shards = aie_gguf::open_shards(files.model, false).map_err(|e| e.to_string())?;
    let mut all: Vec<PathBuf> = shards.into_iter().map(|s| s.path).collect();
    all.extend(weights(codec)?);
    Ok(all)
}

/// `serde_json::to_string` with this crate's kind of error.
mod erased {
    pub(super) trait Json {
        fn json(&self) -> Result<String, String>;
    }

    impl<T: serde::Serialize> Json for T {
        fn json(&self) -> Result<String, String> {
            serde_json::to_string(self).map_err(|e| e.to_string())
        }
    }
}

/// A loaded speech model, by what it does.
pub(crate) enum Model {
    Listens(Box<dyn SpeechToText>),
    Speaks(Box<dyn TextToSpeech>),
}

/// A loaded speech model, as it is served.
pub(crate) struct Speech {
    bundle: Bundle,
    model: Model,
    /// The model's name, for errors.
    pub(crate) name: String,
    /// Whose requests are computed now; the others wait in order.
    pub(crate) turn: Arc<Semaphore>,
    /// How many that is at most.
    pub(crate) places: usize,
    /// A kernel panicked: nothing more can be computed in this process.
    failed: AtomicBool,
}

impl Speech {
    fn check_alive(&self) -> Result<(), Status> {
        if self.failed.load(Ordering::SeqCst) {
            return Err(Status::internal(format!(
                "an earlier speech request panicked{RESTARTS}"
            )));
        }
        Ok(())
    }

    pub(crate) fn bundle(&self) -> Bundle {
        self.bundle
    }
}

fn status(e: aie_speech::Error) -> Status {
    match e {
        aie_speech::Error::Request(m) => Status::invalid_argument(m),
        aie_speech::Error::Cancelled => Status::cancelled("cancelled"),
        aie_speech::Error::Backend(ref b) if b.to_string().contains("OUT_OF_MEMORY") => {
            Status::resource_exhausted(e.to_string())
        }
        e @ (aie_speech::Error::Model(_) | aie_speech::Error::Backend(_)) => {
            Status::internal(e.to_string())
        }
    }
}

/// The request's options and then its audio, whole.
async fn receive(
    mut parts: Streaming<pb::TranscribeRequest>,
) -> Result<(pb::TranscribeOptions, Vec<f32>), Status> {
    let bad = |m: &str| Status::invalid_argument(m.to_string());
    let Some(Part::Options(options)) = parts.message().await?.and_then(|m| m.part) else {
        return Err(bad("the first message must hold the options"));
    };
    let max = u64::from(MAX_AUDIO_SECONDS) * u64::from(SAMPLE_RATE);
    let total = usize::try_from(options.total_samples)
        .ok()
        .filter(|_| options.total_samples <= max)
        .ok_or_else(|| bad("the audio is longer than 2 hours"))?;
    let mut samples: Vec<f32> = Vec::new();
    while let Some(message) = parts.message().await? {
        let Some(Part::Samples(bytes)) = message.part else {
            return Err(bad("only audio may follow the options"));
        };
        let (whole, rest) = bytes.as_chunks::<4>();
        if !rest.is_empty() || whole.len() > total - samples.len() {
            return Err(bad("the audio isn't the samples the options announced"));
        }
        samples.reserve(whole.len());
        samples.extend(whole.iter().map(|b| f32::from_le_bytes(*b)));
    }
    if samples.len() != total {
        return Err(bad("the audio ended before all of it arrived"));
    }
    Ok((options, samples))
}

/// A request's options, as the models take them.
pub fn options(o: pb::TranscribeOptions) -> Options {
    Options {
        task: match o.translate {
            true => Task::Translate,
            false => Task::Transcribe,
        },
        language: o.language,
        prompt: o.prompt,
        temperature: o.temperature,
        word_times: o.word_times,
        seed: 0,
    }
}

fn segment(s: &Segment) -> pb::TranscribeEvent {
    pb::TranscribeEvent {
        event: Some(Event::Segment(pb::TranscriptSegment {
            id: s.id as u32,
            seek: s.seek as u32,
            start: s.start,
            end: s.end,
            text: s.text.clone(),
            tokens: s.tokens.clone(),
            temperature: s.temperature,
            avg_logprob: s.avg_logprob,
            compression_ratio: s.compression_ratio,
            no_speech_prob: s.no_speech_prob,
            words: s
                .words
                .iter()
                .map(|w| pb::TranscriptWord {
                    word: w.word.clone(),
                    start: w.start,
                    end: w.end,
                    probability: w.probability,
                })
                .collect(),
        })),
    }
}

fn done(t: Transcript) -> pb::TranscriptDone {
    pb::TranscriptDone {
        language: t.language.map(String::from),
        duration: t.duration,
        text: t.text,
        dropped: t
            .dropped_windows
            .iter()
            .map(|w| pb::DroppedRange {
                start: w.start,
                end: w.end,
            })
            .collect(),
    }
}

/// Events are never waited for: a client that reads slowly must not keep
/// the model from the next one. A request's queue is bounded by what one
/// request can produce (a transcript; or at most
/// `aie_speech::MAX_AUDIO_SECONDS` of audio).
pub(crate) type Events = UnboundedReceiverStream<Result<pb::TranscribeEvent, Status>>;

/// Sends a `Speak` call's events.
pub(crate) type SpeakEvents = UnboundedReceiverStream<Result<pb::SpeakEvent, Status>>;

/// The speech model of `loaded`, ready for a request only a model that
/// `speaks` (or, if false, listens) takes.
fn speech_model(loaded: &Loaded, speaks: bool) -> Result<Arc<Speech>, Status> {
    let Kind::Speech(speech) = &loaded.kind else {
        return Err(Status::invalid_argument(format!(
            "this model isn't a {} model",
            task(speaks)
        )));
    };
    speech.check_alive()?;
    if speech.bundle().speaks() != speaks {
        return Err(Status::invalid_argument(format!(
            "{} is a {} model, not a {} one",
            speech.name,
            speech.bundle().task(),
            task(speaks)
        )));
    }
    Ok(speech.clone())
}

/// Serve one `Transcribe` request.
pub(crate) async fn transcribe(
    loaded: &Arc<Loaded>,
    parts: Streaming<pb::TranscribeRequest>,
) -> Result<Response<Events>, Status> {
    let speech = speech_model(loaded, false)?;
    // counted from now, so that an exit waits for it
    let counted = InFlight::new(loaded);
    let (request, samples) = receive(parts).await?;
    let options = options(request);
    // what the model can't do is the call's own error, before any stream
    if let Model::Listens(model) = &speech.model {
        model.check(&options).map_err(status)?;
    }
    let (tx, rx) = mpsc::unbounded_channel();
    let loaded = loaded.clone();
    tokio::spawn(async move {
        let _counted = counted;
        run(loaded, speech, samples, options, tx).await;
    });
    Ok(Response::new(UnboundedReceiverStream::new(rx)))
}

/// Serve one `Speak` request.
pub(crate) async fn speak(
    loaded: &Arc<Loaded>,
    request: pb::SpeakRequest,
) -> Result<Response<SpeakEvents>, Status> {
    let speech = speech_model(loaded, true)?;
    let counted = InFlight::new(loaded);
    let options = SpeakOptions {
        voice: Some(request.voice),
        // every request samples anew, as ollama and OpenAI do
        seed: std::hash::BuildHasher::hash_one(&std::hash::RandomState::new(), ()),
    };
    let text = request.text;
    if let Model::Speaks(model) = &speech.model {
        model.check(&text, &options).map_err(status)?;
    }
    let (tx, rx) = mpsc::unbounded_channel();
    let loaded = loaded.clone();
    tokio::spawn(async move {
        let _counted = counted;
        run_speak(loaded, speech, text, options, tx).await;
    });
    Ok(Response::new(UnboundedReceiverStream::new(rx)))
}

type Sender<E> = mpsc::UnboundedSender<Result<E, Status>>;

/// Run `work` when this request's turn comes, off the async threads, and say
/// what it made and how long it took. `None`: the client has gone. A panic
/// ends the worker.
async fn in_turn<E: Send + 'static, T: Send + 'static>(
    loaded: &Arc<Loaded>,
    speech: &Arc<Speech>,
    tx: &Sender<E>,
    what: &str,
    work: impl FnOnce(&Model, &Sender<E>) -> aie_speech::Result<T> + Send + 'static,
) -> Option<Result<(T, Duration), Status>> {
    // tokio's semaphore is fair
    let permit = tokio::select! {
        permit = speech.turn.clone().acquire_owned() => permit,
        _ = tx.closed() => return None,
    };
    let permit = permit.ok()?;
    if let Err(status) = speech.check_alive() {
        return Some(Err(status));
    }
    let (this, client) = (speech.clone(), tx.clone());
    let result = tokio::task::spawn_blocking(move || {
        // given back when this ends, however it ends
        let _permit = permit;
        // dropped before the permit: the next in line sees it
        let _fail = FailOnPanic(&this.failed);
        let t0 = Instant::now();
        let out = work(&this.model, &client);
        (out, t0.elapsed())
    })
    .await;
    // as when a chat model's engine dies: only a new process recovers
    if let Model::Speaks(m) = &speech.model
        && let Some(why) = m.failed()
    {
        exit_soon(loaded, &format!("the {what} engine failed: {why}"));
    }
    match result {
        Ok((Ok(made), took)) => {
            let mut s = loaded.stats.lock().unwrap_or_else(|e| e.into_inner());
            s.requests += 1;
            s.decode_ns += took.as_nanos() as u64;
            Some(Ok((made, took)))
        }
        // the client has gone
        Ok((Err(aie_speech::Error::Cancelled), _)) => None,
        Ok((Err(e), _)) => Some(Err(status(e))),
        Err(e) => {
            // a panic in a kernel can leave candle unusable
            exit_soon(loaded, &format!("{what} panicked: {e}"));
            Some(Err(Status::internal(format!("{what} panicked: {e}"))))
        }
    }
}

/// A request whose model is of the other family: [`speech_model`] refuses it.
fn wrong_family() -> aie_speech::Error {
    aie_speech::Error::Model("not this family of speech model".into())
}

async fn run(
    loaded: Arc<Loaded>,
    speech: Arc<Speech>,
    samples: Vec<f32>,
    options: Options,
    tx: Sender<pb::TranscribeEvent>,
) {
    let done_work = in_turn(&loaded, &speech, &tx, "transcription", move |model, tx| {
        let Model::Listens(model) = model else {
            return Err(wrong_family());
        };
        model.transcribe(&samples, &options, &|| tx.is_closed(), &mut |s| {
            let _ = tx.send(Ok(segment(s)));
        })
    });
    let Some(result) = done_work.await else {
        return;
    };
    let last = result.map(|(t, _)| {
        // no response format has room to say so: the log does (no text)
        for w in &t.dropped_windows {
            eprintln!(
                "warning: {}: left {:.1}-{:.1} s of a recording out of its transcript: \
                 no decoding of it was usable",
                speech.name, w.start, w.end
            );
        }
        pb::TranscribeEvent {
            event: Some(Event::Done(done(t))),
        }
    });
    let _ = tx.send(last);
}

async fn run_speak(
    loaded: Arc<Loaded>,
    speech: Arc<Speech>,
    text: String,
    options: SpeakOptions,
    tx: Sender<pb::SpeakEvent>,
) {
    let done_work = in_turn(&loaded, &speech, &tx, "speech", move |model, tx| {
        let Model::Speaks(model) = model else {
            return Err(wrong_family());
        };
        let sample_rate = model.sample_rate();
        model.speak(&text, &options, &|| tx.is_closed(), &mut |samples| {
            let audio = pb::SpeechAudio {
                sample_rate,
                samples: samples.iter().flat_map(|x| x.to_le_bytes()).collect(),
            };
            let _ = tx.send(Ok(pb::SpeakEvent {
                event: Some(speak_event::Event::Audio(audio)),
            }));
        })
    });
    let Some(result) = done_work.await else {
        return;
    };
    let last = result.map(|(spoken, _)| {
        if spoken.capped > 0 {
            eprintln!(
                "warning: {}: {} of {} parts of a text reached the length cap before the model \
                 ended them: their audio may be cut off, or run on",
                speech.name, spoken.capped, spoken.parts
            );
        }
        pb::SpeakEvent {
            event: Some(speak_event::Event::Done(pb::SpeakDone {
                input_tokens: spoken.input_tokens as u64,
                output_tokens: spoken.output_tokens as u64,
                parts: spoken.parts as u32,
                capped: spoken.capped as u32,
            })),
        }
    });
    let _ = tx.send(last);
}

#[cfg(test)]
mod tests {
    use super::*;
    use aie_plan::Share;

    fn candle(tier: Tier) -> Intent {
        Intent {
            backend: Backend::Candle,
            ..Intent::all_on(tier, 0)
        }
    }

    #[test]
    fn a_speech_model_goes_whole_to_ram_or_one_gpu() {
        assert_eq!(placement_tier(&candle(Tier::Ram)), Ok(Tier::Ram));
        let mut i = candle(Tier::Gpu(1));
        i.embeddings = Some(Tier::Gpu(1));
        i.layers = vec![
            Share::new(Tier::Ram, Amount::Fraction(0.0)),
            Share::all(Tier::Gpu(1)),
        ];
        assert_eq!(placement_tier(&i), Ok(Tier::Gpu(1)));
        for (change, want) in [
            (Some(Tier::Ram), "split"),
            (Some(Tier::Gpu(0)), "split"),
            (Some(Tier::Disk), "split"),
        ] {
            i.output = change;
            let e = placement_tier(&i).unwrap_err();
            assert!(e.contains(want), "{e}");
        }
        let e = placement_tier(&candle(Tier::Disk)).unwrap_err();
        assert!(e.contains("disk"), "{e}");
        let mut i = candle(Tier::Ram);
        i.layers = vec![Share::new(Tier::Ram, Amount::Fraction(0.5))];
        let e = placement_tier(&i).unwrap_err();
        assert!(e.contains("unplaced"), "{e}");
        // no engine named is candle; llama.cpp has no speech models
        assert!(placement_tier(&Intent::all_on(Tier::Ram, 0)).is_ok());
        let mut llama = candle(Tier::Ram);
        llama.backend = Backend::Llama;
        let e = placement_tier(&llama).unwrap_err();
        assert!(e.contains("candle"), "{e}");
    }

    #[test]
    fn dropped_windows_are_sent_on() {
        let sent = done(Transcript {
            language: Some("en"),
            duration: 60.0,
            text: "a".into(),
            segments: Vec::new(),
            timings: Default::default(),
            dropped_windows: vec![aie_speech::DroppedWindow {
                start: 30.0,
                end: 60.0,
                attempts: Vec::new(),
            }],
        });
        assert_eq!(
            sent.dropped,
            [pb::DroppedRange {
                start: 30.0,
                end: 60.0
            }]
        );
    }

    #[test]
    fn every_bundle_the_store_installs_has_a_family() {
        for t in aie_store::BUNDLE_ARCHITECTURES {
            assert_eq!(Bundle::from_model_type(t).map(Bundle::model_type), Some(*t));
        }
    }

    #[test]
    fn a_bundle_travels_as_its_model_type() {
        for t in aie_store::BUNDLE_ARCHITECTURES.iter().chain(&["orpheus"]) {
            let bundle = Bundle::try_from(t.to_string()).unwrap();
            let sent = serde_json::to_string(&bundle).unwrap();
            assert_eq!(sent, format!("{t:?}"));
            assert_eq!(serde_json::from_str::<Bundle>(&sent).unwrap(), bundle);
        }
    }
}
