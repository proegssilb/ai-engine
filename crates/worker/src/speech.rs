//! Speech to text: a safetensors bundle (`aie-speech`) and its `Transcribe`
//! call.
//!
//! The model is placed as one piece, in RAM or on one GPU. One request
//! computes at a time; the others wait their turn, in the order their audio
//! arrived. A client that hangs up stops its request between two decoder
//! steps or encoder layers.

use crate::embed::FailOnPanic;
use crate::{
    Config, DryRun, InFlight, Kind, Loaded, Placement, RESTARTS, candle_backend, exit_soon, numa,
    with_reclaimed,
};
use aie_anatomy::Anatomy;
use aie_llama::fit::Measured;
use aie_plan::{Amount, Backend, Intent, Plan, Tier};
use aie_proto::worker::{self as pb, transcribe_event::Event, transcribe_request::Part};
use aie_speech::{Device, Memory, Options, Segment, Task, Transcriber, Transcript};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use tokio::sync::{Semaphore, mpsc};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::{Response, Status, Streaming};

/// The most audio in one request: 2 hours.
pub const MAX_AUDIO_SECONDS: u32 = 2 * 60 * 60;

/// The rate of the audio a `Transcribe` request carries.
pub const SAMPLE_RATE: u32 = 16_000;

/// The families of safetensors bundles a worker runs. Which one a model is
/// comes from its `config.json` (`model_type`), never from its name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Bundle {
    /// Speech to text.
    Whisper,
}

impl Bundle {
    pub fn from_model_type(model_type: &str) -> Option<Bundle> {
        match model_type {
            "whisper" => Some(Bundle::Whisper),
            _ => None,
        }
    }

    pub fn model_type(self) -> &'static str {
        match self {
            Bundle::Whisper => "whisper",
        }
    }
}

/// Where a saved placement puts a speech model: all of it in RAM or on one
/// GPU. Anything else is refused, with what to change.
pub fn placement_tier(intent: &Intent) -> Result<Tier, String> {
    const HOW: &str = "a speech-to-text model is placed as one piece: put all of it in RAM or on \
                       one GPU";
    if intent.backend == Backend::Llama {
        return Err(
            "speech-to-text models run on the candle engine: set \"backend\": \"candle\" in this \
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

/// What the model in `dir` takes on a GPU or in RAM.
pub fn memory(dir: &Path, on_gpu: bool) -> Result<Memory, String> {
    Transcriber::memory(dir, on_gpu).map_err(|e| e.to_string())
}

/// The model as the placement views see it: one piece, of the size it has
/// where it is (F16 on a GPU, F32 in RAM).
pub fn anatomy(dir: &Path, bundle: Bundle, on_gpu: bool) -> Result<Anatomy, String> {
    let ty = match on_gpu {
        true => aie_gguf::GgmlType::F16,
        false => aie_gguf::GgmlType::F32,
    };
    let bytes = memory(dir, on_gpu)?.weights_bytes;
    Ok(Anatomy::whole(bundle.model_type(), ty, bytes))
}

/// What a load and a dry run start from.
struct Prepared {
    tier: Tier,
    plan: Plan,
    memory: Memory,
    rows: Vec<Measured>,
    choice: numa::Choice,
}

fn prepare(cfg: &Config) -> Result<Prepared, String> {
    let Placement::Intent { intent } = &cfg.placement else {
        return Err("a speech-to-text model needs a placement written as an intent".into());
    };
    let tier = usable_tier(intent)?;
    if let Tier::Gpu(n) = tier {
        let count = aie_candle::gpu::device_count();
        if n as usize >= count {
            return Err(format!("there is no GPU {n}: this machine has {count}"));
        }
    }
    let memory = memory(&cfg.model, matches!(tier, Tier::Gpu(_)))?;
    // weights and working memory; the audio of a request comes on top
    let need = memory.weights_bytes + memory.working_bytes;
    // the GPUs aren't listed here: that opens CUDA on every one of them, and
    // a model in RAM must not take GPU memory
    let host = aie_plan::fit::Machine {
        gpus: Vec::new(),
        ram: crate::ram(),
    };
    let ram = with_reclaimed(host, &cfg.reclaim).ram;
    let mut rows = Vec::new();
    let mut row = Measured {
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
    match tier {
        Tier::Gpu(n) => {
            let (free, total) = aie_candle::gpu::mem_info(n as usize).unwrap_or((0, 0));
            let name = format!("CUDA{n}");
            let free_then = free.saturating_add(cfg.reclaim.get(&name).copied().unwrap_or(0));
            if total > 0 && need > free_then.min(total) {
                return Err(too_big(need, &format!("GPU {n}"), free_then));
            }
            rows.push(row.clone());
            rows.push(Measured {
                name,
                kind: "device".into(),
                total,
                free,
                model: memory.weights_bytes,
                context: 0,
                compute: memory.working_bytes,
                context_estimated: false,
                // working memory comes and goes with each request
                compute_estimated: true,
                // `prepare` refuses on it, so the daemon does too
                soft: 0,
            });
        }
        Tier::Ram | Tier::Disk => {
            if ram.total > 0 && need > ram.free {
                return Err(too_big(need, "RAM", ram.free));
            }
            row.model = memory.weights_bytes;
            row.compute = memory.working_bytes;
            rows.push(row);
        }
    }
    let topo = numa::Topology::read(Path::new("/"));
    let plan = plan(tier, intent.host_node);
    let choice = candle_backend::choose_node(&topo, &plan, aie_candle::gpu::pci_address)?;
    Ok(Prepared {
        plan,
        tier,
        memory,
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

pub(crate) fn dry_run(cfg: &Config) -> Result<DryRun, String> {
    let p = prepare(cfg)?;
    Ok(DryRun {
        plan: p.plan,
        measured: p.rows,
        backend: Backend::Candle,
        backend_reason: None,
    })
}

/// Load the model. Blocking; run before serving.
pub(crate) fn load(cfg: &Config, bundle: Bundle) -> Result<Loaded, String> {
    let p = prepare(cfg)?;
    let topo = numa::Topology::read(Path::new("/"));
    let host = numa::apply_affinity(&topo, &p.choice)?;
    let threads = candle_backend::threads_for(cfg);
    let device = match p.tier {
        Tier::Gpu(n) => Device::new_cuda(n as usize).map_err(|e| e.to_string())?,
        Tier::Ram | Tier::Disk => Device::Cpu,
    };
    let t0 = Instant::now();
    let model = match bundle {
        Bundle::Whisper => Transcriber::load(&cfg.model, &device).map_err(|e| e.to_string())?,
    };
    let load_ms = t0.elapsed().as_millis() as u64;
    let model_files: Vec<PathBuf> = std::fs::read_dir(&cfg.model)
        .map_err(|e| format!("{}: {e}", cfg.model.display()))?
        .filter_map(|e| Some(e.ok()?.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .collect();
    let json = |v: &dyn erased::Json| v.json();
    let precision = match p.tier {
        Tier::Gpu(_) => "F16",
        Tier::Ram | Tier::Disk => "F32",
    };
    // the working memory is a guess, so it isn't named
    let host_alloc = numa::HostAlloc {
        weights: p
            .rows
            .iter()
            .filter(|r| r.kind == "host")
            .map(|r| r.model)
            .sum(),
        ..Default::default()
    };
    let report = numa::report(&topo, &host, threads as i32, &model_files, host_alloc);
    let status = pb::StatusReply {
        model_path: cfg.model.display().to_string(),
        description: format!("{} speech to text, {precision}", bundle.model_type()),
        weight_bytes: p.memory.weights_bytes,
        placement_json: serde_json::json!({
            "weights": { Anatomy::WHOLE: aie_llama::verify::Where::Tier(p.tier) }
        })
        .to_string(),
        load_ms,
        plan_json: json(&p.plan)?,
        memory_json: json(&p.rows)?,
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
            model,
            name,
            turn: Arc::new(Semaphore::new(1)),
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

/// A loaded speech model.
pub(crate) struct Speech {
    model: Transcriber,
    /// The model's name, for errors.
    pub(crate) name: String,
    /// Whose audio is computed now; the others wait in order.
    pub(crate) turn: Arc<Semaphore>,
    /// A kernel panicked: nothing more can be computed in this process.
    failed: AtomicBool,
}

impl Speech {
    fn check_alive(&self) -> Result<(), Status> {
        if self.failed.load(Ordering::SeqCst) {
            return Err(Status::internal(format!(
                "an earlier transcription panicked{RESTARTS}"
            )));
        }
        Ok(())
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

fn options(o: pb::TranscribeOptions) -> Options {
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
        language: t.language.to_string(),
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
/// the model from the next one.
pub(crate) type Events = UnboundedReceiverStream<Result<pb::TranscribeEvent, Status>>;

/// Serve one `Transcribe` request.
pub(crate) async fn transcribe(
    loaded: &Arc<Loaded>,
    parts: Streaming<pb::TranscribeRequest>,
) -> Result<Response<Events>, Status> {
    let Kind::Speech(speech) = &loaded.kind else {
        return Err(Status::invalid_argument(
            "this model isn't a speech-to-text model",
        ));
    };
    let speech = speech.clone();
    speech.check_alive()?;
    // counted from now, so that an exit waits for it
    let counted = InFlight::new(loaded);
    let (request, samples) = receive(parts).await?;
    let options = options(request);
    // what the model can't do is the call's own error, before any stream
    speech.model.check(&options).map_err(status)?;
    let (tx, rx) = mpsc::unbounded_channel();
    let loaded = loaded.clone();
    tokio::spawn(async move {
        let _counted = counted;
        run(loaded, speech, samples, options, tx).await;
    });
    Ok(Response::new(UnboundedReceiverStream::new(rx)))
}

async fn run(
    loaded: Arc<Loaded>,
    speech: Arc<Speech>,
    samples: Vec<f32>,
    options: Options,
    tx: mpsc::UnboundedSender<Result<pb::TranscribeEvent, Status>>,
) {
    // tokio's semaphore is fair
    let permit = tokio::select! {
        permit = speech.turn.clone().acquire_owned() => permit,
        _ = tx.closed() => return,
    };
    let Ok(permit) = permit else { return };
    if let Err(status) = speech.check_alive() {
        let _ = tx.send(Err(status));
        return;
    }
    let (this, client) = (speech.clone(), tx.clone());
    let result = tokio::task::spawn_blocking(move || {
        // given back when this ends, however it ends
        let _permit = permit;
        // dropped before the permit: the next in line sees it
        let _fail = FailOnPanic(&this.failed);
        let t0 = Instant::now();
        let out = this
            .model
            .transcribe(&samples, &options, &|| client.is_closed(), &mut |s| {
                let _ = client.send(Ok(segment(s)));
            });
        (out, t0.elapsed())
    })
    .await;
    let last = match result {
        Ok((Ok(t), took)) => {
            // no response format has room to say so: the log does (no text)
            for w in &t.dropped_windows {
                eprintln!(
                    "warning: {}: left {:.1}-{:.1} s of a recording out of its transcript: \
                     no decoding of it was usable",
                    speech.name, w.start, w.end
                );
            }
            let mut s = loaded.stats.lock().unwrap_or_else(|e| e.into_inner());
            s.requests += 1;
            s.decode_ns += took.as_nanos() as u64;
            Ok(pb::TranscribeEvent {
                event: Some(Event::Done(done(t))),
            })
        }
        // the client has gone
        Ok((Err(aie_speech::Error::Cancelled), _)) => return,
        Ok((Err(e), _)) => Err(status(e)),
        Err(e) => {
            // a panic in a kernel can leave candle unusable
            exit_soon(&loaded, &format!("transcription panicked: {e}"));
            Err(Status::internal(format!("transcription panicked: {e}")))
        }
    };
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
            language: "en",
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
}
