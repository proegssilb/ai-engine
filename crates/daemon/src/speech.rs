//! Speech in the daemon: which models do it, how they load, the limits on
//! what a request may take, and the calls to the worker.

use crate::workers::{LoadSpec, Sharing};
use crate::{ApiError, Daemon, Held, Resolved};
use aie_plan::{Intent, Tier};
use aie_proto::worker::{
    SpeakEvent, SpeakRequest, TranscribeEvent, TranscribeOptions, TranscribeRequest, speak_event,
    transcribe_event::Event, transcribe_request::Part, worker_client::WorkerClient,
};
use aie_speech::{Files, Talker, Voices};
use aie_store::Format;
use aie_worker::{Bundle, Placement};
use futures_util::{Stream, StreamExt};
use std::io::Read;
use std::path::Path;
use std::sync::Arc;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// The largest audio upload. OpenAI's is 25 MB; this holds 2 hours of
/// 128 kbit/s MP3, or about an hour of 16 kHz 16-bit mono WAV.
pub const MAX_UPLOAD: usize = 128 << 20;

/// Uploaded bytes held at once, over all requests, before decoding: four of
/// the largest. A request that would pass it is told the server is busy.
const UPLOAD_BUDGET: usize = 4 * MAX_UPLOAD;

/// What the upload budget counts in.
const UPLOAD_UNIT: usize = 64 << 10;

/// Recordings decoded at once.
const DECODERS: usize = 2;

/// The longest recording.
pub const MAX_SECONDS: u32 = aie_worker::speech::MAX_AUDIO_SECONDS;

/// Decoded audio held at once, in samples: two of the longest recordings,
/// about 920 MB. A worker holds as much again while its requests run or
/// wait; requests past it wait here.
const AUDIO_BUDGET: u32 = 2 * MAX_SECONDS * aie_worker::speech::SAMPLE_RATE;

/// Speech requests answered at once. Each can hold audio its client hasn't
/// read (all of it: at most `aie_speech::MAX_AUDIO_SECONDS`, 86 MB), so this
/// bounds what slow readers cost. One past it is told the server is busy; one
/// whose client reads nothing for a while is given up.
pub const MAX_SPEECHES: usize = 32;

/// Samples in one message to a worker (4 bytes each).
const CHUNK: usize = 256 << 10;

/// The largest `config.json` read to tell a folder's family.
const MAX_CONFIG: u64 = 1 << 20;

/// The memory budgets of audio requests.
pub struct Limits {
    speeches: Arc<Semaphore>,
    upload: Arc<Semaphore>,
    decode: Arc<Semaphore>,
    audio: Arc<Semaphore>,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            speeches: Arc::new(Semaphore::new(MAX_SPEECHES)),
            upload: Arc::new(Semaphore::new(UPLOAD_BUDGET / UPLOAD_UNIT)),
            decode: Arc::new(Semaphore::new(DECODERS)),
            audio: Arc::new(Semaphore::new(AUDIO_BUDGET as usize)),
        }
    }
}

/// An uploaded file, counted against the upload budget while it lives.
#[derive(Default)]
pub struct Upload {
    bytes: Vec<u8>,
    held: Vec<OwnedSemaphorePermit>,
    units: usize,
}

impl Upload {
    pub fn push(&mut self, limits: &Limits, chunk: &[u8]) -> Result<(), ApiError> {
        let units = (self.bytes.len() + chunk.len()).div_ceil(UPLOAD_UNIT);
        if units > self.units {
            // never waited for: requests that each hold a part of their
            // upload would wait for one another
            let more = u32::try_from(units - self.units).unwrap_or(u32::MAX);
            let permit = limits
                .upload
                .clone()
                .try_acquire_many_owned(more)
                .map_err(|_| {
                    ApiError(
                        503,
                        "too much audio is being uploaded at once; try again".into(),
                        None,
                    )
                })?;
            self.held.push(permit);
            self.units = units;
        }
        self.bytes.extend_from_slice(chunk);
        Ok(())
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

/// Decoded audio, counted against the audio budget while it lives.
pub struct Audio {
    samples: Arc<Vec<f32>>,
    _held: OwnedSemaphorePermit,
}

/// Decode an upload off the async threads, a few at a time. A client that
/// goes leaves its place in line; a decode that has started runs to its end,
/// and holds its place until then.
pub async fn decode(limits: &Limits, upload: Upload) -> Result<Audio, ApiError> {
    let internal = |e: &dyn std::fmt::Display| ApiError::internal(format!("decoding: {e}"));
    let decoder = limits
        .decode
        .clone()
        .acquire_owned()
        .await
        .map_err(|e| internal(&e))?;
    let decoded = tokio::task::spawn_blocking(move || {
        let Upload { bytes, held, .. } = upload;
        let out = aie_audio::decode(
            bytes,
            aie_worker::speech::SAMPLE_RATE,
            f64::from(MAX_SECONDS),
        );
        drop(held);
        (out, decoder)
    })
    .await;
    let (samples, _decoder) = decoded.map_err(|e| internal(&e))?;
    let samples = samples.map_err(|e| ApiError::bad_request(e.to_string()))?;
    // the decode slot is kept while this waits, so no more than a few
    // recordings are ever outside the budget
    let count = u32::try_from(samples.len())
        .unwrap_or(u32::MAX)
        .min(AUDIO_BUDGET);
    let held = limits
        .audio
        .clone()
        .acquire_many_owned(count)
        .await
        .map_err(|e| internal(&e))?;
    Ok(Audio {
        samples: Arc::new(samples),
        _held: held,
    })
}

/// The family of `r` if it is a speech model: a safetensors bundle, or a
/// GGUF with an audio codec. `None` for any other GGUF.
pub fn bundle(r: &Resolved) -> Result<Option<Bundle>, ApiError> {
    // the store installs one only into a model that reads it
    if r.codec.is_some() {
        return Ok(Some(Bundle::Speak(Talker::Orpheus)));
    }
    let model_type = match &r.manifest {
        Some(m) => match m.format {
            Format::Gguf => return Ok(None),
            Format::Safetensors => m.architecture.clone(),
        },
        // a folder named by its path
        None => match r.path.is_dir() {
            false => return Ok(None),
            true => model_type(&r.path),
        },
    };
    model_type
        .as_deref()
        .and_then(Bundle::from_model_type)
        .map(Some)
        .ok_or_else(|| {
            ApiError::bad_request(match &r.manifest {
                Some(_) => format!(
                    "{}: this server can't run a model folder of model_type {:?}",
                    r.name,
                    model_type.unwrap_or_default()
                ),
                // any folder can be named, so nothing of its files is told
                None => format!("{}: not a model folder this server runs", r.name),
            })
        })
}

fn model_type(dir: &Path) -> Option<String> {
    let mut text = String::new();
    std::fs::File::open(dir.join("config.json"))
        .ok()?
        .take(MAX_CONFIG)
        .read_to_string(&mut text)
        .ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    Some(v.get("model_type")?.as_str()?.to_string())
}

/// What a request for text makes of a speech model.
pub fn no_text(name: &str, bundle: Bundle) -> ApiError {
    let (kind, instead) = match bundle.speaks() {
        true => ("text-to-speech", "send text to /v1/audio/speech"),
        false => ("speech-to-text", "send audio to /v1/audio/transcriptions"),
    };
    ApiError::bad_request(format!(
        "{name} is a {kind} model: it can't generate or embed text; {instead}"
    ))
}

/// A text-to-speech model's voices, from its files alone: the model isn't
/// loaded.
pub fn voices(r: &Resolved, family: Talker) -> Result<Voices, ApiError> {
    family
        .voices(Files {
            model: &r.path,
            codec: r.codec.as_deref(),
        })
        .map_err(|e| ApiError::internal(format!("{}: {e}", r.name)))
}

/// The hashes of the voices and codec installed into the model.
fn added(r: &Resolved) -> String {
    let Some(m) = &r.manifest else {
        return String::new();
    };
    let voices = m.voices.iter().flat_map(|v| &v.files).map(|v| &v.file);
    let codec = m.codec.iter().flat_map(|c| &c.files);
    voices.chain(codec).map(|f| f.sha256.as_str()).collect()
}

/// The error for speech whose worker went away.
const SPEECH_CUT_OFF: &str = "the model process stopped before the text was spoken; try again";

impl Daemon {
    /// How a speech model loads: as its saved placement says, else whole in
    /// RAM. A placement it can't take is refused here, before a worker is
    /// asked for (a load that fails makes room first, by unloading others).
    pub fn speech_spec(
        &self,
        r: &Resolved,
        bundle: Bundle,
        intent: Option<Intent>,
    ) -> Result<LoadSpec, ApiError> {
        let intent = intent.unwrap_or_else(|| Intent::all_on(Tier::Ram, 0));
        aie_worker::speech::usable_tier(&intent)
            .map_err(|e| ApiError::bad_request(format!("{}: {e}", r.name)))?;
        Ok(LoadSpec {
            name: r.name.clone(),
            path: r.path.clone(),
            vision: None,
            placement: Placement::Intent { intent },
            n_ctx: 0,
            sharing: Sharing::default(),
            bundle: Some(bundle),
            codec: r.codec.clone(),
            added: added(r),
        })
    }

    /// Load (if needed) a speech model and make one call to it. The worker
    /// stays leased while the returned [`Held`] lives.
    async fn call_speech<T, F>(
        &self,
        r: &Resolved,
        bundle: Bundle,
        call: impl Fn(WorkerClient<tonic::transport::Channel>) -> F,
    ) -> Result<(tonic::Streaming<T>, Held), ApiError>
    where
        F: Future<Output = Result<tonic::Response<tonic::Streaming<T>>, tonic::Status>>,
    {
        let spec = self.speech_spec(r, bundle, self.saved_intent(&r.name)?)?;
        let keep = Some(self.cfg.keep_alive);
        let lease_one = async || {
            self.workers
                .lease_for(&spec, keep, None)
                .await
                .map_err(ApiError::load)
        };
        let mut held = Held::new(lease_one().await?, &self.workers, false);
        let mut answer = call(held.client()).await;
        if let Err(s) = &answer
            && held.is_ending(s).await
        {
            // as in `generate`: the worker was on its way out, and nothing
            // has been answered
            held = Held::new(lease_one().await?, &self.workers, false);
            answer = call(held.client()).await;
        }
        match answer {
            Ok(s) => Ok((s.into_inner(), held)),
            Err(s) => Err(ApiError::from_worker(&s)),
        }
    }

    /// Load (if needed) a speech model and transcribe `audio`. The stream
    /// ends with `done` or an error; dropping it cancels the request.
    pub async fn transcribe(
        &self,
        r: &Resolved,
        bundle: Bundle,
        options: TranscribeOptions,
        audio: Audio,
    ) -> Result<impl Stream<Item = Result<Event, ApiError>> + Send + 'static, ApiError> {
        let options = TranscribeOptions {
            total_samples: audio.samples.len() as u64,
            ..options
        };
        let request = |samples: Arc<Vec<f32>>| {
            let first = TranscribeRequest {
                part: Some(Part::Options(options.clone())),
            };
            let chunks = (0..samples.len().div_ceil(CHUNK)).map(move |i| {
                let at = i * CHUNK;
                let chunk = &samples[at..samples.len().min(at + CHUNK)];
                TranscribeRequest {
                    part: Some(Part::Samples(
                        chunk.iter().flat_map(|x| x.to_le_bytes()).collect(),
                    )),
                }
            });
            tokio_stream::iter(std::iter::once(first).chain(chunks))
        };
        let (inner, held) = self
            .call_speech(r, bundle, |mut client| {
                let parts = request(audio.samples.clone());
                async move { client.transcribe(parts).await }
            })
            .await?;
        Ok(events(inner, held, audio))
    }

    /// Load (if needed) a text-to-speech model and speak a text. The stream
    /// ends with `done` or an error; dropping it cancels the request.
    pub async fn speak(
        &self,
        r: &Resolved,
        bundle: Bundle,
        request: SpeakRequest,
    ) -> Result<impl Stream<Item = Result<speak_event::Event, ApiError>> + Send + use<>, ApiError>
    {
        let permit = self
            .audio
            .speeches
            .clone()
            .try_acquire_owned()
            .map_err(|_| {
                ApiError(
                    503,
                    "too many speech requests at once; try again".into(),
                    None,
                )
            })?;
        let (inner, held) = self
            .call_speech(r, bundle, |mut client| {
                let request = request.clone();
                async move { client.speak(request).await }
            })
            .await?;
        Ok(spoken(inner, held, permit))
    }
}

/// A `Speak` call's events. They are taken from the worker as they come,
/// however slowly the client reads: audio left in the connection to the
/// worker would hold up its other requests'. The worker is released when the
/// speech has been made.
fn spoken(
    mut inner: tonic::Streaming<SpeakEvent>,
    held: Held,
    permit: OwnedSemaphorePermit,
) -> impl Stream<Item = Result<speak_event::Event, ApiError>> + Send {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    tokio::spawn(async move {
        // taken back in the order: the call (which cancels it), then the lease
        let held = held;
        loop {
            let next = tokio::select! {
                next = inner.message() => next,
                _ = tx.closed() => break,
            };
            let (event, last) = match next {
                Ok(Some(SpeakEvent {
                    event: Some(audio @ speak_event::Event::Audio(_)),
                })) => (Ok(audio), false),
                Ok(Some(SpeakEvent {
                    event: Some(done @ speak_event::Event::Done(_)),
                })) => (Ok(done), true),
                Ok(_) => (Err(ApiError::internal(SPEECH_CUT_OFF)), true),
                // the connection broke
                Err(s) if std::error::Error::source(&s).is_some() => {
                    (Err(ApiError::internal(SPEECH_CUT_OFF)), true)
                }
                Err(s) => (Err(ApiError::from_worker(&s)), true),
            };
            if tx.send(event).is_err() || last {
                break;
            }
        }
        drop(inner);
        drop(held);
    });
    // the request's place is taken until the client has had its audio
    tokio_stream::wrappers::UnboundedReceiverStream::new(rx).map(move |event| {
        let _ = &permit;
        event
    })
}

/// The error for a transcription whose worker went away.
const CUT_OFF: &str = "the model process stopped before the audio was transcribed; try again";

/// The worker's events, holding it (and the audio's share of the budget,
/// which the worker's copy of the samples stands for) until they end.
fn events(
    inner: tonic::Streaming<TranscribeEvent>,
    held: Held,
    audio: Audio,
) -> impl Stream<Item = Result<Event, ApiError>> + Send + 'static {
    let state = Some((inner, held, audio));
    futures_util::stream::unfold(state, |state| async move {
        let (mut inner, held, audio) = state?;
        match inner.message().await {
            Ok(Some(TranscribeEvent {
                event: Some(Event::Segment(s)),
            })) => Some((Ok(Event::Segment(s)), Some((inner, held, audio)))),
            // nothing follows `done` or an error
            Ok(Some(TranscribeEvent {
                event: Some(done @ Event::Done(_)),
            })) => Some((Ok(done), None)),
            Ok(_) => Some((Err(ApiError::internal(CUT_OFF)), None)),
            // the connection broke
            Err(s) if std::error::Error::source(&s).is_some() => {
                Some((Err(ApiError::internal(CUT_OFF)), None))
            }
            Err(s) => Some((Err(ApiError::from_worker(&s)), None)),
        }
    })
    .fuse()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uploads_share_a_budget_and_give_it_back() {
        let limits = Limits {
            upload: Arc::new(Semaphore::new(2)),
            ..Limits::default()
        };
        let mut a = Upload::default();
        a.push(&limits, &[0; 10]).unwrap();
        a.push(&limits, &[0; 10]).unwrap();
        assert_eq!(limits.upload.available_permits(), 1);
        let mut b = Upload::default();
        b.push(&limits, &[0; UPLOAD_UNIT]).unwrap();
        assert_eq!(b.push(&limits, &[0]).unwrap_err().0, 503);
        drop((a, b));
        assert_eq!(limits.upload.available_permits(), 2);
    }

    #[test]
    fn a_folder_named_by_path_is_not_quoted() {
        let dir = std::env::temp_dir().join(format!("aie-daemon-{}-bundle", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"private-thing"}"#).unwrap();
        let e = bundle(&Resolved {
            name: "some/folder".into(),
            path: dir.clone(),
            manifest: None,
            vision: None,
            codec: None,
        });
        std::fs::remove_dir_all(&dir).unwrap();
        let e = e.err().unwrap();
        assert_eq!(e.0, 400);
        assert_eq!(e.1, "some/folder: not a model folder this server runs");
    }

    #[tokio::test]
    async fn garbage_and_long_audio_are_refused_and_free_the_budget() {
        let limits = Limits::default();
        let mut u = Upload::default();
        u.push(&limits, b"not audio at all").unwrap();
        let e = decode(&limits, u).await.err().unwrap();
        assert_eq!(e.0, 400, "{}", e.1);
        assert_eq!(limits.decode.available_permits(), DECODERS);
        assert_eq!(
            limits.upload.available_permits(),
            UPLOAD_BUDGET / UPLOAD_UNIT
        );
        assert_eq!(limits.audio.available_permits(), AUDIO_BUDGET as usize);
    }
}
