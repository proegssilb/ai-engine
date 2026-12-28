//! `POST /v1/audio/speech` (OpenAI's) and `GET /v1/audio/voices`, for
//! text-to-speech models. As with transcriptions, a field is followed or
//! refused by name, never ignored.
//!
//! Audio is sent as it is made. Nothing is sent before the first of it, so
//! what goes wrong until then is an ordinary error; after that, a failure
//! breaks the connection (or, with `stream_format: "sse"`, ends the stream
//! with an error event), so that part of a text is never taken for all of it.

use super::State;
use super::audio::{Refusal, error_body, refuse};
use crate::speech;
use crate::{ApiError, Resolved};
use aie_audio::{Encoder, Format, Resampler};
use aie_proto::worker::{SpeakRequest, SpeechAudio, speak_event::Event};
use aie_speech::{Talker, Voices};
use aie_worker::Bundle;
use axum::Json;
use axum::body::{Body, Bytes};
use axum::extract::Query;
use axum::extract::rejection::BytesRejection;
use axum::http::header;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use futures_util::{Stream, StreamExt};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::collections::VecDeque;
use std::time::Duration;
use tokio::sync::mpsc;

/// The largest request body.
pub const MAX_BODY: usize = 1 << 20;

/// The longest text, in characters (OpenAI's limit).
const MAX_INPUT_CHARS: usize = 4096;

/// The rate of the audio sent: what clients of OpenAI's `pcm` assume.
const RATE: u32 = 24_000;

/// How long a response waits for its client to take more of it.
const CLIENT_IDLE: Duration = Duration::from_secs(60);

/// A request with every field checked.
struct Request {
    model: String,
    input: String,
    voice: Option<String>,
    format: Format,
    sse: bool,
}

fn content_type(format: Format) -> &'static str {
    match format {
        Format::Wav => "audio/wav",
        Format::Pcm => "audio/pcm",
        Format::Flac => "audio/flac",
        Format::Mp3 => "audio/mpeg",
        Format::Opus => "audio/opus",
    }
}

/// A field that is a string; `null` counts as left out.
fn string<'a>(body: &'a Map<String, Value>, name: &str) -> Result<Option<&'a str>, Refusal> {
    match body.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s)),
        Some(_) => Err(refuse(name, format!("{name} must be a string"))),
    }
}

fn parse(body: &[u8]) -> Result<Request, Refusal> {
    let body: Map<String, Value> = serde_json::from_slice(body)
        .map_err(|e| ApiError::bad_request(format!("the body must be a JSON object: {e}")))?;
    for name in body.keys() {
        if !matches!(
            name.as_str(),
            "model"
                | "input"
                | "voice"
                | "response_format"
                | "speed"
                | "instructions"
                | "stream_format"
                | "stream"
        ) {
            let shown: String = name.chars().take(80).collect();
            return Err(refuse(
                &shown,
                format!("{shown} isn't supported: unknown field"),
            ));
        }
    }
    let model = string(&body, "model")?
        .filter(|m| !m.is_empty())
        .ok_or_else(|| refuse("model", "model is required"))?;
    let input = string(&body, "input")?
        .filter(|i| !i.is_empty())
        .ok_or_else(|| refuse("input", "input is required"))?;
    if input.chars().nth(MAX_INPUT_CHARS).is_some() {
        return Err(refuse(
            "input",
            format!("input is longer than {MAX_INPUT_CHARS} characters"),
        ));
    }
    if body.get("voice").is_some_and(Value::is_object) {
        return Err(refuse(
            "voice",
            "custom voices ({\"id\": ...}) aren't supported: give a voice's name",
        ));
    }
    let voice = string(&body, "voice")?.filter(|v| !v.is_empty());
    let format = match string(&body, "response_format")? {
        None | Some("" | "mp3") => Format::Mp3,
        Some("opus") => Format::Opus,
        Some("flac") => Format::Flac,
        Some("wav") => Format::Wav,
        Some("pcm") => Format::Pcm,
        Some(other) => {
            let shown: String = other.chars().take(80).collect();
            return Err(refuse(
                "response_format",
                format!("response_format {shown:?} isn't supported: mp3, opus, flac, wav or pcm"),
            ));
        }
    };
    match body.get("speed") {
        None | Some(Value::Null) => {}
        Some(v) if v.as_f64() == Some(1.0) => {}
        Some(_) => {
            return Err(refuse(
                "speed",
                "speed isn't supported: only 1, the model's own pace",
            ));
        }
    }
    if string(&body, "instructions")?.is_some_and(|i| !i.is_empty()) {
        return Err(refuse(
            "instructions",
            "instructions aren't supported: the voice can't be steered",
        ));
    }
    let sse = match string(&body, "stream_format")? {
        None | Some("" | "audio") => false,
        Some("sse") => true,
        Some(_) => {
            return Err(refuse(
                "stream_format",
                "stream_format must be audio or sse",
            ));
        }
    };
    // audio is streamed whatever this says
    if !matches!(
        body.get("stream"),
        None | Some(Value::Null | Value::Bool(_))
    ) {
        return Err(refuse("stream", "stream must be true or false"));
    }
    Ok(Request {
        model: model.to_string(),
        input: input.to_string(),
        voice: voice.map(String::from),
        format,
        sse,
    })
}

pub async fn speech(st: State, body: Result<Bytes, BytesRejection>) -> Response {
    serve(st, body)
        .await
        .unwrap_or_else(IntoResponse::into_response)
}

/// The text-to-speech model a request names.
fn speaker(st: &State, name: &str) -> Result<(Resolved, Talker), Refusal> {
    let about_model = |e: ApiError| Refusal(e, Some("model".into()));
    let model = st.0.resolve(name).map_err(about_model)?;
    let Some(Bundle::Speak(family)) = speech::bundle(&model).map_err(about_model)? else {
        return Err(refuse("model", not_a_speaker(&model)));
    };
    Ok((model, family))
}

/// Why `model` can't speak, and for a GGUF that only lacks its codec, how to
/// add one.
fn not_a_speaker(model: &Resolved) -> String {
    let name = &model.name;
    let writes_audio = model.path.is_file()
        && aie_gguf::Gguf::open_header(&model.path)
            .is_ok_and(|g| aie_gguf::orpheus_layout(&g).is_ok());
    if !writes_audio {
        return format!("{name} isn't a text-to-speech model");
    }
    let how = match &model.manifest {
        Some(_) => format!("`ai-engine pull {name} --codec REPO`"),
        None => "`ai-engine add FILE.gguf --codec DIR`".into(),
    };
    format!("{name} has no audio codec, so it can't speak: add one with {how}")
}

/// Audio on its way out, or the end of it.
enum Piece {
    Audio(Vec<u8>),
    Done { input: u64, output: u64 },
}

/// The model's samples into the bytes asked for.
struct Encoding {
    /// Made for the model's rate, with the first audio.
    resampler: Option<(u32, Resampler)>,
    encoder: Option<Encoder>,
}

impl Encoding {
    fn failed(e: impl std::fmt::Display) -> ApiError {
        ApiError::internal(format!("encoding speech: {e}"))
    }

    fn new(format: Format) -> Result<Encoding, ApiError> {
        Ok(Encoding {
            resampler: None,
            encoder: Some(Encoder::new(format, RATE).map_err(Self::failed)?),
        })
    }

    fn push(&mut self, audio: &SpeechAudio) -> Result<Vec<u8>, ApiError> {
        let (whole, rest) = audio.samples.as_chunks::<4>();
        if !rest.is_empty() || audio.sample_rate == 0 {
            return Err(Self::failed("the model process sent broken audio"));
        }
        let samples: Vec<f32> = whole.iter().map(|b| f32::from_le_bytes(*b)).collect();
        let (_, resampler) = self
            .resampler
            .get_or_insert_with(|| (audio.sample_rate, Resampler::new(audio.sample_rate, RATE)));
        let mut resampled = Vec::with_capacity(samples.len());
        resampler.push(&samples, &mut resampled);
        let mut out = Vec::new();
        if let Some(encoder) = &mut self.encoder {
            encoder.push(&resampled, &mut out).map_err(Self::failed)?;
        }
        Ok(out)
    }

    fn finish(&mut self) -> Result<Vec<u8>, ApiError> {
        let mut out = Vec::new();
        let Some(mut encoder) = self.encoder.take() else {
            return Ok(out);
        };
        if let Some((_, resampler)) = self.resampler.take() {
            let mut rest = Vec::new();
            resampler.finish(&mut rest);
            encoder.push(&rest, &mut out).map_err(Self::failed)?;
        }
        encoder.finish(&mut out).map_err(Self::failed)?;
        Ok(out)
    }
}

/// The worker's events as the pieces to send. It ends with `Done` or an
/// error.
fn pieces(
    events: impl Stream<Item = Result<Event, ApiError>> + Send + Unpin + 'static,
    first: Event,
    format: Format,
) -> Result<impl Stream<Item = Result<Piece, ApiError>> + Send + 'static, ApiError> {
    let events = futures_util::stream::iter([Ok(first)]).chain(events);
    let state = (
        events.boxed(),
        Encoding::new(format)?,
        VecDeque::new(),
        false,
    );
    Ok(futures_util::stream::unfold(
        state,
        |(mut events, mut encoding, mut ready, mut ended)| async move {
            loop {
                if let Some(next) = ready.pop_front() {
                    return Some((next, (events, encoding, ready, ended)));
                }
                if ended {
                    return None;
                }
                match events.next().await {
                    Some(Ok(Event::Audio(audio))) => match encoding.push(&audio) {
                        Ok(bytes) if bytes.is_empty() => {}
                        Ok(bytes) => ready.push_back(Ok(Piece::Audio(bytes))),
                        Err(e) => {
                            ready.push_back(Err(e));
                            ended = true;
                        }
                    },
                    Some(Ok(Event::Done(done))) => {
                        ended = true;
                        match encoding.finish() {
                            Ok(bytes) => {
                                if !bytes.is_empty() {
                                    ready.push_back(Ok(Piece::Audio(bytes)));
                                }
                                ready.push_back(Ok(Piece::Done {
                                    input: done.input_tokens,
                                    output: done.output_tokens,
                                }));
                            }
                            Err(e) => ready.push_back(Err(e)),
                        }
                    }
                    Some(Err(e)) => {
                        ended = true;
                        ready.push_back(Err(e));
                    }
                    None => {
                        ended = true;
                        ready.push_back(Err(ApiError::internal("speech ended without a result")));
                    }
                }
            }
        },
    ))
}

/// `pieces`, given up when the client takes nothing for `idle`: what they
/// hold (the request's place among the speeches, the audio not yet sent, the
/// worker's call) is let go, and the response ends in an error if it is ever
/// read again. The body is only polled when the connection can take more, so
/// this has a task of its own.
fn while_taken(
    pieces: impl Stream<Item = Result<Piece, ApiError>> + Send + 'static,
    idle: Duration,
) -> impl Stream<Item = Result<Piece, ApiError>> + Send + 'static {
    let (tx, rx) = mpsc::channel(1);
    tokio::spawn(async move {
        let mut pieces = Box::pin(pieces);
        loop {
            let next = tokio::select! {
                next = pieces.next() => next,
                _ = tx.closed() => break,
            };
            let Some(next) = next else { break };
            // waits only while the client doesn't take the one before
            if let Err(mpsc::error::SendTimeoutError::Timeout(_)) =
                tx.send_timeout(next, idle).await
            {
                eprintln!("warning: speech given up: its client stopped reading");
                break;
            }
        }
    });
    futures_util::stream::unfold(Some(rx), |rx| async move {
        let mut rx = rx?;
        match rx.recv().await {
            // `Done` or an error is the last of them
            Some(piece @ Ok(Piece::Audio(_))) => Some((piece, Some(rx))),
            Some(last) => Some((last, None)),
            None => Some((Err(ApiError::internal("the client stopped reading")), None)),
        }
    })
}

/// The audio itself as the body. An error breaks the connection, so that what
/// was sent isn't taken for the whole.
fn audio_body(
    pieces: impl Stream<Item = Result<Piece, ApiError>> + Send + 'static,
    format: Format,
) -> Response {
    let chunks = pieces.filter_map(|piece| {
        std::future::ready(match piece {
            Ok(Piece::Audio(bytes)) => Some(Ok(Bytes::from(bytes))),
            Ok(Piece::Done { .. }) => None,
            Err(e) => {
                eprintln!("warning: speech broke off: {}", e.1);
                Some(Err(std::io::Error::other(e.1)))
            }
        })
    });
    (
        [(header::CONTENT_TYPE, content_type(format))],
        Body::from_stream(chunks),
    )
        .into_response()
}

/// `speech.audio.delta` events, then `speech.audio.done`.
fn events_body(pieces: impl Stream<Item = Result<Piece, ApiError>> + Send + 'static) -> Response {
    let events = pieces.map(|piece| {
        let data = match piece {
            Ok(Piece::Audio(bytes)) => {
                json!({ "type": "speech.audio.delta", "audio": STANDARD.encode(bytes) })
            }
            Ok(Piece::Done { input, output }) => json!({
                "type": "speech.audio.done",
                "usage": {
                    "input_tokens": input,
                    "output_tokens": output,
                    "total_tokens": input + output,
                },
            }),
            Err(e) => error_body(&e.into()),
        };
        Ok::<_, std::convert::Infallible>(SseEvent::default().data(data.to_string()))
    });
    Sse::new(events)
        .keep_alive(
            KeepAlive::new()
                .interval(super::KEEP_ALIVE)
                .text("keep-alive"),
        )
        .into_response()
}

async fn serve(st: State, body: Result<Bytes, BytesRejection>) -> Result<Response, Refusal> {
    let body = body.map_err(|e| ApiError(e.status().as_u16(), e.body_text(), None))?;
    let r = parse(&body)?;
    // everything that can be refused is, before a model is loaded
    let (model, family) = speaker(&st, &r.model)?;
    let bundle = Bundle::Speak(family);
    let voice = match &r.voice {
        None => String::new(),
        Some(asked) => {
            let names = speech::voices(&model, family)?.names;
            let names = names.iter().map(String::as_str);
            aie_speech::find_voice(names.clone(), asked)
                .ok_or_else(|| refuse("voice", aie_speech::unknown_voice(names, asked)))?
                .to_string()
        }
    };
    let saved = st.0.current_intent(&model.name)?;
    st.0.speech_spec(&model, bundle, saved)
        .map_err(|e| Refusal(e, Some("model".into())))?;
    let request = SpeakRequest {
        text: r.input,
        voice,
    };
    // the voice is one the model has, so what the worker finds wrong with the
    // request is its text
    let about_input = |e: ApiError| {
        let param = (e.0 == 400).then(|| "input".to_string());
        Refusal(e, param)
    };
    let events =
        st.0.speak(&model, bundle, request)
            .await
            .map_err(about_input)?;
    let mut events = Box::pin(events);
    // headers wait for the first audio
    let first = match events.next().await {
        Some(Ok(first @ Event::Audio(_))) => first,
        Some(Ok(Event::Done(_))) => {
            return Err(refuse("input", "the input has no text to speak"));
        }
        Some(Err(e)) => return Err(about_input(e)),
        None => return Err(ApiError::internal("speech ended without a result").into()),
    };
    let pieces = while_taken(pieces(events, first, r.format)?, CLIENT_IDLE);
    Ok(match r.sse {
        true => events_body(pieces),
        false => audio_body(pieces, r.format),
    })
}

#[derive(Deserialize)]
pub struct VoicesQuery {
    model: Option<String>,
}

/// One model's voices; without `model`, those of every installed
/// text-to-speech model, each with its `model`.
pub async fn voices(st: State, Query(q): Query<VoicesQuery>) -> Response {
    list_voices(&st, q.model.filter(|m| !m.is_empty()))
        .map(|v| Json(v).into_response())
        .unwrap_or_else(IntoResponse::into_response)
}

fn voice_entry(name: &str) -> Value {
    json!({ "id": name, "name": name })
}

fn list_voices(st: &State, model: Option<String>) -> Result<Value, Refusal> {
    if let Some(model) = model {
        let (model, family) = speaker(st, &model)?;
        let voices = speech::voices(&model, family)?;
        let entries: Vec<Value> = voices.names.iter().map(|v| voice_entry(v)).collect();
        return Ok(json!({ "voices": entries, "default_voice": voices.default }));
    }
    let installed =
        st.0.stores
            .list()
            .map_err(|e| ApiError::internal(e.to_string()))?;
    let mut models = Vec::new();
    for m in installed {
        let family = match (&m.codec, m.manifest.architecture.as_deref()) {
            (Some(_), _) => Talker::Orpheus,
            (None, architecture) => match architecture.and_then(Bundle::from_model_type) {
                Some(Bundle::Speak(family)) => family,
                _ => continue,
            },
        };
        match family.voices(aie_speech::Files {
            model: &m.path,
            codec: m.codec.as_deref(),
        }) {
            Ok(voices) => models.push((m.manifest.name, voices)),
            // one broken model doesn't hide the others' voices
            Err(e) => eprintln!("voices of {}: {e}", m.manifest.name),
        }
    }
    Ok(all_voices(&models))
}

/// The voices of several models: each model's default is marked, and there is
/// a `default_voice` only if they all have the same one.
fn all_voices(models: &[(String, Voices)]) -> Value {
    let mut entries = Vec::new();
    for (model, voices) in models {
        for name in &voices.names {
            let mut entry = voice_entry(name);
            entry["model"] = json!(model);
            if *name == voices.default {
                entry["default"] = json!(true);
            }
            entries.push(entry);
        }
    }
    let mut out = json!({ "voices": entries });
    let mut defaults = models.iter().map(|(_, v)| &v.default);
    if let Some(first) = defaults.next()
        && defaults.all(|d| d == first)
    {
        out["default_voice"] = json!(first);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use aie_proto::worker::SpeakDone;

    fn audio(rate: u32, samples: usize) -> Event {
        Event::Audio(SpeechAudio {
            sample_rate: rate,
            samples: (0..samples)
                .flat_map(|i| (i as f32 * 0.01).sin().to_le_bytes())
                .collect(),
        })
    }

    /// The server reads the response to the end, or finds it broken.
    async fn body(events: Vec<Result<Event, ApiError>>, rate: u32) -> Result<usize, String> {
        let pieces = pieces(
            futures_util::stream::iter(events),
            audio(rate, rate as usize),
            Format::Pcm,
        )
        .map_err(|e| e.1)?;
        let response = audio_body(while_taken(pieces, CLIENT_IDLE), Format::Pcm);
        axum::body::to_bytes(response.into_body(), 1 << 24)
            .await
            .map(|b| b.len())
            .map_err(|e| e.to_string())
    }

    #[test]
    fn a_default_voice_is_named_only_when_every_model_has_it() {
        let model = |name: &str, default: &str| {
            let names = vec!["a".to_string(), "b".to_string()];
            let default = default.to_string();
            (name.to_string(), Voices { names, default })
        };
        let v = all_voices(&[model("x", "a"), model("y", "a")]);
        assert_eq!(v["default_voice"], "a");
        let v = all_voices(&[model("x", "a"), model("y", "b")]);
        assert!(v.get("default_voice").is_none(), "{v}");
        assert_eq!(
            v["voices"][0],
            json!({ "id": "a", "name": "a", "model": "x", "default": true })
        );
        assert!(v["voices"][1].get("default").is_none(), "{v}");
        assert_eq!(v["voices"][3]["default"], true);
        assert_eq!(all_voices(&[]), json!({ "voices": [] }));
    }

    #[tokio::test]
    async fn a_failure_after_the_first_audio_breaks_the_body() {
        let done = || Ok(Event::Done(SpeakDone::default()));
        assert_eq!(body(vec![done()], RATE).await, Ok(RATE as usize * 2));
        for broken in [
            vec![Err(ApiError::internal("the worker died"))],
            // ended with no word of it
            vec![Ok(audio(RATE, 10))],
        ] {
            assert!(body(broken, RATE).await.is_err());
        }
    }

    #[tokio::test]
    async fn a_client_that_stops_reading_loses_its_place() {
        let held = std::sync::Arc::new(());
        let inside = held.clone();
        let events = futures_util::stream::repeat_with(move || {
            let _ = &inside;
            Ok(audio(RATE, 2400))
        });
        let pieces = pieces(events, audio(RATE, 2400), Format::Pcm)
            .map_err(|e| e.1)
            .unwrap();
        let idle = Duration::from_millis(20);
        let response = audio_body(while_taken(pieces, idle), Format::Pcm);
        // nothing is read of it
        for _ in 0..500 {
            if std::sync::Arc::strong_count(&held) == 1 {
                break;
            }
            tokio::time::sleep(idle).await;
        }
        assert_eq!(std::sync::Arc::strong_count(&held), 1);
        // and what is read later is not taken for the whole
        assert!(
            axum::body::to_bytes(response.into_body(), 1 << 24)
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn audio_at_another_rate_is_resampled() {
        let done = vec![Ok(Event::Done(SpeakDone::default()))];
        assert_eq!(body(done, 16_000).await, Ok(RATE as usize * 2));
    }
}
