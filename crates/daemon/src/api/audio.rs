//! OpenAI's `/v1/audio/transcriptions` and `/v1/audio/translations`, for
//! speech models. A field is followed or refused by name, never ignored: one
//! that was dropped could change the transcript.

use super::State;
use crate::ApiError;
use crate::speech::{self, MAX_UPLOAD, Upload};
use aie_proto::worker::{TranscribeOptions, TranscriptSegment, transcribe_event::Event};
use aie_worker::Bundle;
use aie_worker::speech::options;
use axum::Json;
use axum::extract::multipart::{Field, Multipart, MultipartError, MultipartRejection};
use axum::http::{StatusCode, header};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures_util::{Stream, StreamExt};
use serde_json::{Map, Value, json};
use std::fmt::Write;
use std::time::Duration;

/// The longest a text field may be: far past any prompt the model can use.
const MAX_FIELD: usize = 64 << 10;

/// The most values one list field may hold.
const MAX_VALUES: usize = 8;

/// The longest an upload may send nothing.
const UPLOAD_IDLE: Duration = Duration::from_secs(60);

/// The longest a whole upload may take, however steadily it comes.
const UPLOAD_DEADLINE: Duration = Duration::from_secs(15 * 60);

/// An error and the request field it is about.
pub(super) struct Refusal(pub(super) ApiError, pub(super) Option<String>);

impl From<ApiError> for Refusal {
    fn from(e: ApiError) -> Refusal {
        Refusal(e, None)
    }
}

pub(super) fn refuse(param: &str, why: impl Into<String>) -> Refusal {
    Refusal(ApiError::bad_request(why), Some(param.to_string()))
}

/// OpenAI's error body, all four keys.
pub(super) fn error_body(Refusal(e, param): &Refusal) -> Value {
    let kind = match e.0 {
        404 => "not_found_error",
        0..500 => "invalid_request_error",
        _ => "server_error",
    };
    json!({ "error": { "message": e.1, "type": kind, "param": param, "code": e.2 } })
}

impl IntoResponse for Refusal {
    fn into_response(self) -> Response {
        let code = StatusCode::from_u16(self.0.0).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        (code, Json(error_body(&self))).into_response()
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Route {
    Transcriptions,
    Translations,
}

#[derive(Clone, Copy, PartialEq)]
enum Format {
    Json,
    Text,
    Srt,
    Vtt,
    VerboseJson,
}

/// The form as sent: each field's text, checked afterwards.
#[derive(Default)]
struct Form {
    file: Option<Upload>,
    /// The fields that are given once.
    one: Map<String, Value>,
    languages: Vec<String>,
    granularities: Vec<String>,
}

type Posted = Result<Multipart, MultipartRejection>;

pub async fn transcriptions(st: State, body: Posted) -> Response {
    serve(st, Route::Transcriptions, body)
        .await
        .unwrap_or_else(IntoResponse::into_response)
}

pub async fn translations(st: State, body: Posted) -> Response {
    serve(st, Route::Translations, body)
        .await
        .unwrap_or_else(IntoResponse::into_response)
}

fn too_large() -> Refusal {
    Refusal(
        ApiError(
            413,
            format!("the upload is larger than {} MiB", MAX_UPLOAD >> 20),
            None,
        ),
        Some("file".into()),
    )
}

fn broken(e: &MultipartError) -> Refusal {
    if e.status() == StatusCode::PAYLOAD_TOO_LARGE {
        return too_large();
    }
    ApiError(e.status().as_u16(), e.body_text(), None).into()
}

/// The next piece of a field.
async fn chunk(field: &mut Field<'_>) -> Result<Option<axum::body::Bytes>, Refusal> {
    match tokio::time::timeout(UPLOAD_IDLE, field.chunk()).await {
        Ok(chunk) => chunk.map_err(|e| broken(&e)),
        Err(_) => Err(ApiError(408, "the upload stalled".into(), None).into()),
    }
}

async fn text(field: &mut Field<'_>, name: &str) -> Result<String, Refusal> {
    let mut out = Vec::new();
    while let Some(c) = chunk(field).await? {
        if out.len() + c.len() > MAX_FIELD {
            return Err(refuse(name, format!("{name} is too long")));
        }
        out.extend_from_slice(&c);
    }
    String::from_utf8(out).map_err(|_| refuse(name, format!("{name} isn't UTF-8 text")))
}

/// Why `route` doesn't take the field `name` (without its `[]`).
fn unsupported(route: Route, name: &str) -> Refusal {
    let why = match name {
        "include" => "token probabilities aren't returned",
        "keywords" => "words can't be biased; `prompt` can give the spelling",
        "known_speaker_names" | "known_speaker_references" => "speakers aren't told apart",
        "to_language" => "translation is into English only",
        "timestamp_granularities" | "languages" => "translations don't take it",
        "chunking_strategy" if route == Route::Translations => "translations don't take it",
        "chunking_strategy" => "only \"auto\"; there is no server_vad",
        _ => "unknown field",
    };
    refuse(name, format!("{name} isn't supported: {why}"))
}

/// Read one field into `form`.
async fn take(
    limits: &speech::Limits,
    route: Route,
    field: &mut Field<'_>,
    form: &mut Form,
) -> Result<(), Refusal> {
    let sent = field.name().unwrap_or_default().to_string();
    let (name, list) = match sent.strip_suffix("[]") {
        Some(n) => (n, true),
        None => (sent.as_str(), false),
    };
    // `chunking_strategy[type]`: an object, which only server_vad is
    if name.starts_with("chunking_strategy[") {
        return Err(unsupported(route, "chunking_strategy"));
    }
    let transcribing = route == Route::Transcriptions;
    let given_twice = || refuse(name, format!("{name} is given more than once"));
    match name {
        "file" if !list => {
            if form.file.is_some() {
                return Err(given_twice());
            }
            let mut upload = Upload::default();
            let mut size = 0;
            while let Some(c) = chunk(field).await? {
                size += c.len();
                if size > MAX_UPLOAD {
                    return Err(too_large());
                }
                upload.push(limits, &c)?;
            }
            form.file = Some(upload);
        }
        "languages" | "timestamp_granularities" if transcribing => {
            let value = text(field, name).await?;
            let values = match name {
                "languages" => &mut form.languages,
                _ => &mut form.granularities,
            };
            if values.len() >= MAX_VALUES {
                return Err(refuse(name, format!("{name} has too many values")));
            }
            values.push(value);
        }
        "model" | "language" | "prompt" | "response_format" | "temperature" | "stream" if !list => {
            let value = text(field, name).await?;
            if form.one.insert(name.to_string(), value.into()).is_some() {
                return Err(given_twice());
            }
        }
        "chunking_strategy" if !list && transcribing => {
            let value = text(field, name).await?;
            if value != "auto" {
                return Err(unsupported(route, name));
            }
            if form.one.insert(name.to_string(), value.into()).is_some() {
                return Err(given_twice());
            }
        }
        _ => return Err(unsupported(route, name)),
    }
    Ok(())
}

/// The whole form. A field that is refused doesn't stop the reading: a
/// client still sending would miss the answer.
async fn read(limits: &speech::Limits, route: Route, mut body: Multipart) -> Result<Form, Refusal> {
    let mut form = Form::default();
    let mut refused: Option<Refusal> = None;
    loop {
        let next = tokio::time::timeout(UPLOAD_IDLE, body.next_field())
            .await
            .map_err(|_| Refusal::from(ApiError(408, "the upload stalled".into(), None)))?;
        let Some(mut field) = next.map_err(|e| broken(&e))? else {
            break;
        };
        if refused.is_none()
            && let Err(e) = take(limits, route, &mut field, &mut form).await
        {
            // nothing more is kept
            form = Form::default();
            refused = Some(e);
        }
        // the rest of a refused field, piece by piece: left to
        // `next_field`, a large one would have to arrive within one wait
        while chunk(&mut field).await?.is_some() {}
    }
    match refused {
        Some(e) => Err(e),
        None => Ok(form),
    }
}

/// [`read`], given up on after `deadline`.
async fn read_within(
    deadline: Duration,
    limits: &speech::Limits,
    route: Route,
    body: Multipart,
) -> Result<Form, Refusal> {
    tokio::time::timeout(deadline, read(limits, route, body))
        .await
        .unwrap_or_else(|_| Err(ApiError(408, "the upload took too long".into(), None).into()))
}

/// A request with every field checked.
struct Request {
    model: String,
    format: Format,
    stream: bool,
    words: bool,
    segments: bool,
    options: TranscribeOptions,
}

/// The code of a language given as a code, an English name, or a code with a
/// region (`pt-BR`), which the model knows nothing of.
fn language(given: &str) -> Option<&'static str> {
    aie_speech::language_code(given).or_else(|| {
        let (code, region) = given.split_once(['-', '_'])?;
        let letters = region.len() == 2 && region.bytes().all(|b| b.is_ascii_alphabetic());
        let digits = region.len() == 3 && region.bytes().all(|b| b.is_ascii_digit());
        aie_speech::language_code(code).filter(|_| letters || digits)
    })
}

fn check(route: Route, form: &Form) -> Result<Request, Refusal> {
    let get = |name: &str| form.one.get(name).and_then(Value::as_str);
    let filled = |name: &str| get(name).filter(|v| !v.is_empty());
    let model = filled("model").ok_or_else(|| refuse("model", "model is required"))?;
    let format = match get("response_format") {
        None | Some("" | "json") => Format::Json,
        Some("text") => Format::Text,
        Some("srt") => Format::Srt,
        Some("vtt") => Format::Vtt,
        Some("verbose_json") => Format::VerboseJson,
        Some("diarized_json") => {
            return Err(refuse(
                "response_format",
                "diarized_json isn't supported: speakers aren't told apart",
            ));
        }
        Some(other) => {
            return Err(refuse(
                "response_format",
                format!("unknown response_format {other:?}: json, text, srt, vtt or verbose_json"),
            ));
        }
    };
    let stream = match get("stream").map(str::to_ascii_lowercase).as_deref() {
        None | Some("false" | "0") => false,
        Some("true" | "1") => true,
        Some(_) => return Err(refuse("stream", "stream must be true or false")),
    };
    if stream && route == Route::Translations {
        return Err(refuse("stream", "translations aren't streamed"));
    }
    if stream && !matches!(format, Format::Json | Format::Text) {
        return Err(refuse(
            "stream",
            "only json and text transcripts are streamed",
        ));
    }
    let (param, given) = match (filled("language"), form.languages.as_slice()) {
        (Some(_), [_, ..]) => {
            return Err(refuse("languages", "give language or languages, not both"));
        }
        (Some(one), []) => ("language", Some(one)),
        (None, []) => ("language", None),
        (None, [one]) => ("languages", Some(one.as_str()).filter(|v| !v.is_empty())),
        (None, _) => {
            return Err(refuse(
                "languages",
                "only one language is taken: leave languages out to have it detected",
            ));
        }
    };
    let language = given
        .map(|g| language(g).ok_or_else(|| refuse(param, format!("unknown language {g:?}"))))
        .transpose()?
        .map(String::from);
    let temperature = get("temperature")
        .map(|t| {
            t.parse::<f32>()
                .ok()
                .filter(|t| (0.0..=1.0).contains(t))
                .ok_or_else(|| refuse("temperature", "temperature must be a number from 0 to 1"))
        })
        .transpose()?;
    let (mut words, mut segments) = (false, form.granularities.is_empty());
    for g in &form.granularities {
        match g.as_str() {
            "word" => words = true,
            "segment" => segments = true,
            _ => {
                return Err(refuse(
                    "timestamp_granularities",
                    format!("unknown timestamp granularity {g:?}: word or segment"),
                ));
            }
        }
    }
    if !form.granularities.is_empty() && format != Format::VerboseJson {
        return Err(refuse(
            "timestamp_granularities",
            "timestamp_granularities needs response_format verbose_json",
        ));
    }
    Ok(Request {
        model: model.to_string(),
        format,
        stream,
        words,
        segments,
        options: TranscribeOptions {
            translate: route == Route::Translations,
            language,
            prompt: filled("prompt").map(String::from),
            temperature,
            word_times: words,
            total_samples: 0,
        },
    })
}

async fn serve(st: State, route: Route, body: Posted) -> Result<Response, Refusal> {
    let body = body.map_err(|e| ApiError(e.status().as_u16(), e.body_text(), None))?;
    let d = &st.0;
    let mut form = read_within(UPLOAD_DEADLINE, &d.audio, route, body).await?;
    let r = check(route, &form)?;
    // the model first: nothing is decoded for one that can't transcribe, and
    // nothing is loaded for audio that can't be decoded
    let about_model = |e: ApiError| Refusal(e, Some("model".into()));
    let model = d.resolve(&r.model).map_err(about_model)?;
    let bundle = speech::bundle(&model)
        .map_err(about_model)?
        .filter(|b| !b.speaks())
        .ok_or_else(|| {
            refuse(
                "model",
                format!("{} isn't a speech-to-text model", model.name),
            )
        })?;
    // what its family never does is refused here, by the field's name; the
    // worker checks what depends on the model itself
    if let Bundle::Listen(family) = bundle
        && let Some((field, why)) = family.refusal(&options(r.options.clone()))
    {
        let field = match field {
            "language" if !form.languages.is_empty() => "languages",
            field => field,
        };
        return Err(refuse(field, format!("{}: {why}", model.name)));
    }
    let saved = d.current_intent(&model.name)?;
    d.speech_spec(&model, bundle, saved).map_err(about_model)?;
    let upload = form
        .file
        .take()
        .filter(|f| !f.is_empty())
        .ok_or_else(|| refuse("file", "file is required, with audio in it"))?;
    let audio = speech::decode(&d.audio, upload).await.map_err(|e| {
        let param = (e.0 == 400).then(|| "file".to_string());
        Refusal(e, param)
    })?;
    let events = d
        .transcribe(&model, bundle, r.options.clone(), audio)
        .await?;
    if r.stream {
        return Ok(stream(events));
    }
    collect(&r, events).await
}

/// A segment's text on one line, as a subtitle cue may hold it.
fn cue(text: &str) -> String {
    text.trim().replace("-->", "->").replace(['\r', '\n'], " ")
}

/// `HH:MM:SS,mmm` (SRT) or with a dot (WebVTT).
fn timestamp(seconds: f64, mark: char) -> String {
    let ms = (seconds.max(0.0) * 1000.0).round() as u64;
    format!(
        "{:02}:{:02}:{:02}{mark}{:03}",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1000 % 60,
        ms % 1000
    )
}

fn subtitles(segments: &[TranscriptSegment], vtt: bool) -> String {
    let mut out = String::from(if vtt { "WEBVTT\n\n" } else { "" });
    let mark = if vtt { '.' } else { ',' };
    for (i, s) in segments.iter().enumerate() {
        if !vtt {
            let _ = writeln!(out, "{}", i + 1);
        }
        let _ = writeln!(
            out,
            "{} --> {}\n{}\n",
            timestamp(s.start, mark),
            timestamp(s.end, mark),
            cue(&s.text)
        );
    }
    out
}

async fn collect(
    r: &Request,
    events: impl Stream<Item = Result<Event, ApiError>>,
) -> Result<Response, Refusal> {
    let mut events = std::pin::pin!(events);
    let mut segments: Vec<TranscriptSegment> = Vec::new();
    let done = loop {
        match events.next().await {
            Some(Ok(Event::Segment(s))) => segments.push(s),
            Some(Ok(Event::Done(done))) => break done,
            Some(Err(e)) => return Err(e.into()),
            None => return Err(ApiError::internal("transcription ended without a result").into()),
        }
    };
    // a stretch with nothing said has no segment to show
    segments.retain(|s| !s.text.trim().is_empty());
    let text = done.text.trim();
    let plain = |content_type: &'static str, body: String| {
        ([(header::CONTENT_TYPE, content_type)], body).into_response()
    };
    Ok(match r.format {
        Format::Json => Json(json!({ "text": text })).into_response(),
        Format::Text => plain("text/plain; charset=utf-8", text.to_string()),
        Format::Srt => plain(
            "application/x-subrip; charset=utf-8",
            subtitles(&segments, false),
        ),
        Format::Vtt => plain("text/vtt; charset=utf-8", subtitles(&segments, true)),
        Format::VerboseJson => {
            // the language of the text: English for a translation
            let language = match r.options.translate {
                true => "english",
                false => done
                    .language
                    .as_deref()
                    .or(r.options.language.as_deref())
                    .map_or("unknown", |code| {
                        aie_speech::language_name(code).unwrap_or(code)
                    }),
            };
            let mut v = json!({
                "task": if r.options.translate { "translate" } else { "transcribe" },
                "language": language,
                "duration": done.duration,
                "text": text,
                "usage": { "type": "duration", "seconds": done.duration.ceil() as u64 },
            });
            if r.words {
                let words: Vec<Value> = segments
                    .iter()
                    .flat_map(|s| &s.words)
                    .map(|w| json!({ "word": w.word.trim(), "start": w.start, "end": w.end }))
                    .collect();
                v["words"] = words.into();
            }
            if r.segments {
                let segments: Vec<Value> = segments
                    .iter()
                    .enumerate()
                    .map(|(id, s)| {
                        // OpenAI's schema requires no_speech_prob; a segment
                        // exists only where the model heard words, so 0.0
                        // when the model has no estimate
                        json!({
                            "id": id,
                            "seek": s.seek,
                            "start": s.start,
                            "end": s.end,
                            "text": s.text,
                            "tokens": s.tokens,
                            "temperature": s.temperature,
                            "avg_logprob": s.avg_logprob,
                            "compression_ratio": s.compression_ratio,
                            "no_speech_prob": s.no_speech_prob.unwrap_or(0.0),
                        })
                    })
                    .collect();
                v["segments"] = segments.into();
            }
            // stretches of speech that are not in the transcript
            if !done.dropped.is_empty() {
                v["dropped"] = done
                    .dropped
                    .iter()
                    .map(|r| json!({ "start": r.start, "end": r.end }))
                    .collect();
            }
            Json(v).into_response()
        }
    })
}

/// `transcript.text.delta` for each segment, then `transcript.text.done`.
/// Dropping the response cancels the transcription.
fn stream(events: impl Stream<Item = Result<Event, ApiError>> + Send + 'static) -> Response {
    let mut first = true;
    let chunks = events.filter_map(move |event| {
        let out = match event {
            Ok(Event::Segment(s)) => {
                // the deltas add up to `done`'s text, which starts at a word
                let delta = match first {
                    true => s.text.trim_start(),
                    false => &s.text,
                };
                (!delta.trim().is_empty()).then(|| {
                    first = false;
                    json!({ "type": "transcript.text.delta", "delta": delta })
                })
            }
            Ok(Event::Done(done)) => {
                Some(json!({ "type": "transcript.text.done", "text": done.text.trim() }))
            }
            Err(e) => Some(error_body(&e.into())),
        };
        std::future::ready(
            out.map(|v| Ok::<_, std::convert::Infallible>(SseEvent::default().data(v.to_string()))),
        )
    });
    Sse::new(chunks)
        .keep_alive(
            KeepAlive::new()
                .interval(super::KEEP_ALIVE)
                .text("keep-alive"),
        )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use aie_proto::worker::{DroppedRange, TranscriptDone};

    #[test]
    fn cues_are_formatted_as_subtitles_want() {
        assert_eq!(timestamp(0.0, ','), "00:00:00,000");
        assert_eq!(timestamp(3723.4567, '.'), "01:02:03.457");
        let s = TranscriptSegment {
            start: 0.5,
            end: 2.0,
            text: " a --> b\nc".into(),
            ..Default::default()
        };
        assert_eq!(
            subtitles(std::slice::from_ref(&s), false),
            "1\n00:00:00,500 --> 00:00:02,000\na -> b c\n\n"
        );
        assert_eq!(
            subtitles(&[s], true),
            "WEBVTT\n\n00:00:00.500 --> 00:00:02.000\na -> b c\n\n"
        );
    }

    #[test]
    fn languages_are_codes_names_or_codes_with_a_region() {
        assert_eq!(language("de"), Some("de"));
        assert_eq!(language("German"), Some("de"));
        assert_eq!(language("pt-BR"), Some("pt"));
        assert_eq!(language("es_419"), Some("es"));
        assert_eq!(language("zh-Hant"), None);
        assert_eq!(language("xx"), None);
    }

    /// An upload that never stalls, but never ends either.
    #[tokio::test]
    async fn a_trickled_upload_meets_the_deadline() {
        use axum::extract::FromRequest;
        let head = "--x\r\nContent-Disposition: form-data; name=\"file\"; \
                    filename=\"a.wav\"\r\n\r\n";
        let pieces = futures_util::stream::unfold(Some(head), |head| async move {
            tokio::time::sleep(Duration::from_millis(1)).await;
            Some((
                Ok::<_, std::io::Error>(head.unwrap_or("a").to_string()),
                None,
            ))
        });
        let request = axum::http::Request::builder()
            .header(header::CONTENT_TYPE, "multipart/form-data; boundary=x")
            .body(axum::body::Body::from_stream(pieces))
            .unwrap();
        let body = Multipart::from_request(request, &()).await.unwrap();
        let limits = speech::Limits::default();
        let read = read_within(
            Duration::from_millis(100),
            &limits,
            Route::Transcriptions,
            body,
        );
        let refused = tokio::time::timeout(Duration::from_secs(30), read)
            .await
            .expect("the deadline did not end the upload")
            .err()
            .unwrap();
        assert_eq!(refused.0.0, 408, "{}", refused.0.1);
    }

    #[tokio::test]
    async fn verbose_json_names_dropped_stretches_only_when_there_are_any() {
        let mut form = Form::default();
        form.one.insert("model".into(), "m".into());
        form.one
            .insert("response_format".into(), "verbose_json".into());
        let request = check(Route::Transcriptions, &form).ok().unwrap();
        for dropped in [
            Vec::new(),
            vec![DroppedRange {
                start: 30.0,
                end: 60.0,
            }],
        ] {
            let done = Event::Done(TranscriptDone {
                language: Some("en".into()),
                duration: 60.0,
                text: "hello".into(),
                dropped: dropped.clone(),
            });
            let events = futures_util::stream::iter([Ok(done)]);
            let response = collect(&request, events).await.ok().unwrap();
            let body = axum::body::to_bytes(response.into_body(), 1 << 20)
                .await
                .unwrap();
            let v: Value = serde_json::from_slice(&body).unwrap();
            match dropped.is_empty() {
                true => assert!(v.get("dropped").is_none(), "{v}"),
                false => assert_eq!(v["dropped"], json!([{ "start": 30.0, "end": 60.0 }])),
            }
        }
    }

    /// The verbose_json of one segment from a model, for a request that
    /// names `named` as its language.
    async fn verbose(named: Option<&str>, heard: Option<&str>, no_speech: Option<f32>) -> Value {
        let mut form = Form::default();
        form.one.insert("model".into(), "m".into());
        form.one
            .insert("response_format".into(), "verbose_json".into());
        if let Some(named) = named {
            form.one.insert("language".into(), named.into());
        }
        let request = check(Route::Transcriptions, &form).ok().unwrap();
        let events = futures_util::stream::iter([
            Ok(Event::Segment(TranscriptSegment {
                text: "hello".into(),
                no_speech_prob: no_speech,
                ..Default::default()
            })),
            Ok(Event::Done(TranscriptDone {
                language: heard.map(String::from),
                duration: 1.0,
                text: "hello".into(),
                dropped: Vec::new(),
            })),
        ]);
        let response = collect(&request, events).await.ok().unwrap();
        let body = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .unwrap();
        serde_json::from_slice(&body).unwrap()
    }

    #[tokio::test]
    async fn verbose_json_says_unknown_for_a_language_nobody_named() {
        assert_eq!(verbose(None, None, None).await["language"], "unknown");
        assert_eq!(verbose(Some("de"), None, None).await["language"], "german");
        assert_eq!(verbose(None, Some("fr"), None).await["language"], "french");
    }

    #[tokio::test]
    async fn verbose_json_has_a_no_speech_prob_without_an_estimate() {
        let v = verbose(None, None, None).await;
        assert_eq!(v["segments"][0]["no_speech_prob"], 0.0);
        let v = verbose(None, None, Some(0.5)).await;
        assert_eq!(v["segments"][0]["no_speech_prob"], 0.5);
    }
}
