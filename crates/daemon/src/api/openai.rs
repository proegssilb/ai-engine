//! OpenAI-compatible API: /v1/models, /v1/chat/completions, /v1/completions.

use super::{Body, State};
use crate::sampling::stop_list;
use crate::{ApiError, GenOptions};
use aie_proto::worker::done::Reason;
use aie_proto::worker::generate_event::Event;
use aie_proto::worker::generate_request::Input;
use axum::Json;
use axum::http::HeaderMap;
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{Value, json};
use std::time::{SystemTime, UNIX_EPOCH};

/// OpenAI-style error body: `{"error": {"message", "type", "code"}}`.
fn error_body(e: &ApiError) -> Value {
    let kind = if e.0 == 404 {
        "not_found_error"
    } else if e.0 < 500 {
        "invalid_request_error"
    } else {
        "server_error"
    };
    json!({ "error": { "message": e.1, "type": kind, "code": e.2 } })
}

pub(super) fn err(e: ApiError) -> Response {
    let code = StatusCode::from_u16(e.0).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (code, Json(error_body(&e))).into_response()
}

/// OpenAI's `usage`, with the prompt tokens served from the cache (#18).
fn usage(d: &aie_proto::worker::Done) -> Value {
    json!({
        "prompt_tokens": d.prompt_tokens,
        "completion_tokens": d.completion_tokens,
        "total_tokens": d.prompt_tokens + d.completion_tokens,
        "prompt_tokens_details": {
            "cached_tokens": d.cached_tokens,
            "audio_tokens": d.audio_tokens,
        },
    })
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// A finished tool call wins over a length stop: the parser only reports
/// complete calls, and the client has to act on them either way (#11).
fn finish_reason(r: i32, tool_calls: bool) -> &'static str {
    match Reason::try_from(r).unwrap_or(Reason::Unspecified) {
        _ if tool_calls => "tool_calls",
        Reason::Length | Reason::ContextFull => "length",
        _ => "stop",
    }
}

pub async fn models(st: State, headers: HeaderMap) -> Response {
    // Anthropic's SDKs list models on the same path, and say who they are
    if headers.contains_key("anthropic-version") {
        return super::anthropic::models(st);
    }
    match st.0.stores.list() {
        Ok(ms) => Json(json!({
            "object": "list",
            "data": ms.iter().map(|m| json!({ "id": m.manifest.name, "object": "model", "created": m.manifest.pulled_at, "owned_by": "ai-engine" })).collect::<Vec<_>>(),
        }))
        .into_response(),
        Err(e) => err(ApiError::internal(e.to_string())),
    }
}

#[derive(Deserialize)]
pub struct Req {
    model: String,
    #[serde(default)]
    prompt: Option<Value>,
    #[serde(default)]
    stream: bool,
    max_tokens: Option<u32>,
    max_completion_tokens: Option<u32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    /// Not OpenAI's, but sent by clients that know llama.cpp's server.
    top_k: Option<i32>,
    min_p: Option<f32>,
    seed: Option<i64>,
    stop: Option<Value>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    /// Not OpenAI's, but vLLM's.
    repetition_penalty: Option<f32>,
    /// Not OpenAI's, but vLLM's: the most tokens reasoning may take.
    thinking_token_budget: Option<Value>,
    /// Choices to return; only 1 is supported. Signed, so that a negative
    /// one gets the same 400 as any other.
    n: Option<i64>,
    /// OpenAI's key for routing requests to the same prompt cache (#18).
    prompt_cache_key: Option<String>,
}

/// What a request asks that can't be served as asked. One choice per
/// request: say so rather than quietly return one of `n`. A malformed
/// `stop` is an error too, not a reason to use the model's own.
fn check(r: &Req) -> Result<(), ApiError> {
    if let Some(n) = r.n
        && n != 1
    {
        return Err(ApiError::bad_request(format!(
            "n = {n} isn't supported; only one choice per request (n = 1)"
        )));
    }
    stop_list(r.stop.as_ref()).map_err(ApiError::bad_request)?;
    for (name, v) in [
        ("presence_penalty", r.presence_penalty),
        ("frequency_penalty", r.frequency_penalty),
    ] {
        if v.is_some_and(|v| !(-2.0..=2.0).contains(&v)) {
            return Err(ApiError::bad_request(format!(
                "{name} must be between -2 and 2"
            )));
        }
    }
    if r.repetition_penalty
        .is_some_and(|v| !(v.is_finite() && v > 0.0))
    {
        return Err(ApiError::bad_request(
            "repetition_penalty must be a number above 0",
        ));
    }
    if r.thinking_token_budget
        .as_ref()
        .is_some_and(|v| v.as_u64().is_none())
    {
        return Err(ApiError::bad_request(
            "thinking_token_budget must be a whole number, 0 or more",
        ));
    }
    Ok(())
}

fn options(d: &crate::Daemon, r: &Req, headers: &HeaderMap) -> GenOptions {
    let s = crate::sampling::Requested {
        temperature: r.temperature,
        top_k: r.top_k,
        top_p: r.top_p,
        min_p: r.min_p,
        // a negative seed asks for a random one (ollama's and llama.cpp's
        // -1): llama.cpp's u32::MAX, not "unset", which a model's own seed
        // would fill
        seed: r.seed.map(|v| u32::try_from(v).unwrap_or(u32::MAX)),
        presence_penalty: r.presence_penalty,
        frequency_penalty: r.frequency_penalty,
        repeat_penalty: r.repetition_penalty,
        ..Default::default()
    };
    GenOptions {
        audio: Vec::new(),
        sampling: s,
        max_tokens: r.max_completion_tokens.or(r.max_tokens).unwrap_or(0),
        // checked in `check`
        stop: stop_list(r.stop.as_ref()).ok().flatten(),
        n_ctx: None,
        keep_alive: Some(d.cfg.keep_alive),
        session: r
            .prompt_cache_key
            .as_deref()
            .map(str::trim)
            .filter(|k| !k.is_empty())
            .map(String::from)
            .or_else(|| super::session_header(headers)),
        // chat only; set there
        json_schema: None,
        // checked in `check`; one too large to count is no cap at all
        thinking_budget: r
            .thinking_token_budget
            .as_ref()
            .and_then(Value::as_u64)
            .map(|n| u32::try_from(n).unwrap_or(u32::MAX)),
        thinking_budget_required: true,
    }
}

type Parsed = Result<Body<Value>, ApiError>;

/// A body this server can serve: the request's fields, and the body itself.
fn parse(body: Parsed) -> Result<(Req, Value), ApiError> {
    let Body(body) = body?;
    super::unsupported::openai(&body)?;
    // from a reference: the body may hold pictures, not worth a copy
    let r = Req::deserialize(&body)
        .map_err(|e| ApiError::bad_request(format!("invalid request: {e}")))?;
    check(&r)?;
    Ok((r, body))
}

/// What only a stream is asked: whether its usage comes on its own, last.
fn include_usage(body: &Value) -> bool {
    body["stream_options"]["include_usage"] == true
}

pub async fn chat(st: State, headers: HeaderMap, body: Parsed) -> Response {
    let (r, body) = match parse(body) {
        Ok(x) => x,
        Err(e) => return err(e),
    };
    // The model's own template, with tools and thinking (issue #11).
    let mut req = match super::chat::from_openai(body.as_object().unwrap_or(&Default::default())) {
        Ok(v) => v,
        Err(e) => return err(e),
    };
    let mut o = options(&st.0, &r, &headers);
    o.audio = match super::clips::take(&mut req) {
        Ok(a) => a,
        Err(e) => return err(e),
    };
    o.json_schema = match super::chat::openai_response_format(body.get("response_format")) {
        Ok(f) => f,
        Err(e) => return err(e),
    };
    respond(
        st,
        r.model,
        Input::ChatJson(req.to_string()),
        o,
        r.stream,
        include_usage(&body),
        true,
    )
    .await
}

pub async fn completions(st: State, headers: HeaderMap, body: Parsed) -> Response {
    let (r, body) = match parse(body) {
        Ok(x) => x,
        Err(e) => return err(e),
    };
    if r.thinking_token_budget.is_some() {
        return err(ApiError::bad_request(
            "thinking_token_budget isn't supported on /v1/completions: \
             a raw prompt's reply isn't read for reasoning",
        ));
    }
    let prompt = match &r.prompt {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(a)) if a.len() == 1 && a[0].is_string() => {
            a[0].as_str().unwrap().to_string()
        }
        _ => return err(ApiError::bad_request("prompt must be a string")),
    };
    let o = options(&st.0, &r, &headers);
    respond(
        st,
        r.model,
        Input::Prompt(prompt),
        o,
        r.stream,
        include_usage(&body),
        false,
    )
    .await
}

/// A stream's response: a comment whenever it has been silent for `every`,
/// so that neither the client nor a proxy gives up on it.
fn sse<S>(chunks: S, every: std::time::Duration) -> Response
where
    S: futures_util::Stream<Item = Value> + Send + 'static,
{
    let events = chunks
        .map(|v| Ok::<_, std::convert::Infallible>(SseEvent::default().data(v.to_string())))
        .chain(futures_util::stream::once(async {
            Ok(SseEvent::default().data("[DONE]"))
        }));
    Sse::new(events)
        .keep_alive(KeepAlive::new().interval(every).text("keep-alive"))
        .into_response()
}

async fn respond(
    st: State,
    model: String,
    input: Input,
    o: GenOptions,
    stream: bool,
    usage_last: bool,
    chat: bool,
) -> Response {
    let (resolved, events) = match st.0.generate(&model, input, o).await {
        Ok(x) => x,
        Err(e) => return err(e),
    };
    let name = resolved.name;
    let id = format!(
        "{}-{:x}",
        if chat { "chatcmpl" } else { "cmpl" },
        now() ^ (std::process::id() as u64) << 32 ^ rand_suffix()
    );
    let created = now();
    let object = if chat {
        "chat.completion"
    } else {
        "text_completion"
    };

    if stream {
        let (id2, name2) = (id.clone(), name.clone());
        let mut first = chat;
        let mut called = false;
        let chunks = events.flat_map(move |ev| {
            let mut out: Vec<Value> = Vec::new();
            let object = if chat { "chat.completion.chunk" } else { "text_completion" };
            let chunk = |choice: Value| {
                let mut c = json!({ "id": id2, "object": object, "created": created, "model": name2, "choices": [choice] });
                // with `include_usage`, every chunk has the field
                if usage_last {
                    c["usage"] = Value::Null;
                }
                c
            };
            let mut delta = |mut d: Value| {
                if first {
                    d["role"] = json!("assistant");
                    first = false;
                }
                chunk(json!({ "index": 0, "delta": d, "finish_reason": Value::Null }))
            };
            match ev {
                Ok(e) => match e.event {
                    Some(Event::Text(t)) => {
                        if chat {
                            out.push(delta(json!({ "content": t })));
                        } else {
                            out.push(chunk(json!({ "index": 0, "text": t, "finish_reason": Value::Null })));
                        }
                    }
                    Some(Event::Reasoning(t)) => out.push(delta(json!({ "reasoning_content": t }))),
                    Some(Event::ToolCallsJson(j)) => match super::chat::tool_calls(&j) {
                        Ok(calls) => {
                            called |= !calls.is_empty();
                            let calls: Vec<Value> = calls
                                .iter()
                                .enumerate()
                                .map(|(i, c)| {
                                    let mut v = super::chat::openai_tool_call(c, i, &id2);
                                    v["index"] = json!(i);
                                    v
                                })
                                .collect();
                            out.push(delta(json!({ "tool_calls": calls })));
                        }
                        Err(e) => out.push(json!({ "error": { "message": e.1, "type": "server_error" } })),
                    },
                    Some(Event::Done(d)) => {
                        let fin = finish_reason(d.reason, called);
                        let mut c = if chat {
                            chunk(json!({ "index": 0, "delta": {}, "finish_reason": fin }))
                        } else {
                            chunk(json!({ "index": 0, "text": "", "finish_reason": fin }))
                        };
                        if usage_last {
                            out.push(c);
                            out.push(json!({ "id": id2, "object": object, "created": created, "model": name2, "choices": [], "usage": usage(&d) }));
                        } else {
                            c["usage"] = usage(&d);
                            out.push(c);
                        }
                    }
                    None => {}
                },
                Err(e) => out.push(error_body(&e)),
            }
            futures_util::stream::iter(out)
        });
        return sse(chunks, super::KEEP_ALIVE);
    }

    let mut text = String::new();
    let mut reasoning = String::new();
    let mut calls = Vec::new();
    let mut events = Box::pin(events);
    while let Some(ev) = events.next().await {
        match ev {
            Err(e) => return err(e),
            Ok(e) => match e.event {
                Some(Event::Text(t)) => text.push_str(&t),
                Some(Event::Reasoning(t)) => reasoning.push_str(&t),
                Some(Event::ToolCallsJson(j)) => match super::chat::tool_calls(&j) {
                    Ok(c) => calls = c,
                    Err(e) => return err(e),
                },
                Some(Event::Done(d)) => {
                    let usage = usage(&d);
                    let fin = finish_reason(d.reason, !calls.is_empty());
                    let choice = if chat {
                        let mut message = json!({ "role": "assistant", "content": text });
                        if !reasoning.is_empty() {
                            message["reasoning_content"] = json!(reasoning);
                        }
                        if !calls.is_empty() {
                            message["tool_calls"] = calls
                                .iter()
                                .enumerate()
                                .map(|(i, c)| super::chat::openai_tool_call(c, i, &id))
                                .collect();
                        }
                        json!({ "index": 0, "message": message, "finish_reason": fin })
                    } else {
                        json!({ "index": 0, "text": text, "finish_reason": fin })
                    };
                    return Json(json!({ "id": id, "object": object, "created": created, "model": name, "choices": [choice], "usage": usage })).into_response();
                }
                None => {}
            },
        }
    }
    err(ApiError::internal("generation ended without a result"))
}

fn rand_suffix() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u64(now());
    h.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_oversized_message_is_not_a_context_overflow() {
        let e = ApiError::from_worker(&tonic::Status::out_of_range(
            "Error, decoded message length too large: found 9 bytes, the limit is: 8 bytes",
        ));
        assert_eq!((e.0, e.2), (413, None));
    }

    #[tokio::test]
    async fn a_silent_stream_gets_comments() {
        let quiet = futures_util::stream::once(async {
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            json!({ "a": 1 })
        });
        let r = sse(quiet, std::time::Duration::from_millis(10));
        let body = axum::body::to_bytes(r.into_body(), usize::MAX)
            .await
            .unwrap();
        let body = String::from_utf8(body.to_vec()).unwrap();
        assert!(body.starts_with(": keep-alive\n\n"), "{body}");
        assert!(
            body.ends_with("data: {\"a\":1}\n\ndata: [DONE]\n\n"),
            "{body}"
        );
    }

    #[test]
    fn penalties_reach_the_sampling_request() {
        let d = crate::Config::new(
            std::env::temp_dir().join(format!("aie-openai-penalties-{}", std::process::id())),
        );
        let home = d.home.clone();
        let d = crate::Daemon::new(d).unwrap();
        let body = json!({ "model": "m", "presence_penalty": 1.5, "frequency_penalty": -0.5,
            "repetition_penalty": 1.2 });
        let (r, _) = parse(Ok(Body(body))).unwrap();
        let s = options(&d, &r, &HeaderMap::new()).sampling;
        assert_eq!(
            (s.presence_penalty, s.frequency_penalty, s.repeat_penalty),
            (Some(1.5), Some(-0.5), Some(1.2))
        );
        assert!(!s.windowed && s.repeat_last_n.is_none());
        std::fs::remove_dir_all(&home).ok();
    }

    #[test]
    fn context_overflow_is_an_invalid_request_with_openais_code() {
        let e = ApiError::from_worker(&tonic::Status::out_of_range(
            "prompt is 9 tokens, context is 8",
        ));
        assert_eq!(e.0, 400);
        assert_eq!(
            error_body(&e),
            json!({ "error": {
                "message": "prompt is 9 tokens, context is 8",
                "type": "invalid_request_error",
                "code": "context_length_exceeded",
            } })
        );
    }

    #[test]
    fn other_worker_errors_keep_their_kind() {
        let bad = ApiError::from_worker(&tonic::Status::invalid_argument("bad template"));
        assert_eq!((bad.0, bad.2), (400, None));
        let internal = ApiError::from_worker(&tonic::Status::internal("decode failed"));
        assert_eq!(internal.0, 500);
        assert_eq!(error_body(&internal)["error"]["type"], "server_error");
        assert_eq!(error_body(&internal)["error"]["code"], Value::Null);
    }
}
