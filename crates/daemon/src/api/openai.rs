//! OpenAI-compatible API: /v1/models, /v1/chat/completions, /v1/completions.

use super::{Body, State, content_text};
use crate::sampling::stop_list;
use crate::{ApiError, GenOptions};
use aie_proto::worker::done::Reason;
use aie_proto::worker::generate_event::Event;
use aie_proto::worker::generate_request::Input;
use aie_proto::worker::{Chat, ChatMessage};
use axum::Json;
use axum::http::HeaderMap;
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, Sse};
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

fn err(e: ApiError) -> Response {
    let code = StatusCode::from_u16(e.0).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (code, Json(error_body(&e))).into_response()
}

/// OpenAI's `usage`, with the prompt tokens served from the cache (#18).
fn usage(d: &aie_proto::worker::Done) -> Value {
    json!({
        "prompt_tokens": d.prompt_tokens,
        "completion_tokens": d.completion_tokens,
        "total_tokens": d.prompt_tokens + d.completion_tokens,
        "prompt_tokens_details": { "cached_tokens": d.cached_tokens },
    })
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn finish_reason(r: i32) -> &'static str {
    match Reason::try_from(r).unwrap_or(Reason::Unspecified) {
        Reason::Length | Reason::ContextFull => "length",
        _ => "stop",
    }
}

pub async fn models(st: State) -> Response {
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
    messages: Vec<Value>,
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
    };
    GenOptions {
        sampling: s,
        max_tokens: r.max_completion_tokens.or(r.max_tokens).unwrap_or(0),
        // checked in `check`
        stop: stop_list(r.stop.as_ref()).ok().flatten(),
        n_ctx: None,
        keep_alive: Some(d.cfg.keep_alive),
        session: r
            .prompt_cache_key
            .clone()
            .or_else(|| super::session_header(headers)),
    }
}

pub async fn chat(st: State, headers: HeaderMap, Body(r): Body<Req>) -> Response {
    let mut messages = Vec::new();
    for m in &r.messages {
        let Some(role) = m.get("role").and_then(|x| x.as_str()) else {
            return err(ApiError::bad_request("message without a role"));
        };
        let role = if role == "developer" { "system" } else { role };
        match content_text(m.get("content").unwrap_or(&Value::Null)) {
            Ok(c) => messages.push(ChatMessage {
                role: role.into(),
                content: c,
            }),
            Err(e) => return err(e),
        }
    }
    if messages.is_empty() {
        return err(ApiError::bad_request("messages is empty"));
    }
    if let Err(e) = check(&r) {
        return err(e);
    }
    let o = options(&st.0, &r, &headers);
    respond(
        st,
        r.model,
        Input::Chat(Chat { messages }),
        o,
        r.stream,
        true,
    )
    .await
}

pub async fn completions(st: State, headers: HeaderMap, Body(r): Body<Req>) -> Response {
    let prompt = match &r.prompt {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(a)) if a.len() == 1 && a[0].is_string() => {
            a[0].as_str().unwrap().to_string()
        }
        _ => return err(ApiError::bad_request("prompt must be a string")),
    };
    if let Err(e) = check(&r) {
        return err(e);
    }
    let o = options(&st.0, &r, &headers);
    respond(st, r.model, Input::Prompt(prompt), o, r.stream, false).await
}

async fn respond(
    st: State,
    model: String,
    input: Input,
    o: GenOptions,
    stream: bool,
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
        let chunks = events.flat_map(move |ev| {
            let mut out: Vec<Value> = Vec::new();
            let chunk = |choice: Value| {
                json!({ "id": id2, "object": if chat { "chat.completion.chunk" } else { "text_completion" }, "created": created, "model": name2, "choices": [choice] })
            };
            match ev {
                Ok(e) => match e.event {
                    Some(Event::Text(t)) => {
                        if chat {
                            let delta = if first { json!({ "role": "assistant", "content": t }) } else { json!({ "content": t }) };
                            first = false;
                            out.push(chunk(json!({ "index": 0, "delta": delta, "finish_reason": Value::Null })));
                        } else {
                            out.push(chunk(json!({ "index": 0, "text": t, "finish_reason": Value::Null })));
                        }
                    }
                    Some(Event::Done(d)) => {
                        let fin = finish_reason(d.reason);
                        let mut c = if chat {
                            chunk(json!({ "index": 0, "delta": {}, "finish_reason": fin }))
                        } else {
                            chunk(json!({ "index": 0, "text": "", "finish_reason": fin }))
                        };
                        c["usage"] = usage(&d);
                        out.push(c);
                    }
                    None => {}
                },
                Err(e) => out.push(error_body(&e)),
            }
            futures_util::stream::iter(out)
        });
        let sse = chunks
            .map(|v| Ok::<_, std::convert::Infallible>(SseEvent::default().data(v.to_string())))
            .chain(futures_util::stream::once(async {
                Ok(SseEvent::default().data("[DONE]"))
            }));
        return Sse::new(sse).into_response();
    }

    let mut text = String::new();
    let mut events = Box::pin(events);
    while let Some(ev) = events.next().await {
        match ev {
            Err(e) => return err(e),
            Ok(e) => match e.event {
                Some(Event::Text(t)) => text.push_str(&t),
                Some(Event::Done(d)) => {
                    let usage = usage(&d);
                    let choice = if chat {
                        json!({ "index": 0, "message": { "role": "assistant", "content": text }, "finish_reason": finish_reason(d.reason) })
                    } else {
                        json!({ "index": 0, "text": text, "finish_reason": finish_reason(d.reason) })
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
