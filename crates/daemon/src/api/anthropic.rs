//! Anthropic-compatible API (#65): /v1/messages and
//! /v1/messages/count_tokens, translated onto the same worker chat request
//! as the other APIs.
//!
//! Fields this server has no use for and that don't change the answer
//! (`cache_control`, `metadata` beyond the session, `service_tier`, the
//! `anthropic-beta` header, ...) are accepted and ignored. What it can't do
//! (documents, images by URL or file id, server tools, MCP servers, a
//! `strict` tool it can't enforce) is refused.

use super::{State, session_header};
use crate::{ApiError, CONTEXT_LENGTH_EXCEEDED, GenOptions};
use aie_proto::worker::Done;
use aie_proto::worker::done::Reason;
use aie_proto::worker::generate_event::Event;
use aie_proto::worker::generate_request::Input;
use axum::Json;
use axum::body::Bytes;
use axum::extract::rejection::BytesRejection;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use futures_util::{Stream, StreamExt};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::hash::BuildHasher;
use std::time::Duration;

/// How long a stream stays silent (a long prefill, a tool call being written,
/// thinking that isn't shown) before it sends a `ping`.
const PING_EVERY: Duration = Duration::from_secs(10);

/// What a thinking block carries as its `signature`. Nothing is signed here:
/// clients only hand it back, and it isn't checked.
const SIGNATURE: &str = "ai-engine";

fn error_body(e: &ApiError) -> Value {
    let kind = match e.0 {
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        529 => "overloaded_error",
        c if c < 500 => "invalid_request_error",
        _ => "api_error",
    };
    let message = if e.2 == Some(CONTEXT_LENGTH_EXCEEDED) {
        too_long(&e.1)
    } else {
        e.1.clone()
    };
    json!({ "type": "error", "error": { "type": kind, "message": message } })
}

/// Anthropic's wording for a prompt that doesn't fit, which clients such as
/// Claude Code look for to compact the conversation and retry. The numbers
/// are the first two in the worker's message: the prompt's and the context's.
fn too_long(message: &str) -> String {
    let mut numbers = message
        .split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty());
    match (numbers.next(), numbers.next()) {
        (Some(prompt), Some(max)) => {
            format!("prompt is too long: {prompt} tokens > {max} maximum")
        }
        _ => format!("prompt is too long: {message}"),
    }
}

fn err(e: ApiError) -> Response {
    let code = StatusCode::from_u16(e.0).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (code, Json(error_body(&e))).into_response()
}

fn bad(m: impl Into<String>) -> ApiError {
    ApiError::bad_request(m)
}

#[derive(Deserialize)]
struct Req {
    model: String,
    messages: Vec<Value>,
    #[serde(default)]
    system: Value,
    max_tokens: Option<u32>,
    #[serde(default)]
    stream: bool,
    stop_sequences: Option<Vec<String>>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    #[serde(default)]
    metadata: Value,
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Value,
    #[serde(default)]
    thinking: Value,
    #[serde(default)]
    output_config: Value,
    /// The older spelling of `output_config.format`.
    #[serde(default)]
    output_format: Value,
    #[serde(default)]
    mcp_servers: Value,
    #[serde(default)]
    container: Value,
}

/// A request, translated.
#[derive(Debug)]
struct Translated {
    model: String,
    /// The worker's chat request (`GenerateRequest.chat_json`).
    chat: Value,
    max_tokens: Option<u32>,
    stream: bool,
    stop: Vec<String>,
    sampling: crate::sampling::Requested,
    json_schema: Option<String>,
    /// Whether the client asked for thinking, and so gets thinking blocks.
    thinking: bool,
    /// `thinking.budget_tokens`.
    thinking_budget: Option<u32>,
    user_id: Option<String>,
}

fn translate(body: &[u8]) -> Result<Translated, ApiError> {
    let r: Req = serde_json::from_slice(body).map_err(|e| bad(format!("invalid request: {e}")))?;
    if r.max_tokens == Some(0) {
        return Err(bad("max_tokens must be at least 1"));
    }
    if super::unsupported::set(&r.mcp_servers) {
        return Err(bad(
            "mcp_servers isn't supported: this server connects to no MCP server",
        ));
    }
    if super::unsupported::set(&r.container) {
        return Err(bad("container isn't supported: there is no code execution"));
    }
    let mut strict = Vec::new();
    let mut chat = Map::new();
    chat.insert(
        "messages".into(),
        json!(conversation(&r.system, &r.messages)?),
    );

    let offered = r.tools.as_ref().filter(|t| !t.is_empty());
    if offered.is_none() && matches!(r.tool_choice["type"].as_str(), Some("any" | "tool")) {
        return Err(bad("tool_choice any and tool need tools"));
    }
    if let Some(tools) = offered {
        strict = tools
            .iter()
            .filter(|t| t["strict"] == true)
            .filter_map(|t| t["name"].as_str().map(String::from))
            .collect();
        let mut tools = tools.iter().map(tool).collect::<Result<Vec<_>, _>>()?;
        let choice = &r.tool_choice;
        if !choice.is_null() {
            let choice_type = match choice["type"].as_str() {
                Some("auto") => "auto",
                Some("none") => "none",
                Some("any") => "required",
                Some("tool") => {
                    let name = choice["name"]
                        .as_str()
                        .ok_or_else(|| bad("tool_choice.name is missing"))?;
                    // offered alone, so it is the only one the model can call
                    tools.retain(|t| t["function"]["name"] == name);
                    if tools.is_empty() {
                        return Err(bad(format!("tool_choice names no tool: {name:?}")));
                    }
                    "required"
                }
                _ => return Err(bad("tool_choice.type must be auto, any, tool or none")),
            };
            chat.insert("tool_choice".into(), json!(choice_type));
            // held under auto too: the answer ends with the first call
            if choice["disable_parallel_tool_use"] == true {
                chat.insert("parallel_tool_calls".into(), json!(false));
            }
        }
        chat.insert("tools".into(), Value::Array(tools));
    }

    let effort = match &r.output_config["effort"] {
        Value::Null => None,
        Value::String(e) => match e.as_str() {
            "low" | "medium" | "high" | "xhigh" => Some(e.as_str()),
            // templates that don't name their levels refuse "max"; ones that
            // do take the nearest to "xhigh", their highest
            "max" => Some("xhigh"),
            _ => {
                return Err(bad(
                    "output_config.effort must be low, medium, high, xhigh or max",
                ));
            }
        },
        _ => return Err(bad("output_config.effort must be a string")),
    };
    let mut thinking_budget = None;
    let budget_effort = match r.thinking.get("type").map(|t| t.as_str()) {
        // as Anthropic: no `thinking` means no thinking
        None if r.thinking.is_null() => None,
        // "between_tools" asks for no thinking before the answer, only
        // between tool calls, which this server can't do: none, then
        Some(Some("disabled" | "between_tools")) => None,
        Some(Some("enabled")) => {
            let budget = match &r.thinking["budget_tokens"] {
                Value::Null => return Err(bad("thinking.budget_tokens is missing")),
                v => v.as_u64().filter(|n| *n >= 1024).ok_or_else(|| {
                    bad("thinking.budget_tokens must be a whole number, at least 1024")
                })?,
            };
            thinking_budget = Some(u32::try_from(budget).unwrap_or(u32::MAX));
            // templates that take an effort level get one too
            Some(Some(match budget {
                0..4096 => "low",
                4096..16384 => "medium",
                _ => "high",
            }))
        }
        Some(Some("adaptive")) => Some(None),
        _ => {
            return Err(bad(
                "thinking.type must be enabled, disabled, adaptive or between_tools",
            ));
        }
    };
    let thinking = budget_effort.is_some();
    chat.insert("enable_thinking".into(), json!(thinking));
    if let Some(from_budget) = budget_effort
        && let Some(e) = effort.or(from_budget)
    {
        chat.insert("reasoning_effort".into(), json!(e));
    }

    let format = match &r.output_config["format"] {
        Value::Null => &r.output_format,
        f => f,
    };
    let json_schema = match format {
        Value::Null => None,
        f if f["type"] == "json_schema" && f["schema"].is_object() => {
            Some(super::chat::checked_schema(&f["schema"])?)
        }
        _ => {
            return Err(bad(
                "output_config.format must be {\"type\": \"json_schema\", \"schema\": {...}}",
            ));
        }
    };

    let mut chat = Value::Object(chat);
    super::chat::strict_tools(&mut chat, strict)?;
    super::images::check_count(&chat)?;

    Ok(Translated {
        model: r.model,
        chat,
        max_tokens: r.max_tokens,
        stream: r.stream,
        stop: r.stop_sequences.unwrap_or_default(),
        sampling: crate::sampling::Requested {
            temperature: r.temperature,
            top_k: r.top_k,
            top_p: r.top_p,
            min_p: None,
            seed: None,
            // Anthropic has no penalties: only the model's defaults
            ..Default::default()
        },
        json_schema,
        thinking,
        thinking_budget,
        user_id: r.metadata["user_id"]
            .as_str()
            .map(str::trim)
            .filter(|u| !u.is_empty())
            .map(String::from),
    })
}

/// A custom tool in OpenAI's shape, which chat templates expect.
fn tool(t: &Value) -> Result<Value, ApiError> {
    if let Some(kind) = t["type"].as_str()
        && kind != "custom"
    {
        return Err(bad(format!(
            "tool type {kind:?} isn't supported; only custom tools with an input_schema"
        )));
    }
    let name = t["name"]
        .as_str()
        .ok_or_else(|| bad("tool without a name"))?;
    if !t["input_schema"].is_object() {
        return Err(bad(format!("tool {name:?} has no input_schema")));
    }
    let mut f = Map::new();
    f.insert("name".into(), json!(name));
    if let Some(d) = t["description"].as_str() {
        f.insert("description".into(), json!(d));
    }
    f.insert("parameters".into(), t["input_schema"].clone());
    Ok(json!({ "type": "function", "function": f }))
}

/// The blocks of a `content` that is a string or a list of blocks. Borrowed
/// where it can be: an image block is large.
fn blocks(content: &Value) -> Result<Cow<'_, [Value]>, ApiError> {
    match content {
        Value::String(s) => Ok(Cow::Owned(vec![json!({ "type": "text", "text": s })])),
        Value::Array(a) => Ok(Cow::Borrowed(a)),
        _ => Err(bad("content must be a string or a list of blocks")),
    }
}

fn block_type(b: &Value) -> Result<&str, ApiError> {
    b["type"]
        .as_str()
        .ok_or_else(|| bad("content block without a type"))
}

fn text_of(b: &Value) -> Result<&str, ApiError> {
    b["text"]
        .as_str()
        .ok_or_else(|| bad("text block without text"))
}

fn unsupported(kind: &str) -> ApiError {
    match kind {
        "image" => bad(
            "image content isn't supported here: put images in a user message \
             or a tool_result",
        ),
        "document" => bad(
            "document blocks aren't supported: send the text in a text block, or pages as \
             image blocks",
        ),
        _ => bad(format!("content block type {kind:?} isn't supported here")),
    }
}

/// An `image` block's picture.
fn image(b: &Value) -> Result<Value, ApiError> {
    let source = &b["source"];
    match source["type"].as_str() {
        Some("base64") => {}
        Some(kind @ ("url" | "file")) => {
            return Err(bad(format!(
                "image source type {kind:?} isn't supported, this server fetches nothing: \
                 send the image as a base64 source"
            )));
        }
        _ => return Err(bad("image.source.type must be base64")),
    }
    if let Some(media) = source["media_type"].as_str()
        && !media.starts_with("image/")
    {
        return Err(bad("image.source.media_type must be an image type"));
    }
    let data = source["data"]
        .as_str()
        .ok_or_else(|| bad("image.source.data is missing"))?;
    super::images::from_base64(data)
}

/// A turn's text and pictures as a message's content: without pictures, the
/// texts joined by newlines; else the parts, with neighbouring texts joined.
fn content_of(parts: Vec<Value>) -> Value {
    let mut out: Vec<Value> = Vec::new();
    for part in parts {
        match (out.last_mut(), part["text"].as_str()) {
            (Some(last), Some(text)) if last["type"] == "text" => {
                let joined = format!("{}\n{text}", last["text"].as_str().unwrap_or(""));
                last["text"] = json!(joined);
            }
            _ => out.push(part),
        }
    }
    match out.as_slice() {
        [] => json!(""),
        [only] if only["type"] == "text" => only["text"].clone(),
        _ => Value::Array(out),
    }
}

fn text_part(text: &str) -> Value {
    json!({ "type": "text", "text": text })
}

/// A `content` that may only hold text, joined by newlines.
fn only_text(content: &Value) -> Result<String, ApiError> {
    let mut out = Vec::new();
    for b in blocks(content)?.iter() {
        match block_type(b)? {
            "text" => out.push(text_of(b)?.to_string()),
            other => return Err(unsupported(other)),
        }
    }
    Ok(out.join("\n"))
}

/// A `tool_result`'s text and pictures. A `tool_reference` (Claude Code's
/// tool search) names a tool it has just loaded, whose definition is now
/// among `tools`.
fn tool_result_parts(content: &Value) -> Result<Vec<Value>, ApiError> {
    let mut out = Vec::new();
    for b in blocks(content)?.iter() {
        match block_type(b)? {
            "text" => out.push(text_part(text_of(b)?)),
            "image" => out.push(image(b)?),
            "tool_reference" => {
                let name = b["tool_name"]
                    .as_str()
                    .ok_or_else(|| bad("tool_reference without a tool_name"))?;
                out.push(text_part(&format!("Loaded tool: {name}")));
            }
            other => return Err(unsupported(other)),
        }
    }
    Ok(out)
}

/// The conversation in OpenAI's shape: `system` first, `tool_use` as tool
/// calls, each `tool_result` as a `tool` message, `thinking` as reasoning.
fn conversation(system: &Value, input: &[Value]) -> Result<Vec<Value>, ApiError> {
    if input.is_empty() {
        return Err(bad("messages is empty"));
    }
    let mut system = match system {
        Value::Null => Vec::new(),
        s => vec![only_text(s)?],
    };
    let mut out: Vec<Value> = Vec::new();
    // tool_use id to name, for templates that print a result's tool name
    let mut names: HashMap<String, String> = HashMap::new();
    for m in input {
        let content = &m["content"];
        match m["role"].as_str() {
            // templates take a system message only at the start; a later one
            // is told to the model as the user's
            Some("system") if out.is_empty() => system.push(only_text(content)?),
            Some("system") => {
                // a marker with no text (a change of effort) is no turn
                let text = only_text(content)?;
                if !text.is_empty() {
                    out.push(json!({ "role": "user", "content": text }));
                }
            }
            Some("user") => {
                let mut parts: Vec<Value> = Vec::new();
                let flush = |parts: &mut Vec<Value>, out: &mut Vec<Value>| {
                    if !parts.is_empty() {
                        let content = content_of(std::mem::take(parts));
                        out.push(json!({ "role": "user", "content": content }));
                    }
                };
                for b in blocks(content)?.iter() {
                    match block_type(b)? {
                        "text" => parts.push(text_part(text_of(b)?)),
                        "image" => parts.push(image(b)?),
                        "tool_result" => {
                            flush(&mut parts, &mut out);
                            let id = b["tool_use_id"]
                                .as_str()
                                .ok_or_else(|| bad("tool_result without a tool_use_id"))?;
                            let mut result = match &b["content"] {
                                Value::Null => Vec::new(),
                                c => tool_result_parts(c)?,
                            };
                            if b["is_error"] == true {
                                match result.first_mut().filter(|p| p["type"] == "text") {
                                    Some(p) => {
                                        let text = p["text"].as_str().unwrap_or("");
                                        p["text"] = json!(format!("Error: {text}"));
                                    }
                                    None => result.insert(0, text_part("Error: ")),
                                }
                            }
                            let mut msg = json!({ "role": "tool", "tool_call_id": id,
                                "content": content_of(result) });
                            if let Some(n) = names.get(id) {
                                msg["name"] = json!(n);
                            }
                            out.push(msg);
                        }
                        other => return Err(unsupported(other)),
                    }
                }
                flush(&mut parts, &mut out);
            }
            Some("assistant") => {
                let mut text = String::new();
                let mut reasoning = String::new();
                let mut calls = Vec::new();
                for b in blocks(content)?.iter() {
                    match block_type(b)? {
                        "text" => text.push_str(text_of(b)?),
                        "thinking" => reasoning.push_str(b["thinking"].as_str().unwrap_or("")),
                        // nothing in it that could be read back
                        "redacted_thinking" => {}
                        "tool_use" => {
                            let (Some(id), Some(name)) = (b["id"].as_str(), b["name"].as_str())
                            else {
                                return Err(bad("tool_use needs an id and a name"));
                            };
                            if !b["input"].is_object() {
                                return Err(bad("tool_use.input must be an object"));
                            }
                            names.insert(id.into(), name.into());
                            calls.push(json!({ "id": id, "type": "function",
                                "function": { "name": name, "arguments": b["input"].to_string() } }));
                        }
                        other => return Err(unsupported(other)),
                    }
                }
                let mut msg = json!({ "role": "assistant", "content": text });
                if !reasoning.is_empty() {
                    msg["reasoning_content"] = json!(reasoning);
                }
                if !calls.is_empty() {
                    msg["tool_calls"] = Value::Array(calls);
                }
                out.push(msg);
            }
            _ => return Err(bad("message role must be user or assistant")),
        }
    }
    if out.last().is_some_and(|m| m["role"] == "assistant") {
        return Err(bad(
            "the last message is the assistant's: prefilling the answer isn't supported",
        ));
    }
    if !system.is_empty() {
        out.insert(
            0,
            json!({ "role": "system", "content": system.join("\n\n") }),
        );
    }
    Ok(out)
}

/// Anthropic's `usage`: `input_tokens` leaves out what came from the cache.
fn usage(d: &Done) -> Value {
    json!({
        "input_tokens": d.prompt_tokens.saturating_sub(d.cached_tokens),
        "output_tokens": d.completion_tokens,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": d.cached_tokens,
    })
}

/// The content block being written.
enum Open {
    Thinking(String),
    Text(String),
}

/// One response, built from the worker's events. Each event gives the stream
/// events it amounts to; a non-streamed answer is what they added up to, so
/// the two can't differ.
struct Answer {
    id: String,
    model: String,
    show_thinking: bool,
    /// The request's own stop sequences, to say which one ended it.
    stops: Vec<String>,
    content: Vec<Value>,
    open: Option<Open>,
    /// Whitespace not yet known to begin a text block.
    space: String,
    called: bool,
    /// The prompt's length, for `message_start`; how much of it the cache
    /// had is only known at the end.
    prompt_tokens: u32,
    /// `stop_reason`, `stop_sequence` and `usage`, once done.
    end: Option<(&'static str, Value, Value)>,
}

impl Answer {
    fn new(id: String, model: String, show_thinking: bool, stops: Vec<String>) -> Answer {
        Answer {
            id,
            model,
            show_thinking,
            stops,
            content: Vec::new(),
            open: None,
            space: String::new(),
            called: false,
            prompt_tokens: 0,
            end: None,
        }
    }

    fn message(&self) -> Value {
        let (reason, sequence, usage) = match &self.end {
            Some((r, s, u)) => (json!(r), s.clone(), u.clone()),
            None => (
                Value::Null,
                Value::Null,
                json!({ "input_tokens": self.prompt_tokens, "output_tokens": 0 }),
            ),
        };
        json!({
            "id": self.id,
            "type": "message",
            "role": "assistant",
            "model": self.model,
            "content": self.content,
            "stop_reason": reason,
            "stop_sequence": sequence,
            "usage": usage,
        })
    }

    /// The stream's first event: the message, still empty.
    fn start(&self) -> Value {
        json!({ "type": "message_start", "message": self.message() })
    }

    fn start_block(&self, block: Value) -> Value {
        json!({ "type": "content_block_start", "index": self.content.len(), "content_block": block })
    }

    fn delta(&self, delta: Value) -> Value {
        json!({ "type": "content_block_delta", "index": self.content.len(), "delta": delta })
    }

    fn stop_block(&mut self, block: Value, out: &mut Vec<Value>) {
        out.push(json!({ "type": "content_block_stop", "index": self.content.len() }));
        self.content.push(block);
    }

    fn close(&mut self, out: &mut Vec<Value>) {
        match self.open.take() {
            Some(Open::Thinking(t)) => {
                out.push(self.delta(json!({ "type": "signature_delta", "signature": SIGNATURE })));
                self.stop_block(
                    json!({ "type": "thinking", "thinking": t, "signature": SIGNATURE }),
                    out,
                );
            }
            Some(Open::Text(t)) => self.stop_block(json!({ "type": "text", "text": t }), out),
            None => {}
        }
    }

    fn push(&mut self, event: Event) -> Result<Vec<Value>, ApiError> {
        let mut out = Vec::new();
        match event {
            Event::Reasoning(t) if self.show_thinking => {
                if !matches!(self.open, Some(Open::Thinking(_))) {
                    self.close(&mut out);
                    out.push(self.start_block(
                        json!({ "type": "thinking", "thinking": "", "signature": "" }),
                    ));
                    self.open = Some(Open::Thinking(String::new()));
                }
                out.push(self.delta(json!({ "type": "thinking_delta", "thinking": t })));
                if let Some(Open::Thinking(all)) = &mut self.open {
                    all.push_str(&t);
                }
            }
            Event::Reasoning(_) => {}
            Event::Text(mut t) => {
                if !matches!(self.open, Some(Open::Text(_))) {
                    self.space.push_str(&t);
                    if self.space.trim().is_empty() {
                        return Ok(out);
                    }
                    t = std::mem::take(&mut self.space);
                    self.close(&mut out);
                    out.push(self.start_block(json!({ "type": "text", "text": "" })));
                    self.open = Some(Open::Text(String::new()));
                }
                out.push(self.delta(json!({ "type": "text_delta", "text": t })));
                if let Some(Open::Text(all)) = &mut self.open {
                    all.push_str(&t);
                }
            }
            Event::ToolCallsJson(j) => {
                self.close(&mut out);
                self.space.clear();
                for c in super::chat::tool_calls(&j)? {
                    // the worker only reports calls whose arguments are an object
                    let input: Value = serde_json::from_str(&c.arguments)
                        .map_err(|e| ApiError::internal(format!("tool call arguments: {e}")))?;
                    let id = format!(
                        "toolu_{}_{}",
                        self.id.trim_start_matches("msg_"),
                        self.content.len()
                    );
                    let block =
                        json!({ "type": "tool_use", "id": id, "name": c.name, "input": {} });
                    out.push(self.start_block(block.clone()));
                    out.push(
                        self.delta(
                            json!({ "type": "input_json_delta", "partial_json": c.arguments }),
                        ),
                    );
                    let mut block = block;
                    block["input"] = input;
                    self.stop_block(block, &mut out);
                    self.called = true;
                }
            }
            Event::Done(d) => {
                self.close(&mut out);
                let reason = Reason::try_from(d.reason).unwrap_or(Reason::Unspecified);
                let (reason, sequence) = match reason {
                    // the client has to act on a finished call either way
                    _ if self.called => ("tool_use", Value::Null),
                    Reason::Length => ("max_tokens", Value::Null),
                    Reason::ContextFull => ("model_context_window_exceeded", Value::Null),
                    // not one the model's own stop list added
                    Reason::StopString if self.stops.contains(&d.stop_sequence) => {
                        ("stop_sequence", json!(d.stop_sequence))
                    }
                    _ => ("end_turn", Value::Null),
                };
                let usage = usage(&d);
                out.push(json!({
                    "type": "message_delta",
                    "delta": { "stop_reason": reason, "stop_sequence": sequence },
                    "usage": usage,
                }));
                out.push(json!({ "type": "message_stop" }));
                self.end = Some((reason, sequence, usage));
            }
        }
        Ok(out)
    }
}

/// The stream's events, `ping`s included: `message_start` first, then the
/// answer's, ending after `message_stop` or an `error`.
fn stream_events<S>(answer: Answer, events: S, ping: Duration) -> impl Stream<Item = Value>
where
    S: Stream<Item = Result<aie_proto::worker::GenerateEvent, ApiError>>,
{
    let first = VecDeque::from([answer.start(), json!({ "type": "ping" })]);
    // the last time the client was sent something: events that give it
    // nothing (hidden thinking) don't count
    let sent = tokio::time::Instant::now();
    let state = (first, answer, Some(Box::pin(events)), sent);
    futures_util::stream::unfold(
        state,
        move |(mut queue, mut answer, mut events, mut sent)| async move {
            loop {
                if let Some(v) = queue.pop_front() {
                    sent = tokio::time::Instant::now();
                    return Some((v, (queue, answer, events, sent)));
                }
                let source = events.as_mut()?;
                // `timeout_at` polls first: a source that is always ready
                // wouldn't be interrupted, so look at the clock too
                let next = if sent.elapsed() >= ping {
                    None
                } else {
                    tokio::time::timeout_at(sent + ping, source.next())
                        .await
                        .ok()
                };
                let Some(next) = next else {
                    sent = tokio::time::Instant::now();
                    return Some((json!({ "type": "ping" }), (queue, answer, events, sent)));
                };
                let pushed = match next {
                    Some(Ok(e)) => match e.event {
                        Some(e) => answer.push(e),
                        None => Ok(Vec::new()),
                    },
                    Some(Err(e)) => Err(e),
                    None => Err(ApiError::internal("generation ended without a result")),
                };
                match pushed {
                    Ok(out) => queue.extend(out),
                    Err(e) => {
                        queue.push_back(error_body(&e));
                        events = None;
                        continue;
                    }
                }
                if answer.end.is_some() {
                    // lets go of the worker
                    events = None;
                }
            }
        },
    )
}

fn read_body(body: Result<Bytes, BytesRejection>) -> Result<Translated, ApiError> {
    let body = body.map_err(|e| ApiError(e.status().as_u16(), e.body_text(), None))?;
    translate(&body)
}

/// The session: the `X-Session-Id` header, as on the other APIs, else
/// `metadata.user_id` (Claude Code puts its session in it).
fn session(headers: &HeaderMap, user_id: Option<String>) -> Option<String> {
    session_header(headers).or(user_id)
}

fn message_id() -> String {
    // two differently keyed hashes of nothing: 128 random bits
    let r = || std::collections::hash_map::RandomState::new().hash_one(());
    format!("msg_{:016x}{:016x}", r(), r())
}

/// A name that is no model reference (`claude-...`) is a model this server
/// doesn't have, like any other: 404, as Anthropic answers.
fn known(model: &str) -> Result<(), ApiError> {
    match aie_store::ModelRef::parse(model) {
        Ok(_) => Ok(()),
        Err(_) => Err(ApiError::not_found(format!("model {model} not found"))),
    }
}

/// `GET /v1/models` in Anthropic's shape.
pub fn models(st: State) -> Response {
    let list = match st.0.stores.list() {
        Ok(ms) => ms,
        Err(e) => return err(ApiError::internal(e.to_string())),
    };
    let data: Vec<Value> = list
        .iter()
        .map(|m| (m.manifest.name.clone(), m.manifest.pulled_at))
        .map(|(id, at)| {
            let created = std::time::UNIX_EPOCH + Duration::from_secs(at);
            json!({ "type": "model", "id": id, "display_name": id,
                "created_at": crate::rfc3339(created) })
        })
        .collect();
    let end = |m: Option<&Value>| m.map_or(Value::Null, |m| m["id"].clone());
    Json(json!({
        "first_id": end(data.first()),
        "last_id": end(data.last()),
        "has_more": false,
        "data": data,
    }))
    .into_response()
}

async fn answer(st: State, headers: HeaderMap, t: Translated) -> Result<Response, ApiError> {
    let max_tokens = t.max_tokens.ok_or_else(|| bad("max_tokens is required"))?;
    // as Anthropic: the budget is part of max_tokens, except with
    // interleaved thinking, where it spans a turn's tool calls
    let interleaved = headers
        .get_all("anthropic-beta")
        .iter()
        .any(|v| v.to_str().is_ok_and(|v| v.contains("interleaved-thinking")));
    if t.thinking_budget.is_some_and(|n| n >= max_tokens) && !interleaved {
        return Err(bad("thinking.budget_tokens must be less than max_tokens"));
    }
    known(&t.model)?;
    let o = GenOptions {
        audio: Vec::new(),
        sampling: t.sampling,
        max_tokens,
        // none given: the model's own stop strings still apply
        stop: (!t.stop.is_empty()).then(|| t.stop.clone()),
        n_ctx: None,
        keep_alive: Some(st.0.cfg.keep_alive),
        session: session(&headers, t.user_id),
        json_schema: t.json_schema,
        thinking_budget: t.thinking_budget,
        // clients send it as a matter of course: ignored where it can't be
        thinking_budget_required: false,
    };
    let input = Input::ChatJson(t.chat.to_string());
    let (started, events) = st.0.generate(&t.model, input, o).await?;
    let mut answer = Answer::new(message_id(), started.name, t.thinking, t.stop);
    answer.prompt_tokens = started.prompt_tokens;
    if t.stream {
        let sse = stream_events(answer, events, PING_EVERY).map(|v| {
            let name = v["type"].as_str().unwrap_or_default().to_string();
            Ok::<_, std::convert::Infallible>(SseEvent::default().event(name).data(v.to_string()))
        });
        return Ok(Sse::new(sse).into_response());
    }
    let mut events = Box::pin(events);
    while let Some(ev) = events.next().await {
        if let Some(e) = ev?.event {
            answer.push(e)?;
        }
        if answer.end.is_some() {
            return Ok(Json(answer.message()).into_response());
        }
    }
    Err(ApiError::internal("generation ended without a result"))
}

pub async fn messages(
    st: State,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let t = match read_body(body) {
        Ok(t) => t,
        Err(e) => return err(e),
    };
    answer(st, headers, t).await.unwrap_or_else(err)
}

pub async fn count_tokens(
    st: State,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let t = match read_body(body) {
        Ok(t) => t,
        Err(e) => return err(e),
    };
    if let Err(e) = known(&t.model) {
        return err(e);
    }
    let session = session(&headers, t.user_id);
    match st
        .0
        .count_tokens(&t.model, t.chat.to_string(), session.as_deref())
        .await
    {
        Ok(n) => Json(json!({ "input_tokens": n })).into_response(),
        Err(e) => err(e),
    }
}

#[cfg(test)]
mod tests;
