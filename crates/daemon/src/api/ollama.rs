//! ollama-compatible API, so existing ollama clients work unchanged
//! (features.md). Shapes follow ollama's docs/api.md.

use super::{Body, State};
use crate::{ApiError, GenOptions, rfc3339};
use aie_proto::worker::done::Reason;
use aie_proto::worker::generate_event::Event;
use aie_proto::worker::generate_request::Input;
use aie_store::ModelRef;
use axum::Json;
use axum::body::Body as HttpBody;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime};

/// The ollama release whose API shapes this compatibility layer follows.
/// Clients compare `/api/version` against minimums of their own (Open WebUI
/// refused old ollamas), so this is an ollama version, not ai-engine's.
/// Going lower to claim only what is served isn't useful: `tools` arrived in
/// 0.3.0, so any version clients accept implies features this API doesn't
/// handle yet. Each model's `capabilities` in `/api/show` says what it really
/// serves: `images`, say, only for a model with a vision file. 0.9.0 added
/// `think`, which the chat endpoints handle (#11).
pub const OLLAMA_API_VERSION: &str = "0.9.0";

pub async fn version() -> Json<Value> {
    Json(json!({
        "version": OLLAMA_API_VERSION,
        "aie_version": env!("CARGO_PKG_VERSION"),
    }))
}

/// `general.file_type` (llama.cpp's `llama_ftype`) as ollama names it.
pub fn file_type_name(ft: u64) -> Option<&'static str> {
    Some(match ft {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        // legacy: Q4_1 with F16 output, and two formats llama.cpp dropped
        4 => "Q4_1_F16",
        5 => "Q4_2",
        6 => "Q4_3",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        // no longer written, but older files still carry them
        33 => "Q4_0_4_4",
        34 => "Q4_0_4_8",
        35 => "Q4_0_8_8",
        36 => "TQ1_0",
        37 => "TQ2_0",
        38 => "MXFP4",
        39 => "NVFP4",
        40 => "Q1_0",
        41 => "Q2_0",
        42 => "F8_E4M3",
        _ => return None,
    })
}

/// The capabilities this API actually serves. A capability is advertised
/// only when the template has it *and* it is in this list, so clients never
/// get a plain completion back for a feature they were told works. Tool
/// calls and thinking are handled by the chat endpoints (#11); `insert`
/// needs `suffix` on `/api/generate`. `vision` and `audio` aren't here: they
/// depend on the `mmproj` file, not on the template (see [`sees`], [`hears`]).
const SERVED: &[&str] = &["completion", "tools", "thinking"];

/// ollama's `capabilities`, from what the chat templates can do (the
/// default and any named variants), limited to what is in `SERVED`.
pub fn capabilities<'a>(templates: impl IntoIterator<Item = &'a str>) -> Vec<&'static str> {
    let mut out = vec!["completion"];
    let templates: Vec<&str> = templates.into_iter().collect();
    let any = |keys: &[&str]| templates.iter().any(|t| keys.iter().any(|k| t.contains(k)));
    if any(&["tools", "tool_calls"]) {
        out.push("tools");
    }
    if any(&["enable_thinking", "reasoning_content", "<think>"]) {
        out.push("thinking");
    }
    if any(&["suffix"]) {
        out.push("insert");
    }
    out.retain(|c| SERVED.contains(c));
    out
}

/// Whether pictures can be sent to a model, as ollama's `vision` capability
/// says. A loaded copy knows. Otherwise: it has a vision file, pictures are
/// on, and it would load on the candle backend, batched. A vision file that
/// turns out not to load is only known then, as is a model candle supports
/// but has no room for.
async fn sees(d: &crate::Daemon, res: &crate::Resolved) -> Result<bool, ApiError> {
    let loaded = d.workers.list().await;
    if let Some(w) = loaded.iter().find(|w| w.name == res.name) {
        return Ok(w.status.vision);
    }
    let Some(file) = &res.vision else {
        return Ok(false);
    };
    Ok(takes_pictures(d, &res.name, &res.path)? && aie_worker::mmproj_has_pictures(file))
}

/// Whether recordings can be sent to a model, as ollama's `audio` capability
/// says (transcription models have it too, without `completion`). As
/// [`sees`] for a model that isn't loaded.
async fn hears(d: &crate::Daemon, res: &crate::Resolved) -> Result<bool, ApiError> {
    let loaded = d.workers.list().await;
    if let Some(w) = loaded.iter().find(|w| w.name == res.name) {
        return Ok(w.status.audio);
    }
    let Some(file) = &res.vision else {
        return Ok(false);
    };
    Ok(runs_batched_on_candle(d, &res.name, &res.path)?
        && aie_gguf::open_shards(&res.path, false).is_ok_and(|s| aie_worker::takes_audio(&s, file)))
}

/// Whether a model with a vision file, loaded now, would take pictures:
/// pictures are on, and it would run on the candle backend, batched.
fn takes_pictures(d: &crate::Daemon, name: &str, path: &std::path::Path) -> Result<bool, ApiError> {
    Ok(d.cfg.max_image_tokens != 0 && runs_batched_on_candle(d, name, path)?)
}

fn runs_batched_on_candle(
    d: &crate::Daemon,
    name: &str,
    path: &std::path::Path,
) -> Result<bool, ApiError> {
    use aie_plan::Backend;
    if d.cfg.max_batch == 0 {
        return Ok(false);
    }
    let saved = d.current_intent(name)?;
    Ok(match saved.as_ref().map(|i| i.backend) {
        Some(Backend::Llama) => false,
        Some(Backend::Candle) => true,
        // what the worker goes by, short of whether it fits
        Some(Backend::Auto) | None => {
            saved.is_none_or(|i| i.expert_cache_bytes == 0)
                && aie_gguf::open_shards(path, false)
                    .is_ok_and(|s| aie_worker::chat_support(&s).is_ok())
        }
    })
}

/// Whether a pull gave a model a vision file it didn't have (`before`, the
/// model as stored before the pull), or another one.
fn new_vision(before: Option<&aie_store::Model>, now: &aie_store::Manifest) -> bool {
    // one whose file was gone counts as none
    let had = before
        .filter(|m| m.vision.is_some())
        .and_then(|m| m.manifest.vision.as_ref());
    now.vision
        .as_ref()
        .is_some_and(|v| had.is_none_or(|had| had.sha256 != v.sha256))
}

/// Every chat template in the file: `tokenizer.chat_template` and the named
/// variants (`tokenizer.chat_template.<name>`, e.g. `tool_use`), which is
/// how llama.cpp's converter stores Hugging Face's list of templates.
fn chat_templates(g: &aie_gguf::Gguf) -> Vec<&str> {
    g.metadata
        .iter()
        .filter(|(k, _)| {
            *k == "tokenizer.chat_template" || k.starts_with("tokenizer.chat_template.")
        })
        .filter_map(|(_, v)| v.as_str())
        .collect()
}

#[derive(Deserialize, Default)]
pub struct Options {
    temperature: Option<f32>,
    top_k: Option<i32>,
    top_p: Option<f32>,
    min_p: Option<f32>,
    seed: Option<i64>,
    num_predict: Option<i64>,
    pub(super) num_ctx: Option<u32>,
    stop: Option<Vec<String>>,
    repeat_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    repeat_last_n: Option<i64>,
}

/// The penalty options must be numbers a logit can take.
fn check_penalties(o: &Options) -> Result<(), ApiError> {
    for (name, v) in [
        ("presence_penalty", o.presence_penalty),
        ("frequency_penalty", o.frequency_penalty),
    ] {
        if v.is_some_and(|v| !v.is_finite()) {
            return Err(ApiError::bad_request(format!(
                "options.{name} must be a finite number"
            )));
        }
    }
    // 0 is off, as 1 is
    if o.repeat_penalty
        .is_some_and(|v| !(v.is_finite() && v >= 0.0))
    {
        return Err(ApiError::bad_request(
            "options.repeat_penalty must be a number, 0 or more",
        ));
    }
    Ok(())
}

/// ollama's `keep_alive`: a duration string or seconds; negative = forever.
pub(super) fn keep_alive(
    v: &Option<Value>,
    default: Duration,
) -> Result<Option<Duration>, ApiError> {
    match v {
        None | Some(Value::Null) => Ok(Some(default)),
        Some(Value::Number(n)) => {
            let s = n.as_f64().unwrap_or(0.0);
            Ok((s >= 0.0).then(|| Duration::from_secs_f64(s)))
        }
        Some(Value::String(s)) if s.trim_start().starts_with('-') => Ok(None),
        Some(Value::String(s)) => crate::config::parse_duration(s)
            .map(Some)
            .ok_or_else(|| ApiError::bad_request(format!("bad keep_alive {s:?}"))),
        _ => Err(ApiError::bad_request(
            "keep_alive must be a duration or a number of seconds",
        )),
    }
}

fn gen_options(
    d: &crate::Daemon,
    o: Option<Options>,
    ka: &Option<Value>,
) -> Result<GenOptions, ApiError> {
    let o = o.unwrap_or_default();
    check_penalties(&o)?;
    let s = crate::sampling::Requested {
        temperature: o.temperature,
        top_k: o.top_k,
        top_p: o.top_p,
        min_p: o.min_p,
        // a negative seed asks for a random one (ollama's and llama.cpp's
        // -1): llama.cpp's u32::MAX, not "unset", which a model's own seed
        // would fill
        seed: o.seed.map(|v| u32::try_from(v).unwrap_or(u32::MAX)),
        presence_penalty: o.presence_penalty,
        frequency_penalty: o.frequency_penalty,
        repeat_penalty: o.repeat_penalty,
        repeat_last_n: o.repeat_last_n,
        windowed: true,
    };
    Ok(GenOptions {
        audio: Vec::new(),
        sampling: s,
        max_tokens: o
            .num_predict
            .filter(|n| *n > 0)
            .map(|n| n as u32)
            .unwrap_or(0),
        stop: o.stop,
        n_ctx: o.num_ctx,
        keep_alive: keep_alive(ka, d.cfg.keep_alive)?,
        session: None,
        json_schema: None,
        // ollama has no such field: only the model's default
        thinking_budget: None,
        thinking_budget_required: false,
    })
}

fn done_reason(r: i32) -> &'static str {
    match Reason::try_from(r).unwrap_or(Reason::Unspecified) {
        Reason::Length | Reason::ContextFull => "length",
        _ => "stop",
    }
}

/// `lines`, with `idle`'s line whenever they have been silent for `every`.
/// ollama has no comment or ping; an empty piece of the answer is one of its
/// ordinary lines (it sends them itself), which clients add up to nothing.
fn keep_alive_lines<S>(
    lines: S,
    every: Duration,
    idle: impl Fn() -> Value + Send + 'static,
) -> impl futures_util::Stream<Item = Value> + Send + 'static
where
    S: futures_util::Stream<Item = Value> + Send + 'static,
{
    futures_util::stream::unfold(
        (Box::pin(lines), idle),
        move |(mut lines, idle)| async move {
            match tokio::time::timeout(every, lines.next()).await {
                Ok(line) => line.map(|l| (l, (lines, idle))),
                Err(_) => Some((idle(), (lines, idle))),
            }
        },
    )
}

fn ndjson(stream: impl futures_util::Stream<Item = Value> + Send + 'static) -> Response {
    let body =
        HttpBody::from_stream(stream.map(|v| Ok::<_, std::convert::Infallible>(format!("{v}\n"))));
    ([("content-type", "application/x-ndjson")], body).into_response()
}

/// Builds one response line from the message parts (`content`, and maybe
/// `thinking` and `tool_calls`) and, on the last line, the final stats.
type Wrap = fn(&str, &Value, Option<&Value>) -> Value;

/// Shared by /api/chat and /api/generate: `wrap` builds each line from a
/// piece of text (or the final line with stats).
async fn run(
    st: State,
    model: String,
    input: Input,
    o: GenOptions,
    stream: bool,
    wrap: Wrap,
) -> Result<Response, ApiError> {
    let t0 = std::time::Instant::now();
    let (started, events) = st.0.generate(&model, input, o).await?;
    let name = started.name;
    let load_ns = t0.elapsed().as_nanos() as u64;
    let finish = move |d: &aie_proto::worker::Done, total_ns: u64| {
        json!({
            "done": true,
            "done_reason": done_reason(d.reason),
            "total_duration": total_ns,
            "load_duration": load_ns.saturating_sub(d.prefill_ns + d.decode_ns),
            "prompt_eval_count": d.prompt_tokens,
            "prompt_eval_duration": d.prefill_ns,
            "eval_count": d.completion_tokens,
            "eval_duration": d.decode_ns,
        })
    };
    if stream {
        let name2 = name.clone();
        let lines = events.filter_map(move |ev| {
            let line = match ev {
                Ok(e) => match e.event {
                    Some(Event::Text(t)) => Some(wrap(&name2, &json!({ "content": t }), None)),
                    Some(Event::Reasoning(t)) => {
                        Some(wrap(&name2, &json!({ "content": "", "thinking": t }), None))
                    }
                    Some(Event::ToolCallsJson(j)) => Some(match super::chat::tool_calls(&j) {
                        Ok(calls) => wrap(
                            &name2,
                            &json!({ "content": "", "tool_calls": calls.iter().map(super::chat::ollama_tool_call).collect::<Vec<_>>() }),
                            None,
                        ),
                        Err(e) => json!({ "error": e.1 }),
                    }),
                    Some(Event::Done(d)) => Some(wrap(
                        &name2,
                        &json!({ "content": "" }),
                        Some(&finish(&d, t0.elapsed().as_nanos() as u64)),
                    )),
                    None => None,
                },
                Err(e) => Some(json!({ "error": e.1 })),
            };
            std::future::ready(line)
        });
        let idle = move || wrap(&name, &json!({ "content": "" }), None);
        return Ok(ndjson(keep_alive_lines(lines, super::KEEP_ALIVE, idle)));
    }
    let mut text = String::new();
    let mut thinking = String::new();
    let mut calls = Vec::new();
    let mut events = Box::pin(events);
    while let Some(ev) = events.next().await {
        match ev?.event {
            Some(Event::Text(t)) => text.push_str(&t),
            Some(Event::Reasoning(t)) => thinking.push_str(&t),
            Some(Event::ToolCallsJson(j)) => calls = super::chat::tool_calls(&j)?,
            Some(Event::Done(d)) => {
                let mut parts = json!({ "content": text });
                if !thinking.is_empty() {
                    parts["thinking"] = json!(thinking);
                }
                if !calls.is_empty() {
                    parts["tool_calls"] = calls.iter().map(super::chat::ollama_tool_call).collect();
                }
                return Ok(Json(wrap(
                    &name,
                    &parts,
                    Some(&finish(&d, t0.elapsed().as_nanos() as u64)),
                ))
                .into_response());
            }
            None => {}
        }
    }
    Err(ApiError::internal("generation ended without a result"))
}

#[derive(Deserialize)]
pub struct ChatReq {
    model: String,
    #[serde(default)]
    messages: Vec<Value>,
    stream: Option<bool>,
    options: Option<Options>,
    keep_alive: Option<Value>,
    tools: Option<Value>,
    /// true/false, or an effort level ("low", "medium", "high").
    think: Option<Value>,
    /// Structured output: "json" or a JSON schema.
    format: Option<Value>,
    #[serde(flatten)]
    rest: serde_json::Map<String, Value>,
}

pub async fn chat(
    st: State,
    headers: HeaderMap,
    Body(r): Body<ChatReq>,
) -> Result<Response, ApiError> {
    // without a key (when keys are set), keep_alive can't unload or pin
    let may_keep = super::auth::authorized(&st.0.cfg.api_keys, &headers);
    super::unsupported::ollama(&r.rest)?;
    if r.messages.is_empty() {
        // ollama: an empty chat just loads the model
        if !may_keep && r.keep_alive.is_some() {
            return Ok(super::auth::unauthorized(&headers));
        }
        let d = &st.0;
        let res = d.resolve(&r.model)?;
        d.embedders.load(&res.path).await;
        let ka = keep_alive(&r.keep_alive, d.cfg.keep_alive)?;
        if ka == Some(Duration::ZERO) {
            d.workers.unload(&res.name).await;
        } else {
            drop(d.lease(&res, None, ka, None).await?);
        }
        return Ok(Json(json!({ "model": res.name, "created_at": rfc3339(SystemTime::now()), "message": { "role": "assistant", "content": "" }, "done": true, "done_reason": if ka == Some(Duration::ZERO) { "unload" } else { "load" } })).into_response());
    }
    // The model's own template, with tools and thinking (issue #11).
    let mut req = super::chat::from_ollama(&r.messages, r.tools.as_ref(), r.think.as_ref())?;
    let audio = super::clips::take(&mut req)?;
    let ka = if may_keep { r.keep_alive } else { None };
    let mut o = gen_options(&st.0, r.options, &ka)?;
    o.audio = audio;
    o.session = super::session_header(&headers);
    o.json_schema = super::chat::ollama_format(r.format.as_ref())?;
    let wrap: Wrap = |model, parts, done| {
        let mut message = json!({ "role": "assistant" });
        if let (Value::Object(m), Value::Object(p)) = (&mut message, parts) {
            m.extend(p.clone());
        }
        let mut v = json!({ "model": model, "created_at": rfc3339(SystemTime::now()), "message": message, "done": false });
        if let Some(Value::Object(d)) = done {
            v.as_object_mut().unwrap().extend(d.clone());
        }
        v
    };
    run(
        st,
        r.model,
        Input::ChatJson(req.to_string()),
        o,
        r.stream.unwrap_or(true),
        wrap,
    )
    .await
}

#[derive(Deserialize)]
pub struct GenerateReq {
    model: String,
    #[serde(default)]
    prompt: String,
    system: Option<String>,
    #[serde(default)]
    raw: bool,
    /// Base64 pictures that go with the prompt.
    #[serde(default)]
    images: Value,
    stream: Option<bool>,
    options: Option<Options>,
    keep_alive: Option<Value>,
    think: Option<Value>,
    /// Structured output: "json" or a JSON schema.
    format: Option<Value>,
    #[serde(flatten)]
    rest: serde_json::Map<String, Value>,
}

pub async fn generate(
    st: State,
    headers: HeaderMap,
    Body(r): Body<GenerateReq>,
) -> Result<Response, ApiError> {
    super::unsupported::ollama(&r.rest)?;
    let has_images = super::unsupported::set(&r.images);
    if has_images && r.raw {
        return Err(ApiError::bad_request(
            "a raw prompt has no place for images: leave `raw` out",
        ));
    }
    if r.prompt.is_empty() && !has_images {
        return chat(
            st,
            headers,
            Body(ChatReq {
                model: r.model,
                messages: vec![],
                stream: r.stream,
                options: r.options,
                keep_alive: r.keep_alive,
                tools: None,
                think: None,
                format: None,
                rest: r.rest,
            }),
        )
        .await;
    }
    let input = if r.raw {
        Input::Prompt(r.prompt)
    } else {
        let mut messages = Vec::new();
        if let Some(s) = r.system {
            messages.push(json!({ "role": "system", "content": s }));
        }
        messages.push(json!({ "role": "user", "content": r.prompt, "images": r.images }));
        let req = super::chat::from_ollama(&messages, None, r.think.as_ref())?;
        Input::ChatJson(req.to_string())
    };
    // without a key (when keys are set), keep_alive can't unload or pin
    let ka = if super::auth::authorized(&st.0.cfg.api_keys, &headers) {
        r.keep_alive
    } else {
        None
    };
    let mut o = gen_options(&st.0, r.options, &ka)?;
    o.session = super::session_header(&headers);
    o.json_schema = super::chat::ollama_format(r.format.as_ref())?;
    let wrap: Wrap = |model, parts, done| {
        let mut v = json!({ "model": model, "created_at": rfc3339(SystemTime::now()), "response": parts["content"], "done": false });
        if let Some(t) = parts.get("thinking") {
            v["thinking"] = t.clone();
        }
        if let Some(Value::Object(d)) = done {
            v.as_object_mut().unwrap().extend(d.clone());
        }
        v
    };
    run(st, r.model, input, o, r.stream.unwrap_or(true), wrap).await
}

fn parameter_size(params: u64) -> String {
    if params >= 1_000_000_000 {
        format!("{:.1}B", params as f64 / 1e9)
    } else {
        format!("{:.0}M", params as f64 / 1e6)
    }
}

/// `details` of a safetensors bundle, and its parameter count (0 if its
/// weights can't be read; the reason goes to the daemon's log).
fn bundle_details(dir: &std::path::Path) -> (Value, u64) {
    let family = std::fs::read(dir.join("config.json"))
        .ok()
        .and_then(|c| serde_json::from_slice::<Value>(&c).ok())
        .and_then(|c| c["model_type"].as_str().map(String::from))
        .unwrap_or_default();
    let info = aie_speech::info(dir);
    if let Err(e) = &info {
        eprintln!("details of {}: {e}", dir.display());
    }
    let (params, dtype) = info.map_or((0, String::new()), |i| (i.parameters, i.dtype));
    let details = json!({ "format": "safetensors", "family": family, "families": [family],
        "parameter_size": parameter_size(params), "quantization_level": dtype });
    (details, params)
}

/// The tensors' values in every file of a GGUF model; 0 if it can't be read.
fn parameter_count(path: &std::path::Path) -> u64 {
    aie_gguf::open_shards(path, false).map_or(0, |shards| {
        let tensors = shards.iter().flat_map(|s| &s.gguf.tensors);
        tensors.map(|t| t.elements()).sum()
    })
}

/// Not ollama's: where an installed codec is from.
fn list_codec(shown: &mut Value, res: &crate::Resolved) {
    if let Some(codec) = res.manifest.as_ref().and_then(|m| m.codec.as_ref()) {
        shown["codec"] = json!({ "repo": codec.repo, "revision": codec.revision });
    }
}

/// ollama's `details` for a model, from its GGUF header.
pub fn details(path: &std::path::Path) -> Value {
    // a safetensors bundle's model is a folder
    if path.is_dir() {
        return bundle_details(path).0;
    }
    // Every file of a split model: the later ones hold tensors too. A model
    // that can't be read whole gets no details rather than partial ones;
    // the reason goes to the daemon's log (loading it would fail the same way).
    let shards = match aie_gguf::open_shards(path, false) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("details of {}: {e}", path.display());
            return json!({ "format": "gguf" });
        }
    };
    let g = &shards[0].gguf;
    let mut seen = std::collections::HashSet::new();
    let tensors: Vec<&aie_gguf::TensorInfo> = shards.iter().flat_map(|s| &s.gguf.tensors).collect();
    if let Some(t) = tensors.iter().find(|t| !seen.insert(t.name.as_str())) {
        eprintln!(
            "details of {}: tensor {} appears in more than one file",
            path.display(),
            t.name
        );
        return json!({ "format": "gguf" });
    }
    let params: u64 = tensors.iter().map(|t| t.elements()).sum();
    let mut by_type: BTreeMap<String, u64> = BTreeMap::new();
    for t in &tensors {
        *by_type.entry(t.ty.to_string().to_uppercase()).or_default() += t.size;
    }
    // the file's own label, as ollama reports it; the type holding the most
    // bytes only when there's none (mixed quants rarely match it)
    let quant = g
        .get_u64("general.file_type")
        // a value this table doesn't know is still the file's label:
        // report it as ollama does rather than guess from the tensors
        .map(|ft| file_type_name(ft).unwrap_or("unknown").to_string())
        .or_else(|| by_type.into_iter().max_by_key(|(_, b)| *b).map(|(t, _)| t))
        .unwrap_or_default();
    let size = parameter_size(params);
    let arch = g.architecture().unwrap_or("").to_string();
    json!({ "format": "gguf", "family": arch, "families": [arch], "parameter_size": size, "quantization_level": quant })
}

pub async fn tags(st: State) -> Result<Json<Value>, ApiError> {
    let models =
        st.0.stores
            .list()
            .map_err(|e| ApiError::internal(e.to_string()))?;
    let list: Vec<Value> = models
        .iter()
        .map(|m| {
            let t = SystemTime::UNIX_EPOCH + Duration::from_secs(m.manifest.pulled_at);
            json!({
                "name": m.manifest.name,
                "model": m.manifest.name,
                "modified_at": rfc3339(t),
                "size": m.manifest.size(),
                "digest": m.manifest.files.first().map(|f| f.sha256.clone()).unwrap_or_default(),
                "details": details(&m.path),
            })
        })
        .collect();
    Ok(Json(json!({ "models": list })))
}

#[derive(Deserialize)]
pub struct ModelReq {
    #[serde(alias = "name")]
    model: String,
    stream: Option<bool>,
    /// Pull only: which store (disk) to put it in, by root path; default the first.
    store: Option<String>,
    /// Pull only: a voices repo (`hf.co/OWNER/REPO`) whose voices to install
    /// into the model.
    voices: Option<String>,
    /// Pull only: a codec repo (`hf.co/OWNER/REPO`) to install into a GGUF
    /// model that writes audio tokens.
    codec: Option<String>,
}

pub async fn show(st: State, Body(r): Body<ModelReq>) -> Result<Json<Value>, ApiError> {
    let res = st.0.resolve(&r.model)?;
    // when it was pulled, else when the file was last written
    let modified = res
        .manifest
        .as_ref()
        .map(|m| SystemTime::UNIX_EPOCH + Duration::from_secs(m.pulled_at))
        .or_else(|| std::fs::metadata(&res.path).ok()?.modified().ok())
        .unwrap_or(SystemTime::UNIX_EPOCH);
    if let Some(bundle) = crate::speech::bundle(&res)? {
        // a bundle is a folder; a GGUF with a codec, a file
        let (details, params) = match res.path.is_dir() {
            true => bundle_details(&res.path),
            false => (details(&res.path), parameter_count(&res.path)),
        };
        let mut shown = json!({
            "modelfile": "",
            "parameters": "",
            "template": "",
            "details": details,
            "model_info": {
                "general.architecture": bundle.model_type(),
                "general.parameter_count": params,
            },
            // ollama's word for models that take audio, its transcription
            // models among them; not "completion": there is no chat
            "capabilities": ["audio"],
            "modified_at": rfc3339(modified),
        });
        if let aie_worker::Bundle::Speak(family) = bundle {
            shown["capabilities"] = json!(["speech"]);
            shown["voices"] = json!(crate::speech::voices(&res, family)?.names);
        }
        list_codec(&mut shown, &res);
        return Ok(Json(shown));
    }
    let g =
        aie_gguf::Gguf::open_header(&res.path).map_err(|e| ApiError::internal(e.to_string()))?;
    let mut info = serde_json::Map::new();
    for (k, v) in &g.metadata {
        if k.starts_with("tokenizer.") {
            continue;
        }
        let jv = match v {
            aie_gguf::Value::String(s) => json!(s),
            aie_gguf::Value::Bool(b) => json!(b),
            aie_gguf::Value::Array(..) => continue,
            other => other.as_f64().map(|x| json!(x)).unwrap_or(Value::Null),
        };
        info.insert(k.clone(), jv);
    }
    // from the header read above, not a second read
    let mut defaults = crate::sampling::with_header(&res, &g);
    defaults.config = st.0.configured(&res);
    let parameters = defaults.ollama_text();
    let template = g
        .get_str("tokenizer.chat_template")
        .unwrap_or("")
        .to_string();
    // an embedding model serves nothing else, whatever its template says
    let capabilities = if aie_gguf::embeds(&g) {
        vec!["embedding"]
    } else {
        let mut c = capabilities(chat_templates(&g));
        if sees(&st.0, &res).await? {
            c.push("vision");
        }
        if hears(&st.0, &res).await? {
            c.push("audio");
        }
        c
    };
    let mut shown = json!({
        "modelfile": "",
        "parameters": parameters,
        "template": template,
        "details": details(&res.path),
        "model_info": info,
        "capabilities": capabilities,
        "modified_at": rfc3339(modified),
    });
    list_codec(&mut shown, &res);
    Ok(Json(shown))
}

/// The `voices` or `codec` of a pull: a Hugging Face repo, without a tag.
fn side_repo(field: &str, s: &str) -> Result<aie_store::HfRef, ApiError> {
    match ModelRef::parse(s) {
        Ok(ModelRef::Hf(r)) if r.tag.is_none() => Ok(r),
        _ => Err(ApiError::bad_request(format!(
            "{field}: {s:?} isn't a Hugging Face repo (hf.co/OWNER/REPO, without a tag)"
        ))),
    }
}

/// The root of the store that has the model a pull of `target` with voices
/// or a codec is for.
fn holder(d: &crate::Daemon, target: &ModelRef) -> Option<String> {
    let mut r = target.clone();
    if let ModelRef::Hf(h) = &mut r {
        h.tag.get_or_insert_with(|| aie_store::BUNDLE_TAG.into());
    }
    let root = d.stores.holder(&r).ok().flatten()?;
    Some(root.to_str()?.to_string())
}

pub async fn pull(st: State, Body(r): Body<ModelReq>) -> Result<Response, ApiError> {
    let target = ModelRef::parse(&r.model).map_err(|e| ApiError::bad_request(e.to_string()))?;
    let voices = r
        .voices
        .as_deref()
        .filter(|v| !v.is_empty())
        .map(|v| side_repo("voices", v))
        .transpose()?;
    let codec = r
        .codec
        .as_deref()
        .filter(|c| !c.is_empty())
        .map(|c| side_repo("codec", c))
        .transpose()?;
    if voices.is_some() && codec.is_some() {
        return Err(ApiError::bad_request("give voices or codec, not both"));
    }
    // a codec for a name without a tag goes where that name's requests do
    let target = match (&codec, target) {
        (Some(_), ModelRef::Hf(h)) if h.tag.is_none() => match st.0.resolve(&r.model) {
            Ok(res) => ModelRef::parse(&res.name).map_err(|e| ApiError::internal(e.to_string()))?,
            // not installed: the pull chooses the tag
            Err(e) if e.0 == 404 => ModelRef::Hf(h),
            Err(e) => return Err(e),
        },
        (_, target) => target,
    };
    // a model added from a folder can be given voices or a codec
    let added = matches!(target, ModelRef::Added(_)) && voices.is_none() && codec.is_none();
    if added || matches!(target, ModelRef::Local(_)) {
        return Err(ApiError::bad_request(
            "local files don't need pulling; serve one by its path, or add it to the store with `ai-engine add PATH`",
        ));
    }
    st.0.stores
        .pick(r.store.as_deref())
        .map_err(ApiError::bad_request)?;
    let store = r.store.clone();
    let (tx, rx) = tokio::sync::mpsc::channel::<Value>(256);
    let d = st.0.clone();
    tokio::spawn(async move {
        let _one = d.pulling.lock().await;
        let _ = tx.send(json!({ "status": "pulling manifest" })).await;
        let tx2 = tx.clone();
        let mut last = std::time::Instant::now() - Duration::from_secs(1);
        let mut progress = |p: aie_store::Progress| {
            if p.done == p.total || last.elapsed() > Duration::from_millis(250) {
                last = std::time::Instant::now();
                let _ = tx2.try_send(json!({ "status": format!("pulling {}", p.file), "digest": p.file, "total": p.total, "completed": p.done }));
            }
        };
        // to see afterwards what the pull changed
        let before = d.stores.list().unwrap_or_default();
        // voices and a codec go to the store that has the model
        let holder = match voices.as_ref().or(codec.as_ref()) {
            Some(_) => holder(&d, &target),
            None => None,
        };
        if let Some(holder) = &holder
            && let Some(named) = store.as_deref().filter(|s| !s.is_empty())
            && d.stores.pick(Some(named)).map(|s| s.root()).ok()
                != Some(std::path::Path::new(holder))
        {
            let e = format!(
                "{name} is already in the store at {holder}; add to it there, or remove it first",
                name = r.model
            );
            let _ = tx.send(json!({ "error": e })).await;
            return;
        }
        let into = d
            .stores
            .pick(holder.as_deref().or(store.as_deref()))
            .expect("store checked before the pull started");
        let result = match (&target, &voices, &codec) {
            (_, Some(v), _) => into.pull_voices(&d.hub, &target, v, &mut progress).await,
            (_, None, Some(c)) => into.pull_codec(&d.hub, &target, c, &mut progress).await,
            (ModelRef::Hf(h), None, None) => into.pull(&d.hub, h, &mut progress).await,
            (ModelRef::Oci(o), None, None) => into.pull_oci(o, &mut progress).await,
            (ModelRef::Local(_) | ModelRef::Added(_), None, None) => unreachable!(),
        };
        let _ = match result {
            Ok(m) => {
                // A worker loaded before the model had this vision file takes
                // it at its next load. Only an idle one is unloaded for that:
                // a pull never cuts off a reply.
                let name = &m.manifest.name;
                let old = before.iter().find(|b| &b.manifest.name == name);
                // likewise for voices and a codec, which are read at load
                let new_voices = old.is_some_and(|o| {
                    o.manifest.voices != m.manifest.voices || o.manifest.codec != m.manifest.codec
                });
                // and for new weights
                let sums = |m: &aie_store::Manifest| -> Vec<String> {
                    m.files.iter().map(|f| f.sha256.clone()).collect()
                };
                let new_files = old.is_some_and(|o| sums(&o.manifest) != sums(&m.manifest));
                if codec.is_none()
                    && old.is_some_and(|o| o.manifest.codec.is_some())
                    && m.manifest.codec.is_none()
                {
                    let why = "the new model file doesn't take the codec: it was removed";
                    let _ = tx.send(json!({ "status": why })).await;
                }
                if new_voices
                    || new_files
                    || (new_vision(old, &m.manifest)
                        && takes_pictures(&d, name, &m.path).unwrap_or(false))
                {
                    // after a load under way, which may read the old files
                    let _loading = d.workers.hold_loading().await;
                    for w in d.workers.copies(name).await {
                        d.workers.unload_outdated_if_idle(&w).await;
                    }
                }
                let _ = tx
                    .send(json!({ "status": "verifying sha256 digest" }))
                    .await;
                let _ = tx.send(json!({ "status": "writing manifest" })).await;
                tx.send(json!({ "status": "success" })).await
            }
            Err(e) => tx.send(json!({ "error": e.to_string() })).await,
        };
    });
    let events = tokio_stream::wrappers::ReceiverStream::new(rx);
    if r.stream.unwrap_or(true) {
        return Ok(ndjson(events));
    }
    let all: Vec<Value> = events.collect().await;
    match all.last() {
        Some(v) if v.get("error").is_some() => Err(ApiError::internal(
            v["error"].as_str().unwrap_or("").to_string(),
        )),
        _ => Ok(Json(json!({ "status": "success" })).into_response()),
    }
}

#[derive(Deserialize)]
pub struct AddReq {
    /// The GGUF file on the daemon's machine (for a split model, its first part).
    path: String,
    /// The model's vision file (`mmproj` GGUF) on the daemon's machine;
    /// without one, a single `mmproj*.gguf` beside `path` is taken.
    vision: Option<String>,
    /// The folder of the model's audio codec (`config.json` and weights) on
    /// the daemon's machine.
    codec: Option<String>,
    /// `NAME` or `NAME:TAG`; the model is then `local/NAME:TAG`.
    name: String,
    /// Copy the file even when it could be hard-linked.
    #[serde(default)]
    copy: bool,
    /// Which store (disk) to put it in, by root path; default the first.
    store: Option<String>,
    stream: Option<bool>,
}

/// POST /api/aie/add: put a GGUF that's already on this machine into the
/// store as `local/NAME:TAG`, streaming progress like /api/pull (issue #5).
pub async fn add(st: State, Body(r): Body<AddReq>) -> Result<Response, ApiError> {
    let (name, tag) = match r.name.split_once(':') {
        Some((n, t)) => (n, Some(t)),
        None => (r.name.as_str(), None),
    };
    let target = aie_store::LocalRef::new(
        name.strip_prefix(aie_store::LocalRef::PREFIX)
            .unwrap_or(name),
        tag,
    )
    .map_err(|e| ApiError::bad_request(e.to_string()))?;
    let path = std::path::PathBuf::from(&r.path);
    let vision = r.vision.as_ref().map(std::path::PathBuf::from);
    let codec = r.codec.as_ref().map(std::path::PathBuf::from);
    if !path.is_absolute() || vision.iter().chain(&codec).any(|p| !p.is_absolute()) {
        return Err(ApiError::bad_request(
            "path must be absolute (it is read by the daemon, not the client)",
        ));
    }
    let into =
        st.0.stores
            .pick(r.store.as_deref())
            .map_err(ApiError::bad_request)?
            .root()
            .to_path_buf();
    let mode = if r.copy {
        aie_store::AddMode::Copy
    } else {
        aie_store::AddMode::LinkOrCopy
    };
    let (tx, rx) = tokio::sync::mpsc::channel::<Value>(256);
    let d = st.0.clone();
    let store = r.store.clone();
    tokio::spawn(async move {
        let _one = d.pulling.lock().await;
        // Requests find the first store that has a name; adding it to
        // another would leave the new files unreachable. Checked under the
        // lock, so two adds of one name can't both pass it.
        let held = d.stores.holder(&ModelRef::Added(target.clone()));
        let refused = match held {
            Err(e) => Some(e.to_string()),
            Ok(Some(holder)) if holder != into => Some(format!(
                "{target} is already in the store at {}; add it there, or remove it first",
                holder.display()
            )),
            Ok(_) => None,
        };
        if let Some(e) = refused {
            let _ = tx.send(json!({ "error": e })).await;
            return;
        }
        let tx2 = tx.clone();
        let mut last = std::time::Instant::now() - Duration::from_secs(1);
        let mut progress = |p: aie_store::Progress| {
            if p.done == p.total || last.elapsed() > Duration::from_millis(250) {
                last = std::time::Instant::now();
                let _ = tx2.try_send(json!({ "status": format!("adding {}", p.file), "total": p.total, "completed": p.done }));
            }
        };
        let result = d
            .stores
            .pick(store.as_deref())
            .expect("store checked before the add started")
            .add_with_codec(
                &path,
                vision.as_deref(),
                codec.as_deref(),
                &target,
                mode,
                &mut progress,
            )
            .await;
        let _ = match result {
            Ok(m) => {
                // a worker still serving the files this replaced
                d.workers.unload(&m.manifest.name).await;
                let _ = tx
                    .send(json!({ "status": format!("added {}", m.manifest.name) }))
                    .await;
                tx.send(json!({ "status": "success", "model": m.manifest.name }))
                    .await
            }
            Err(e) => tx.send(json!({ "error": e.to_string() })).await,
        };
    });
    let events = tokio_stream::wrappers::ReceiverStream::new(rx);
    if r.stream.unwrap_or(true) {
        return Ok(ndjson(events));
    }
    let all: Vec<Value> = events.collect().await;
    match all.last() {
        Some(v) if v.get("error").is_some() => Err(ApiError::bad_request(
            v["error"].as_str().unwrap_or("").to_string(),
        )),
        Some(v) => Ok(Json(v.clone()).into_response()),
        None => Err(ApiError::internal("add ended without a result")),
    }
}

#[derive(Deserialize)]
pub struct VerifyReq {
    #[serde(alias = "name")]
    model: String,
    /// Download what is missing or damaged; otherwise only report.
    #[serde(default)]
    repair: bool,
    /// Check file sizes only, not their content.
    #[serde(default)]
    quick: bool,
    stream: Option<bool>,
}

/// The models `target` names: itself, or for a tagless hf.co reference the
/// only installed tag, or Q4_K_M among several (as requests resolve it).
/// Incomplete models count.
fn installed(stores: &crate::stores::Stores, target: ModelRef) -> Result<ModelRef, String> {
    let ModelRef::Hf(mut h) = target else {
        return Ok(target);
    };
    if h.tag.is_none() {
        let mut tags = Vec::new();
        for s in stores.iter() {
            tags.extend(s.hf_tags(&h.repo).map_err(|e| e.to_string())?);
        }
        tags.sort();
        tags.dedup();
        h.tag = match tags.len() {
            1 => tags.pop(),
            _ if tags.iter().any(|t| t == "Q4_K_M") => Some("Q4_K_M".into()),
            0 => None,
            _ => {
                return Err(format!(
                    "{h} is ambiguous; installed tags: {}",
                    tags.join(", ")
                ));
            }
        };
    }
    Ok(ModelRef::Hf(h))
}

/// Marks the holder of the `pulling` lock as a verify, for those refused.
struct Verifying<'a>(&'a AtomicBool);

impl<'a> Verifying<'a> {
    fn new(flag: &'a AtomicBool) -> Self {
        flag.store(true, Ordering::SeqCst);
        Verifying(flag)
    }
}

impl Drop for Verifying<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

/// Check the model in every store that has it.
async fn verify_all(
    d: &crate::Daemon,
    target: ModelRef,
    name: &str,
    opts: aie_store::VerifyOptions,
    progress: &mut (dyn FnMut(aie_store::Progress) + Send),
) -> Result<Vec<aie_store::Report>, String> {
    let target = installed(&d.stores, target)?;
    let mut reports = Vec::new();
    for s in d.stores.iter() {
        if s.manifest(&target).map_err(|e| e.to_string())?.is_some() {
            let r = s.verify(&d.hub, &target, opts, progress).await;
            reports.push(r.map_err(|e| e.to_string())?);
        }
    }
    if reports.is_empty() {
        return Err(format!("{name} isn't installed"));
    }
    Ok(reports)
}

/// POST /api/aie/verify: check an installed model's files, and with `repair`
/// download the missing and damaged ones, streaming progress like /api/pull.
/// The last line carries the reports.
pub async fn verify(st: State, Body(r): Body<VerifyReq>) -> Result<Response, ApiError> {
    let target = ModelRef::parse(&r.model).map_err(|e| ApiError::bad_request(e.to_string()))?;
    if matches!(target, ModelRef::Local(_)) {
        return Err(ApiError::bad_request(
            "a file served by path isn't installed; there is nothing to verify it against",
        ));
    }
    let opts = aie_store::VerifyOptions {
        repair: r.repair,
        quick: r.quick,
    };
    let (tx, rx) = tokio::sync::mpsc::channel::<Value>(256);
    let d = st.0.clone();
    tokio::spawn(async move {
        // as a pull: no other change to the stores meanwhile
        let _one = d.pulling.lock().await;
        let _verifying = Verifying::new(&d.verifying);
        let tx2 = tx.clone();
        let mut last = std::time::Instant::now() - Duration::from_secs(1);
        let mut shown = String::new();
        let mut progress = |p: aie_store::Progress| {
            let doing = if p.downloading {
                "downloading"
            } else {
                "checking"
            };
            let status = format!("{doing} {}", p.file);
            // a new file or step is shown at once
            if status != shown || p.done == p.total || last.elapsed() > Duration::from_millis(250) {
                last = std::time::Instant::now();
                shown.clone_from(&status);
                let _ = tx2
                    .try_send(json!({ "status": status, "total": p.total, "completed": p.done }));
            }
        };
        let _ = match verify_all(&d, target, &r.model, opts, &mut progress).await {
            Ok(reports) => {
                // a loaded copy still has the old files: as after a pull,
                // only an idle one is unloaded
                for r in &reports {
                    if r.findings.iter().any(|f| f.repaired) {
                        let _loading = d.workers.hold_loading().await;
                        for w in d.workers.copies(&r.model).await {
                            d.workers.unload_outdated_if_idle(&w).await;
                        }
                    }
                }
                tx.send(json!({ "status": "success", "reports": reports }))
                    .await
            }
            Err(e) => tx.send(json!({ "error": e })).await,
        };
    });
    let events = tokio_stream::wrappers::ReceiverStream::new(rx);
    if r.stream.unwrap_or(true) {
        return Ok(ndjson(events));
    }
    let all: Vec<Value> = events.collect().await;
    match all.last() {
        Some(v) if v.get("error").is_some() => Err(ApiError::bad_request(
            v["error"].as_str().unwrap_or("").to_string(),
        )),
        Some(v) => Ok(Json(v.clone()).into_response()),
        None => Err(ApiError::internal("verify ended without a result")),
    }
}

pub async fn delete(st: State, Body(r): Body<ModelReq>) -> Result<Response, ApiError> {
    // Not while a pull or add is between placing blobs and committing its
    // manifest: removal's garbage collection would take those blobs. Taken
    // first, so the unload below is the last thing before the removal. A
    // pull can take many minutes, so say so rather than wait behind it.
    let Ok(_one) = st.0.pulling.try_lock() else {
        return Err(ApiError::conflict(
            if st.0.verifying.load(Ordering::SeqCst) {
                "a verify is in progress; try again when it has finished"
            } else {
                "a pull or add is in progress; try again when it has finished"
            },
        ));
    };
    let res = st.0.resolve(&r.model)?;
    let target = ModelRef::parse(&res.name).map_err(|e| ApiError::bad_request(e.to_string()))?;
    if matches!(target, ModelRef::Local(_)) {
        return Err(ApiError::bad_request(
            "local files aren't deleted; remove them yourself",
        ));
    }
    st.0.workers.unload(&res.name).await;
    st.0.stores
        .remove(&target)
        .map_err(|e| ApiError::internal(e.to_string()))?;
    Ok(Json(json!({})).into_response())
}

pub async fn ps(st: State) -> Json<Value> {
    let mut list = Vec::new();
    let workers = st.0.workers.list().await;
    let (usage, _) = st.0.workers.measure(&workers).await;
    for (w, usage) in workers.into_iter().zip(usage) {
        // as /api/tags gives it
        let digest =
            st.0.resolve(&w.name)
                .ok()
                .and_then(|r| r.manifest?.files.first().map(|f| f.sha256.clone()))
                .unwrap_or_default();
        list.push(json!({
            "name": w.name,
            "model": w.name,
            // all the memory it holds; size - size_vram is in RAM
            "size": usage.gpu + usage.ram,
            "size_vram": usage.gpu,
            // Not Ollama's: the weights' size in the files, and the breakdown
            "size_weights": w.status.weight_bytes,
            "usage": usage,
            "digest": digest,
            "details": details(&w.model_path),
            // never, while a preset keeps it
            "expires_at": w.expires_at().filter(|_| !st.0.workers.holds(&w.name)).map(rfc3339).unwrap_or_else(|| "9999-12-31T23:59:59Z".into()),
            "context_length": w.n_ctx,
            // Not Ollama's: the engine, and why where the engine chose
            "backend": w.status.backend,
            "backend_reason": super::aie::reason(&w.status),
            "kv_tokens": w.status.kv_tokens,
            // which copy, when the placement serves several (#17)
            "copy": w.copy,
            // Not Ollama's: requests running on this copy, how many it runs
            // at once, and those waiting for a place (#19)
            "active": w.active(),
            "max_batch": w.capacity(),
            "queued": w.queued(),
        }));
    }
    Json(json!({ "models": list }))
}

#[cfg(test)]
mod tests {
    #[test]
    fn voices_name_a_hugging_face_repo() {
        let repo = super::side_repo("voices", "hf.co/o/r").map(|r| r.repo);
        assert_eq!(repo.ok().as_deref(), Some("o/r"));
        for bad in [
            "hf.co/o/r:main",
            "local/x",
            "/tmp/voices",
            "registry.ollama.ai/a/b",
        ] {
            assert!(super::side_repo("codec", bad).is_err(), "{bad}");
        }
    }

    use super::*;
    use aie_gguf::{GgmlType, Value as G};

    fn gguf(name: &str, file_type: Option<u32>) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("aie-{name}-{}.gguf", std::process::id()));
        let mut w = aie_gguf::write::Writer::new().str("general.architecture", "llama");
        if let Some(ft) = file_type {
            w = w.kv("general.file_type", G::U32(ft));
        }
        // most bytes in Q6_K, as in a mixed "Q4_K_M" quant
        let w = w
            .tensor("blk.0.ffn_down.weight", GgmlType::Q6_K, &[256, 64])
            .tensor("blk.0.attn_q.weight", GgmlType::Q4_K, &[256, 16]);
        w.write(std::fs::File::create(&path).unwrap()).unwrap();
        path
    }

    #[tokio::test]
    async fn a_silent_stream_gets_empty_lines() {
        let quiet = futures_util::stream::once(async {
            tokio::time::sleep(Duration::from_millis(100)).await;
            json!({ "done": true })
        });
        let idle = || json!({ "done": false });
        let got: Vec<Value> = keep_alive_lines(quiet, Duration::from_millis(10), idle)
            .collect()
            .await;
        assert!(got.len() > 2, "{got:?}");
        assert_eq!(got[0], json!({ "done": false }));
        assert_eq!(got.last(), Some(&json!({ "done": true })));
    }

    #[test]
    fn quantization_level_is_the_files_own_label() {
        let p = gguf("ft", Some(15));
        let d = details(&p);
        std::fs::remove_file(&p).ok();
        assert_eq!(d["quantization_level"], "Q4_K_M");
        // without a label: the type holding the most bytes
        let p = gguf("noft", None);
        let d = details(&p);
        std::fs::remove_file(&p).ok();
        assert_eq!(d["quantization_level"], "Q6_K");
        assert_eq!(file_type_name(26), Some("IQ3_S"));
        assert_eq!(file_type_name(39), Some("NVFP4"));
        assert_eq!(file_type_name(33), Some("Q4_0_4_4"));
        assert_eq!(file_type_name(35), Some("Q4_0_8_8"));
        // llama.h in vendor/llama.cpp: LLAMA_FTYPE_MOSTLY_F8_E4M3 = 42
        assert_eq!(file_type_name(42), Some("F8_E4M3"));
        assert_eq!(file_type_name(4), Some("Q4_1_F16"));
        assert_eq!(file_type_name(6), Some("Q4_3"));
        assert_eq!(file_type_name(1024), None);
        // a label the table doesn't know is not replaced by a guess
        let p = gguf("ftunknown", Some(999));
        let d = details(&p);
        std::fs::remove_file(&p).ok();
        assert_eq!(d["quantization_level"], "unknown");
    }

    #[test]
    fn capabilities_follow_the_chat_template() {
        assert_eq!(capabilities([""]), vec!["completion"]);
        let qwen = "{%- if tools %}...{%- if enable_thinking is defined %}<think>";
        assert_eq!(
            capabilities([qwen]),
            vec!["completion", "tools", "thinking"]
        );
        // the template has it, but the API doesn't serve it yet
        assert_eq!(
            capabilities(["{{ prefix }}<fim>{{ suffix }}"]),
            vec!["completion"]
        );
    }

    #[tokio::test]
    async fn vision_is_listed_only_where_pictures_are_taken() {
        let dir = std::env::temp_dir().join(format!("aie-show-vision-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("m.gguf");
        std::fs::copy(gguf("show", None), &model).unwrap();
        let mut cfg = crate::Config::new(dir.join("home"));
        cfg.max_image_tokens = 4096;
        let d = crate::Daemon::new(cfg.clone()).unwrap();
        let has = async |d: &crate::Daemon| {
            let res = d.resolve(model.to_str().unwrap()).unwrap();
            sees(d, &res).await.unwrap()
        };
        let name = model.display().to_string();
        let mut intent = aie_plan::Intent::all_on(aie_plan::Tier::Ram, 512);
        intent.backend = aie_plan::Backend::Candle;
        d.save_intent(&name, Some(&intent)).unwrap();
        assert!(!has(&d).await, "no vision file");
        std::fs::write(dir.join("mmproj-F16.gguf"), b"x").unwrap();
        assert!(has(&d).await);
        cfg.max_image_tokens = 0;
        assert!(!has(&crate::Daemon::new(cfg).unwrap()).await, "turned off");
        // llama.cpp takes none
        intent.backend = aie_plan::Backend::Llama;
        d.save_intent(&name, Some(&intent)).unwrap();
        assert!(!has(&d).await);
        // nothing saved, and a model candle can't run (no config in it)
        d.save_intent(&name, None).unwrap();
        assert!(!has(&d).await);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn named_template_variants_are_read_too() {
        let w = aie_gguf::write::Writer::new()
            .str("tokenizer.chat_template", "{{ messages }}")
            .str("tokenizer.chat_template.tool_use", "{% if tools %}")
            .tensor("t", GgmlType::F32, &[1]);
        let mut buf = Vec::new();
        w.write(&mut buf).unwrap();
        let g = aie_gguf::Gguf::from_reader(&buf[..]).unwrap();
        assert_eq!(chat_templates(&g), vec!["{{ messages }}", "{% if tools %}"]);
    }

    #[test]
    fn penalty_options_reach_the_sampling_request() {
        let home =
            std::env::temp_dir().join(format!("aie-ollama-penalties-{}", std::process::id()));
        let d = crate::Daemon::new(crate::Config::new(home.clone())).unwrap();
        let o: Options = serde_json::from_value(json!({ "repeat_penalty": 1.3,
            "presence_penalty": 1, "frequency_penalty": 0.5, "repeat_last_n": 128 }))
        .unwrap();
        let s = gen_options(&d, Some(o), &None).unwrap().sampling;
        assert_eq!(
            (s.presence_penalty, s.frequency_penalty, s.repeat_penalty),
            (Some(1.0), Some(0.5), Some(1.3))
        );
        assert_eq!((s.repeat_last_n, s.windowed), (Some(128), true));
        std::fs::remove_dir_all(&home).ok();
    }

    #[tokio::test]
    async fn a_delete_is_locked_out_while_a_model_is_verified() {
        use axum::routing::get;
        let asked = std::sync::Arc::new(tokio::sync::Notify::new());
        let answer = std::sync::Arc::new(tokio::sync::Notify::new());
        let (a, b) = (asked.clone(), answer.clone());
        // a Hub that holds the listing until told to answer
        let app = axum::Router::new().route(
            "/api/models/o/r/tree/abc",
            get(move || async move {
                a.notify_one();
                b.notified().await;
                axum::http::StatusCode::NOT_FOUND
            }),
        );
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", l.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });

        let home = std::env::temp_dir().join(format!("aie-ollama-verify-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        let hub = aie_store::hf::Hub::new(base, None).unwrap();
        let d = crate::Daemon::with_hub(crate::Config::new(home.clone()), hub).unwrap();
        let root = d.stores.roots().next().unwrap().to_path_buf();
        let manifests = root.join("manifests/hf.co/o/r");
        std::fs::create_dir_all(&manifests).unwrap();
        let manifest = json!({
            "schema": 1, "name": "hf.co/o/r:Q8_0", "pulled_at": 0,
            "source": { "kind": "hf", "repo": "o/r", "tag": "Q8_0", "revision": "abc" },
            "files": [{ "path": "M-Q8_0.gguf", "sha256": "0".repeat(64), "size": 1 }],
        });
        std::fs::write(manifests.join("Q8_0.json"), manifest.to_string()).unwrap();

        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let api = format!("http://{}", l.local_addr().unwrap());
        let router = crate::api::router(d.clone());
        tokio::spawn(async move { axum::serve(l, router).await.unwrap() });
        let c = reqwest::Client::builder().no_proxy().build().unwrap();
        // an incomplete model, named without its tag
        let verify = c
            .post(format!("{api}/api/aie/verify"))
            .body(r#"{"model":"hf.co/o/r","stream":false}"#)
            .send();
        let verify = tokio::spawn(verify);
        asked.notified().await;
        let rm = c
            .delete(format!("{api}/api/delete"))
            .body(r#"{"model":"hf.co/o/r:Q8_0"}"#)
            .send()
            .await
            .unwrap();
        assert_eq!(rm.status().as_u16(), 409);
        let why = rm.text().await.unwrap();
        assert!(why.contains("a verify is in progress"), "{why}");
        assert!(manifests.join("Q8_0.json").exists());
        answer.notify_one();
        let done: Value = verify.await.unwrap().unwrap().json().await.unwrap();
        assert_eq!(done["reports"][0]["complete"], false, "{done}");
        assert_eq!(done["reports"][0]["findings"][0]["problem"], "missing");
        assert!(d.pulling.try_lock().is_ok());
        std::fs::remove_dir_all(&home).ok();
    }

    #[tokio::test]
    async fn a_repair_says_when_it_is_downloading() {
        use axum::routing::get;
        // the SHA-256 of "x"
        const X: &str = "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881";
        let app = axum::Router::new()
            .route(
                "/api/models/o/r/tree/abc",
                get(|| async {
                    Json(json!([{ "type": "file", "path": "M-Q8_0.gguf", "size": 1,
                        "lfs": { "oid": X } }]))
                }),
            )
            .route("/o/r/resolve/abc/M-Q8_0.gguf", get(|| async { "x" }));
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", l.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });

        let home = std::env::temp_dir().join(format!("aie-ollama-repair-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        let hub = aie_store::hf::Hub::new(base, None).unwrap();
        let d = crate::Daemon::with_hub(crate::Config::new(home.clone()), hub).unwrap();
        let root = d.stores.roots().next().unwrap().to_path_buf();
        let manifests = root.join("manifests/hf.co/o/r");
        std::fs::create_dir_all(&manifests).unwrap();
        let manifest = json!({
            "schema": 1, "name": "hf.co/o/r:Q8_0", "pulled_at": 0,
            "source": { "kind": "hf", "repo": "o/r", "tag": "Q8_0", "revision": "abc" },
            "files": [{ "path": "M-Q8_0.gguf", "sha256": X, "size": 1 }],
        });
        std::fs::write(manifests.join("Q8_0.json"), manifest.to_string()).unwrap();

        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let api = format!("http://{}", l.local_addr().unwrap());
        let router = crate::api::router(d.clone());
        tokio::spawn(async move { axum::serve(l, router).await.unwrap() });
        let c = reqwest::Client::builder().no_proxy().build().unwrap();
        let out = c
            .post(format!("{api}/api/aie/verify"))
            .body(r#"{"model":"hf.co/o/r:Q8_0","repair":true}"#)
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(out.contains("downloading M-Q8_0.gguf"), "{out}");
        assert!(
            !out.contains("checking"),
            "nothing was there to check: {out}"
        );
        assert!(out.contains(r#""repaired":true"#), "{out}");
        assert!(!d.verifying.load(Ordering::SeqCst));
        std::fs::remove_dir_all(&home).ok();
    }

    #[test]
    fn only_a_new_or_changed_vision_file_is_taken_after_a_pull() {
        let stored = |vision: Option<&str>| {
            let manifest = aie_store::Manifest {
                schema: 1,
                name: "hf.co/o/r:Q8_0".into(),
                source: aie_store::Source::Hf {
                    repo: "o/r".into(),
                    tag: "Q8_0".into(),
                    revision: "main".into(),
                },
                files: Vec::new(),
                pulled_at: 0,
                params: Default::default(),
                format: Default::default(),
                architecture: None,
                voices: None,
                codec: None,
                vision: vision.map(|sha| aie_store::FileEntry {
                    path: "mmproj.gguf".into(),
                    sha256: sha.into(),
                    size: 1,
                }),
            };
            aie_store::Model {
                manifest,
                path: "m.gguf".into(),
                vision: vision.map(|_| "mmproj.gguf".into()),
                codec: None,
            }
        };
        let (none, a, b) = (stored(None), stored(Some("a")), stored(Some("b")));
        // added, or another one
        assert!(new_vision(Some(&none), &a.manifest));
        assert!(new_vision(Some(&a), &b.manifest));
        assert!(new_vision(None, &a.manifest));
        // the same again, or none: nothing to reload for
        assert!(!new_vision(Some(&a), &a.manifest));
        assert!(!new_vision(Some(&a), &none.manifest));
        assert!(!new_vision(Some(&none), &none.manifest));
        // its file was missing, and the pull fetched it again
        let mut lost = a.clone();
        lost.vision = None;
        assert!(new_vision(Some(&lost), &a.manifest));
    }
}
