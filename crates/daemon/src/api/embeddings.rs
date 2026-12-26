//! The embedding endpoints: ollama's `/api/embed` and its older
//! `/api/embeddings`, and OpenAI's `/v1/embeddings`. Text only.

use super::{Body, State};
use crate::{ApiError, EmbedOptions, Embedded, embeddings};
use aie_proto::worker::embed_input::Input;
use aie_proto::worker::{EmbedInput, TokenList};
use axum::Json;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// The most inputs one OpenAI request may hold (OpenAI's limit).
const MAX_INPUTS: usize = 2048;

fn request<T: serde::de::DeserializeOwned>(body: &Value) -> Result<T, ApiError> {
    T::deserialize(body).map_err(|e| ApiError::bad_request(format!("invalid request: {e}")))
}

fn text(t: String) -> EmbedInput {
    EmbedInput {
        input: Some(Input::Text(t)),
    }
}

#[derive(Deserialize)]
struct EmbedReq {
    model: String,
    #[serde(default)]
    input: Value,
    truncate: Option<bool>,
    /// 0 or less is unset, as in ollama.
    dimensions: Option<i64>,
    options: Option<super::ollama::Options>,
    keep_alive: Option<Value>,
}

/// `/api/embed`'s answer. A struct, like the other answers here, because a
/// `serde_json::Value` holds an f32 as f64 and writes twice the digits.
#[derive(Serialize)]
struct EmbedReply {
    model: String,
    embeddings: Vec<Vec<f32>>,
    total_duration: u64,
    load_duration: u64,
    prompt_eval_count: u64,
}

/// One item of `/api/embed`'s `input` that is an object: `{"text": ...}`.
fn object_text(o: &serde_json::Map<String, Value>) -> Result<String, ApiError> {
    let mut out = "";
    for (key, v) in o {
        match key.as_str() {
            "text" => {
                out = v
                    .as_str()
                    .ok_or_else(|| ApiError::bad_request("input.text must be a string"))?;
            }
            "image" | "audio" | "video" => {
                return Err(ApiError::bad_request(format!(
                    "input.{key} isn't supported: only text is embedded"
                )));
            }
            _ => {
                return Err(ApiError::bad_request(format!(
                    "unknown input field {key:?}"
                )));
            }
        }
    }
    if out.is_empty() {
        return Err(ApiError::bad_request("input item has no text"));
    }
    Ok(out.to_string())
}

/// `/api/embed`'s `input`, as ollama takes it. A lone empty string is no
/// input; one inside an array is embedded.
fn ollama_inputs(v: &Value) -> Result<Vec<String>, ApiError> {
    match v {
        Value::Null => Ok(Vec::new()),
        Value::String(s) if s.is_empty() => Ok(Vec::new()),
        Value::String(s) => Ok(vec![s.clone()]),
        Value::Object(o) => Ok(vec![object_text(o)?]),
        Value::Array(a) => a
            .iter()
            .map(|v| match v {
                Value::String(s) => Ok(s.clone()),
                Value::Object(o) => object_text(o),
                _ => Err(ApiError::bad_request("invalid input type")),
            })
            .collect(),
        _ => Err(ApiError::bad_request("invalid input type")),
    }
}

/// ollama's `keep_alive`, under the chat routes' rule: without a key (when
/// keys are set) it can't unload or pin, and a request with nothing to embed
/// that asks for either is refused.
fn options(
    d: &crate::Daemon,
    headers: &HeaderMap,
    ka: Option<Value>,
    n_ctx: Option<u32>,
    empty: bool,
) -> Result<Result<EmbedOptions, Response>, ApiError> {
    let may_keep = super::auth::authorized(&d.cfg.api_keys, headers);
    if empty && !may_keep && ka.is_some() {
        return Ok(Err(super::auth::unauthorized(headers)));
    }
    let ka = if may_keep { ka } else { None };
    Ok(Ok(EmbedOptions {
        n_ctx,
        keep_alive: super::ollama::keep_alive(&ka, d.cfg.keep_alive)?,
    }))
}

fn finish_all(e: &mut Embedded, dimensions: Option<usize>) -> Result<Vec<Vec<f32>>, ApiError> {
    std::mem::take(&mut e.vectors)
        .into_iter()
        .map(|v| embeddings::finish(v, dimensions))
        .collect()
}

/// POST /api/embed.
pub async fn embed(
    st: State,
    headers: HeaderMap,
    Body(body): Body<Value>,
) -> Result<Response, ApiError> {
    let t0 = std::time::Instant::now();
    super::unsupported::embeddings(&body, false)?;
    let r: EmbedReq = request(&body)?;
    let inputs: Vec<EmbedInput> = ollama_inputs(&r.input)?.into_iter().map(text).collect();
    let empty = inputs.is_empty();
    // 0 is unset
    let n_ctx = r.options.and_then(|o| o.num_ctx).filter(|n| *n > 0);
    let o = match options(&st.0, &headers, r.keep_alive, n_ctx, empty)? {
        Ok(o) => o,
        Err(refused) => return Ok(refused),
    };
    let mut e =
        st.0.embed(&r.model, inputs, r.truncate.unwrap_or(true), o)
            .await?;
    if empty {
        return Ok(Json(json!({ "model": e.name, "embeddings": [] })).into_response());
    }
    let dimensions = r
        .dimensions
        .filter(|n| *n > 0)
        .map(|n| usize::try_from(n).unwrap_or(usize::MAX));
    let vectors = finish_all(&mut e, dimensions)?;
    Ok(Json(EmbedReply {
        model: e.name,
        embeddings: vectors,
        total_duration: t0.elapsed().as_nanos() as u64,
        load_duration: e.load.as_nanos() as u64,
        prompt_eval_count: e.prompt_tokens,
    })
    .into_response())
}

#[derive(Deserialize)]
struct LegacyReq {
    model: String,
    #[serde(default)]
    prompt: String,
    options: Option<super::ollama::Options>,
    keep_alive: Option<Value>,
}

#[derive(Serialize)]
struct LegacyReply {
    embedding: Vec<f32>,
}

/// POST /api/embeddings, ollama's older endpoint: one prompt, never cut to
/// fit (ollama gives an error for one that is too long, too).
pub async fn legacy(
    st: State,
    headers: HeaderMap,
    Body(body): Body<Value>,
) -> Result<Response, ApiError> {
    super::unsupported::embeddings(&body, true)?;
    let r: LegacyReq = request(&body)?;
    let empty = r.prompt.is_empty();
    // 0 is unset
    let n_ctx = r.options.and_then(|o| o.num_ctx).filter(|n| *n > 0);
    let o = match options(&st.0, &headers, r.keep_alive, n_ctx, empty)? {
        Ok(o) => o,
        Err(refused) => return Ok(refused),
    };
    let inputs = if empty { vec![] } else { vec![text(r.prompt)] };
    let mut e = st.0.embed(&r.model, inputs, false, o).await?;
    let vector = finish_all(&mut e, None)?.pop().unwrap_or_default();
    Ok(Json(LegacyReply { embedding: vector }).into_response())
}

#[derive(Deserialize)]
struct OpenAiReq {
    model: String,
    #[serde(default)]
    input: Value,
    encoding_format: Option<String>,
    dimensions: Option<Value>,
}

/// One array of token ids.
fn token_list(a: &[Value]) -> Result<EmbedInput, ApiError> {
    if a.is_empty() {
        return Err(ApiError::bad_request("input holds an empty token array"));
    }
    let tokens = a
        .iter()
        .map(|t| {
            t.as_u64()
                .and_then(|t| i32::try_from(t).ok())
                .ok_or_else(|| ApiError::bad_request("input token ids must be whole numbers"))
        })
        .collect::<Result<_, _>>()?;
    Ok(EmbedInput {
        input: Some(Input::Tokens(TokenList { tokens })),
    })
}

/// OpenAI's `input`: a string, strings, token ids, or arrays of token ids.
fn openai_inputs(v: &Value) -> Result<Vec<EmbedInput>, ApiError> {
    const SHAPE: &str =
        "input must be a string, an array of strings, an array of token ids, or an array of those";
    let string = |s: &str| match s {
        "" => Err(ApiError::bad_request("input holds an empty string")),
        s => Ok(text(s.to_string())),
    };
    let a = match v {
        Value::String(s) => return Ok(vec![string(s)?]),
        Value::Array(a) => a,
        _ => return Err(ApiError::bad_request(SHAPE)),
    };
    match a.first() {
        None => return Err(ApiError::bad_request("input is an empty array")),
        // one input, however many its tokens
        Some(Value::Number(_)) => return Ok(vec![token_list(a)?]),
        _ => {}
    }
    if a.len() > MAX_INPUTS {
        return Err(ApiError::bad_request(format!(
            "input holds {} items: the most is {MAX_INPUTS}",
            a.len()
        )));
    }
    let strings = a[0].is_string();
    a.iter()
        .map(|v| match v {
            Value::String(s) if strings => string(s),
            Value::Array(t) if !strings => token_list(t),
            _ => Err(ApiError::bad_request(SHAPE)),
        })
        .collect()
}

/// What a `/v1/embeddings` body asks for: the model, inputs, whether to
/// answer in base64, and the dimensions.
type OpenAi = (String, Vec<EmbedInput>, bool, Option<usize>);

fn openai_request(body: &Value) -> Result<OpenAi, ApiError> {
    super::unsupported::embeddings(body, false)?;
    let r: OpenAiReq = request(body)?;
    let base64 = match r.encoding_format.as_deref() {
        None | Some("float") => false,
        Some("base64") => true,
        Some(other) => {
            return Err(ApiError::bad_request(format!(
                "encoding_format {other:?} isn't supported: \"float\" or \"base64\""
            )));
        }
    };
    let dimensions = match r.dimensions {
        None => None,
        Some(v) => Some(
            v.as_u64()
                .filter(|n| *n > 0)
                .map(|n| usize::try_from(n).unwrap_or(usize::MAX))
                .ok_or_else(|| ApiError::bad_request("dimensions must be a positive integer"))?,
        ),
    };
    Ok((r.model, openai_inputs(&r.input)?, base64, dimensions))
}

/// `/v1/embeddings`'s answer.
#[derive(Serialize)]
struct OpenAiReply {
    object: &'static str,
    data: Vec<OpenAiEmbedding>,
    model: String,
    usage: Usage,
}

#[derive(Serialize)]
struct OpenAiEmbedding {
    object: &'static str,
    index: usize,
    embedding: Values,
}

/// One vector, as `encoding_format` asks for it.
#[derive(Serialize)]
#[serde(untagged)]
enum Values {
    Float(Vec<f32>),
    Base64(String),
}

#[derive(Serialize)]
struct Usage {
    prompt_tokens: u64,
    total_tokens: u64,
}

async fn openai_answer(st: State, body: Value) -> Result<OpenAiReply, ApiError> {
    let (model, inputs, base64, dimensions) = openai_request(&body)?;
    let o = EmbedOptions {
        n_ctx: None,
        keep_alive: Some(st.0.cfg.keep_alive),
    };
    // OpenAI refuses an input that is too long rather than cutting it
    let mut e = st.0.embed(&model, inputs, false, o).await?;
    let data = finish_all(&mut e, dimensions)?
        .into_iter()
        .enumerate()
        .map(|(index, v)| OpenAiEmbedding {
            object: "embedding",
            index,
            embedding: if base64 {
                Values::Base64(embeddings::base64(&v))
            } else {
                Values::Float(v)
            },
        })
        .collect();
    Ok(OpenAiReply {
        object: "list",
        data,
        model: e.name,
        usage: Usage {
            prompt_tokens: e.prompt_tokens,
            total_tokens: e.prompt_tokens,
        },
    })
}

/// POST /v1/embeddings.
pub async fn openai(st: State, body: Result<Body<Value>, ApiError>) -> Response {
    let answer = match body {
        Ok(Body(body)) => openai_answer(st, body).await,
        Err(e) => Err(e),
    };
    match answer {
        Ok(v) => Json(v).into_response(),
        Err(e) => super::openai::err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ollama_takes_ollamas_shapes() {
        let of = |v: Value| ollama_inputs(&v).map_err(|e| (e.0, e.1));
        for none in [json!(null), json!(""), json!([])] {
            assert_eq!(of(none), Ok(vec![]));
        }
        assert_eq!(of(json!("a")), Ok(vec!["a".into()]));
        assert_eq!(of(json!({ "text": "a" })), Ok(vec!["a".into()]));
        assert_eq!(
            of(json!(["a", "", { "text": "b" }])),
            Ok(vec!["a".into(), "".into(), "b".into()])
        );
        for (bad, why) in [
            (json!(3), "invalid input type"),
            (json!(["a", 3]), "invalid input type"),
            (json!([["a"]]), "invalid input type"),
            (json!([{ "image": "aGk=" }]), "only text"),
            (json!({ "text": "a", "audio": "aGk=" }), "only text"),
            (json!([{ "video": "aGk=" }]), "only text"),
            (json!({ "txt": "a" }), "unknown input field"),
            (json!({}), "no text"),
        ] {
            let (code, message) = of(bad.clone()).unwrap_err();
            assert_eq!(code, 400, "{bad}");
            assert!(message.contains(why), "{bad}: {message}");
        }
    }

    #[test]
    fn openai_takes_openais_shapes() {
        for (good, n) in [
            (json!("a"), 1),
            (json!(["a", "b"]), 2),
            (json!([1, 2, 3]), 1),
            (json!([[1], [2, 3]]), 2),
            (json!(vec![1; MAX_INPUTS + 1]), 1),
        ] {
            assert_eq!(openai_inputs(&good).unwrap().len(), n);
        }
        for bad in [
            json!(null),
            json!(""),
            json!([]),
            json!([""]),
            json!(["a", ""]),
            json!([[]]),
            json!([[1], []]),
            json!(["a", 1]),
            json!([1, "a"]),
            json!(["a", [1]]),
            json!([[1], "a"]),
            json!([1.5]),
            json!([-1]),
            json!([1u64 << 40]),
            json!({ "text": "a" }),
            json!(vec!["a"; MAX_INPUTS + 1]),
        ] {
            assert_eq!(openai_inputs(&bad).unwrap_err().0, 400, "{bad}");
        }
    }

    #[test]
    fn openai_checks_its_other_fields() {
        let of = |extra: Value| {
            let mut body = json!({ "model": "m", "input": "a" });
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            openai_request(&body).map(|(_, _, base64, dimensions)| (base64, dimensions))
        };
        assert_eq!(of(json!({ "user": "u" })).unwrap(), (false, None));
        assert_eq!(
            of(json!({ "encoding_format": "base64", "dimensions": 8 })).unwrap(),
            (true, Some(8))
        );
        // at their defaults
        assert!(of(json!({ "normalize": true, "add_special_tokens": true })).is_ok());
        for bad in [
            json!({ "encoding_format": "int8" }),
            json!({ "dimensions": 0 }),
            json!({ "dimensions": -1 }),
            json!({ "dimensions": 1.5 }),
            json!({ "normalize": false }),
            json!({ "add_special_tokens": false }),
            json!({ "truncate_prompt_tokens": -1 }),
            json!({ "input_type": "query" }),
            json!({ "prompt_name": "query" }),
            json!({ "messages": [{ "role": "user", "content": "a" }] }),
        ] {
            assert_eq!(of(bad.clone()).unwrap_err().0, 400, "{bad}");
        }
    }
}
