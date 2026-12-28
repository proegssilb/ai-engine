//! Request fields that would change the answer if they were followed, and
//! that nothing here follows: refused rather than ignored. A field at its
//! default, which many clients send, is fine, as is one that changes
//! nothing about the answer (`store`, `metadata`, `user`, ...).

use crate::ApiError;
use serde_json::Value;

/// Whether a field asks for anything: not absent, null, false, zero or empty.
pub fn set(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn refuse(field: &str, why: &str) -> ApiError {
    ApiError::bad_request(format!("{field} isn't supported: {why}"))
}

const NO_LOGPROBS: &str = "token probabilities aren't returned";

/// An OpenAI `/v1/chat/completions` or `/v1/completions` body.
pub fn openai(body: &Value) -> Result<(), ApiError> {
    for (field, why) in [
        ("logit_bias", "tokens can't be biased"),
        ("logprobs", NO_LOGPROBS),
        ("top_logprobs", NO_LOGPROBS),
        ("functions", "use tools"),
        ("audio", "this server only writes text"),
        ("suffix", "there is no fill-in-the-middle"),
        ("echo", "the prompt isn't returned"),
    ] {
        if set(&body[field]) {
            return Err(refuse(field, why));
        }
    }
    // an empty object asks for a search too
    if !body["web_search_options"].is_null() {
        return Err(refuse("web_search_options", "there is no web search"));
    }
    if body["function_call"].is_object() {
        return Err(refuse("function_call", "use tools and tool_choice"));
    }
    if body["modalities"]
        .as_array()
        .is_some_and(|m| m.iter().any(|m| m != "text"))
    {
        return Err(refuse("modalities", "this server only writes text"));
    }
    if body["best_of"].as_u64().is_some_and(|n| n > 1) {
        return Err(refuse("best_of", "only one choice is made"));
    }
    for t in body["tools"].as_array().into_iter().flatten() {
        if t.get("type").is_some_and(|k| k != "function") {
            return Err(refuse("tool type", "only function tools"));
        }
    }
    Ok(())
}

/// Fields of an ollama /api/chat or /api/generate body that the request
/// types don't name.
pub fn ollama(rest: &serde_json::Map<String, Value>) -> Result<(), ApiError> {
    for (field, why) in [
        ("images", "put them in a message of `messages`"),
        ("audio", "put it in a message of `messages`"),
        ("suffix", "there is no fill-in-the-middle"),
        ("template", "the model's own template is used"),
        ("context", "send the conversation as messages to /api/chat"),
        ("logprobs", NO_LOGPROBS),
        ("top_logprobs", NO_LOGPROBS),
    ] {
        if rest.get(field).is_some_and(set) {
            return Err(refuse(field, why));
        }
    }
    Ok(())
}

/// Fields that would change an embedding, on any of the embedding endpoints:
/// other servers' (vLLM's, mostly) and the other routes' of this one.
pub fn embeddings(body: &Value, legacy: bool) -> Result<(), ApiError> {
    for (field, why) in [
        ("truncate_prompt_tokens", "inputs can't be cut to a length"),
        ("input_type", "add the instruction to the text itself"),
        ("prompt_name", "add the instruction to the text itself"),
        ("instruction", "add the instruction to the text itself"),
        ("task", "add the instruction to the text itself"),
        ("messages", "send text, formatted as the model wants it"),
        ("images", "only text is embedded"),
        ("late_chunking", "each input is embedded on its own"),
        ("output_dimension", "use dimensions"),
        ("output_dtype", "values are floats"),
    ] {
        if set(&body[field]) {
            return Err(refuse(field, why));
        }
    }
    let other = if legacy {
        [
            ("input", "use prompt, or /api/embed"),
            ("dimensions", "use /api/embed"),
        ]
    } else {
        [
            ("prompt", "use input"),
            ("embedding_types", "values are floats"),
        ]
    };
    for (field, why) in other {
        if set(&body[field]) {
            return Err(refuse(field, why));
        }
    }
    // on unless switched off
    if body["normalize"] == false {
        return Err(refuse("normalize: false", "embeddings are normalized"));
    }
    if body["add_special_tokens"] == false {
        return Err(refuse(
            "add_special_tokens: false",
            "send token ids to /v1/embeddings instead",
        ));
    }
    if set(&body["embed_dtype"]) && body["embed_dtype"] != "float32" {
        return Err(refuse("embed_dtype", "values are float32"));
    }
    if set(&body["endianness"]) && body["endianness"] != "little" && body["endianness"] != "native"
    {
        return Err(refuse("endianness", "base64 is little-endian"));
    }
    Ok(())
}
