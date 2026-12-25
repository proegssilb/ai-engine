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
        ("images", "this server takes no image input"),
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

/// Images in ollama's messages.
pub fn ollama_messages(messages: &[Value]) -> Result<(), ApiError> {
    if messages.iter().any(|m| set(&m["images"])) {
        return Err(refuse("images", "this server takes no image input"));
    }
    Ok(())
}
