//! Chat requests for the worker's template path (issue #11): both APIs'
//! messages, tools and thinking switches as one OpenAI-shaped request, and
//! the parsed answer back in each API's shape.

use crate::ApiError;
use serde_json::{Map, Value, json};

/// A tool call as the worker reports it.
#[derive(Clone, Debug, Default, PartialEq, serde::Deserialize)]
pub struct ToolCall {
    #[serde(default)]
    pub id: String,
    pub name: String,
    /// JSON text.
    #[serde(default)]
    pub arguments: String,
}

/// Parse the worker's tool calls event.
pub fn tool_calls(json: &str) -> Result<Vec<ToolCall>, ApiError> {
    serde_json::from_str(json).map_err(|e| ApiError::internal(format!("tool calls: {e}")))
}

/// OpenAI's shape: `{id, type, function: {name, arguments}}`, with an id
/// made up when the model gave none (clients answer by id).
pub fn openai_tool_call(c: &ToolCall, i: usize, base: &str) -> Value {
    let id = if c.id.is_empty() {
        format!("call_{base}_{i}")
    } else {
        c.id.clone()
    };
    json!({ "id": id, "type": "function", "function": { "name": c.name, "arguments": c.arguments } })
}

/// ollama's shape: `{function: {name, arguments}}` with arguments an object.
/// The worker only reports calls whose arguments are a JSON object; should
/// one not parse, its text is passed on rather than erased.
pub fn ollama_tool_call(c: &ToolCall) -> Value {
    let args: Value =
        serde_json::from_str(&c.arguments).unwrap_or_else(|_| Value::String(c.arguments.clone()));
    json!({ "function": { "name": c.name, "arguments": args } })
}

/// Fields copied from an OpenAI request into the worker's chat request.
const OPENAI_PASSTHROUGH: &[&str] = &[
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "reasoning_effort",
    "chat_template_kwargs",
];

/// Reasoning effort levels a request may ask for: OpenAI's, ollama's
/// `think` levels, "xhigh" (Qwen 4), "max", and "none"/"off" for no
/// thinking (as llama-server). The worker gives a template that names its
/// own levels the closest one it has.
const EFFORTS: &[&str] = &[
    "none", "off", "minimal", "low", "medium", "high", "xhigh", "max",
];

fn check_effort(e: &str) -> Result<(), ApiError> {
    if EFFORTS.contains(&e) {
        Ok(())
    } else {
        Err(ApiError::bad_request(format!(
            "unsupported reasoning effort {e:?}; use one of {}",
            EFFORTS.join(", ")
        )))
    }
}

fn check_roles(messages: &[Value]) -> Result<(), ApiError> {
    if messages.is_empty() {
        return Err(ApiError::bad_request("messages is empty"));
    }
    if messages
        .iter()
        .any(|m| m.get("role").and_then(Value::as_str).is_none())
    {
        return Err(ApiError::bad_request("message without a role"));
    }
    Ok(())
}

/// `strict` tools: every call of one, demanded by `tool_choice` or chosen by
/// the model (`auto`), is held to its schema, so a schema that can't be is
/// refused. The names go to the worker, which knows the model's call syntax
/// and checks again.
pub fn strict_tools(req: &mut Value, strict: Vec<String>) -> Result<(), ApiError> {
    if strict.is_empty() || req["tool_choice"] == "none" {
        return Ok(());
    }
    let named = req["tool_choice"]["function"]["name"].as_str();
    let held = req["tools"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|t| {
            let name = t["function"]["name"].as_str()?;
            (strict.iter().any(|s| s == name) && named.is_none_or(|n| n == name))
                .then_some((name, &t["function"]["parameters"]))
        });
    aie_constrain::check_strict_tools(held, None).map_err(ApiError::bad_request)?;
    req["strict_tools"] = json!(strict);
    Ok(())
}

/// The names of the tools of an OpenAI request marked `strict`.
pub fn openai_strict(req: &Value) -> Vec<String> {
    req["tools"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|t| t["function"]["strict"] == true)
        .filter_map(|t| t["function"]["name"].as_str().map(String::from))
        .collect()
}

/// The schema to hold the answer to, as text for the worker, or why it
/// can't be.
pub fn checked_schema(schema: &Value) -> Result<String, ApiError> {
    aie_constrain::Schema::new(schema)
        .map_err(|e| ApiError::bad_request(format!("unsupported JSON schema: {e}")))?;
    Ok(schema.to_string())
}

/// Ollama's `format`: "json", or a JSON Schema object.
pub fn ollama_format(format: Option<&Value>) -> Result<Option<String>, ApiError> {
    match format {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) if s.is_empty() => Ok(None),
        Some(Value::String(s)) if s == "json" => {
            checked_schema(&json!({ "type": "object" })).map(Some)
        }
        Some(v @ Value::Object(_)) => checked_schema(v).map(Some),
        Some(_) => Err(ApiError::bad_request(
            "format must be \"json\" or a JSON schema object",
        )),
    }
}

/// OpenAI's `response_format`. `strict` is accepted either way: the schema
/// is always enforced.
pub fn openai_response_format(format: Option<&Value>) -> Result<Option<String>, ApiError> {
    let Some(f) = format.filter(|f| !f.is_null()) else {
        return Ok(None);
    };
    let object = || checked_schema(&json!({ "type": "object" })).map(Some);
    match f.get("type").and_then(Value::as_str) {
        Some("text") => Ok(None),
        Some("json_object") => object(),
        Some("json_schema") => {
            let spec = f
                .get("json_schema")
                .filter(|s| s.is_object())
                .ok_or_else(|| ApiError::bad_request("response_format.json_schema is missing"))?;
            if !spec.get("name").is_some_and(Value::is_string) {
                return Err(ApiError::bad_request(
                    "response_format.json_schema.name must be a string",
                ));
            }
            match spec.get("schema") {
                None | Some(Value::Null) => object(),
                Some(v) => checked_schema(v).map(Some),
            }
        }
        _ => Err(ApiError::bad_request(
            "response_format.type must be \"text\", \"json_object\" or \"json_schema\"",
        )),
    }
}

/// The worker's chat request from an OpenAI chat completions body.
pub fn from_openai(body: &Map<String, Value>) -> Result<Value, ApiError> {
    let messages = body
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    check_roles(&messages)?;
    let messages: Vec<Value> = messages
        .into_iter()
        .map(|mut m| {
            if m["role"] == "developer" {
                m["role"] = json!("system");
            }
            // a string, text and image parts, or null (an assistant's tool
            // calls): anything else is refused, not dropped or passed on
            let content = m.get_mut("content").map(Value::take);
            match content {
                None => {}
                Some(c @ (Value::Null | Value::String(_))) => m["content"] = c,
                Some(c) => {
                    let user = m["role"] == "user";
                    m["content"] = openai_content(&c, user)?
                }
            }
            Ok(m)
        })
        .collect::<Result<_, ApiError>>()?;
    let mut out = Map::new();
    out.insert("messages".into(), Value::Array(messages));
    for k in OPENAI_PASSTHROUGH {
        if let Some(v) = body.get(*k).filter(|v| !v.is_null()) {
            out.insert((*k).into(), v.clone());
        }
    }
    match out.get("reasoning_effort") {
        None => {}
        Some(Value::String(e)) => check_effort(e)?,
        Some(_) => return Err(ApiError::bad_request("reasoning_effort must be a string")),
    }
    let mut out = Value::Object(out);
    let strict = openai_strict(&out);
    strict_tools(&mut out, strict)?;
    super::images::check_count(&out)?;
    Ok(out)
}

/// An OpenAI content array: its text joined, or with pictures or (in a
/// `user` message) recordings among it, the list of parts the worker takes.
fn openai_content(content: &Value, user: bool) -> Result<Value, ApiError> {
    let is_image = |p: &Value| p["type"] == "image_url";
    let is_audio = |p: &Value| user && p["type"] == "input_audio";
    let Some(parts) = content
        .as_array()
        .filter(|parts| parts.iter().any(|p| is_image(p) || is_audio(p)))
    else {
        return Ok(json!(super::content_text(content)?));
    };
    let parts = parts
        .iter()
        .map(|p| {
            if is_audio(p) {
                return super::clips::from_input_audio(&p["input_audio"]);
            }
            if !is_image(p) {
                let text = super::content_text(&json!([p]))?;
                return Ok(json!({ "type": "text", "text": text }));
            }
            // `{"url": ...}`, or the URL itself; `detail` changes nothing
            let image = &p["image_url"];
            let url = image
                .as_str()
                .or_else(|| image["url"].as_str())
                .ok_or_else(|| ApiError::bad_request("image_url part without a url"))?;
            super::images::from_url(url)
        })
        .collect::<Result<Vec<_>, ApiError>>()?;
    Ok(Value::Array(parts))
}

/// The worker's chat request from an ollama /api/chat body: its messages
/// (tool calls with object arguments, `thinking`, `tool_name`) in OpenAI's
/// shape, `tools` as they are, and `think` as a switch or an effort level.
pub fn from_ollama(
    messages: &[Value],
    tools: Option<&Value>,
    think: Option<&Value>,
) -> Result<Value, ApiError> {
    check_roles(messages)?;
    let mut msgs = Vec::new();
    // ids for calls that came without one: unique across the conversation,
    // ids the client gave included, so a template pairing calls with results
    // never sees two the same
    let mut used: std::collections::HashSet<String> = messages
        .iter()
        .filter_map(|m| m.get("tool_calls")?.as_array())
        .flatten()
        .filter_map(|c| c.get("id")?.as_str().map(String::from))
        .collect();
    let mut next_id = 0;
    for m in messages {
        let mut o = Map::new();
        o.insert("role".into(), m["role"].clone());
        let text = super::content_text(m.get("content").unwrap_or(&Value::Null))?;
        let audio = &m["audio"];
        if m["role"] != "user" && super::unsupported::set(audio) {
            return Err(ApiError::bad_request(
                "audio is only taken in user messages",
            ));
        }
        o.insert("content".into(), ollama_content(text, &m["images"], audio)?);
        if let Some(t) = m.get("thinking").and_then(Value::as_str) {
            o.insert("reasoning_content".into(), json!(t));
        }
        if let Some(id) = m.get("tool_call_id").and_then(Value::as_str) {
            o.insert("tool_call_id".into(), json!(id));
        }
        if let Some(n) = m.get("tool_name").and_then(Value::as_str) {
            o.insert("name".into(), json!(n));
        }
        if let Some(calls) = m.get("tool_calls").and_then(Value::as_array) {
            let calls: Vec<Value> = calls
                .iter()
                .map(|c| {
                    let f = &c["function"];
                    // ollama sends arguments as an object; OpenAI as text
                    let args = match &f["arguments"] {
                        Value::String(s) => s.clone(),
                        Value::Null => "{}".into(),
                        other => other.to_string(),
                    };
                    let id = c
                        .get("id")
                        .and_then(Value::as_str)
                        .map(String::from)
                        .unwrap_or_else(|| loop {
                            let id = format!("call_{next_id}");
                            next_id += 1;
                            if used.insert(id.clone()) {
                                break id;
                            }
                        });
                    json!({ "id": id, "type": "function", "function": { "name": f["name"], "arguments": args } })
                })
                .collect();
            o.insert("tool_calls".into(), Value::Array(calls));
        }
        msgs.push(Value::Object(o));
    }
    let mut out = Map::new();
    out.insert("messages".into(), Value::Array(msgs));
    if let Some(t) = tools.filter(|t| !t.is_null()) {
        out.insert("tools".into(), t.clone());
    }
    match think {
        None | Some(Value::Null) => {}
        Some(Value::Bool(b)) => {
            out.insert("enable_thinking".into(), json!(b));
        }
        Some(Value::String(level)) => {
            check_effort(level)?;
            out.insert("reasoning_effort".into(), json!(level));
        }
        Some(_) => {
            return Err(ApiError::bad_request(
                "think must be true, false, or an effort level such as \"low\", \"medium\" or \"high\"",
            ));
        }
    }
    let out = Value::Object(out);
    super::images::check_count(&out)?;
    Ok(out)
}

/// An ollama message's content: its `images` go before its text, as ollama's
/// own renderer for Qwen writes them, and its `audio` after it, as Gemma 4's
/// model card asks.
fn ollama_content(text: String, images: &Value, audio: &Value) -> Result<Value, ApiError> {
    let mut parts = base64_list(images, "images", super::images::from_base64)?;
    let clips = base64_list(audio, "audio", super::clips::from_base64)?;
    if parts.is_empty() && clips.is_empty() {
        return Ok(json!(text));
    }
    if !text.is_empty() {
        parts.push(json!({ "type": "text", "text": text }));
    }
    parts.extend(clips);
    Ok(Value::Array(parts))
}

fn base64_list(
    list: &Value,
    field: &str,
    part: fn(&str) -> Result<Value, ApiError>,
) -> Result<Vec<Value>, ApiError> {
    let bad = || ApiError::bad_request(format!("{field} must be a list of base64 strings"));
    let list = match list {
        Value::Null => return Ok(Vec::new()),
        Value::Array(a) => a,
        _ => return Err(bad()),
    };
    list.iter()
        .map(|i| part(i.as_str().ok_or_else(bad)?))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openai_requests_pass_tools_and_effort_through() {
        let body = json!({
            "model": "m",
            "messages": [{ "role": "developer", "content": "be brief" }, { "role": "user", "content": "hi" }],
            "tools": [{ "type": "function", "function": { "name": "read_file", "parameters": {} } }],
            "reasoning_effort": "none",
            "temperature": 0
        });
        let r = from_openai(body.as_object().unwrap()).unwrap();
        assert_eq!(r["messages"][0]["role"], "system");
        assert_eq!(r["tools"][0]["function"]["name"], "read_file");
        assert_eq!(r["reasoning_effort"], "none");
        assert!(r.get("temperature").is_none());
        let empty = json!({ "messages": [] });
        assert!(from_openai(empty.as_object().unwrap()).is_err());
        let banana = json!({ "messages": [{ "role": "user", "content": "hi" }], "reasoning_effort": "banana" });
        assert!(from_openai(banana.as_object().unwrap()).is_err());
        let xhigh = json!({ "messages": [{ "role": "user", "content": "hi" }], "reasoning_effort": "xhigh" });
        assert!(from_openai(xhigh.as_object().unwrap()).is_ok());
        let max =
            json!({ "messages": [{ "role": "user", "content": "hi" }], "reasoning_effort": "max" });
        assert!(from_openai(max.as_object().unwrap()).is_ok());
        let audio = json!({ "messages": [{ "role": "user", "content": [
            { "type": "input_audio", "input_audio": { "data": "aGk=" } }
        ] }] });
        assert!(from_openai(audio.as_object().unwrap()).is_err());
        let parts = json!({ "messages": [{ "role": "user", "content": [
            { "type": "text", "text": "a" }, { "type": "text", "text": "b" }
        ] }] });
        let r = from_openai(parts.as_object().unwrap()).unwrap();
        assert_eq!(r["messages"][0]["content"], "ab");
    }

    #[test]
    fn openai_images_keep_their_place_among_the_text() {
        let url = "data:image/png;base64,aGk=";
        let body = |part: Value| {
            json!({ "messages": [{ "role": "user", "content": [
                { "type": "text", "text": "a" }, part, { "type": "text", "text": "b" }
            ] }] })
        };
        let get = |part| from_openai(body(part).as_object().unwrap());
        for image in [json!({ "url": url, "detail": "high" }), json!(url)] {
            let r = get(json!({ "type": "image_url", "image_url": image })).unwrap();
            assert_eq!(
                r["messages"][0]["content"],
                json!([
                    { "type": "text", "text": "a" },
                    { "type": "image", "data": "aGk=" },
                    { "type": "text", "text": "b" },
                ])
            );
        }
        for part in [
            json!({ "type": "image_url", "image_url": { "url": "https://x/a.png" } }),
            json!({ "type": "image_url", "image_url": { "url": "data:image/png;base64,!!" } }),
            json!({ "type": "image_url" }),
            // the worker's own form isn't the API's: nothing gets past the checks
            json!({ "type": "image", "data": "aGk=" }),
        ] {
            assert_eq!(get(part.clone()).unwrap_err().0, 400, "{part}");
        }
    }

    #[test]
    fn recordings_are_taken_from_user_messages_only() {
        let wav = "UklGRgAAAABXQVZFZm10IA==";
        let input =
            json!({ "type": "input_audio", "input_audio": { "data": wav, "format": "wav" } });
        let openai = |role: &str| {
            let body = json!({ "messages": [{ "role": role, "content": [
                { "type": "text", "text": "what is said?" }, input ] }] });
            from_openai(body.as_object().unwrap())
        };
        let r = openai("user").unwrap();
        assert_eq!(
            r["messages"][0]["content"],
            json!([{ "type": "text", "text": "what is said?" }, { "type": "audio", "data": wav }])
        );
        let ollama = |role: &str| {
            let m = json!({ "role": role, "content": "hi", "audio": [wav] });
            from_ollama(&[m], None, None)
        };
        let r = ollama("user").unwrap();
        assert_eq!(
            r["messages"][0]["content"],
            json!([{ "type": "text", "text": "hi" }, { "type": "audio", "data": wav }])
        );
        for role in ["system", "developer", "tool", "assistant"] {
            assert_eq!(openai(role).unwrap_err().0, 400, "{role}");
            assert_eq!(ollama(role).unwrap_err().0, 400, "{role}");
        }
    }

    #[test]
    fn ollama_images_go_before_the_text() {
        let messages = vec![
            json!({ "role": "user", "content": "both?", "images": ["aGk=", "data:image/png;base64,eW8="] }),
            json!({ "role": "tool", "content": "", "images": ["aGk="] }),
            json!({ "role": "user", "content": "no", "images": [] }),
        ];
        let r = from_ollama(&messages, None, None).unwrap();
        let image = |d: &str| json!({ "type": "image", "data": d });
        assert_eq!(
            r["messages"][0]["content"],
            json!([image("aGk="), image("eW8="), { "type": "text", "text": "both?" }])
        );
        assert_eq!(r["messages"][1]["content"], json!([image("aGk=")]));
        assert_eq!(r["messages"][2]["content"], "no");
        for images in [json!("aGk="), json!([1]), json!(["!!"])] {
            let m = vec![json!({ "role": "user", "content": "hi", "images": images })];
            assert_eq!(from_ollama(&m, None, None).unwrap_err().0, 400, "{images}");
        }
    }

    #[test]
    fn strict_tools_are_enforced_or_refused() {
        let body = |choice: Value, parameters: Value| {
            json!({ "messages": [{ "role": "user", "content": "hi" }], "tool_choice": choice,
                "tools": [{ "type": "function", "function": { "name": "f", "strict": true, "parameters": parameters } }] })
        };
        let get = |v: Value| from_openai(v.as_object().unwrap());
        let ok = json!({ "type": "object", "properties": { "a": { "type": "string" } } });
        let refused = json!({ "type": "object", "properties": { "a": { "type": "string", "pattern": "(?=x)" } } });
        let named = json!({ "type": "function", "function": { "name": "f" } });
        for choice in [json!("required"), named, Value::Null, json!("auto")] {
            let r = get(body(choice.clone(), ok.clone())).unwrap();
            assert_eq!(r["strict_tools"], json!(["f"]));
            assert!(get(body(choice, refused.clone())).is_err());
        }
        // no call, nothing to hold
        let r = get(body(json!("none"), refused)).unwrap();
        assert!(r.get("strict_tools").is_none());
    }

    #[test]
    fn ollama_messages_become_openai_ones() {
        let messages = vec![
            json!({ "role": "user", "content": "weather?" }),
            json!({ "role": "assistant", "content": "", "thinking": "need the tool",
                    "tool_calls": [{ "function": { "name": "weather", "arguments": { "city": "Oslo" } } }] }),
            json!({ "role": "tool", "content": "rain", "tool_name": "weather" }),
        ];
        let r = from_ollama(&messages, None, Some(&json!(false))).unwrap();
        let a = &r["messages"][1];
        assert_eq!(a["reasoning_content"], "need the tool");
        assert_eq!(
            a["tool_calls"][0]["function"]["arguments"],
            r#"{"city":"Oslo"}"#
        );
        assert_eq!(a["tool_calls"][0]["id"], "call_0");
        assert_eq!(r["messages"][2]["name"], "weather");
        assert_eq!(r["enable_thinking"], false);
        let r = from_ollama(&messages, None, Some(&json!("high"))).unwrap();
        assert_eq!(r["reasoning_effort"], "high");
        assert!(from_ollama(&messages, None, Some(&json!(3))).is_err());
        assert!(from_ollama(&messages, None, Some(&json!("banana"))).is_err());
        // a second round of calls gets ids of its own
        let mut two = messages.clone();
        two.push(messages[1].clone());
        let r = from_ollama(&two, None, None).unwrap();
        assert_eq!(r["messages"][1]["tool_calls"][0]["id"], "call_0");
        assert_eq!(r["messages"][3]["tool_calls"][0]["id"], "call_1");
        // an id the client gave isn't handed out again
        let mut given = two.clone();
        given[1]["tool_calls"][0]["id"] = json!("call_0");
        given[3]["tool_calls"][0]
            .as_object_mut()
            .unwrap()
            .remove("id");
        let r = from_ollama(&given, None, None).unwrap();
        assert_eq!(r["messages"][1]["tool_calls"][0]["id"], "call_0");
        assert_eq!(r["messages"][3]["tool_calls"][0]["id"], "call_1");
    }

    #[test]
    fn ollama_format_is_parsed_and_checked() {
        assert_eq!(ollama_format(None).unwrap(), None);
        assert_eq!(ollama_format(Some(&json!(""))).unwrap(), None);
        assert_eq!(
            ollama_format(Some(&json!("json"))).unwrap().unwrap(),
            r#"{"type":"object"}"#
        );
        let s = json!({ "type": "object", "properties": { "a": { "type": "string" } } });
        assert_eq!(ollama_format(Some(&s)).unwrap().unwrap(), s.to_string());
        for bad in [
            json!("yaml"),
            json!(3),
            json!({ "type": "str" }),
            json!({ "type": "string", "pattern": "(?=a)" }),
        ] {
            assert_eq!(ollama_format(Some(&bad)).unwrap_err().0, 400, "{bad}");
        }
    }

    #[test]
    fn openai_response_format_is_parsed_and_checked() {
        let get = |v| openai_response_format(Some(&v));
        assert_eq!(openai_response_format(None).unwrap(), None);
        assert_eq!(get(json!({ "type": "text" })).unwrap(), None);
        assert!(get(json!({ "type": "json_object" })).unwrap().is_some());
        let schema = json!({ "type": "array", "items": { "type": "integer" } });
        let f = json!({ "type": "json_schema", "json_schema": { "name": "n", "strict": true, "schema": schema } });
        assert_eq!(get(f).unwrap().unwrap(), schema.to_string());
        for bad in [
            json!("json_object"),
            json!({ "type": "xml" }),
            json!({ "type": "json_schema" }),
            json!({ "type": "json_schema", "json_schema": { "schema": {} } }),
            json!({ "type": "json_schema", "json_schema": { "name": "n", "schema": { "not": {} } } }),
        ] {
            assert_eq!(get(bad.clone()).unwrap_err().0, 400, "{bad}");
        }
    }

    #[test]
    fn tool_calls_in_each_shape() {
        let c = ToolCall {
            id: String::new(),
            name: "read_file".into(),
            arguments: r#"{"path":"a.rs"}"#.into(),
        };
        let o = openai_tool_call(&c, 1, "x");
        assert_eq!(o["id"], "call_x_1");
        assert_eq!(o["function"]["arguments"], r#"{"path":"a.rs"}"#);
        assert_eq!(
            ollama_tool_call(&c)["function"]["arguments"]["path"],
            "a.rs"
        );
    }
}
