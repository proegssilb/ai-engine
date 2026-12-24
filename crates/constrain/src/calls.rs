//! Forced tool calls (`tool_choice`): the grammar of a model's call syntax,
//! as a [`Schema`] the matcher runs like any other. The same text is what
//! the worker's output parser reads back.

use serde_json::{Map, Value, json};

use crate::matcher::NEWLINE;
use crate::schema::{Builder, Kind, NodeId, Param, Schema, Then};

pub const CALL_OPEN: &str = "<tool_call>";
pub const CALL_CLOSE: &str = "</tool_call>";
/// Qwen3-Coder's and Qwen 4's XML style.
pub const FUNCTION_OPEN: &str = "<function=";
pub const PARAMETER_OPEN: &str = "<parameter=";
pub const PARAMETER_CLOSE: &str = "</parameter>";
/// The end of an XML-style call.
pub(crate) const FUNCTION_CLOSE: &str = "</function>\n</tool_call>";

/// How a model writes a tool call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallSyntax {
    /// `{"name": ..., "arguments": {...}}` between the call tags (Qwen 3,
    /// Hermes).
    Json,
    /// `<function=NAME><parameter=KEY>VALUE</parameter></function>` between
    /// the call tags.
    Xml,
}

/// A tool a forced call may name.
#[derive(Clone, Copy, Debug)]
pub struct Tool<'a> {
    pub name: &'a str,
    /// Its arguments' JSON Schema (`null` if it gives none).
    pub parameters: &'a Value,
}

impl Schema {
    /// One call of one of `tools`, and with `parallel` any number more.
    ///
    /// Arguments follow the tool's schema as far as it is supported: past
    /// that, any object (JSON) or free text (XML).
    pub fn tool_calls(
        syntax: CallSyntax,
        tools: &[Tool<'_>],
        parallel: bool,
    ) -> Result<Schema, String> {
        if tools.is_empty() {
            return Err("there is no tool to call".into());
        }
        let null = Value::Null;
        let mut b = Builder::new(&null);
        let newline = b.literal(vec!["\n".into()]);
        debug_assert_eq!(newline, NEWLINE);
        let any_value = b.any()?;
        let any_object = b.single(Kind::Object(crate::schema::Object {
            props: Vec::new(),
            extra: Some(any_value),
        }))?;
        let mut calls = Vec::new();
        for t in tools {
            b.root = t.parameters;
            b.refs.clear();
            let (open, then) = match syntax {
                CallSyntax::Json => {
                    let supported = Schema::new(t.parameters).is_ok_and(|s| s.only_objects());
                    let args = supported
                        .then(|| b.node(t.parameters, "#").ok())
                        .flatten()
                        .unwrap_or(any_object);
                    let close = b.literal(vec![format!("}}\n{CALL_CLOSE}")]);
                    let name = Value::from(t.name);
                    let open = format!("{CALL_OPEN}\n{{\"name\": {name}, \"arguments\": ");
                    (open, Then::Json { args, close })
                }
                CallSyntax::Xml => {
                    let params = parameters(&mut b, t.parameters);
                    let open = format!("{CALL_OPEN}\n{FUNCTION_OPEN}{}>\n", t.name);
                    (
                        open,
                        Then::Xml {
                            params: b.kind(params),
                        },
                    )
                }
            };
            calls.push((open.into_bytes(), then));
        }
        calls.sort_by(|a, b| a.0.cmp(&b.0));
        calls.dedup_by(|a, b| a.0 == b.0);
        let root = b.single(Kind::Calls { calls, parallel })?;
        b.finish(root)
    }
}

/// An XML call's parameters, from the tool's schema.
fn parameters<'a>(b: &mut Builder<'a>, schema: &'a Value) -> Kind {
    let declared = schema["properties"].as_object();
    let required: Vec<&str> = schema["required"]
        .as_array()
        .map(|r| r.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    // a schema that names no parameters, and doesn't say there are none
    let open = declared.is_none() && schema["additionalProperties"] != false;
    let mut names: Vec<&str> = declared
        .into_iter()
        .flat_map(Map::keys)
        .map(String::as_str)
        .collect();
    for r in &required {
        if !names.contains(r) {
            names.push(r);
        }
    }
    let params = names
        .into_iter()
        .map(|name| Param {
            tag: format!("{PARAMETER_OPEN}{name}>\n").into_bytes(),
            value: declared
                .and_then(|d| d.get(name))
                .and_then(|p| value(b, schema, p))
                .map(|node| {
                    let close = format!("\n{PARAMETER_CLOSE}\n");
                    (node, b.literal(vec![close]))
                }),
            required: required.contains(&name),
        })
        .collect();
    Kind::Params { params, open }
}

/// What a parameter's value must be, if it isn't free text. The output
/// parser takes a value as JSON only where `type` names one type other than
/// string, so only those are held to JSON here.
fn value<'a>(b: &mut Builder<'a>, root: &Value, p: &'a Value) -> Option<NodeId> {
    let kind = p["type"].as_str();
    if matches!(kind, None | Some("string")) {
        let texts: Vec<String> = p["enum"]
            .as_array()?
            .iter()
            .map(|v| v.as_str().filter(|s| !s.is_empty()).map(String::from))
            .collect::<Option<_>>()?;
        if texts.is_empty() {
            return None;
        }
        let literal = b.literal(texts);
        return b.node_of(literal).ok();
    }
    // with the definitions its `$ref`s may point at
    let mut alone = p.clone();
    for k in ["$defs", "definitions"] {
        if let (Some(a), Some(d)) = (alone.as_object_mut(), root.get(k)) {
            a.entry(k).or_insert_with(|| json!(d));
        }
    }
    Schema::new(&alone).ok()?;
    b.node(p, "#").ok()
}
