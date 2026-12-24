//! Forced tool calls (`tool_choice`): the grammar of a model's call syntax,
//! as a [`Schema`] the matcher runs like any other. The same text is what
//! the worker's output parser reads back.

use std::collections::HashSet;

use serde_json::{Map, Value};

use crate::matcher::NEWLINE;
use crate::schema::{Builder, Kind, MAX_ITEMS, MAX_SCHEMA_BYTES, NodeId, Param, Schema, Then};
use crate::strict::check_one;
use crate::xml::{self, Shape};

/// Tools one forced call may choose between.
pub const MAX_TOOLS: usize = 512;
/// Parameters of one tool whose schema may fail to compile before the rest
/// are left as free text untried: each attempt can walk the whole schema.
const MAX_UNSUPPORTED: usize = 32;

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
    /// `strict`: its arguments are held to all of `parameters`, or the
    /// grammar isn't made.
    pub strict: bool,
}

impl Schema {
    /// One call of one of `tools`, and with `parallel` any number more.
    ///
    /// Arguments follow the tool's schema as far as it is supported: past
    /// that, any object (JSON) or free text (XML), unless the tool is
    /// `strict`, when that is an error. More than [`MAX_TOOLS`]
    /// tools, or a schema over the limits [`Schema::new`] has for size and
    /// properties, is an error.
    ///
    /// No string in the arguments can hold a tag that would end it early
    /// for the output parser.
    pub fn tool_calls(
        syntax: CallSyntax,
        tools: &[Tool<'_>],
        parallel: bool,
    ) -> Result<Schema, String> {
        if tools.is_empty() {
            return Err("there is no tool to call".into());
        }
        if tools.len() > MAX_TOOLS {
            return Err(format!("more than {MAX_TOOLS} tools to choose from"));
        }
        for t in tools {
            check_size(t)?;
        }
        let null = Value::Null;
        let mut b = Builder::new(&null);
        b.forbidden = match syntax {
            CallSyntax::Json => &[CALL_CLOSE],
            CallSyntax::Xml => &[CALL_CLOSE, PARAMETER_CLOSE],
        };
        let newline = b.literal(vec!["\n".into()]);
        debug_assert_eq!(newline, NEWLINE);
        let any_value = b.any()?;
        let any_object = b.single(Kind::Object(crate::schema::Object {
            props: Vec::new(),
            extra: Some(any_value),
        }))?;
        let mut calls = Vec::new();
        for t in tools {
            let refused = |e| format!("strict tool {:?} can't be enforced: {e}", t.name);
            if t.strict {
                check_one(t.parameters, Some(syntax), &mut b.rules).map_err(refused)?;
            }
            b.root = t.parameters;
            b.refs.clear();
            b.uncarried = None;
            b.verbatim("the name", t.name);
            // `>` ends a name in this syntax
            if syntax == CallSyntax::Xml && t.name.contains("</function>") {
                b.uncarried = Some(("the name", "</function>"));
            }
            let (open, then) = match syntax {
                CallSyntax::Json => {
                    let supported = Schema::with_rules(t.parameters, &mut b.rules)
                        .is_ok_and(|s| s.only_objects());
                    let mark = b.mark();
                    let args = match supported.then(|| b.node(t.parameters, "#")) {
                        Some(Ok(n)) => n,
                        Some(Err(e)) if t.strict => return Err(refused(e)),
                        _ => {
                            b.rollback(mark);
                            any_object
                        }
                    };
                    let close = b.literal(vec![format!("}}\n{CALL_CLOSE}")]);
                    let name = Value::from(t.name);
                    let open = format!("{CALL_OPEN}\n{{\"name\": {name}, \"arguments\": ");
                    (open, Then::Json { args, close })
                }
                CallSyntax::Xml => {
                    let params = parameters(&mut b, t.parameters, t.strict).map_err(refused)?;
                    let open = format!("{CALL_OPEN}\n{FUNCTION_OPEN}{}>\n", t.name);
                    (
                        open,
                        Then::Xml {
                            params: b.kind(params),
                        },
                    )
                }
            };
            if let Some((what, tag)) = b.uncarried {
                return Err(format!(
                    "tool {:?}: {what} contains {tag}, which the model's tool syntax can't carry",
                    t.name
                ));
            }
            calls.push((open.into_bytes(), then));
        }
        calls.sort_by(|a, b| a.0.cmp(&b.0));
        calls.dedup_by(|a, b| a.0 == b.0);
        let root = b.single(Kind::Calls { calls, parallel })?;
        b.finish(root)
    }
}

/// The limits a tool's `parameters` must be within.
fn check_size(t: &Tool<'_>) -> Result<(), String> {
    let p = t.parameters;
    let over = |what: String| Err(format!("tool {:?}: {what}", t.name));
    if p.to_string().len() > MAX_SCHEMA_BYTES {
        return over(format!("the schema is over {} KiB", MAX_SCHEMA_BYTES >> 10));
    }
    let properties = p["properties"].as_object().map_or(0, Map::len);
    let required = p["required"].as_array().map_or(0, Vec::len);
    if properties > MAX_ITEMS || required > MAX_ITEMS {
        return over(format!("more than {MAX_ITEMS} properties"));
    }
    Ok(())
}

/// An XML call's parameters, from the tool's schema.
fn parameters<'a>(b: &mut Builder<'a>, schema: &'a Value, strict: bool) -> Result<Kind, String> {
    let declared = schema["properties"].as_object();
    let listed = || {
        let r = schema["required"].as_array();
        r.into_iter().flatten().filter_map(Value::as_str)
    };
    let wanted: HashSet<&str> = listed().collect();
    // a schema that names no parameters, and doesn't say there are none
    let open = declared.is_none() && schema["additionalProperties"] != false;
    let mut seen = HashSet::new();
    let mut names: Vec<&str> = declared
        .into_iter()
        .flat_map(Map::keys)
        .map(String::as_str)
        .chain(listed())
        .filter(|n| seen.insert(*n))
        .collect();
    // the order of their tags, which the matcher searches
    let tag = |name: &str| format!("{PARAMETER_OPEN}{name}>\n").into_bytes();
    names.sort_by_cached_key(|n| tag(n));
    for &name in &names {
        b.verbatim("a parameter name", name);
        if name.contains("</function>") {
            b.uncarried = b.uncarried.or(Some(("a parameter name", "</function>")));
        }
    }
    let mut required = vec![0u64; names.len().div_ceil(64)];
    let mut unsupported = 0;
    let params = names
        .into_iter()
        .enumerate()
        .map(|(i, name)| {
            if wanted.contains(name) {
                required[i / 64] |= 1 << (i % 64);
            }
            let node = declared
                .and_then(|d| d.get(name))
                .filter(|_| strict || unsupported < MAX_UNSUPPORTED);
            let node = match node {
                None => None,
                Some(p) => {
                    let mark = b.mark();
                    match value(b, p) {
                        Ok(node) => node,
                        Err(e) if strict => return Err(e),
                        Err(_) => {
                            b.rollback(mark);
                            unsupported += 1;
                            None
                        }
                    }
                }
            };
            Ok(Param {
                tag: tag(name),
                value: node.map(|node| {
                    let close = format!("\n{PARAMETER_CLOSE}\n");
                    (node, b.literal(vec![close]))
                }),
            })
        })
        .collect::<Result<_, String>>()?;
    Ok(Kind::Params {
        params,
        required,
        open,
    })
}

/// What a parameter's value must be; `None`: free text. The output parser
/// reads the value as [`xml::shape`] says, so JSON is asked for only where
/// it reads JSON.
fn value<'a>(b: &mut Builder<'a>, p: &'a Value) -> Result<Option<NodeId>, String> {
    let (nullable, strings) = match xml::shape(b.root, p) {
        Shape::Json => return b.node(p, "#").map(Some),
        Shape::Mixed => return Ok(None),
        Shape::Any => (false, None),
        Shape::Text { nullable, strings } => (nullable, Some(strings)),
    };
    // the schema as a whole must be one that can be enforced
    let mark = b.mark();
    b.node(p, "#")?;
    b.rollback(mark);
    // nothing says what it is: free text
    let Some(strings) = strings else {
        return Ok(None);
    };
    let mut kinds = Vec::new();
    for leaf in strings {
        let rule = b.string_rule(leaf, "#")?;
        let listed: Option<Vec<&Value>> = match (leaf.get("enum"), leaf.get("const")) {
            (_, Some(c)) => Some(vec![c]),
            (Some(e), None) => e.as_array().map(|e| e.iter().collect()),
            (None, None) => None,
        };
        match (listed, rule) {
            (Some(values), rule) => {
                let texts: Vec<String> = values
                    .into_iter()
                    .filter_map(Value::as_str)
                    .filter(|v| rule.as_ref().is_none_or(|r| r.matches(v)))
                    .map(String::from)
                    .collect();
                for t in &texts {
                    b.verbatim("an enum or const value", t);
                }
                if !texts.is_empty() {
                    kinds.push(b.literal(texts));
                }
            }
            (None, Some(rule)) => kinds.push(b.kind(Kind::Raw(rule))),
            (None, None) => return Ok(None),
        }
    }
    if nullable {
        kinds.push(b.literal(vec!["null".into()]));
    }
    b.node_of_all(kinds).map(Some)
}
