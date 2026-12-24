//! JSON Schema to the automaton's nodes.
//!
//! Every schema becomes a [`Node`]: the list of the concrete [`Kind`]s of
//! value it accepts. `$ref`, `anyOf` and lists of types are all flattened
//! into that list, so the matcher never follows a reference and a recursive
//! schema is just a node that points back at an earlier one.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use serde_json::{Map, Number, Value};

use crate::numbers::Bounds;
use crate::strings::{FORMATS, MAX_LENGTH, NO_MAX, Rule, Rules};

/// The largest schema text accepted.
pub(crate) const MAX_SCHEMA_BYTES: usize = 256 << 10;
/// Properties one object may declare, and values one `enum` may list.
pub(crate) const MAX_ITEMS: usize = 1000;
/// Schemas within one schema, and one inside another (references included):
/// compiling recurses, and a request must not overflow the stack.
const MAX_NODES: usize = 5_000;
const MAX_NESTING: usize = 64;

pub(crate) type NodeId = usize;
pub(crate) type KindId = usize;

#[derive(Debug)]
pub(crate) enum Kind {
    /// One of these exact texts (`true`, `null`, an `enum`'s values), sorted.
    Literal(Vec<Vec<u8>>),
    /// A JSON string, which keeps the rule if there is one.
    String(Option<Arc<Rule>>),
    /// Text as it is, ended by a newline that the next state reads (an XML
    /// call's parameter).
    Raw(Arc<Rule>),
    Number {
        integer: bool,
        bounds: Option<Arc<Bounds>>,
    },
    Object(Object),
    Array {
        items: NodeId,
        min: u32,
        max: u32,
    },
    /// Tool calls (see [`crate::calls`]): one of these, each by the text it
    /// opens with (sorted, none the start of another), and with `parallel`
    /// any number more.
    Calls {
        calls: Vec<(Vec<u8>, Then)>,
        parallel: bool,
    },
    /// An XML-style call's parameters and its end.
    Params {
        /// Sorted by tag.
        params: Vec<Param>,
        /// Which of them must be written, a bit each.
        required: Vec<u64>,
        /// Parameters of any name are taken too.
        open: bool,
    },
}

/// What follows a call's opening text.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Then {
    /// The arguments' JSON value, then this literal.
    Json {
        args: NodeId,
        close: KindId,
    },
    Xml {
        params: KindId,
    },
}

#[derive(Debug)]
pub(crate) struct Param {
    /// `<parameter=NAME>` and its newline.
    pub tag: Vec<u8>,
    /// The value's schema and the literal after it; `None`: free text.
    pub value: Option<(NodeId, KindId)>,
}

#[derive(Debug)]
pub(crate) struct Object {
    /// Declared properties: the key as JSON writes it (without quotes), the
    /// value's schema, and whether it is required.
    pub props: Vec<(Vec<u8>, NodeId, bool)>,
    /// The schema of keys not declared, if they are allowed.
    pub extra: Option<NodeId>,
}

/// The kinds of value one schema accepts.
pub(crate) type Node = Vec<KindId>;

/// A node before references and alternatives are flattened.
#[derive(Default)]
struct Raw {
    kinds: Vec<KindId>,
    also: Vec<NodeId>,
}

/// A compiled schema.
#[derive(Clone, Debug)]
pub struct Schema(Arc<Compiled>);

#[derive(Debug)]
pub(crate) struct Compiled {
    pub kinds: Vec<Kind>,
    pub nodes: Vec<Node>,
    pub root: NodeId,
    /// Which nodes can be completed at all.
    pub productive: Vec<bool>,
    /// Texts no string may contain, as the output parser would end there:
    /// the call's closing tag first. Empty outside tool calls.
    pub forbidden: &'static [&'static str],
}

impl Schema {
    pub(crate) fn compiled(&self) -> &Compiled {
        &self.0
    }

    /// Any JSON object: Ollama's `"json"` and OpenAI's `json_object`.
    pub fn json_object() -> Schema {
        Schema::new(&serde_json::json!({ "type": "object" })).expect("a valid schema")
    }

    /// Compile a schema from its JSON text.
    pub fn parse(text: &str) -> Result<Schema, String> {
        if text.len() > MAX_SCHEMA_BYTES {
            return Err(format!("the schema is over {} KiB", MAX_SCHEMA_BYTES >> 10));
        }
        let v = serde_json::from_str(text).map_err(|e| format!("the schema isn't JSON: {e}"))?;
        Schema::new(&v)
    }

    /// Compile a schema; an error names what is wrong or not supported.
    pub fn new(schema: &Value) -> Result<Schema, String> {
        Schema::with_rules(schema, &mut Rules::default())
    }

    /// [`Schema::new`], sharing what was compiled for other schemas of the
    /// same request, and its budget.
    pub(crate) fn with_rules(schema: &Value, rules: &mut Rules) -> Result<Schema, String> {
        if schema.to_string().len() > MAX_SCHEMA_BYTES {
            return Err(format!("the schema is over {} KiB", MAX_SCHEMA_BYTES >> 10));
        }
        let mut b = Builder::new(schema);
        b.rules = std::mem::take(rules);
        let root = b.node(schema, "#");
        *rules = std::mem::take(&mut b.rules);
        let root = root?;
        b.refs.entry("#".into()).or_insert(root);
        b.finish(root)
    }

    /// Whether every value the schema accepts is an object.
    pub(crate) fn only_objects(&self) -> bool {
        let c = self.compiled();
        c.nodes[c.root]
            .iter()
            .all(|&k| matches!(c.kinds[k], Kind::Object(_)))
    }
}

/// The kinds a node accepts, following `also` links (which may form loops).
fn flatten(raw: &[Raw], start: NodeId) -> Node {
    let mut seen = BTreeSet::from([start]);
    let mut todo = vec![start];
    let mut kinds = Vec::new();
    while let Some(n) = todo.pop() {
        kinds.extend_from_slice(&raw[n].kinds);
        todo.extend(raw[n].also.iter().copied().filter(|&m| seen.insert(m)));
    }
    kinds.sort_unstable();
    kinds.dedup();
    kinds
}

/// Whether a value of this kind can be completed, given which nodes can.
pub(crate) fn can_end(k: &Kind, productive: &[bool]) -> bool {
    match k {
        Kind::Object(o) => o.props.iter().all(|p| !p.2 || productive[p.1]),
        Kind::Array { items, min, .. } => *min == 0 || productive[*items],
        Kind::String(Some(r)) | Kind::Raw(r) => r.viable(0, 0),
        Kind::Number {
            bounds: Some(b), ..
        } => b.satisfiable(),
        _ => true,
    }
}

/// Which nodes have a finite value: without this, a required property that
/// recurses for ever would leave the model no way to finish.
fn productive(kinds: &[Kind], nodes: &[Node]) -> Vec<bool> {
    let mut ok = vec![false; nodes.len()];
    loop {
        let mut changed = false;
        for (i, node) in nodes.iter().enumerate() {
            if !ok[i] && node.iter().any(|&k| can_end(&kinds[k], &ok)) {
                ok[i] = true;
                changed = true;
            }
        }
        if !changed {
            return ok;
        }
    }
}

/// Keywords that only describe: they don't limit what is valid. (`format` is
/// one of them in JSON Schema 2020-12, but the values in [`FORMATS`] are
/// enforced, as the hosted APIs do.)
pub(crate) const ANNOTATIONS: &[&str] = &[
    "title",
    "description",
    "default",
    "examples",
    "format",
    "$schema",
    "$id",
    "$comment",
    "$defs",
    "definitions",
    "deprecated",
    "readOnly",
    "writeOnly",
    "discriminator",
];

const SHAPE: &[&str] = &[
    "type",
    "enum",
    "const",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "minItems",
    "maxItems",
    "pattern",
    "minLength",
    "maxLength",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
];

const STRING_KEYS: &[&str] = &["pattern", "minLength", "maxLength"];
const NUMBER_KEYS: &[&str] = &[
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
];

pub(crate) struct Builder<'a> {
    /// What `$ref`s are resolved in.
    pub(crate) root: &'a Value,
    kinds: Vec<Kind>,
    raw: Vec<Raw>,
    /// `$ref` targets already given a node.
    pub(crate) refs: HashMap<String, NodeId>,
    /// The node for "any JSON value".
    any: Option<NodeId>,
    nesting: usize,
    /// [`Compiled::forbidden`].
    pub(crate) forbidden: &'static [&'static str],
    /// The first text the grammar has to write as it is though it holds a
    /// call's closing tag: what it is, and the tag.
    pub(crate) uncarried: Option<(&'static str, &'static str)>,
    /// String rules compiled so far, and the budget for more.
    pub(crate) rules: Rules,
}

/// How far a [`Builder`] had got, to go back to.
pub(crate) struct Mark {
    kinds: usize,
    raw: usize,
    uncarried: Option<(&'static str, &'static str)>,
}

impl<'a> Builder<'a> {
    pub(crate) fn new(root: &'a Value) -> Builder<'a> {
        Builder {
            root,
            kinds: Vec::new(),
            raw: Vec::new(),
            refs: HashMap::new(),
            any: None,
            nesting: 0,
            forbidden: &[],
            uncarried: None,
            rules: Rules::default(),
        }
    }

    pub(crate) fn mark(&self) -> Mark {
        Mark {
            kinds: self.kinds.len(),
            raw: self.raw.len(),
            uncarried: self.uncarried,
        }
    }

    /// Note a `text` (a key, a value) the grammar must write as it is. A
    /// tool call's text can't hold its closing tags: the grammar would have
    /// no way on, or the output parser would end the call there.
    pub(crate) fn verbatim(&mut self, what: &'static str, text: &str) {
        let tag = self.forbidden.iter().find(|t| text.contains(**t));
        self.uncarried = self.uncarried.or(tag.map(|&t| (what, t)));
    }

    /// Forget what was built since `mark`, after a part failed to compile:
    /// its half-built nodes must not be found by a later `$ref`.
    pub(crate) fn rollback(&mut self, mark: Mark) {
        self.kinds.truncate(mark.kinds);
        self.raw.truncate(mark.raw);
        self.refs.retain(|_, n| *n < mark.raw);
        self.any = self.any.filter(|&n| n < mark.raw);
        self.uncarried = mark.uncarried;
    }

    /// The compiled schema whose values start at `root`.
    pub(crate) fn finish(mut self, root: NodeId) -> Result<Schema, String> {
        let nodes: Vec<Node> = (0..self.raw.len()).map(|i| flatten(&self.raw, i)).collect();
        let productive = productive(&self.kinds, &nodes);
        if !productive[root] {
            return Err("no JSON value can satisfy this schema".into());
        }
        // a required parameter no value can satisfy is free text instead,
        // or the call could not be finished
        for k in &mut self.kinds {
            if let Kind::Params {
                params, required, ..
            } = k
            {
                for (i, p) in params.iter_mut().enumerate() {
                    if required[i / 64] & (1 << (i % 64)) != 0 {
                        p.value = p.value.filter(|v| productive[v.0]);
                    }
                }
            }
        }
        Ok(Schema(Arc::new(Compiled {
            kinds: self.kinds,
            nodes,
            root,
            productive,
            forbidden: self.forbidden,
        })))
    }

    /// A node accepting one kind.
    pub(crate) fn single(&mut self, k: Kind) -> Result<NodeId, String> {
        let k = self.kind(k);
        self.node_of(k)
    }

    pub(crate) fn node_of(&mut self, k: KindId) -> Result<NodeId, String> {
        let n = self.reserve()?;
        self.raw[n].kinds.push(k);
        Ok(n)
    }

    fn reserve(&mut self) -> Result<NodeId, String> {
        if self.raw.len() >= MAX_NODES {
            return Err("the schema has too many parts".into());
        }
        self.raw.push(Raw::default());
        Ok(self.raw.len() - 1)
    }

    pub(crate) fn kind(&mut self, k: Kind) -> KindId {
        self.kinds.push(k);
        self.kinds.len() - 1
    }

    /// A node accepting any of these kinds.
    pub(crate) fn node_of_all(&mut self, kinds: Vec<KindId>) -> Result<NodeId, String> {
        let n = self.reserve()?;
        self.raw[n].kinds = kinds;
        Ok(n)
    }

    pub(crate) fn literal(&mut self, texts: Vec<String>) -> KindId {
        let mut t: Vec<Vec<u8>> = texts.into_iter().map(String::into_bytes).collect();
        t.sort();
        t.dedup();
        self.kind(Kind::Literal(t))
    }

    pub(crate) fn any(&mut self) -> Result<NodeId, String> {
        if let Some(n) = self.any {
            return Ok(n);
        }
        let n = self.reserve()?;
        self.any = Some(n);
        let kinds = vec![
            self.literal(vec!["null".into(), "true".into(), "false".into()]),
            self.kind(Kind::String(None)),
            self.kind(Kind::Number {
                integer: false,
                bounds: None,
            }),
            self.kind(Kind::Object(Object {
                props: Vec::new(),
                extra: Some(n),
            })),
            self.kind(Kind::Array {
                items: n,
                min: 0,
                max: u32::MAX,
            }),
        ];
        self.raw[n].kinds = kinds;
        Ok(n)
    }

    pub(crate) fn node(&mut self, schema: &'a Value, at: &str) -> Result<NodeId, String> {
        if self.nesting >= MAX_NESTING {
            return Err("the schema is nested too deeply".into());
        }
        self.nesting += 1;
        let n = self.shallow_node(schema, at);
        self.nesting -= 1;
        n
    }

    fn shallow_node(&mut self, schema: &'a Value, at: &str) -> Result<NodeId, String> {
        let s = match schema {
            Value::Bool(true) => return self.any(),
            // accepts nothing
            Value::Bool(false) => return self.reserve(),
            Value::Object(s) => s,
            _ => return Err(format!("{at}: a schema must be an object")),
        };
        let shaped = SHAPE.iter().any(|k| s.contains_key(*k)) || format_of(s).is_some();
        for k in s.keys() {
            let k = k.as_str();
            if !SHAPE.contains(&k)
                && !ANNOTATIONS.contains(&k)
                && !matches!(k, "$ref" | "anyOf" | "allOf")
                && !k.starts_with("x-")
            {
                return Err(format!("{at}: \"{k}\" isn't supported"));
            }
        }
        let links: Vec<&str> = ["$ref", "anyOf", "allOf"]
            .into_iter()
            .filter(|k| s.contains_key(*k))
            .collect();
        if links.len() > 1 || (links.len() == 1 && shaped) {
            return Err(format!(
                "{at}: \"{}\" beside other constraints isn't supported",
                links[0]
            ));
        }
        if let Some(r) = s.get("$ref") {
            let r = r
                .as_str()
                .ok_or_else(|| format!("{at}: $ref must be a string"))?;
            return self.reference(r);
        }
        let n = self.reserve()?;
        if let Some(list) = s.get("anyOf").or_else(|| s.get("allOf")) {
            let list = list
                .as_array()
                .filter(|l| !l.is_empty())
                .ok_or_else(|| format!("{at}: {} must be a non-empty array", links[0]))?;
            if links[0] == "allOf" && list.len() > 1 {
                return Err(format!(
                    "{at}: \"allOf\" with several schemas isn't supported"
                ));
            }
            for (i, v) in list.iter().enumerate() {
                let m = self.node(v, &format!("{at}/{}/{i}", links[0]))?;
                self.raw[n].also.push(m);
            }
            return Ok(n);
        }
        let types = types(s, at)?;
        if let Some(values) = enumerated(s, at)? {
            let rule = self.string_rule(s, at)?;
            let integer = types
                .as_ref()
                .is_some_and(|t| t.contains(&"integer") && !t.contains(&"number"));
            let bounds = bounds(s, integer, at)?;
            let texts = values
                .iter()
                .filter(|v| types.as_ref().is_none_or(|t| t.iter().any(|t| is(v, t))))
                .filter(|v| match v {
                    Value::String(v) => rule.as_ref().is_none_or(|r| r.matches(v)),
                    Value::Number(v) => bounds.as_ref().is_none_or(|b| b.contains(v)),
                    _ => true,
                })
                .map(|v| v.to_string())
                .collect::<Vec<_>>();
            for t in &texts {
                self.verbatim("an enum or const value", t);
            }
            if !texts.is_empty() {
                let k = self.literal(texts);
                self.raw[n].kinds.push(k);
            }
            return Ok(n);
        }
        let types = match types {
            Some(t) => t,
            None if ["properties", "required", "additionalProperties"]
                .iter()
                .any(|k| s.contains_key(*k)) =>
            {
                vec!["object"]
            }
            None if ["items", "minItems", "maxItems"]
                .iter()
                .any(|k| s.contains_key(*k)) =>
            {
                vec!["array"]
            }
            None if format_of(s).is_some() || STRING_KEYS.iter().any(|k| s.contains_key(*k)) => {
                vec!["string"]
            }
            None if NUMBER_KEYS.iter().any(|k| s.contains_key(*k)) => vec!["number"],
            None => {
                let any = self.any()?;
                self.raw[n].also.push(any);
                return Ok(n);
            }
        };
        for t in types {
            let k = match t {
                "null" => self.literal(vec!["null".into()]),
                "boolean" => self.literal(vec!["true".into(), "false".into()]),
                "string" => {
                    let rule = self.string_rule(s, at)?;
                    self.kind(Kind::String(rule))
                }
                "number" | "integer" => {
                    let integer = t == "integer";
                    let bounds = bounds(s, integer, at)?.map(Arc::new);
                    self.kind(Kind::Number { integer, bounds })
                }
                "object" => {
                    let o = self.object(s, at)?;
                    self.kind(Kind::Object(o))
                }
                _ => {
                    let items = match s.get("items") {
                        Some(i) => self.node(i, &format!("{at}/items"))?,
                        None => self.any()?,
                    };
                    let min = count(s, "minItems", at)?.unwrap_or(0);
                    let max = count(s, "maxItems", at)?.unwrap_or(u32::MAX);
                    if min > max {
                        return Err(format!("{at}: minItems is over maxItems"));
                    }
                    self.kind(Kind::Array { items, min, max })
                }
            };
            self.raw[n].kinds.push(k);
        }
        Ok(n)
    }

    /// What `pattern`, `format` and the length keywords ask of a string.
    pub(crate) fn string_rule(
        &mut self,
        s: &Map<String, Value>,
        at: &str,
    ) -> Result<Option<Arc<Rule>>, String> {
        let pattern = match s.get("pattern") {
            None => None,
            Some(p) => Some(
                p.as_str()
                    .ok_or_else(|| format!("{at}: pattern must be a string"))?,
            ),
        };
        let format = format_of(s);
        let length = |key: &str| {
            s.get(key)
                .map(|v| {
                    whole(v)
                        .and_then(|v| u32::try_from(v).ok())
                        .filter(|&v| v <= MAX_LENGTH)
                        .ok_or_else(|| {
                            format!("{at}: {key} must be a number from 0 to {MAX_LENGTH}")
                        })
                })
                .transpose()
        };
        let min = length("minLength")?.unwrap_or(0);
        let max = length("maxLength")?.unwrap_or(NO_MAX);
        if pattern.is_none() && format.is_none() && min == 0 && max == NO_MAX {
            return Ok(None);
        }
        if min > max {
            return Err(format!("{at}: minLength is over maxLength"));
        }
        self.rules
            .rule(pattern, format, min, max)
            .map(Some)
            .map_err(|e| format!("{at}: {e}"))
    }

    fn object(&mut self, s: &'a Map<String, Value>, at: &str) -> Result<Object, String> {
        let declared: Option<&'a Map<String, Value>> = match s.get("properties") {
            None => None,
            Some(p) => Some(
                p.as_object()
                    .ok_or_else(|| format!("{at}: properties must be an object"))?,
            ),
        };
        let required: Vec<&str> = match s.get("required") {
            None => Vec::new(),
            Some(r) => r
                .as_array()
                .and_then(|a| a.iter().map(Value::as_str).collect())
                .ok_or_else(|| format!("{at}: required must be a list of names"))?,
        };
        if declared.map_or(0, Map::len) > MAX_ITEMS || required.len() > MAX_ITEMS {
            return Err(format!("{at}: more than {MAX_ITEMS} properties"));
        }
        let extra = match s.get("additionalProperties") {
            None | Some(Value::Bool(true)) => Some(self.any()?),
            Some(Value::Bool(false)) => None,
            Some(v) => Some(self.node(v, &format!("{at}/additionalProperties"))?),
        };
        let wanted: HashSet<&str> = required.iter().copied().collect();
        let mut props = Vec::new();
        let mut keys = HashSet::new();
        for (name, v) in declared.into_iter().flatten() {
            let node = self.node(v, &format!("{at}/properties/{name}"))?;
            self.verbatim("a property name", name);
            keys.insert(key(name));
            props.push((key(name), node, wanted.contains(name.as_str())));
        }
        for name in required {
            if keys.insert(key(name)) {
                let node = extra.ok_or_else(|| {
                    format!("{at}: \"{name}\" is required but not allowed by the schema")
                })?;
                self.verbatim("a property name", name);
                props.push((key(name), node, true));
            }
        }
        Ok(Object { props, extra })
    }

    /// The node for a `$ref` within this document.
    fn reference(&mut self, r: &str) -> Result<NodeId, String> {
        if let Some(&n) = self.refs.get(r) {
            return Ok(n);
        }
        let target = r
            .strip_prefix('#')
            .and_then(|p| self.root.pointer(p))
            .ok_or_else(|| {
                format!("$ref \"{r}\" isn't supported: only references within the schema")
            })?;
        // a node of its own, known before its target is compiled, so a
        // recursive schema finds it
        let n = self.reserve()?;
        self.refs.insert(r.to_string(), n);
        let m = self.node(target, r)?;
        self.raw[n].also.push(m);
        Ok(n)
    }
}

/// A key as JSON writes it, without the quotes.
fn key(name: &str) -> Vec<u8> {
    let quoted = Value::from(name).to_string();
    quoted.as_bytes()[1..quoted.len() - 1].to_vec()
}

fn types<'a>(s: &'a Map<String, Value>, at: &str) -> Result<Option<Vec<&'a str>>, String> {
    let bad = || format!("{at}: bad \"type\"");
    let list: Vec<&str> = match s.get("type") {
        None => return Ok(None),
        Some(Value::String(t)) => vec![t],
        Some(Value::Array(a)) if !a.is_empty() => a
            .iter()
            .map(Value::as_str)
            .collect::<Option<_>>()
            .ok_or_else(bad)?,
        Some(_) => return Err(bad()),
    };
    const TYPES: &[&str] = &[
        "null", "boolean", "string", "number", "integer", "object", "array",
    ];
    if list.iter().all(|t| TYPES.contains(t)) {
        Ok(Some(list))
    } else {
        Err(bad())
    }
}

/// The values of `enum` or `const`: scalars only.
fn enumerated<'a>(s: &'a Map<String, Value>, at: &str) -> Result<Option<Vec<&'a Value>>, String> {
    let mut values: Vec<&Value> = match (s.get("enum"), s.get("const")) {
        (None, None) => return Ok(None),
        (Some(e), _) => e
            .as_array()
            .filter(|e| !e.is_empty() && e.len() <= MAX_ITEMS)
            .ok_or_else(|| format!("{at}: enum must list 1 to {MAX_ITEMS} values"))?
            .iter()
            .collect(),
        (None, Some(c)) => vec![c],
    };
    if let Some(c) = s.get("const") {
        values.retain(|v| *v == c);
    }
    if values.iter().any(|v| v.is_object() || v.is_array()) {
        return Err(format!(
            "{at}: enum and const of objects or arrays aren't supported"
        ));
    }
    Ok(Some(values))
}

fn is(v: &Value, t: &str) -> bool {
    match t {
        "null" => v.is_null(),
        "boolean" => v.is_boolean(),
        "string" => v.is_string(),
        "number" => v.is_number(),
        "integer" => v.is_i64() || v.is_u64(),
        _ => false,
    }
}

/// The schema's `format`, if it is one that is enforced.
pub(crate) fn format_of(s: &Map<String, Value>) -> Option<&'static str> {
    let f = s.get("format")?.as_str()?;
    FORMATS.iter().find(|&&k| k == f).copied()
}

/// A count, which JSON may write as `2` or `2.0`.
fn whole(v: &Value) -> Option<u64> {
    v.as_u64().or_else(|| {
        v.as_f64()
            .filter(|f| f.fract() == 0.0 && (0.0..1e18).contains(f))
            .map(|f| f as u64)
    })
}

/// What the numeric keywords ask of a number.
fn bounds(s: &Map<String, Value>, integer: bool, at: &str) -> Result<Option<Bounds>, String> {
    if !NUMBER_KEYS.iter().any(|k| s.contains_key(*k)) {
        return Ok(None);
    }
    let number = |key: &str| -> Result<Option<&Number>, String> {
        match s.get(key) {
            None => Ok(None),
            Some(Value::Number(n)) => Ok(Some(n)),
            Some(_) => Err(format!("{at}: {key} must be a number")),
        }
    };
    let lower: Vec<(&Number, bool)> = [("minimum", true), ("exclusiveMinimum", false)]
        .into_iter()
        .filter_map(|(k, inclusive)| number(k).map(|n| n.map(|n| (n, inclusive))).transpose())
        .collect::<Result<_, _>>()?;
    let upper: Vec<(&Number, bool)> = [("maximum", true), ("exclusiveMaximum", false)]
        .into_iter()
        .filter_map(|(k, inclusive)| number(k).map(|n| n.map(|n| (n, inclusive))).transpose())
        .collect::<Result<_, _>>()?;
    let multiple = match s.get("multipleOf") {
        None => None,
        Some(m) => Some(whole(m).filter(|&m| m > 0 && integer).ok_or_else(|| {
            format!("{at}: \"multipleOf\" is only supported as a positive integer, for integers")
        })?),
    };
    Ok(Some(Bounds::new(integer, &lower, &upper, multiple)))
}

fn count(s: &Map<String, Value>, key: &str, at: &str) -> Result<Option<u32>, String> {
    s.get(key)
        .map(|v| {
            v.as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .filter(|&v| v as usize <= MAX_ITEMS)
                .ok_or_else(|| format!("{at}: {key} must be a number from 0 to {MAX_ITEMS}"))
        })
        .transpose()
}
