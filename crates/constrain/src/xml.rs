//! How an XML-style call's parameter is written and read: as its text, or as
//! JSON. The grammar ([`crate::calls`]) and the output parser both ask here,
//! so what is held is what is read.

use serde_json::{Map, Value};

use crate::schema::format_of;

/// How deep `$ref`, `anyOf` and `allOf` are followed.
const MAX_LINKS: usize = 8;
/// Alternatives looked at, however they refer to one another.
const MAX_LEAVES: usize = 64;

/// How a parameter's value is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XmlValue {
    /// The text is the string.
    Text,
    /// The text `null` is JSON null, any other the string.
    NullableText,
    /// The text is JSON.
    Json,
}

pub(crate) enum Shape<'a> {
    Json,
    /// A string (or `null`), by any of the schemas in `strings`; none of
    /// them: any string.
    Text {
        nullable: bool,
        strings: Vec<&'a Map<String, Value>>,
    },
    /// Strings and other things: the text can't say which was meant.
    Mixed,
}

#[derive(Default)]
struct Found<'a> {
    strings: Vec<&'a Map<String, Value>>,
    null: bool,
    other: bool,
    any: bool,
    seen: usize,
}

fn look<'a>(root: &'a Value, p: &'a Value, depth: usize, found: &mut Found<'a>) {
    found.seen += 1;
    let Some(s) = p
        .as_object()
        .filter(|_| depth < MAX_LINKS && found.seen <= MAX_LEAVES)
    else {
        found.any |= *p != Value::Bool(false);
        return;
    };
    if let Some(r) = s.get("$ref").and_then(Value::as_str) {
        match r.strip_prefix('#').and_then(|r| root.pointer(r)) {
            Some(target) => look(root, target, depth + 1, found),
            None => found.any = true,
        }
        return;
    }
    if let Some(list) = ["anyOf", "allOf"]
        .iter()
        .find_map(|k| s.get(*k).and_then(Value::as_array))
    {
        for v in list {
            look(root, v, depth + 1, found);
        }
        return;
    }
    let declared: Vec<&str> = match s.get("type") {
        Some(Value::String(t)) => vec![t],
        Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    };
    let listed: Option<Vec<&Value>> = match (s.get("enum"), s.get("const")) {
        (_, Some(c)) => Some(vec![c]),
        (Some(e), None) => e.as_array().map(|e| e.iter().collect()),
        (None, None) => None,
    };
    let has = |keys: &[&str]| keys.iter().any(|k| s.contains_key(*k));
    let (string, null, other) = if let Some(values) = listed {
        let allowed = |t: &str| declared.is_empty() || declared.contains(&t);
        (
            allowed("string") && values.iter().any(|v| v.is_string()),
            (declared.is_empty() || declared.contains(&"null"))
                && values.iter().any(|v| v.is_null()),
            values.iter().any(|v| !v.is_string() && !v.is_null()),
        )
    } else if !declared.is_empty() {
        (
            declared.contains(&"string"),
            declared.contains(&"null"),
            declared.iter().any(|t| !matches!(*t, "string" | "null")),
        )
    } else if format_of(s).is_some() || has(&["pattern", "minLength", "maxLength"]) {
        (true, false, false)
    } else if has(&[
        "properties",
        "required",
        "additionalProperties",
        "items",
        "minItems",
        "maxItems",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
    ]) {
        (false, false, true)
    } else {
        found.any = true;
        return;
    };
    if string {
        found.strings.push(s);
    }
    found.null |= null;
    found.other |= other;
}

/// The shape of the parameter schema `p`, a part of `root`.
pub(crate) fn shape<'a>(root: &'a Value, p: &'a Value) -> Shape<'a> {
    let mut found = Found::default();
    look(root, p, 0, &mut found);
    let string = !found.strings.is_empty();
    if found.any {
        Shape::Text {
            nullable: false,
            strings: Vec::new(),
        }
    } else if string && found.other {
        Shape::Mixed
    } else if string {
        Shape::Text {
            nullable: found.null,
            strings: found.strings,
        }
    } else if found.null || found.other {
        Shape::Json
    } else {
        Shape::Text {
            nullable: false,
            strings: Vec::new(),
        }
    }
}

/// How the parameter `name` of a tool with these `parameters` is read.
pub fn xml_value(parameters: &Value, name: &str) -> XmlValue {
    let Some(p) = parameters["properties"].get(name) else {
        return XmlValue::Text;
    };
    match shape(parameters, p) {
        Shape::Json => XmlValue::Json,
        Shape::Text { nullable: true, .. } => XmlValue::NullableText,
        Shape::Text { .. } | Shape::Mixed => XmlValue::Text,
    }
}
