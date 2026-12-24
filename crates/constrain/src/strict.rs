//! What a request may ask to have enforced, and whether it can be: tools
//! marked `strict`, and `format`.

use serde_json::Value;

use crate::schema::ANNOTATIONS;
use crate::{CallSyntax, Schema};

/// The `format`s the hosted APIs hold an answer to. Nothing here does, so a
/// schema to be enforced that asks for one is refused. Others (`int32`,
/// `double`, ...) are annotations, as JSON Schema has them.
const FORMATS: &[&str] = &[
    "date-time",
    "date",
    "time",
    "duration",
    "email",
    "hostname",
    "uri",
    "ipv4",
    "ipv6",
    "uuid",
];

/// The first of [`FORMATS`] that `schema` asks for, if any.
pub fn unenforced_format(schema: &Value) -> Option<&str> {
    if let Some(f) = schema["format"].as_str()
        && FORMATS.contains(&f)
    {
        return Some(f);
    }
    // only where a schema can be, so that a property named "format" isn't one
    let maps = ["properties", "$defs", "definitions"]
        .into_iter()
        .filter_map(|k| schema[k].as_object())
        .flat_map(|m| m.values());
    let lists = ["anyOf", "allOf"]
        .into_iter()
        .filter_map(|k| schema[k].as_array())
        .flatten();
    let single = ["items", "additionalProperties"]
        .into_iter()
        .map(|k| &schema[k])
        .filter(|s| s.is_object());
    maps.chain(lists).chain(single).find_map(unenforced_format)
}

/// Whether a forced call's arguments can be held to all of `parameters`.
/// With no syntax given, whether they can in any: what can be said before
/// the model's template is known.
pub fn check_strict(parameters: &Value, syntax: Option<CallSyntax>) -> Result<(), String> {
    if parameters.is_null() {
        return Ok(());
    }
    let schema = Schema::new(parameters)?;
    if !schema.only_objects() {
        return Err("the parameters must be an object".into());
    }
    if let Some(f) = unenforced_format(parameters) {
        return Err(format!("format {f:?} isn't enforced"));
    }
    if syntax == Some(CallSyntax::Xml) {
        check_xml(parameters)?;
    }
    Ok(())
}

/// An XML-style call's parameters are written as they are, outside JSON: a
/// string one is free text unless it is an `enum` of strings.
fn check_xml(parameters: &Value) -> Result<(), String> {
    if ["$ref", "anyOf", "allOf"]
        .iter()
        .any(|k| parameters.get(k).is_some())
    {
        return Err("this model's call syntax needs the parameters listed in `properties`".into());
    }
    let Some(properties) = parameters["properties"].as_object() else {
        return if parameters["additionalProperties"].is_object() {
            Err("this model's call syntax can't hold undeclared parameters to a schema".into())
        } else {
            Ok(())
        };
    };
    for (name, p) in properties {
        let held = match p {
            Value::Bool(b) => *b,
            _ => match p["type"].as_str() {
                // held to JSON, all of it
                Some(t) if t != "string" => true,
                kind => p.as_object().is_some_and(|p| {
                    p.iter().all(|(k, v)| match k.as_str() {
                        "type" => kind.is_some(),
                        "enum" => v.as_array().is_some_and(|e| {
                            !e.is_empty()
                                && e.iter().all(|v| v.as_str().is_some_and(|s| !s.is_empty()))
                        }),
                        k => ANNOTATIONS.contains(&k) || k.starts_with("x-"),
                    })
                }),
            },
        };
        if !held {
            return Err(format!(
                "parameter {name:?}: with this model's call syntax only a plain string, a string \
                 enum, or a single other `type` can be enforced"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn formats_that_would_go_unenforced() {
        for s in [
            json!({ "type": "string", "format": "email" }),
            json!({ "type": "object", "properties": { "at": { "type": "string", "format": "date-time" } } }),
            json!({ "type": "array", "items": { "format": "uuid" } }),
            json!({ "anyOf": [{ "format": "uri" }] }),
            json!({ "$defs": { "a": { "format": "ipv4" } } }),
        ] {
            assert!(unenforced_format(&s).is_some(), "{s}");
        }
        for s in [
            json!({ "type": "integer", "format": "int32" }),
            json!({ "type": "object", "properties": { "format": { "type": "string" } } }),
            json!({ "type": "object", "default": { "format": "email" } }),
        ] {
            assert_eq!(unenforced_format(&s), None, "{s}");
        }
    }

    #[test]
    fn strict_is_what_can_be_enforced() {
        let object = |p: Value| json!({ "type": "object", "properties": { "a": p }, "required": ["a"], "additionalProperties": false });
        let both = |s: &Value| {
            (
                check_strict(s, Some(CallSyntax::Json)).is_ok(),
                check_strict(s, Some(CallSyntax::Xml)).is_ok(),
            )
        };
        for p in [
            json!({ "type": "string", "description": "d" }),
            json!({ "type": "string", "enum": ["x", "y"] }),
            json!({ "type": "integer" }),
            json!({ "type": "array", "items": { "type": "string", "enum": ["x"] } }),
        ] {
            assert_eq!(both(&object(p.clone())), (true, true), "{p}");
        }
        for p in [
            json!({ "type": ["string", "null"] }),
            json!({ "anyOf": [{ "type": "string" }, { "type": "null" }] }),
            json!({ "const": "x" }),
        ] {
            assert_eq!(both(&object(p.clone())), (true, false), "{p}");
        }
        for p in [
            json!({ "type": "string", "pattern": "a+" }),
            json!({ "type": "integer", "minimum": 1 }),
            json!({ "type": "string", "format": "email" }),
        ] {
            assert_eq!(both(&object(p.clone())), (false, false), "{p}");
        }
        assert!(check_strict(&Value::Null, None).is_ok());
        assert!(check_strict(&json!({ "type": "string" }), None).is_err());
    }
}
