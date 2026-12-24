//! Whether a tool marked `strict` can be held to its schema.

use serde_json::Value;

use crate::strings::Rules;
use crate::xml::{Shape, shape};
use crate::{CallSyntax, Schema};

/// Whether a call's arguments can be held to all of `parameters`. With no
/// syntax given, whether they can in any: what can be said before the
/// model's template is known.
pub fn check_strict(parameters: &Value, syntax: Option<CallSyntax>) -> Result<(), String> {
    check_one(parameters, syntax, &mut Rules::default())
}

/// [`check_strict`] for each of a request's strict tools (name and
/// parameters), within one budget for compiling them.
pub fn check_strict_tools<'a>(
    tools: impl IntoIterator<Item = (&'a str, &'a Value)>,
    syntax: Option<CallSyntax>,
) -> Result<(), String> {
    let mut rules = Rules::default();
    tools.into_iter().try_for_each(|(name, parameters)| {
        check_one(parameters, syntax, &mut rules)
            .map_err(|e| format!("strict tool {name:?} can't be enforced: {e}"))
    })
}

pub(crate) fn check_one(
    parameters: &Value,
    syntax: Option<CallSyntax>,
    rules: &mut Rules,
) -> Result<(), String> {
    if parameters.is_null() {
        return Ok(());
    }
    let schema = Schema::with_rules(parameters, rules)?;
    if !schema.only_objects() {
        return Err("the parameters must be an object".into());
    }
    if syntax == Some(CallSyntax::Xml) {
        check_xml(parameters)?;
    }
    Ok(())
}

/// An XML-style call's parameters are written as they are, outside JSON, so
/// each must be one the output parser can tell how to read.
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
        if matches!(shape(parameters, p), Shape::Mixed) {
            return Err(format!(
                "parameter {name:?}: with this model's call syntax a string can't share a \
                 parameter with anything but null"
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
            json!({ "type": ["string", "null"] }),
            json!({ "anyOf": [{ "type": "string" }, { "type": "null" }] }),
            json!({ "const": "x" }),
            json!({ "type": "string", "pattern": "a+" }),
            json!({ "type": "string", "format": "email" }),
            json!({ "type": "integer", "minimum": 1 }),
            json!({ "type": "string", "format": "int32" }),
        ] {
            assert_eq!(both(&object(p.clone())), (true, true), "{p}");
        }
        for p in [
            json!({ "type": ["string", "integer"] }),
            json!({ "anyOf": [{ "type": "string" }, { "type": "object" }] }),
        ] {
            assert_eq!(both(&object(p.clone())), (true, false), "{p}");
        }
        for p in [
            json!({ "oneOf": [{ "type": "string" }] }),
            json!({ "type": "string", "pattern": "(?=a)" }),
            json!({ "type": "number", "multipleOf": 2 }),
        ] {
            assert_eq!(both(&object(p.clone())), (false, false), "{p}");
        }
        assert!(check_strict(&Value::Null, None).is_ok());
        assert!(check_strict(&json!({ "type": "string" }), None).is_err());
        let e = check_strict_tools([("f", &json!({ "type": "string" }))], None).unwrap_err();
        assert!(e.contains("strict tool \"f\""), "{e}");
    }
}
