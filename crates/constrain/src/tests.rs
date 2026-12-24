use std::sync::Arc;

use aie_backend::{Constraint, Token};
use serde_json::{Value, json};

use super::*;

fn matcher(s: &Value) -> Matcher {
    Matcher::new(Schema::new(s).unwrap())
}

/// Whether `text` is, as a whole, a value of `schema`.
fn accepts(schema: &Value, text: &str) -> bool {
    let mut m = matcher(schema);
    m.advance(text.as_bytes()) && m.complete()
}

fn check(schema: Value, good: &[&str], bad: &[&str]) {
    for g in good {
        assert!(accepts(&schema, g), "{schema} should take {g}");
    }
    for b in bad {
        assert!(!accepts(&schema, b), "{schema} should refuse {b}");
    }
}

#[test]
fn json_object_takes_any_object_and_nothing_else() {
    check(
        json!({ "type": "object" }),
        &[
            "{}",
            "{ \"a\": [1, -2.5e+3, true, false, null, {\"b\":\"c\"}] }",
            "{\"é\":\"日本 \\u00e9 \\ud83d\\ude00 \\n\",\"\":[]}",
        ],
        &[
            "[]",
            "1",
            "```json\n{}",
            "{\"a\":1,}",
            "{a:1}",
            "{\"a\" 1}",
            "{\"a\":01}",
            "{\"a\":+1}",
            "{\"a\":1.}",
            "{\"a\":\"\n\"}",
            "{\"a\":\"\\q\"}",
            "{\"a\":\"\\ud800\"}",
            "{\"a\":\"\\udc00\"}",
            "{\"a\":\"\\ud800\\u0041\"}",
            "{}{}",
            "{} ",
        ],
    );
}

#[test]
fn scalar_types() {
    check(
        json!({ "type": "string" }),
        &["\"\"", "\"a\\\"b\""],
        &["a", "1", "\"a", "null"],
    );
    check(
        json!({ "type": "integer" }),
        &["0", "-12", "100"],
        &["1.0", "1e3", "\"1\"", "-", "007"],
    );
    check(
        json!({ "type": "number" }),
        &["0", "-0.5", "1E-9"],
        &[".5", "1.e3", "NaN", "Infinity"],
    );
    check(
        json!({ "type": "boolean" }),
        &["true", "false"],
        &["tru", "1"],
    );
    check(json!({ "type": "null" }), &["null"], &["nul", "none"]);
    check(
        json!({ "type": ["string", "null"] }),
        &["null", "\"x\""],
        &["0"],
    );
}

#[test]
fn objects_keys_and_requirements() {
    let closed = json!({
        "type": "object",
        "properties": { "name": { "type": "string" }, "age": { "type": "integer" }, "nick": { "type": "string" } },
        "required": ["name", "age"],
        "additionalProperties": false
    });
    check(
        closed,
        &[
            r#"{"name":"a","age":1}"#,
            r#"{"age": 1, "name": "a", "nick": "b"}"#,
        ],
        &[
            "{}",
            r#"{"name":"a"}"#,
            r#"{"name":"a","age":"1"}"#,
            r#"{"name":"a","age":1,"x":2}"#,
            r#"{"name":"a","name":"b","age":1}"#,
            r#"{"nam":"a","age":1}"#,
        ],
    );
    let open = json!({
        "type": "object",
        "properties": { "a": { "type": "integer" } },
        "required": ["a"]
    });
    check(
        open,
        &[r#"{"a":1,"ab":"x","":null}"#],
        &[
            r#"{"a":"x"}"#,
            r#"{"a":1,"a":"x"}"#,
            r#"{"\u0061":"x","a":1}"#,
        ],
    );
    check(
        json!({ "type": "object", "additionalProperties": { "type": "boolean" } }),
        &[r#"{"x":true,"y":false}"#, "{}"],
        &[r#"{"x":1}"#],
    );
    check(
        json!({ "type": "object", "required": ["k"] }),
        &[r#"{"k":[1]}"#],
        &["{}"],
    );
    // names that need escaping, and more than 64 of them
    let many: serde_json::Map<String, Value> = (0..70)
        .map(|i| (format!("p{i}\""), json!({ "type": "null" })))
        .collect();
    let schema = json!({ "type": "object", "properties": many, "required": ["p69\""], "additionalProperties": false });
    check(
        schema,
        &[r#"{"p69\"":null,"p1\"":null}"#],
        &[r#"{"p1\"":null}"#, r#"{"p69\"":null,"p69\"":null}"#],
    );
}

#[test]
fn arrays() {
    check(
        json!({ "type": "array", "items": { "type": "integer" } }),
        &["[]", "[1]", "[ 1 , 10,100 ]"],
        &["[1,]", "[,1]", "[\"a\"]", "[1 2]"],
    );
    check(
        json!({ "type": "array", "items": { "type": "null" }, "minItems": 1, "maxItems": 2 }),
        &["[null]", "[null,null]"],
        &["[]", "[null,null,null]"],
    );
}

#[test]
fn enums_and_const() {
    check(
        json!({ "enum": ["red", "redder", "é", 1, 10, null] }),
        &["\"red\"", "\"redder\"", "\"é\"", "1", "10", "null"],
        &["\"re\"", "2", "100", "\"blue\""],
    );
    check(
        json!({ "type": "array", "items": { "enum": [1, 10, 2] } }),
        &["[1,10,2,1]"],
        &["[11]"],
    );
    check(
        json!({ "type": "string", "enum": ["a", 1] }),
        &["\"a\""],
        &["1"],
    );
    check(json!({ "const": "x" }), &["\"x\""], &["\"y\""]);
}

#[test]
fn nesting_refs_and_any_of() {
    // as Pydantic writes a nested, optional, recursive model
    let tree = json!({
        "$defs": {
            "Node": {
                "type": "object",
                "title": "Node",
                "properties": {
                    "v": { "type": "integer" },
                    "kids": { "type": "array", "items": { "$ref": "#/$defs/Node" } },
                    "next": { "anyOf": [{ "$ref": "#/$defs/Node" }, { "type": "null" }], "default": null }
                },
                "required": ["v"],
                "additionalProperties": false
            }
        },
        "$ref": "#/$defs/Node"
    });
    check(
        tree,
        &[
            r#"{"v":1}"#,
            r#"{"v":1,"kids":[{"v":2,"next":{"v":3,"next":null}}]}"#,
        ],
        &[r#"{"v":1,"kids":[{}]}"#, r#"{"next":null}"#],
    );
    // alternatives that only differ late
    let either = json!({ "anyOf": [
        { "type": "object", "properties": { "a": { "type": "integer" } }, "required": ["a"], "additionalProperties": false },
        { "type": "object", "properties": { "a": { "type": "integer" }, "b": { "type": "null" } }, "required": ["a", "b"], "additionalProperties": false }
    ] });
    check(
        either,
        &[r#"{"a":1}"#, r#"{"a":1,"b":null}"#],
        &[r#"{"b":null}"#],
    );
    check(
        json!({ "type": "object", "properties": { "self": { "$ref": "#" } }, "additionalProperties": false }),
        &[r#"{"self":{"self":{}}}"#],
        &[r#"{"self":1}"#],
    );
}

#[test]
fn whitespace_and_depth_are_bounded() {
    check(
        json!({ "type": "object" }),
        &[
            "{ \"a\": 1 , \"b\":[ 1, 2 ] }",
            "{\n  \"a\": {\n    \"b\": [\n      1\n    ]\n  }\n}",
            "{\n    \"a\": 1\n}",
        ],
        &[
            "{\"a\" :1}",
            "{\"a\"\n:1}",
            "{\"a\":  1}",
            "{\"a\":\n1}",
            "{\"a\": \n1}",
            "{\"a\":\t1}",
            "{\t}",
            "{\r\n}",
            "{  }",
            "{ \n}",
            "{\n\n}",
            "[1,  2]",
        ],
    );
    // after a newline, four spaces for each open container
    let mut m = matcher(&json!({ "type": "object" }));
    assert!(m.advance(b"{\n    ") && !m.advance(b" "));
    assert!(m.advance(b"\"a\": [\n        ") && !m.advance(b" "));
    assert!(m.advance(b"1\n      ,\n      2]}") && m.finished());
    // the frames of a tool call are no containers
    let tools = [Tool {
        name: "f",
        parameters: &Value::Null,
        strict: false,
    }];
    let mut m = Matcher::new(Schema::tool_calls(CallSyntax::Json, &tools, true).unwrap());
    assert!(m.advance(b"<tool_call>\n{\"name\": \"f\", \"arguments\": {\n    "));
    assert!(!m.advance(b" "));
    // a number always has room to end
    for text in ["1".repeat(39), "1".repeat(38) + "e"] {
        let mut m = matcher(&json!({ "type": "number" }));
        assert!(m.advance(text.as_bytes()));
        assert!(!m.advance(b".") && !m.advance(b"+"));
        assert!(m.advance(b"1") && m.complete());
    }

    let mut m = matcher(&json!({}));
    assert!(m.advance(&[b'['; 100]));
    assert!(!m.advance(b"["));
}

#[test]
fn a_top_level_number_may_end_or_go_on() {
    let mut m = matcher(&json!({ "type": "integer" }));
    assert!(m.advance(b"4") && m.complete() && !m.finished());
    assert!(m.advance(b"2") && m.complete());
}

#[test]
fn a_property_that_can_never_end_is_left_out() {
    let s = json!({
        "$defs": { "Loop": { "type": "object", "properties": { "l": { "$ref": "#/$defs/Loop" } }, "required": ["l"] } },
        "type": "object",
        "properties": { "x": { "$ref": "#/$defs/Loop" } },
        "additionalProperties": false
    });
    check(s.clone(), &["{}"], &[r#"{"x":{}}"#]);
    // nor is the endless object of an alternative that has another way
    let either =
        json!({ "$defs": s["$defs"], "anyOf": [{ "$ref": "#/$defs/Loop" }, { "type": "null" }] });
    check(either, &["null"], &["{"]);
}

#[test]
fn unsupported_or_impossible_schemas_are_refused() {
    for s in [
        json!(3),
        json!(false),
        json!({ "type": "strin" }),
        json!({ "type": "string", "pattern": "(?<!a)b" }),
        json!({ "type": "string", "maxLength": -1 }),
        json!({ "type": "integer", "minimum": "0" }),
        json!({ "oneOf": [{ "type": "string" }] }),
        json!({ "allOf": [{}, {}] }),
        json!({ "type": "object", "anyOf": [{}] }),
        json!({ "anyOf": [] }),
        json!({ "enum": [] }),
        json!({ "enum": [{ "a": 1 }] }),
        json!({ "type": "integer", "enum": ["a"] }),
        json!({ "$ref": "https://example.com/s.json" }),
        json!({ "$ref": "#/$defs/missing" }),
        json!({ "$ref": "#" }),
        json!({ "type": "array", "minItems": 2, "maxItems": 1 }),
        json!({ "type": "object", "required": ["a"], "additionalProperties": false }),
    ] {
        assert!(Schema::new(&s).is_err(), "{s}");
    }
    assert!(Schema::parse("{").is_err());
    // a long chain of references, which would recurse as deep
    let defs: serde_json::Map<String, Value> = (0..1000)
        .map(|i| {
            (
                format!("d{i}"),
                json!({ "$ref": format!("#/$defs/d{}", i + 1) }),
            )
        })
        .collect();
    assert!(Schema::new(&json!({ "$defs": defs, "$ref": "#/$defs/d0" })).is_err());
    // annotations are fine
    let s = json!({ "$schema": "x", "title": "t", "description": "d", "type": "string", "format": "date", "x-y": 1 });
    assert!(Schema::new(&s).is_ok());
}

/// Tokens: every byte, some longer pieces, then EOS, `<think>`, `</think>`,
/// `<tool_call>` and a control token.
fn pieces() -> Vec<Vec<u8>> {
    let mut p: Vec<Vec<u8>> = (0..=255).map(|b| vec![b]).collect();
    for s in [
        "{\"",
        "\":",
        "\",\"",
        "\"}",
        "name",
        "age",
        ": ",
        "}\n",
        "true",
        "null",
        "[{\"",
        "```",
        "```json\n",
        " {",
        "é",
        "}]",
        "\n\n",
        "</",
        "think>",
        ">\n{",
    ] {
        p.push(s.as_bytes().to_vec());
    }
    p
}
const EOS: &[u8] = b"<eos>";

fn vocab() -> (Arc<Vocab>, Vec<Vec<u8>>) {
    vocab_with(&["<tool_call>"])
}

fn vocab_with(tags: &[&str]) -> (Arc<Vocab>, Vec<Vec<u8>>) {
    let mut p = pieces();
    for s in ["<eos>", "<think>", "</think>"].iter().chain(tags) {
        p.push(s.as_bytes().to_vec());
    }
    let v = Vocab::new(
        p.len(),
        |t, _| p[t as usize].clone(),
        |t| p[t as usize] == EOS,
    );
    (Arc::new(v), p)
}

fn id(p: &[Vec<u8>], s: &str) -> Token {
    p.iter().position(|x| x == s.as_bytes()).unwrap() as Token
}

/// A small generator, for repeatable random choices.
fn next(seed: &mut u64) -> usize {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (*seed >> 16) as usize
}

#[test]
fn the_walk_over_the_vocabulary_agrees_with_asking_token_by_token() {
    let (v, p) = vocab();
    let schema = json!({
        "type": "object",
        "properties": { "name": { "type": "string" }, "age": { "anyOf": [{ "type": "integer" }, { "type": "null" }] },
                        "tags": { "type": "array", "items": { "enum": ["a", "é"] } } },
        "required": ["name"]
    });
    let mut seed = 99;
    for round in 0..40 {
        let start = Start::Answer {
            may_think: round % 2 == 0,
        };
        let mut c = TokenConstraint::new(
            v.clone(),
            Schema::new(&schema).unwrap(),
            start,
            round % 3 == 0,
        );
        for _ in 0..200 {
            if c.finished() || !c.active() {
                break;
            }
            let allowed = c.allowed();
            let one_by_one: Vec<Token> = (0..p.len() as Token).filter(|&t| c.allows(t)).collect();
            assert_eq!(allowed, one_by_one);
            assert!(!allowed.is_empty(), "no way on");
            c.accept(allowed[next(&mut seed) % allowed.len()]);
        }
    }
}

#[test]
fn reasoning_is_free_until_it_closes() {
    let (v, p) = vocab();
    for closing in [&["</think>"][..], &["</", "think>"]] {
        let mut c = TokenConstraint::new(v.clone(), Schema::json_object(), Start::Reasoning, false);
        assert!(!c.active() && c.allows(id(&p, "```")) && !c.allows(id(&p, "<eos>")));
        c.accept(id(&p, "```"));
        for t in closing {
            assert!(!c.active());
            c.accept(id(&p, t));
        }
        assert!(c.active() && !c.finished());
        assert!(!c.allows(id(&p, "```")) && !c.allows(id(&p, "<think>")));
        assert!(c.allows(id(&p, "{")) && !c.allows(id(&p, "<eos>")));
        c.accept(id(&p, "{"));
        c.accept(id(&p, "}"));
        assert!(c.finished() && c.allows(id(&p, "<eos>")));
    }
}

#[test]
fn think_and_tool_calls_only_open_the_answer() {
    let (v, p) = vocab();
    let new = |may_think, tools| {
        TokenConstraint::new(
            v.clone(),
            Schema::json_object(),
            Start::Answer { may_think },
            tools,
        )
    };
    let mut c = new(false, false);
    assert!(!c.allows(id(&p, "<think>")) && !c.allows(id(&p, "<tool_call>")));
    let mut c = new(true, true);
    assert!(!c.allows(id(&p, "\n\n")));
    assert!(c.allows(id(&p, "<think>")) && c.allows(id(&p, "<tool_call>")));
    c.accept(id(&p, "{"));
    assert!(!c.allows(id(&p, "<think>")) && !c.allows(id(&p, "<tool_call>")));
    let mut c = new(true, true);
    c.accept(id(&p, "<think>"));
    assert!(!c.active());
    c.accept(id(&p, "</think>"));
    assert!(c.active());
    c.accept(id(&p, "<tool_call>"));
    assert!(!c.active() && !c.finished() && c.allows(id(&p, "```")));
}

fn weather() -> Value {
    json!({ "type": "object", "properties": { "city": { "type": "string" },
        "days": { "type": "integer" }, "unit": { "enum": ["c", "cf"] } },
        "required": ["city"], "additionalProperties": false })
}

fn calls(syntax: CallSyntax, parallel: bool) -> Matcher {
    let (w, t) = (weather(), Value::Null);
    let tools = [
        Tool {
            name: "get_weather",
            parameters: &w,
            strict: false,
        },
        Tool {
            name: "get_time",
            parameters: &t,
            strict: false,
        },
    ];
    Matcher::new(Schema::tool_calls(syntax, &tools, parallel).unwrap())
}

/// Whether the matcher takes `text`, and ends whole.
fn whole(m: &Matcher, text: &str) -> bool {
    let mut m = m.clone();
    m.advance(text.as_bytes()) && m.complete()
}

#[test]
fn forced_json_calls() {
    let one = calls(CallSyntax::Json, false);
    let call = |name: &str, args: &str| {
        format!("<tool_call>\n{{\"name\": \"{name}\", \"arguments\": {args}}}\n</tool_call>")
    };
    let good = call("get_weather", r#"{"city": "Paris", "days": 2}"#);
    assert!(whole(&one, &good));
    assert!(whole(&one, &call("get_time", r#"{"any": [1]}"#)));
    let mut m = one.clone();
    assert!(m.advance(good.as_bytes()) && m.finished());
    for bad in [
        "Hi".to_string(),
        " <tool_call>".to_string(),
        call("rm", "{}"),
        call("get_weather", "{}"),
        call("get_weather", r#" {"city": "P"}"#),
        call("get_weather", r#"{"city": 1}"#),
        call("get_time", "[1]"),
        format!("{good}\n{good}"),
    ] {
        assert!(!whole(&one, &bad), "{bad}");
    }
    let many = calls(CallSyntax::Json, true);
    let mut m = many.clone();
    assert!(m.advance(good.as_bytes()) && m.complete() && !m.finished());
    assert!(whole(&many, &format!("{good}\n{good}{good}")));
    assert!(!whole(&many, &format!("{good}ok")));
    assert!(!whole(&many, &format!("{good}\n\n{good}")));
}

#[test]
fn forced_xml_calls() {
    let one = calls(CallSyntax::Xml, false);
    let call = |name: &str, params: &str| {
        format!("<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>")
    };
    let p = |k: &str, v: &str| format!("<parameter={k}>\n{v}\n</parameter>\n");
    let city = p("city", "São <b>\nPaulo </par");
    assert!(whole(&one, &call("get_weather", &city)));
    let all = format!("{}{}{city}", p("unit", "cf"), p("days", "3"));
    assert!(whole(&one, &call("get_weather", &all)));
    assert!(whole(&one, &call("get_weather", &(p("unit", "c") + &city))));
    // no schema: no parameters, or any
    assert!(whole(&one, &call("get_time", "")));
    assert!(whole(
        &one,
        &call("get_time", &(p("zone", "x") + &p("a.b", "")))
    ));
    for bad in [
        call("rm", ""),
        call("get_weather", ""),
        call("get_weather", &(city.clone() + &city)),
        call("get_weather", &(city.clone() + &p("other", "1"))),
        call("get_weather", &(city.clone() + &p("days", "three"))),
        call("get_weather", &(city.clone() + &p("unit", "k"))),
        call("get_time", "<parameter=>\nx\n</parameter>\n"),
    ] {
        assert!(!whole(&one, &bad), "{bad}");
    }
}

#[test]
fn a_forced_call_starts_the_answer_after_any_reasoning() {
    let (v, p) = vocab_with(&["<tool_call>", "</tool_call>"]);
    let tools = [Tool {
        name: "name",
        parameters: &Value::Null,
        strict: false,
    }];
    let grammar = Schema::tool_calls(CallSyntax::Json, &tools, true).unwrap();
    let mut seed = 5;
    for round in 0..30 {
        let start = if round % 2 == 0 {
            Start::Reasoning
        } else {
            Start::Answer { may_think: false }
        };
        let mut c = TokenConstraint::tool_calls(v.clone(), grammar.clone(), start);
        if start == Start::Reasoning {
            assert!(!c.active() && !c.allows(id(&p, "<eos>")));
            c.accept(id(&p, "</think>"));
        }
        assert!(c.active() && !c.allows(id(&p, "<eos>")) && !c.allows(id(&p, "a")));
        assert!(c.allows(id(&p, "<tool_call>")) && c.allows(id(&p, "<")));
        for _ in 0..300 {
            if c.finished() {
                break;
            }
            let allowed = c.allowed();
            let one_by_one: Vec<Token> = (0..p.len() as Token).filter(|&t| c.allows(t)).collect();
            assert_eq!(allowed, one_by_one);
            assert!(!allowed.is_empty(), "no way on");
            // the tag at once, to get into the arguments
            let t = [id(&p, "<tool_call>"), id(&p, "</tool_call>")]
                .into_iter()
                .find(|t| allowed.contains(t))
                .unwrap_or_else(|| allowed[next(&mut seed) % allowed.len()]);
            c.accept(t);
        }
    }
}

#[test]
fn no_space_before_the_value_and_little_inside() {
    let m = Matcher::new(Schema::json_object());
    for bad in [
        " {}",
        "\n{}",
        "  \n\t\t{}",
        "{\n\n}",
        "{  }",
        "{ \n\n\"a\": 1}",
        "{\"a\":  1}",
    ] {
        assert!(!whole(&m, bad), "{bad:?}");
    }
    for good in [
        "{ }",
        "{\n}",
        "{\n    \"a\": [\n        1, 2\n    ]\n}",
        "{\"a\": 1 }",
    ] {
        assert!(whole(&m, good), "{good:?}");
    }
}

#[test]
fn huge_tool_schemas_are_refused_or_built_quickly() {
    let build = |tools: &[Tool<'_>]| {
        [CallSyntax::Json, CallSyntax::Xml].map(|s| Schema::tool_calls(s, tools, true))
    };
    fn tool(parameters: &Value) -> Tool<'_> {
        Tool {
            name: "f",
            parameters,
            strict: false,
        }
    }
    let names: Vec<String> = (0..50_000).map(|i| format!("p{i}")).collect();
    for over in [
        json!({ "required": names }),
        json!({ "properties": names.iter().take(1001).map(|n| (n.clone(), json!({}))).collect::<serde_json::Map<_, _>>() }),
        json!({ "description": "x".repeat(300 << 10) }),
    ] {
        assert!(build(&[tool(&over)]).iter().all(Result::is_err));
    }
    let many = vec![tool(&Value::Null); MAX_TOOLS + 1];
    assert!(build(&many).iter().all(Result::is_err));

    // within the limits, and at its worst: every parameter points at one big
    // definition that fails to compile only at its end
    let props: serde_json::Map<String, Value> = (0..1000)
        .map(|i| {
            (
                format!("p{i}"),
                json!({ "type": "object", "properties": { "v": { "$ref": "#/$defs/d" } } }),
            )
        })
        .collect();
    let big: serde_json::Map<String, Value> = (0..900)
        .map(|i| (format!("k{i}"), json!({ "enum": ["v".repeat(100)] })))
        .chain([("zz".to_string(), json!({ "not": {} }))])
        .collect();
    let bad = json!({ "$defs": { "d": { "type": "object", "properties": big } },
                      "properties": props, "required": names[..1000] });
    let started = std::time::Instant::now();
    assert!(build(&[tool(&bad)]).iter().all(Result::is_ok));
    assert!(started.elapsed().as_secs() < 30, "{:?}", started.elapsed());
}

#[test]
fn a_part_that_fails_to_compile_leaves_nothing_behind() {
    let p = json!({ "$defs": { "d": { "type": "object", "properties": { "a": { "$ref": "#/$defs/no" } } } },
                    "properties": { "x": { "type": "object", "properties": { "v": { "$ref": "#/$defs/d" } } },
                                    "y": { "type": "object", "properties": { "v": { "$ref": "#/$defs/d" } } },
                                    "n": { "type": "integer" } } });
    let tools = [Tool {
        name: "f",
        parameters: &p,
        strict: false,
    }];
    let m = Matcher::new(Schema::tool_calls(CallSyntax::Xml, &tools, false).unwrap());
    let call = |k: &str, v: &str| {
        format!(
            "<tool_call>\n<function=f>\n<parameter={k}>\n{v}\n</parameter>\n</function>\n</tool_call>"
        )
    };
    assert!(whole(&m, &call("x", "free")) && whole(&m, &call("y", "free")));
    assert!(whole(&m, &call("n", "3")) && !whole(&m, &call("n", "free")));
}

#[test]
fn a_forced_call_cannot_close_itself_inside_an_argument() {
    let p = json!({ "properties": { "text": { "type": "string" }, "o": { "type": "object" } } });
    let tools = [Tool {
        name: "f",
        parameters: &p,
        strict: false,
    }];
    let new = |s| Matcher::new(Schema::tool_calls(s, &tools, false).unwrap());

    let json = new(CallSyntax::Json);
    let call = |args: &str| {
        format!("<tool_call>\n{{\"name\": \"f\", \"arguments\": {args}}}\n</tool_call>")
    };
    for good in [
        r#"{"text": "</tool_cal> <\/tool_call> </parameter>"}"#,
        r#"{"o": {"</tool_cal": 1}}"#,
    ] {
        assert!(whole(&json, &call(good)), "{good}");
    }
    for bad in [
        r#"{"text": "a</tool_call>b"}"#,
        r#"{"text": "<</tool_call>"}"#,
        r#"{"o": {"</tool_call>": 1}}"#,
        r#"{"o": {"a": ["</tool_call>"]}}"#,
    ] {
        assert!(!whole(&json, &call(bad)), "{bad}");
    }

    let xml = new(CallSyntax::Xml);
    let call = |k: &str, v: &str| {
        format!(
            "<tool_call>\n<function=f>\n<parameter={k}>\n{v}\n</parameter>\n</function>\n</tool_call>"
        )
    };
    assert!(whole(&xml, &call("text", "</tool_cal> </function>")));
    assert!(!whole(&xml, &call("text", "a</tool_call>b")));
    assert!(whole(&xml, &call("o", r#"{"a": "</tool_cal"}"#)));
    assert!(!whole(&xml, &call("o", r#"{"a": "</tool_call>"}"#)));
    assert!(!whole(&xml, &call("o", r#"{"a": "</parameter>"}"#)));

    // and a token that brings the whole tag, or its last byte, is masked
    let (v, p) = vocab_with(&["</tool_cal", ">", "x</tool_call>y"]);
    let mut c = TokenConstraint::tool_calls(
        v,
        Schema::tool_calls(CallSyntax::Json, &tools, false).unwrap(),
        Start::Answer { may_think: false },
    );
    for byte in "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"text\": \"".bytes() {
        c.accept(Token::from(byte));
    }
    let tag = id(&p, "x</tool_call>y");
    assert!(!c.allowed().contains(&tag) && !c.allows(tag));
    c.accept(id(&p, "</tool_cal"));
    let last = Token::from(b'l');
    c.accept(last);
    for t in [id(&p, ">"), Token::from(b'>')] {
        assert!(!c.allowed().contains(&t) && !c.allows(t));
    }
    assert!(c.allowed().contains(&Token::from(b' ')));
}

#[test]
fn a_tool_that_must_write_a_closing_tag_is_refused() {
    let null = Value::Null;
    let error = |syntax, name: &str, parameters: &Value, strict| {
        let tools = [Tool {
            name,
            parameters,
            strict,
        }];
        Schema::tool_calls(syntax, &tools, false).err()
    };
    let object = |p: Value| json!({ "type": "object", "properties": p });
    let both = [CallSyntax::Json, CallSyntax::Xml];
    for strict in [false, true] {
        for syntax in both {
            let refused = |name: &str, parameters: &Value, what: &str| {
                let e = error(syntax, name, parameters, strict).expect("refused");
                let want = format!("{what} contains </tool_call>, which");
                assert!(e.contains(&want), "{syntax:?}: {e}");
            };
            refused("a</tool_call>", &null, "the name");
            let key = if syntax == CallSyntax::Xml {
                "a parameter name"
            } else {
                "a property name"
            };
            let p = object(json!({ "</tool_call>": { "type": "string" } }));
            refused("f", &p, key);
            let p = json!({ "type": "object", "required": ["</tool_call>"] });
            refused("f", &p, key);
            for p in [
                json!({ "const": "x</tool_call>" }),
                json!({ "type": "string", "enum": ["ok", "</tool_call>"] }),
                json!({ "type": "array", "items": { "const": "</tool_call>" } }),
            ] {
                refused("f", &object(json!({ "a": p })), "an enum or const value");
            }
        }
        // the XML style's own tags, which JSON calls can hold
        let p = object(json!({ "a": { "const": "</parameter>" } }));
        let e = error(CallSyntax::Xml, "f", &p, strict).expect("refused");
        assert!(
            e.starts_with("tool \"f\": ") && e.contains("</parameter>"),
            "{e}"
        );
        assert_eq!(error(CallSyntax::Json, "f", &p, strict), None);
        let p = object(json!({ "</function>": { "type": "string" } }));
        assert!(error(CallSyntax::Xml, "f", &p, strict).is_some());
        assert!(error(CallSyntax::Xml, "</function>", &null, strict).is_some());
        // as a value it ends nothing
        let p = object(json!({ "a": { "const": "</function>" } }));
        assert_eq!(error(CallSyntax::Xml, "f", &p, strict), None);
    }
    // arguments left free need not write any of it
    let p = json!({ "type": "object", "not": {}, "properties": { "</tool_call>": {} } });
    assert_eq!(error(CallSyntax::Json, "f", &p, false), None);
    // and a schema for an answer has no tags to keep clear of
    assert!(Schema::new(&json!({ "const": "</tool_call>" })).is_ok());
}
