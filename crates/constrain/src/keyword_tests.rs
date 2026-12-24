//! `pattern`, `format`, lengths, numeric bounds, and `strict` calls the model
//! chooses to make.

use std::sync::Arc;

use aie_backend::{Constraint, Token};
use serde_json::{Value, json};

use super::*;

fn accepts(schema: &Value, text: &str) -> bool {
    let mut m = Matcher::new(Schema::new(schema).unwrap());
    m.advance(text.as_bytes()) && m.complete()
}

/// Whether a JSON string of `text` is taken.
fn takes(schema: &Value, text: &str) -> bool {
    accepts(schema, &Value::from(text).to_string())
}

fn check(schema: Value, good: &[&str], bad: &[&str]) {
    for g in good {
        assert!(accepts(&schema, g), "{schema} should take {g}");
    }
    for b in bad {
        assert!(!accepts(&schema, b), "{schema} should refuse {b}");
    }
}

fn strings(schema: Value, good: &[&str], bad: &[&str]) {
    for g in good {
        assert!(takes(&schema, g), "{schema} should take {g:?}");
    }
    for b in bad {
        assert!(!takes(&schema, b), "{schema} should refuse {b:?}");
    }
}

fn next(seed: &mut u64) -> usize {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (*seed >> 16) as usize
}

/// Every string of up to `len` of these characters.
fn all_strings(alphabet: &[char], len: usize) -> Vec<String> {
    let mut all = vec![String::new()];
    let mut from = 0;
    for _ in 0..len {
        let to = all.len();
        for i in from..to {
            for c in alphabet {
                let s = format!("{}{c}", all[i]);
                all.push(s);
            }
        }
        from = to;
    }
    all
}

#[test]
fn patterns_agree_with_the_regex_crate() {
    let alphabet = ['a', 'b', '0', '-', '.', ' ', '\n', '"', 'é', '😀'];
    let texts = all_strings(&alphabet, 4);
    for p in [
        "",
        "a",
        "^a",
        "a$",
        "^a$",
        "^$",
        "^a|b$",
        "(^a|0)b",
        "a($|b)",
        "^(ab|a)*$",
        "^a{2}$",
        "^a{1,3}b?$",
        "^(a|b){2,}$",
        "a+?b*?",
        "[^a-z0]",
        "^[a\\-.]+$",
        "^[^\"]*$",
        "\\d\\D",
        "^\\w+$",
        "\\s",
        "^\\S*$",
        "^.{2,3}$",
        ".",
        "é|😀",
        "^[é😀]+\\.$",
        "(?:a(?<n>b)?){2}",
        "\\u00e9\\x61",
        "[\\n\"]",
    ] {
        let schema = json!({ "type": "string", "pattern": p });
        // ECMA's `.` also leaves out "\r" and the line separators
        // its classes are Unicode ones, so spell out ECMA's
        let ecma = p
            .replace("\\u00e9", "é")
            .replace("\\w", "[A-Za-z0-9_]")
            .replace("\\d", "[0-9]")
            .replace("\\D", "[^0-9]");
        let oracle = ::regex::Regex::new(&ecma).unwrap();
        let schema = Schema::new(&schema).unwrap();
        for t in &texts {
            let mut m = Matcher::new(schema.clone());
            let text = Value::from(t.as_str()).to_string();
            let got = m.advance(text.as_bytes()) && m.complete();
            assert_eq!(got, oracle.is_match(t), "{p:?} on {t:?}");
        }
    }
}

#[test]
fn patterns_that_are_not_supported_are_refused() {
    for p in [
        "(?=a)",
        "(?!a)",
        "(?<=a)",
        "(?<!a)",
        "(a)\\1",
        "(?<n>a)\\k<n>",
        "\\ba",
        "\\p{L}",
        "a**",
        "*a",
        "(a",
        "a)",
        "[a",
        "[z-a]",
        "a{2,1}",
        "a{100000}",
        "^*",
        "\\",
        "\\ud800",
        "\\q",
        // too large to enforce
        "a.{30}",
        "(a{1000}){1000}",
        "((a{0}){4000}){4000}",
    ] {
        let s = json!({ "type": "string", "pattern": p });
        assert!(Schema::new(&s).is_err(), "{p}");
    }
    let long = "a".repeat(3000);
    assert!(Schema::new(&json!({ "pattern": long })).is_err());
    // many costly patterns share one budget
    let props: serde_json::Map<String, Value> = (0..200)
        .map(|i| {
            (
                format!("p{i}"),
                json!({ "pattern": format!("^x{i}.{{0,3000}}$") }),
            )
        })
        .collect();
    let started = std::time::Instant::now();
    assert!(Schema::new(&json!({ "type": "object", "properties": props })).is_err());
    assert!(started.elapsed().as_secs() < 60, "{:?}", started.elapsed());
    assert!(
        Schema::new(&json!({ "pattern": "^[ab]{3000}$", "minLength": 2999, "maxLength": 3000 }))
            .is_err()
    );
    // an impossible combination
    for s in [
        json!({ "type": "string", "pattern": "^a{5}$", "maxLength": 3 }),
        json!({ "type": "string", "pattern": "^(aaa)*$", "minLength": 4, "maxLength": 5 }),
        json!({ "type": "string", "minLength": 3, "maxLength": 2 }),
        json!({ "type": "integer", "minimum": 2, "maximum": 1 }),
        json!({ "type": "integer", "exclusiveMinimum": 1, "exclusiveMaximum": 2 }),
        json!({ "type": "integer", "minimum": 1, "maximum": 6, "multipleOf": 7 }),
        json!({ "type": "integer", "minimum": 1e30 }),
        json!({ "type": "integer", "multipleOf": 0 }),
        json!({ "type": "number", "multipleOf": 2 }),
        json!({ "type": "number", "exclusiveMinimum": true }),
    ] {
        assert!(Schema::new(&s).is_err(), "{s}");
    }
}

#[test]
fn lengths_count_characters() {
    strings(
        json!({ "type": "string", "minLength": 2, "maxLength": 3 }),
        &["ab", "abc", "é😀", "\n\"\\"],
        &["", "a", "abcd", "😀"],
    );
    strings(json!({ "maxLength": 0 }), &[""], &["a"]);
    strings(json!({ "minLength": 2.0 }), &["aa", "aaaaaaaa"], &["a"]);
    // one character, however it is written; `\u` isn't taken here
    let s = json!({ "type": "string", "maxLength": 1 });
    check(s.clone(), &["\"\\n\"", "\"\\/\""], &["\"\\u0061\""]);
    strings(
        json!({ "type": "string", "pattern": "^(aaa)*$", "minLength": 4, "maxLength": 7 }),
        &["aaaaaa"],
        &["aaa", "aaaa", "aaaaaaaaa"],
    );
    // a window wider than the automaton
    strings(
        json!({ "type": "string", "pattern": "^(ab)+$", "minLength": 3, "maxLength": 900000 }),
        &["abab"],
        &["ab", "aba"],
    );
    // large bounds cost nothing
    let started = std::time::Instant::now();
    assert!(Schema::new(&json!({ "minLength": 1, "maxLength": 1000000 })).is_ok());
    assert!(started.elapsed().as_millis() < 1000);
}

#[test]
fn formats() {
    let of = |f: &str| json!({ "type": "string", "format": f });
    strings(
        of("date"),
        &["2026-12-24", "2024-02-29", "2000-02-29", "2026-04-30"],
        &[
            "2026-02-29",
            "1900-02-29",
            "2026-04-31",
            "2026-13-01",
            "2026-1-01",
            "2026-12-24T00:00:00Z",
            "0000-01-01",
            "0000-02-29",
        ],
    );
    strings(
        of("date"),
        &[
            "0001-01-01",
            "9999-12-31",
            "0004-02-29",
            "0400-02-29",
            "2400-02-29",
        ],
        &["0100-02-29"],
    );
    strings(
        of("time"),
        &["00:00:00Z", "23:59:59.123+05:30", "12:00:00-00:00"],
        &["24:00:00Z", "12:00:00", "12:00Z"],
    );
    strings(
        of("date-time"),
        &["2026-12-24T10:11:12Z", "2026-12-24t10:11:12.5+01:00"],
        &[
            "2026-12-24 10:11:12Z",
            "2026-12-24T10:11:12",
            "2026-12-24",
            "0000-01-01T00:00:00Z",
        ],
    );
    strings(
        of("duration"),
        &["P1D", "P1Y2M3DT4H5M6S", "PT1S", "P2W"],
        &["P", "PT", "1D", "P1DT", "P1S"],
    );
    strings(
        of("email"),
        &["a@b.co", "first.last+tag@sub.example.org"],
        &["a", "a@b", "a@@b.co", "a b@c.de", ".a@b.co", "a@-b.co"],
    );
    strings(
        of("hostname"),
        &["a", "example.com", "a-1.b"],
        &["", "-a", "a..b", "a_b"],
    );
    strings(
        of("uri"),
        &[
            "http://example.com",
            "https://u:p@[::1]:80/a/b?c=d&e#f",
            "mailto:a@b.co",
            "urn:isbn:0451450523",
            "file:///tmp/x%20y",
        ],
        &["example.com", "/a/b", "http://a b", "http://x/%zz", ""],
    );
    strings(
        of("ipv4"),
        &["0.0.0.0", "255.255.255.255", "10.1.2.3"],
        &["256.0.0.1", "01.2.3.4", "1.2.3", "1.2.3.4.5"],
    );
    strings(
        of("ipv6"),
        &[
            "::",
            "::1",
            "1::",
            "2001:db8::8a2e:370:7334",
            "1:2:3:4:5:6:7:8",
            "::ffff:1.2.3.4",
            "1:2:3:4:5:6:1.2.3.4",
        ],
        &["1:2:3", "1::2::3", "1:2:3:4:5:6:7:8:9", "g::1", "12345::"],
    );
    strings(
        of("uuid"),
        &["123e4567-e89b-12d3-a456-426614174000"],
        &["123e4567-e89b-12d3-a456-42661417400", "not-a-uuid"],
    );
    // other formats are annotations
    strings(of("int32"), &["anything"], &[]);
    check(
        json!({ "type": "integer", "format": "email" }),
        &["1"],
        &["\"a@b.co\""],
    );
    // with other keywords, all hold
    strings(
        json!({ "type": "string", "format": "email", "pattern": "@example\\.com$", "maxLength": 14 }),
        &["ab@example.com"],
        &["abc@example.com", "a@other.com"],
    );
    // without a type, only strings are left, and a property so named isn't one
    check(json!({ "format": "date" }), &["\"2026-01-01\""], &["1"]);
    check(
        json!({ "type": "object", "properties": { "format": { "type": "string" } } }),
        &["{\"format\":\"x\"}"],
        &[],
    );
}

/// The longest run of `fill` after `open` that some string of this format
/// takes.
fn longest_run(format: &str, open: &str, fill: &str) -> usize {
    let mut m = Matcher::new(Schema::new(&json!({ "format": format })).unwrap());
    assert!(m.advance(format!("\"{open}").as_bytes()), "{format} {open}");
    let mut n = 0;
    while n < 10_000 && m.advance(fill.as_bytes()) {
        n += 1;
    }
    n
}

#[test]
fn no_format_lets_a_run_go_on_for_ever() {
    for (format, open, fill, most) in [
        ("duration", "P", "1", 9),
        ("duration", "PT", "1", 9),
        ("duration", "P1Y", "1", 9),
        ("time", "00:00:00.", "1", 9),
        ("date-time", "2026-01-01T00:00:00.", "1", 9),
        ("email", "", "a", 64),
        ("email", "a@", "a", 63),
        // 64 before the `@`, and 254 in all
        ("email", "", "a.", 31),
        ("email", "a@", "a.", 125),
        ("hostname", "", "a", 63),
        ("hostname", "", "a.", 126),
        ("uri", "a:", "a", 2046),
        ("uri", "http://h/", "/", 2039),
        ("uri", "http://u@h:", "1", 5),
        ("uri", "http://[", "1", 45),
        ("ipv6", "", "1", 4),
        ("uuid", "", "1", 8),
    ] {
        assert_eq!(
            longest_run(format, open, fill),
            most,
            "{format} {open}{fill}"
        );
    }
    let local = "a".repeat(64);
    let label = "b".repeat(63);
    let domain = format!("{label}.{label}.{}", "c".repeat(61));
    let email = format!("{local}@{domain}");
    assert_eq!(email.len(), 254);
    let host = format!("{label}.{label}.{label}.{}", "c".repeat(61));
    assert_eq!(host.len(), 253);
    strings(
        json!({ "format": "email" }),
        &[&email],
        &[&format!("{email}c"), &format!("a{local}@b.co")],
    );
    strings(
        json!({ "format": "hostname" }),
        &[&host],
        &[&format!("{host}c")],
    );
    let over = json!({ "type": "string", "format": "hostname", "minLength": 254 });
    assert!(Schema::new(&over).is_err());
}

#[test]
fn integer_bounds_are_exact() {
    for (min, max, multiple) in [
        (0, 0, 1),
        (0, 10, 1),
        (1, 100, 1),
        (-5, 5, 1),
        (-300, -12, 1),
        (7, 1200, 7),
        (-1000, 1000, 250),
        (99, 101, 1),
        (10, 1000, 3),
    ] {
        let s =
            json!({ "type": "integer", "minimum": min, "maximum": max, "multipleOf": multiple });
        let schema = Schema::new(&s).unwrap();
        let mut ex = s.clone();
        ex["exclusiveMinimum"] = json!(min - 1);
        ex["exclusiveMaximum"] = json!(max + 1);
        ex.as_object_mut().unwrap().remove("minimum");
        ex.as_object_mut().unwrap().remove("maximum");
        let exclusive = Schema::new(&ex).unwrap();
        for v in -2000i64..=2000 {
            let want = v >= min && v <= max && v % multiple == 0;
            for schema in [&schema, &exclusive] {
                let mut m = Matcher::new(schema.clone());
                let got = m.advance(v.to_string().as_bytes()) && m.complete();
                assert_eq!(got, want, "{s} on {v}");
            }
        }
    }
    check(
        json!({ "type": "integer", "minimum": 5 }),
        &["5", "50", "123456789012345678"],
        &["4", "-5", "05", "1234567890123456789", "5.0", "5e1"],
    );
    check(
        json!({ "type": "integer", "maximum": -1.5 }),
        &["-2", "-900"],
        &["-1", "0", "2"],
    );
}

#[test]
fn number_bounds_are_exact_in_decimal() {
    check(
        json!({ "type": "number", "minimum": 0.5, "exclusiveMaximum": 10 }),
        &["0.5", "0.50001", "1", "9.999999999"],
        &["0.4999", "0", "-1", "10", "10.0", "1e0", "1E0"],
    );
    check(
        json!({ "type": "number", "exclusiveMinimum": 0 }),
        &["0.000000000000001", "1", "123456789012345678"],
        &["0", "0.0", "-0", "-1"],
    );
    check(
        json!({ "type": "number", "minimum": -2.25, "maximum": -2.2 }),
        &["-2.25", "-2.2", "-2.21"],
        &["-2.3", "-2", "2.2", "-2.1999"],
    );
    check(
        json!({ "type": "number", "maximum": 1e-7 }),
        &["0", "-5", "0.0000001"],
        &["0.00000011", "1"],
    );
    // 15 significant digits, so a double can't round past a bound
    check(
        json!({ "type": "number", "exclusiveMaximum": 1 }),
        &["0.999999999999999"],
        &["0.9999999999999999"],
    );
    check(
        json!({ "type": "number", "minimum": 100.5 }),
        &["100.5", "100.500000000001"],
        &["100.5000000000001", "100", "100."],
    );
    check(
        json!({ "enum": [1, 5, 10, "ab", "abc"], "minimum": 4, "maxLength": 2 }),
        &["5", "10", "\"ab\""],
        &["1", "\"abc\""],
    );
}

/// Whether `v` keeps the keywords of `s`: a validator for what the tests
/// below ask for.
fn valid(s: &Value, v: &Value) -> bool {
    if let Some(any) = s["anyOf"].as_array() {
        return any.iter().any(|s| valid(s, v));
    }
    if let Some(e) = s["enum"].as_array() {
        return e.contains(v);
    }
    let num = |k: &str| s[k].as_f64();
    let len = |k: &str| s[k].as_u64().map(|n| n as usize);
    match s["type"].as_str().unwrap() {
        "null" => v.is_null(),
        "boolean" => v.is_boolean(),
        t @ ("integer" | "number") => v.as_f64().is_some_and(|x| {
            (t == "number" || v.is_i64() || v.is_u64())
                && num("minimum").is_none_or(|m| x >= m)
                && num("maximum").is_none_or(|m| x <= m)
                && num("exclusiveMinimum").is_none_or(|m| x > m)
                && num("exclusiveMaximum").is_none_or(|m| x < m)
                && num("multipleOf").is_none_or(|m| x % m == 0.0)
        }),
        "string" => v.as_str().is_some_and(|x| {
            let n = x.chars().count();
            let format = s["format"].as_str().is_none_or(|f| {
                let part =
                    |p: &str, n: usize| p.len() == n && p.bytes().all(|b| b.is_ascii_digit());
                match f {
                    "date" => {
                        let p: Vec<&str> = x.split('-').collect();
                        p.len() == 3 && part(p[0], 4) && part(p[1], 2) && part(p[2], 2)
                    }
                    "ipv4" => x.parse::<std::net::Ipv4Addr>().is_ok(),
                    "ipv6" => x.parse::<std::net::Ipv6Addr>().is_ok(),
                    _ => panic!("no check for {f}"),
                }
            });
            format
                && len("minLength").is_none_or(|m| n >= m)
                && len("maxLength").is_none_or(|m| n <= m)
                && s["pattern"]
                    .as_str()
                    .is_none_or(|p| ::regex::Regex::new(p).unwrap().is_match(x))
        }),
        "array" => v.as_array().is_some_and(|a| {
            len("minItems").is_none_or(|m| a.len() >= m)
                && len("maxItems").is_none_or(|m| a.len() <= m)
                && a.iter().all(|v| valid(&s["items"], v))
        }),
        "object" => v.as_object().is_some_and(|o| {
            let props = s["properties"].as_object().unwrap();
            let required = s["required"].as_array().unwrap();
            required.iter().all(|r| o.contains_key(r.as_str().unwrap()))
                && o.iter()
                    .all(|(k, v)| props.get(k).is_some_and(|s| valid(s, v)))
        }),
        other => panic!("no check for {other}"),
    }
}

fn keyword_schema() -> Value {
    let props = json!({
        "code": { "type": "string", "pattern": "^[A-Z]{2}-\\d{3,5}$" },
        "word": { "type": "string", "pattern": "[aé]b", "minLength": 4, "maxLength": 9 },
        "name": { "type": "string", "minLength": 1, "maxLength": 5 },
        "day": { "type": "string", "format": "date" },
        "v4": { "type": "string", "format": "ipv4" },
        "v6": { "type": "string", "format": "ipv6" },
        "n": { "type": "integer", "minimum": -20, "maximum": 3000, "multipleOf": 4 },
        "x": { "type": "number", "exclusiveMinimum": 0.25, "maximum": 30.5 },
        "list": { "type": "array", "minItems": 2, "maxItems": 4,
                  "items": { "type": "integer", "exclusiveMinimum": 8, "exclusiveMaximum": 11 } },
        "or": { "anyOf": [{ "type": "string", "pattern": "^y+$", "maxLength": 3 }, { "type": "null" }] },
    });
    let required: Vec<&String> = props.as_object().unwrap().keys().collect();
    json!({ "type": "object", "required": required, "properties": props,
            "additionalProperties": false })
}

/// Walk at random over what the matcher allows: there is always a way on, and
/// what finishes is valid.
#[test]
fn every_completed_value_is_valid_and_none_is_a_dead_end() {
    let schema = keyword_schema();
    let compiled = Schema::new(&schema).unwrap();
    let mut seed = 7;
    for _ in 0..200 {
        let mut m = Matcher::new(compiled.clone());
        let mut text = Vec::new();
        while !m.finished() {
            assert!(text.len() < 4000, "{}", String::from_utf8_lossy(&text));
            let allowed: Vec<u8> = (0..=255u8).filter(|&b| m.clone().advance(&[b])).collect();
            assert!(
                !allowed.is_empty(),
                "no way on after {}",
                String::from_utf8_lossy(&text)
            );
            // lean to what ends things, or a number or string goes on long
            let ends: Vec<u8> = allowed
                .iter()
                .copied()
                .filter(|b| b"\",}]".contains(b))
                .collect();
            let b = if !ends.is_empty() && next(&mut seed).is_multiple_of(3) {
                ends[next(&mut seed) % ends.len()]
            } else {
                allowed[next(&mut seed) % allowed.len()]
            };
            assert!(m.advance(&[b]));
            text.push(b);
        }
        let v: Value = serde_json::from_slice(&text)
            .unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&text)));
        assert!(valid(&schema, &v), "{v}");
    }
}

const TAGS: &[&str] = &["<tool_call>", "</tool_call>"];

/// Every byte, some longer pieces, then EOS and the think and call tags.
fn pieces() -> Vec<Vec<u8>> {
    let mut p: Vec<Vec<u8>> = (0..=255).map(|b| vec![b]).collect();
    for s in [
        "ab",
        "é😀",
        "12",
        "\":",
        "{\"",
        "\"}",
        "\\n",
        "<tool",
        "_call>",
        "_call>\n",
        "_call>x",
        "_call>{",
        "</",
        "parameter",
        ">\n",
        "\n</",
        "yy",
        "<think",
        "think>",
    ] {
        p.push(s.as_bytes().to_vec());
    }
    for s in ["<eos>", "<think>", "</think>"].iter().chain(TAGS) {
        p.push(s.as_bytes().to_vec());
    }
    p
}

fn vocab() -> (Arc<Vocab>, Vec<Vec<u8>>) {
    let p = pieces();
    let v = Vocab::new(
        p.len(),
        |t, _| p[t as usize].clone(),
        |t| p[t as usize] == b"<eos>",
    );
    (Arc::new(v), p)
}

fn id(p: &[Vec<u8>], s: &str) -> Token {
    p.iter().position(|x| x == s.as_bytes()).unwrap() as Token
}

/// Give `text` to the constraint as tokens of one byte, or as its tags.
fn write(c: &mut TokenConstraint, p: &[Vec<u8>], text: &str) {
    let mut rest = text;
    while !rest.is_empty() {
        let tag = ["<think>", "</think>"]
            .iter()
            .chain(TAGS)
            .find(|t| rest.starts_with(**t));
        let (t, len) = match tag {
            Some(tag) => (id(p, tag), tag.len()),
            None => (Token::from(rest.as_bytes()[0]), 1),
        };
        assert!(
            !c.active() || c.allows(t),
            "refused at {rest:?} of {text:?}"
        );
        c.accept(t);
        rest = &rest[len..];
    }
}

fn strict_parameters() -> Value {
    json!({ "type": "object", "additionalProperties": false, "required": ["code", "n"],
        "properties": {
            "code": { "type": "string", "pattern": "^ab+$", "maxLength": 4 },
            "n": { "type": "integer", "minimum": 10, "maximum": 20 },
            "when": { "anyOf": [{ "type": "string", "format": "date" }, { "type": "null" }] },
        } })
}

fn strict_grammar(syntax: CallSyntax) -> Schema {
    let p = strict_parameters();
    let tools = [
        Tool {
            name: "held",
            parameters: &p,
            strict: true,
        },
        Tool {
            name: "free",
            parameters: &Value::Null,
            strict: false,
        },
    ];
    Schema::tool_calls(syntax, &tools, false).unwrap()
}

fn json_call(name: &str, args: &str) -> String {
    format!("<tool_call>\n{{\"name\": \"{name}\", \"arguments\": {args}}}\n</tool_call>")
}

fn xml_call(name: &str, params: &[(&str, &str)]) -> String {
    let params: String = params
        .iter()
        .map(|(k, v)| format!("<parameter={k}>\n{v}\n</parameter>\n"))
        .collect();
    format!("<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>")
}

#[test]
fn strict_xml_parameters_keep_their_schema() {
    let grammar = strict_grammar(CallSyntax::Xml);
    let whole = |text: &str| {
        let mut m = Matcher::new(grammar.clone());
        m.advance(text.as_bytes()) && m.complete()
    };
    let held = |code: &str, n: &str, when: &str| {
        xml_call("held", &[("code", code), ("n", n), ("when", when)])
    };
    assert!(whole(&held("abb", "10", "null")));
    assert!(whole(&held("ab", "20", "2026-12-24")));
    assert!(whole(&xml_call("held", &[("n", "15"), ("code", "ab")])));
    for bad in [
        held("ba", "10", "null"),
        held("abbbb", "10", "null"),
        held("ab\n", "10", "null"),
        held("ab", "9", "null"),
        held("ab", "21", "null"),
        held("ab", "10", "tomorrow"),
        xml_call("held", &[("code", "ab")]),
        xml_call("held", &[("code", "ab"), ("n", "10"), ("other", "1")]),
        xml_call("other", &[]),
    ] {
        assert!(!whole(&bad), "{bad}");
    }
    // the tool that isn't strict takes anything
    assert!(whole(&xml_call(
        "free",
        &[("any", "<b>\n</par"), ("n", "x")]
    )));
}

#[test]
fn a_call_the_model_chooses_is_held_and_the_answer_goes_on() {
    let (v, p) = vocab();
    for syntax in [CallSyntax::Json, CallSyntax::Xml] {
        let grammar = strict_grammar(syntax);
        let (good, bad) = match syntax {
            CallSyntax::Json => (
                json_call("held", r#"{"code": "abb", "n": 12}"#),
                "\n{\"name\": \"held\", \"arguments\": {\"code\": \"b",
            ),
            CallSyntax::Xml => (
                xml_call("held", &[("code", "abb"), ("n", "12")]),
                "\n<function=held>\n<parameter=code>\nb",
            ),
        };
        let mut c = TokenConstraint::strict_calls(
            v.clone(),
            grammar.clone(),
            Start::Answer { may_think: true },
        );
        // free text, where a tag or `<think>` is only text
        assert!(!c.active() && !c.finished());
        write(&mut c, &p, "Say <think> <tool> ```");
        assert!(!c.active() && c.allows(id(&p, "<eos>")));
        // twice over: call, text, call
        for _ in 0..2 {
            write(&mut c, &p, &good);
            assert!(!c.active() && !c.finished(), "{syntax:?}");
            assert!(c.allows(id(&p, "a")) && c.allows(id(&p, "<eos>")));
            write(&mut c, &p, "\nthen ");
        }
        // and inside a call only what keeps the schema
        c.accept(id(&p, "<tool_call>"));
        write(&mut c, &p, &bad[..bad.len() - 1]);
        assert!(c.active() && !c.allows(id(&p, "<eos>")));
        assert!(!c.allows(Token::from(b'b')) && c.allows(Token::from(b'a')));
    }
}

#[test]
fn a_call_tag_spelled_out_in_parts_is_held_too() {
    let (v, p) = vocab();
    let grammar = strict_grammar(CallSyntax::Json);
    let mut c = TokenConstraint::strict_calls(v, grammar, Start::Answer { may_think: false });
    c.accept(id(&p, "<tool"));
    assert!(c.active());
    // what would complete the tag and not go on as a call is refused
    assert!(!c.allows(id(&p, "_call>{")) && c.allows(id(&p, "_call>\n")));
    assert!(!c.allowed().contains(&id(&p, "_call>{")));
    // anything else is still free
    assert!(c.allows(id(&p, "ab")) && c.allows(id(&p, "<eos>")));
    c.accept(id(&p, "_call>"));
    write(&mut c, &p, "\n{");
    assert!(c.active() && !c.allows(id(&p, "x")) && !c.allows(id(&p, "<eos>")));
}

#[test]
fn reasoning_comes_before_the_watch_for_calls() {
    let (v, p) = vocab();
    for (start, opening) in [
        (Start::Reasoning, ""),
        (Start::Answer { may_think: true }, "\n<think>"),
    ] {
        let mut c =
            TokenConstraint::strict_calls(v.clone(), strict_grammar(CallSyntax::Json), start);
        write(&mut c, &p, opening);
        // a call named in the reasoning is only talk
        write(&mut c, &p, "<tool_call> ?");
        assert!(!c.active());
        write(&mut c, &p, "</think>");
        c.accept(id(&p, "<tool_call>"));
        assert!(c.active());
    }
}

#[test]
fn a_structured_answer_may_turn_to_a_strict_call() {
    let (v, p) = vocab();
    let answer = Schema::json_object();
    let mut c = TokenConstraint::new(v, answer, Start::Answer { may_think: false }, true)
        .with_calls(strict_grammar(CallSyntax::Json));
    assert!(c.active() && c.allows(id(&p, "<tool_call>")));
    write(&mut c, &p, &json_call("held", r#"{"code": "ab", "n": 10}"#));
    assert!(!c.active() && !c.finished());
}

/// Random tokens through strict calls: every call written is valid.
#[test]
fn random_strict_calls_are_valid() {
    let (v, p) = vocab();
    let schema = strict_parameters();
    let mut seed = 11;
    for syntax in [CallSyntax::Json, CallSyntax::Xml] {
        let grammar = strict_grammar(syntax);
        let mut checked = 0;
        for _ in 0..150 {
            let mut c = TokenConstraint::strict_calls(
                v.clone(),
                grammar.clone(),
                Start::Answer { may_think: false },
            );
            let opening = match syntax {
                CallSyntax::Json => "<tool_call>\n{",
                CallSyntax::Xml => "<tool_call>\n<function=",
            };
            c.accept(id(&p, "<tool_call>"));
            write(&mut c, &p, &opening["<tool_call>".len()..]);
            let mut text = opening.as_bytes().to_vec();
            for _ in 0..600 {
                if !c.active() {
                    break;
                }
                let allowed = c.allowed();
                let one_by_one: Vec<Token> =
                    (0..p.len() as Token).filter(|&t| c.allows(t)).collect();
                assert_eq!(allowed, one_by_one);
                assert!(!allowed.is_empty(), "{}", String::from_utf8_lossy(&text));
                let close = id(&p, "</tool_call>");
                let t = if allowed.contains(&close) {
                    close
                } else {
                    allowed[next(&mut seed) % allowed.len()]
                };
                c.accept(t);
                text.extend_from_slice(&p[t as usize]);
            }
            if c.active() {
                continue;
            }
            let text = String::from_utf8(text).unwrap();
            let body = text.strip_prefix("<tool_call>\n").unwrap();
            let body = body.strip_suffix("\n</tool_call>").unwrap();
            let args = match syntax {
                CallSyntax::Json => {
                    // the free tool's numbers may be beyond any parser
                    if !body.starts_with("{\"name\": \"held\"") {
                        continue;
                    }
                    serde_json::from_str::<Value>(body).unwrap()["arguments"].clone()
                }
                CallSyntax::Xml => {
                    let Some(mut rest) = body.strip_prefix("<function=held>\n") else {
                        continue;
                    };
                    let mut args = serde_json::Map::new();
                    while let Some(r) = rest.strip_prefix("<parameter=") {
                        let (name, r) = r.split_once(">\n").unwrap();
                        let (value, r) = r.split_once("\n</parameter>\n").unwrap();
                        let value = match xml_value(&schema, name) {
                            XmlValue::Json => serde_json::from_str(value).unwrap(),
                            XmlValue::NullableText if value == "null" => Value::Null,
                            _ => json!(value),
                        };
                        args.insert(name.into(), value);
                        rest = r;
                    }
                    assert_eq!(rest, "</function>");
                    Value::Object(args)
                }
            };
            let mut held = schema.clone();
            // the validator below knows no "null" beside a format
            if args["when"].is_null() {
                held["properties"]["when"] = json!({ "type": "null" });
            }
            assert!(valid(&held, &args), "{args}");
            checked += 1;
        }
        assert!(checked > 20, "{syntax:?}: only {checked}");
    }
}

#[test]
fn untyped_xml_parameters_are_free_text() {
    let parameters = json!({ "type": "object", "required": ["a"], "properties": {
        "a": {}, "b": { "description": "d" }, "c": true,
        "d": { "anyOf": [{ "type": "string" }, {}] } } });
    for strict in [false, true] {
        let tools = [Tool {
            name: "f",
            parameters: &parameters,
            strict,
        }];
        let grammar = Schema::tool_calls(CallSyntax::Xml, &tools, false).unwrap();
        let whole = |params: &[(&str, &str)]| {
            let mut m = Matcher::new(grammar.clone());
            m.advance(xml_call("f", params).as_bytes()) && m.complete()
        };
        // optional ones skipped, and written
        assert!(whole(&[("a", "x")]));
        assert!(whole(&[("a", "1"), ("b", "<i>"), ("c", "{}"), ("d", "y")]));
        // the required one is not
        assert!(!whole(&[("b", "x")]));
    }
}

#[test]
fn a_minus_is_taken_only_if_a_digit_can_follow() {
    let schema = |minimum: i32| json!({ "type": "integer", "minimum": minimum, "maximum": 100, "multipleOf": 10 });
    check(schema(-5), &["0", "10", "100"], &["-0", "-10"]);
    let mut m = Matcher::new(Schema::new(&schema(-5)).unwrap());
    assert!(!m.advance(b"-"));
    check(schema(-10), &["-10", "0"], &["-20"]);
}

#[test]
fn a_call_tag_only_mentioned_is_not_held() {
    let (v, p) = vocab();
    for (syntax, call) in [
        (CallSyntax::Json, "\n{\"name\": "),
        (CallSyntax::Xml, "\n<function="),
    ] {
        let new = || {
            TokenConstraint::strict_calls(
                v.clone(),
                strict_grammar(syntax),
                Start::Answer { may_think: false },
            )
        };
        let mut c = new();
        for mention in ["<tool_call> tags", "<tool_call>\n<b>", "<tool_call></"] {
            write(&mut c, &p, mention);
            assert!(!c.active(), "{mention}");
            assert!(c.allows(id(&p, "a")) && c.allows(id(&p, "<eos>")));
        }
        // and a call after mentions is still held
        write(&mut c, &p, "<tool_call>");
        write(&mut c, &p, call);
        assert!(c.active() && !c.allows(id(&p, "<eos>")));
        // what the parser would read as a call, but the grammar doesn't take
        for space in ["", " ", "\n\n\n\n\n", "\u{a0}"] {
            let mut c = new();
            write(&mut c, &p, "<tool_call>");
            for b in space.bytes() {
                c.accept(Token::from(b));
            }
            assert!(!c.allows(Token::from(b'{')), "{space:?}");
            assert!(c.allows(id(&p, "a")) && c.allows(id(&p, "<eos>")));
        }
    }
}

/// A schema of a few random keywords; some can't be satisfied.
fn random_schema(seed: &mut u64, depth: usize) -> Value {
    fn pick(seed: &mut u64, from: Value) -> Value {
        let from = from.as_array().unwrap();
        from[next(seed) % from.len()].clone()
    }
    let kinds = if depth < 2 { 9 } else { 6 };
    let mut s = serde_json::Map::new();
    let maybe = |s: &mut serde_json::Map<String, Value>, seed: &mut u64, k: &str, v: Value| {
        if next(seed).is_multiple_of(2) {
            s.insert(k.into(), pick(seed, v));
        }
    };
    match next(seed) % kinds {
        kind @ (0 | 1) => {
            let integer = kind == 0;
            s.insert(
                "type".into(),
                json!(if integer { "integer" } else { "number" }),
            );
            let limits = json!([
                -100, -11, -10, -5, -1, -0.5, 0, 0.001, 0.5, 1, 5, 9, 10, 11, 99, 100, 1e15, 1e18
            ]);
            for k in ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"] {
                if next(seed).is_multiple_of(2) {
                    maybe(&mut s, seed, k, limits.clone());
                }
            }
            if integer {
                maybe(&mut s, seed, "multipleOf", json!([1, 3, 7, 10, 25, 1000]));
            }
        }
        2 => {
            s.insert("type".into(), json!("string"));
            let patterns = json!([
                "^a+$",
                "^(ab)*c$",
                "b",
                "^[0-9]{2,3}$",
                "^é|😀$",
                "^\"\\\\$",
                "^a\nb$",
                "^x{3}$"
            ]);
            maybe(&mut s, seed, "pattern", patterns);
            maybe(&mut s, seed, "minLength", json!([0, 1, 2, 3, 5]));
            maybe(&mut s, seed, "maxLength", json!([0, 1, 2, 3, 5, 9]));
            if next(seed).is_multiple_of(5) {
                maybe(
                    &mut s,
                    seed,
                    "format",
                    json!(["date", "ipv4", "email", "duration"]),
                );
            }
        }
        3 => return pick(seed, json!([{}, true, false, { "description": "d" }])),
        4 => {
            return pick(
                seed,
                json!([{ "enum": [1, 10, 100, "1", null] }, { "const": "a\u{1}" }]),
            );
        }
        5 => {
            return pick(
                seed,
                json!([{ "type": "boolean" }, { "type": ["null", "integer"] }]),
            );
        }
        6 => {
            s.insert("type".into(), json!("array"));
            s.insert("items".into(), random_schema(seed, depth + 1));
            maybe(&mut s, seed, "minItems", json!([0, 1, 2]));
            maybe(&mut s, seed, "maxItems", json!([0, 1, 2, 3]));
        }
        7 => {
            let list = [
                random_schema(seed, depth + 1),
                random_schema(seed, depth + 1),
            ];
            s.insert("anyOf".into(), json!(list));
        }
        _ => return random_object(seed, depth),
    }
    Value::Object(s)
}

fn random_object(seed: &mut u64, depth: usize) -> Value {
    let mut properties = serde_json::Map::new();
    let mut required = Vec::new();
    for name in ["a", "ab", "c\u{1}", "d\"/"] {
        if next(seed).is_multiple_of(3) {
            properties.insert(name.into(), random_schema(seed, depth + 1));
            if next(seed).is_multiple_of(2) {
                required.push(name);
            }
        }
    }
    let mut s = json!({ "type": "object", "properties": properties, "required": required });
    match next(seed) % 3 {
        0 => s["additionalProperties"] = json!(false),
        1 => s["additionalProperties"] = random_schema(seed, depth + 1),
        _ => {}
    }
    s
}

/// A state without what a number's value or a character half read is: the
/// search tries only so many of each, not all the numbers there are.
fn shape_of(state: &str) -> String {
    let mut shape = state.to_string();
    for field in ["value: ", "code: "] {
        let mut parts = shape.split(field);
        let mut without = parts.next().unwrap_or("").to_string();
        for p in parts {
            without.push_str(p.trim_start_matches(|c: char| c.is_ascii_digit()));
        }
        shape = without;
    }
    shape
}

/// Whether some bytes finish the value: a search of the states, trying first
/// what closes things.
fn can_finish(from: &Matcher) -> bool {
    let mut order: Vec<u8> = b"}]\"\n</>:, {[0123456789.-".to_vec();
    let rest = 0..=255u8;
    order.extend(rest.filter(|b| !order.contains(b)).collect::<Vec<_>>());
    let mut seen = std::collections::HashSet::new();
    let mut shapes = std::collections::HashMap::new();
    let mut todo = vec![from.clone()];
    while let Some(m) = todo.pop() {
        if m.complete() {
            return true;
        }
        let state = format!("{:?}", m.states());
        if m.depth() > from.depth() + 10 || !seen.insert(state.clone()) {
            continue;
        }
        let tried = shapes.entry(shape_of(&state)).or_insert(0);
        *tried += 1;
        if *tried > 40 {
            continue;
        }
        assert!(
            seen.len() < 50_000,
            "the search gave up: {:?}",
            from.states()
        );
        // the characters some patterns here need, whole: a search byte by
        // byte would be lost among all the others
        for c in ["é", "😀"] {
            let mut n = m.clone();
            if m.worth_trying(c.as_bytes()[0]) && n.advance(c.as_bytes()) {
                todo.push(n);
            }
        }
        // the last pushed is tried first
        for &b in order.iter().rev() {
            let mut n = m.clone();
            if m.worth_trying(b) && n.advance(&[b]) {
                todo.push(n);
            }
        }
    }
    false
}

/// Whatever byte is taken, the value can still be finished.
#[test]
fn every_state_reached_can_be_finished() {
    let mut seed = 5;
    let mut grammars = 0;
    for round in 0..900 {
        let grammar = match round % 3 {
            0 => Schema::new(&random_schema(&mut seed, 0)),
            n => {
                let syntax = if n == 1 {
                    CallSyntax::Json
                } else {
                    CallSyntax::Xml
                };
                let parameters = random_object(&mut seed, 0);
                let tools = [Tool {
                    name: "f",
                    parameters: &parameters,
                    strict: next(&mut seed).is_multiple_of(2),
                }];
                Schema::tool_calls(syntax, &tools, next(&mut seed).is_multiple_of(2))
            }
        };
        let Ok(grammar) = grammar else {
            continue;
        };
        grammars += 1;
        // a state that can't be finished leads only to others that can't,
        // so it is enough to look at where each walk ends
        for _ in 0..3 {
            let mut m = Matcher::new(grammar.clone());
            let mut text = Vec::new();
            let length = next(&mut seed) % 120;
            while text.len() < length {
                let taken: Vec<u8> = (0..=255).filter(|&b| m.clone().advance(&[b])).collect();
                if taken.is_empty() || (m.complete() && next(&mut seed).is_multiple_of(3)) {
                    break;
                }
                let b = taken[next(&mut seed) % taken.len()];
                m.advance(&[b]);
                text.push(b);
            }
            assert!(
                can_finish(&m),
                "round {round}: {:?} after {:?}\n{grammar:?}",
                m.states(),
                String::from_utf8_lossy(&text)
            );
        }
    }
    assert!(grammars > 400, "only {grammars}");
}

/// Every start of a number that is taken, for many small bounds.
#[test]
fn every_start_of_a_bounded_number_can_be_finished() {
    let ends = [
        -100.0, -11.0, -5.0, -1.0, -0.5, 0.0, 0.5, 1.0, 5.0, 10.0, 99.0,
    ];
    for (integer, multiple) in [(false, 1), (true, 1), (true, 3), (true, 10), (true, 25)] {
        for lo in ends {
            for hi in ends.into_iter().filter(|&hi| hi >= lo) {
                for exclusive in [false, true] {
                    let mut schema = json!({ "type": if integer { "integer" } else { "number" } });
                    let (min, max) = if exclusive {
                        ("exclusiveMinimum", "exclusiveMaximum")
                    } else {
                        ("minimum", "maximum")
                    };
                    schema[min] = json!(lo);
                    schema[max] = json!(hi);
                    if integer {
                        schema["multipleOf"] = json!(multiple);
                    }
                    let Ok(compiled) = Schema::new(&schema) else {
                        continue;
                    };
                    let mut starts = vec![(Matcher::new(compiled), String::new())];
                    while let Some((m, text)) = starts.pop() {
                        assert!(can_finish(&m), "{schema} after {text:?}");
                        if text.len() == 4 {
                            continue;
                        }
                        for c in "-.0123456789".chars() {
                            let mut n = m.clone();
                            if n.advance(&[c as u8]) {
                                starts.push((n, format!("{text}{c}")));
                            }
                        }
                    }
                }
            }
        }
    }
}
