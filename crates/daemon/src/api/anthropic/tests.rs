use super::*;
use aie_proto::worker::GenerateEvent;

fn tr(v: Value) -> Result<Translated, ApiError> {
    translate(v.to_string().as_bytes())
}

fn request(extra: Value) -> Value {
    let mut v = json!({ "model": "m", "max_tokens": 32,
        "messages": [{ "role": "user", "content": "hi" }] });
    for (k, x) in extra.as_object().unwrap() {
        v[k] = x.clone();
    }
    v
}

#[test]
fn system_and_content_blocks_become_openai_messages() {
    let t = tr(request(json!({
        "system": [{ "type": "text", "text": "be brief", "cache_control": { "type": "ephemeral" } },
                   { "type": "text", "text": "be kind" }],
        "messages": [
            { "role": "user", "content": [{ "type": "text", "text": "a" }, { "type": "text", "text": "b" }] },
            { "role": "system", "content": "a note" },
        ],
        "temperature": 0.5, "top_p": 0.9, "top_k": 5,
        "stop_sequences": ["END"],
        "metadata": { "user_id": "u1" },
    })))
    .unwrap();
    assert_eq!(
        t.chat["messages"],
        json!([
            { "role": "system", "content": "be brief\nbe kind" },
            { "role": "user", "content": "a\nb" },
            { "role": "user", "content": "a note" },
        ])
    );
    assert_eq!(t.sampling.temperature, Some(0.5));
    assert_eq!(t.sampling.top_p, Some(0.9));
    assert_eq!(t.sampling.top_k, Some(5));
    assert_eq!(t.stop, ["END"]);
    assert_eq!(t.user_id.as_deref(), Some("u1"));
    let t = tr(request(json!({ "system": "s" }))).unwrap();
    assert_eq!(
        t.chat["messages"][0],
        json!({ "role": "system", "content": "s" })
    );
    assert!(t.chat.get("tools").is_none());
}

fn weather() -> Value {
    json!({ "name": "weather", "description": "look it up",
        "input_schema": { "type": "object", "properties": { "city": { "type": "string" } } } })
}

#[test]
fn tools_round_trip() {
    // the answer's tool_use, sent back with its result
    let mut a = Answer::new("msg_1".into(), "m".into(), false, vec![]);
    a.push(Event::Text("\n\n".into())).unwrap();
    a.push(Event::ToolCallsJson(
        r#"[{"id":"","name":"weather","arguments":"{\"city\":\"Oslo\"}"}]"#.into(),
    ))
    .unwrap();
    a.push(done(Reason::EndOfText)).unwrap();
    let m = a.message();
    assert_eq!(m["stop_reason"], "tool_use");
    assert_eq!(
        m["content"],
        json!([{ "type": "tool_use", "id": "toolu_1_0", "name": "weather", "input": { "city": "Oslo" } }])
    );
    let t = tr(request(json!({
        "tools": [weather()],
        "messages": [
            { "role": "user", "content": "weather?" },
            { "role": "assistant", "content": m["content"] },
            { "role": "user", "content": [
                { "type": "tool_result", "tool_use_id": "toolu_1_0", "is_error": true,
                  "content": [{ "type": "text", "text": "no network" }] },
                { "type": "text", "text": "try again" } ] },
        ],
    })))
    .unwrap();
    assert_eq!(t.chat["tools"][0]["function"]["name"], "weather");
    assert_eq!(
        t.chat["tools"][0]["function"]["parameters"],
        weather()["input_schema"]
    );
    let msgs = &t.chat["messages"];
    assert_eq!(msgs[1]["tool_calls"][0]["id"], "toolu_1_0");
    assert_eq!(
        msgs[1]["tool_calls"][0]["function"]["arguments"],
        r#"{"city":"Oslo"}"#
    );
    assert_eq!(
        msgs[2],
        json!({ "role": "tool", "tool_call_id": "toolu_1_0", "content": "Error: no network", "name": "weather" })
    );
    assert_eq!(msgs[3], json!({ "role": "user", "content": "try again" }));
}

#[test]
fn a_forced_call_with_no_tools_is_refused() {
    for choice in [
        json!({ "type": "any" }),
        json!({ "type": "tool", "name": "x" }),
    ] {
        for tools in [json!(null), json!([])] {
            let e = translate(
                json!({ "model": "m", "max_tokens": 1, "tools": tools, "tool_choice": choice,
                        "messages": [{ "role": "user", "content": "hi" }] })
                .to_string()
                .as_bytes(),
            )
            .unwrap_err();
            assert_eq!(e.0, 400, "{choice} {tools}");
        }
    }
}

#[test]
fn tool_choice_is_mapped() {
    let other = json!({ "name": "other", "input_schema": {} });
    let with = |c: Value| {
        tr(request(
            json!({ "tools": [weather(), other.clone()], "tool_choice": c }),
        ))
    };
    for (c, want) in [("auto", "auto"), ("any", "required"), ("none", "none")] {
        assert_eq!(
            with(json!({ "type": c })).unwrap().chat["tool_choice"],
            want
        );
    }
    let t = with(json!({ "type": "tool", "name": "other", "disable_parallel_tool_use": true }))
        .unwrap();
    assert_eq!(t.chat["tool_choice"], "required");
    assert_eq!(t.chat["parallel_tool_calls"], false);
    assert_eq!(t.chat["tools"].as_array().unwrap().len(), 1);
    assert_eq!(t.chat["tools"][0]["function"]["name"], "other");
    assert!(with(json!({ "type": "tool", "name": "nope" })).is_err());
    assert!(with(json!({ "type": "maybe" })).is_err());
}

#[test]
fn thinking_on_and_off() {
    let of = |extra| {
        let t = tr(request(extra)).unwrap();
        (
            t.thinking,
            t.chat["enable_thinking"].as_bool().unwrap(),
            t.chat["reasoning_effort"].as_str().map(String::from),
        )
    };
    let low = || Some("low".to_string());
    assert_eq!(of(json!({})), (false, false, None));
    assert_eq!(
        of(json!({ "thinking": { "type": "disabled" }, "output_config": { "effort": "high" } })),
        (false, false, None)
    );
    for (budget, effort) in [(1024, "low"), (8000, "medium"), (31999, "high")] {
        assert_eq!(
            of(json!({ "thinking": { "type": "enabled", "budget_tokens": budget } })),
            (true, true, Some(effort.into()))
        );
    }
    assert_eq!(
        of(json!({ "thinking": { "type": "adaptive" } })),
        (true, true, None)
    );
    assert_eq!(
        of(
            json!({ "thinking": { "type": "enabled", "budget_tokens": 30000 }, "output_config": { "effort": "low" } })
        ),
        (true, true, low())
    );
    assert_eq!(
        of(json!({ "thinking": { "type": "adaptive" }, "output_config": { "effort": "max" } })),
        (true, true, Some("xhigh".into()))
    );
    // thinking history goes back to the template as reasoning
    let t = tr(request(json!({ "messages": [
        { "role": "user", "content": "q" },
        { "role": "assistant", "content": [
            { "type": "thinking", "thinking": "hm", "signature": "x" },
            { "type": "redacted_thinking", "data": "x" },
            { "type": "text", "text": "a" } ] },
        { "role": "user", "content": "again" },
    ] })))
    .unwrap();
    assert_eq!(
        t.chat["messages"][1],
        json!({ "role": "assistant", "content": "a", "reasoning_content": "hm" })
    );
}

#[test]
fn a_thinking_budget_is_checked_and_kept() {
    let of = |budget: Value| {
        tr(request(
            json!({ "thinking": { "type": "enabled", "budget_tokens": budget } }),
        ))
        .map(|t| t.thinking_budget)
    };
    assert_eq!(of(json!(1024)).unwrap(), Some(1024));
    assert_eq!(of(json!(5_000_000_000_u64)).unwrap(), Some(u32::MAX));
    for bad in [
        json!(1023),
        json!(0),
        json!(-1),
        json!(2048.5),
        json!("2048"),
    ] {
        let e = of(bad.clone()).unwrap_err();
        assert!(e.1.contains("at least 1024"), "{bad}: {}", e.1);
    }
    assert!(of(Value::Null).unwrap_err().1.contains("missing"));
    for off in [json!({}), json!({ "thinking": { "type": "adaptive" } })] {
        assert_eq!(tr(request(off)).unwrap().thinking_budget, None);
    }
}

#[test]
fn output_format_is_a_checked_schema() {
    let schema = json!({ "type": "object", "properties": { "a": { "type": "string" } } });
    let format = json!({ "type": "json_schema", "schema": schema });
    for extra in [
        json!({ "output_config": { "format": format } }),
        json!({ "output_format": format }),
    ] {
        assert_eq!(
            tr(request(extra)).unwrap().json_schema,
            Some(schema.to_string())
        );
    }
}

#[test]
fn bad_requests_are_refused() {
    let image = json!({ "type": "image", "source": { "type": "url", "url": "x" } });
    for extra in [
        json!({ "messages": [] }),
        json!({ "messages": [{ "role": "tool", "content": "x" }] }),
        json!({ "messages": [{ "role": "user", "content": [image] }] }),
        json!({ "messages": [{ "role": "user", "content": [
            { "type": "tool_result", "tool_use_id": "t", "content": [image] } ] }] }),
        json!({ "messages": [{ "role": "user", "content": "q" }, { "role": "assistant", "content": "{" }] }),
        json!({ "max_tokens": 0 }),
        json!({ "max_tokens": "many" }),
        json!({ "stop_sequences": "END" }),
        json!({ "system": 3 }),
        json!({ "tools": [{ "type": "web_search_20250305", "name": "web_search" }] }),
        json!({ "tools": [{ "name": "x" }] }),
        json!({ "thinking": { "type": "enabled" } }),
        json!({ "thinking": true }),
        json!({ "output_config": { "effort": "lots" } }),
        json!({ "output_config": { "format": { "type": "json_object" } } }),
        json!({ "output_config": { "format": { "type": "json_schema", "schema": { "not": {} } } } }),
    ] {
        assert_eq!(tr(request(extra.clone())).unwrap_err().0, 400, "{extra}");
    }
}

#[test]
fn errors_have_anthropic_shape() {
    for (code, kind) in [
        (400, "invalid_request_error"),
        (404, "not_found_error"),
        (413, "request_too_large"),
        (500, "api_error"),
    ] {
        assert_eq!(
            error_body(&ApiError(code, "m".into(), None)),
            json!({ "type": "error", "error": { "type": kind, "message": "m" } })
        );
    }
    let long = ApiError::context_length_exceeded(
        "prompt is 500 tokens, context is 256; shorten the conversation",
    );
    assert_eq!(
        error_body(&long)["error"]["message"],
        "prompt is too long: 500 tokens > 256 maximum"
    );
}

fn done(reason: Reason) -> Event {
    Event::Done(Done {
        reason: reason as i32,
        prompt_tokens: 10,
        cached_tokens: 4,
        completion_tokens: 7,
        ..Default::default()
    })
}

fn source(
    events: Vec<Event>,
) -> impl Stream<Item = Result<GenerateEvent, ApiError>> + Send + 'static {
    futures_util::stream::iter(
        events
            .into_iter()
            .map(|e| Ok(GenerateEvent { event: Some(e) })),
    )
}

/// The whole stream, in order, for an answer with every kind of block.
#[tokio::test]
async fn streaming_events_golden() {
    let answer = Answer::new("msg_1".into(), "m".into(), true, vec![]);
    let events = source(vec![
        Event::Reasoning("a".into()),
        Event::Reasoning("b".into()),
        Event::Text("\n".into()),
        Event::Text("Hi".into()),
        Event::Text(" there".into()),
        Event::ToolCallsJson(r#"[{"name":"f","arguments":"{\"x\":1}"}]"#.into()),
        done(Reason::EndOfText),
    ]);
    let got: Vec<Value> = stream_events(answer, events, PING_EVERY).collect().await;
    let usage = json!({ "input_tokens": 6, "output_tokens": 7,
        "cache_creation_input_tokens": 0, "cache_read_input_tokens": 4 });
    let start =
        |i: u32, b: Value| json!({ "type": "content_block_start", "index": i, "content_block": b });
    let delta = |i: u32, d: Value| json!({ "type": "content_block_delta", "index": i, "delta": d });
    let stop = |i: u32| json!({ "type": "content_block_stop", "index": i });
    let want = vec![
        json!({ "type": "message_start", "message": {
            "id": "msg_1", "type": "message", "role": "assistant", "model": "m", "content": [],
            "stop_reason": null, "stop_sequence": null,
            "usage": { "input_tokens": 0, "output_tokens": 0 } } }),
        json!({ "type": "ping" }),
        start(
            0,
            json!({ "type": "thinking", "thinking": "", "signature": "" }),
        ),
        delta(0, json!({ "type": "thinking_delta", "thinking": "a" })),
        delta(0, json!({ "type": "thinking_delta", "thinking": "b" })),
        delta(
            0,
            json!({ "type": "signature_delta", "signature": "ai-engine" }),
        ),
        stop(0),
        start(1, json!({ "type": "text", "text": "" })),
        delta(1, json!({ "type": "text_delta", "text": "\nHi" })),
        delta(1, json!({ "type": "text_delta", "text": " there" })),
        stop(1),
        start(
            2,
            json!({ "type": "tool_use", "id": "toolu_1_2", "name": "f", "input": {} }),
        ),
        delta(
            2,
            json!({ "type": "input_json_delta", "partial_json": "{\"x\":1}" }),
        ),
        stop(2),
        json!({ "type": "message_delta",
            "delta": { "stop_reason": "tool_use", "stop_sequence": null }, "usage": usage }),
        json!({ "type": "message_stop" }),
    ];
    assert_eq!(got, want);
}

#[tokio::test]
async fn a_silent_stream_pings_and_a_failed_one_says_so() {
    let answer = Answer::new("msg_1".into(), "m".into(), false, vec![]);
    let slow = futures_util::stream::once(async {
        tokio::time::sleep(Duration::from_millis(60)).await;
        Err(ApiError::internal("boom"))
    });
    let got: Vec<Value> = stream_events(answer, slow, Duration::from_millis(10))
        .collect()
        .await;
    assert!(
        got.iter().filter(|v| v["type"] == "ping").count() > 1,
        "{got:?}"
    );
    assert_eq!(
        got.last().unwrap(),
        &json!({ "type": "error", "error": { "type": "api_error", "message": "boom" } })
    );
    // a source that ends early is an error too
    let answer = Answer::new("msg_1".into(), "m".into(), false, vec![]);
    let got: Vec<Value> = stream_events(answer, source(vec![]), PING_EVERY)
        .collect()
        .await;
    assert_eq!(got.last().unwrap()["type"], "error");
}

#[test]
fn stop_reasons_and_hidden_thinking() {
    let end = |reason, sequence: &str| {
        let mut a = Answer::new("msg_1".into(), "m".into(), false, vec!["END".into()]);
        a.push(Event::Reasoning("secret".into())).unwrap();
        a.push(Event::Text("x".into())).unwrap();
        let Event::Done(mut d) = done(reason) else {
            unreachable!()
        };
        d.stop_sequence = sequence.into();
        a.push(Event::Done(d)).unwrap();
        let m = a.message();
        assert_eq!(m["content"], json!([{ "type": "text", "text": "x" }]));
        (m["stop_reason"].clone(), m["stop_sequence"].clone())
    };
    assert_eq!(end(Reason::EndOfText, ""), (json!("end_turn"), Value::Null));
    assert_eq!(end(Reason::Length, ""), (json!("max_tokens"), Value::Null));
    assert_eq!(
        end(Reason::StopString, "END"),
        (json!("stop_sequence"), json!("END"))
    );
    // one of the model's own stop strings
    assert_eq!(
        end(Reason::StopString, "<|x|>"),
        (json!("end_turn"), Value::Null)
    );
}

#[test]
fn what_cannot_be_honoured_is_refused() {
    let mut strict = weather();
    strict["strict"] = json!(true);
    for bad in [
        json!({ "mcp_servers": [{ "type": "url", "url": "https://x", "name": "x" }] }),
        json!({ "container": "c_1" }),
        json!({ "output_config": { "format": { "type": "json_schema",
            "schema": { "type": "string", "pattern": "(?=a)" } } } }),
    ] {
        assert_eq!(tr(request(bad.clone())).unwrap_err().0, 400, "{bad}");
    }
    let t = tr(request(
        json!({ "tools": [strict], "tool_choice": { "type": "any" } }),
    ))
    .unwrap();
    assert_eq!(t.chat["strict_tools"], json!(["weather"]));
    // the template doesn't see it
    assert!(t.chat["tools"][0]["function"].get("strict").is_none());
    // under auto too, the worker is told what to hold
    let t = tr(request(json!({ "tools": [strict] }))).unwrap();
    assert_eq!(t.chat["strict_tools"], json!(["weather"]));
    for ok in [
        json!({ "tools": [strict] }),
        json!({ "tools": [strict], "tool_choice": { "type": "auto" } }),
        json!({ "tools": [strict], "tool_choice": { "type": "none" } }),
        json!({ "mcp_servers": [], "container": null, "context_management": { "edits": [] },
            "service_tier": "auto", "speed": "fast", "output_config": { "effort": "high" } }),
    ] {
        assert!(tr(request(ok.clone())).is_ok(), "{ok}");
    }
}

#[test]
fn between_tools_is_no_thinking_up_front() {
    let t = tr(request(json!({ "thinking": { "type": "between_tools" } }))).unwrap();
    assert!(!t.thinking);
    assert_eq!(t.chat["enable_thinking"], false);
}

#[test]
fn message_start_counts_the_prompt_and_a_full_context_says_so() {
    let mut a = Answer::new("msg_1".into(), "m".into(), false, vec![]);
    a.prompt_tokens = 17;
    assert_eq!(a.start()["message"]["usage"]["input_tokens"], 17);
    a.push(done(Reason::ContextFull)).unwrap();
    assert_eq!(a.message()["stop_reason"], "model_context_window_exceeded");
}

#[tokio::test]
async fn hidden_thinking_still_pings() {
    // a source that never stops and never says anything a client gets
    let hidden = futures_util::stream::unfold((), |()| async {
        tokio::time::sleep(Duration::from_millis(1)).await;
        let e = GenerateEvent {
            event: Some(Event::Reasoning("hm".into())),
        };
        Some((Ok(e), ()))
    });
    let answer = Answer::new("msg_1".into(), "m".into(), false, vec![]);
    let got: Vec<Value> = stream_events(answer, hidden, Duration::from_millis(20))
        .take(4)
        .collect()
        .await;
    assert_eq!(got[2]["type"], "ping", "{got:?}");
    assert_eq!(got[3]["type"], "ping", "{got:?}");
}

/// What Claude Code sends once its tool search has loaded a tool, and the
/// text-less system messages Pi marks a change of effort with.
#[test]
fn tool_search_results_and_empty_system_messages() {
    let t = tr(request(json!({ "messages": [
        { "role": "user", "content": "fetch it" },
        { "role": "system", "content": [], "output_config": { "effort": "high" } },
        { "role": "assistant", "content": [
            { "type": "tool_use", "id": "t", "name": "ToolSearch", "input": { "query": "x" } } ] },
        { "role": "user", "content": [ { "type": "tool_result", "tool_use_id": "t",
            "content": [ { "type": "tool_reference", "tool_name": "WebFetch" } ] } ] },
        { "role": "system", "content": [] } ] })))
    .unwrap();
    let m = t.chat["messages"].as_array().unwrap();
    let roles: Vec<&str> = m.iter().map(|m| m["role"].as_str().unwrap()).collect();
    assert_eq!(roles, ["user", "assistant", "tool"], "{m:?}");
    assert_eq!(m[2]["content"], "Loaded tool: WebFetch");
}

#[test]
fn images_in_user_messages_and_tool_results() {
    let image = |d: &str| {
        json!({ "type": "image", "cache_control": { "type": "ephemeral" },
            "source": { "type": "base64", "media_type": "image/png", "data": d } })
    };
    let part = |d: &str| json!({ "type": "image", "data": d });
    let text = |t: &str| json!({ "type": "text", "text": t });
    let t = tr(request(json!({ "messages": [
        { "role": "user", "content": [text("a"), text("b"), image("aGk="), text("c")] },
        { "role": "assistant", "content": [
            { "type": "tool_use", "id": "t1", "name": "f", "input": {} },
            { "type": "tool_use", "id": "t2", "name": "f", "input": {} } ] },
        { "role": "user", "content": [
            { "type": "tool_result", "tool_use_id": "t1", "content": [image("eW8=")] },
            { "type": "tool_result", "tool_use_id": "t2", "is_error": true,
              "content": [text("no"), image("aGk=")] } ] },
    ] })))
    .unwrap();
    let m = &t.chat["messages"];
    assert_eq!(
        m[0]["content"],
        json!([text("a\nb"), part("aGk="), text("c")])
    );
    assert_eq!(m[2]["role"], "tool");
    assert_eq!(m[2]["content"], json!([part("eW8=")]));
    assert_eq!(m[3]["content"], json!([text("Error: no"), part("aGk=")]));
}

#[test]
fn images_that_cannot_be_taken_are_refused_with_what_to_send() {
    let user = |block: Value| json!({ "messages": [{ "role": "user", "content": [block] }] });
    let source = |s: Value| user(json!({ "type": "image", "source": s }));
    let data = json!({ "type": "base64", "media_type": "image/png", "data": "aGk=" });
    for (extra, says) in [
        (
            source(json!({ "type": "url", "url": "https://x/a.png" })),
            "base64",
        ),
        (source(json!({ "type": "file", "file_id": "f" })), "base64"),
        (
            source(json!({ "type": "base64", "data": "!!" })),
            "valid base64",
        ),
        (
            source(json!({ "type": "base64", "media_type": "audio/wav", "data": "aGk=" })),
            "image type",
        ),
        (source(json!({ "type": "base64" })), "data is missing"),
        (user(json!({ "type": "document" })), "text block"),
        (
            json!({ "system": [{ "type": "image", "source": data }] }),
            "user message",
        ),
        (
            json!({ "messages": [{ "role": "assistant", "content": [
                { "type": "image", "source": data } ] }] }),
            "user message",
        ),
    ] {
        let e = tr(request(extra.clone())).unwrap_err();
        assert_eq!(e.0, 400, "{extra}");
        assert!(e.1.contains(says), "{extra}: {}", e.1);
    }
}
