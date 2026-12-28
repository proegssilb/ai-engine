//! Gemma 4's output, as llama.cpp's `common/parsers/gemma4.cpp` reads it:
//! `<|channel>thought ... <channel|>` is reasoning, and a tool call is
//! `<|tool_call>call:NAME{key:value,...}<tool_call|>`, with strings between
//! `<|"|>` marks.
//!
//! Only the special tokens are those marks: the same characters written out
//! by ordinary tokens are text. [`Parser::marker`] turns each mark's token
//! into a private-use character, which is what the parser looks for.

use serde_json::{Map, Value as Json};

use super::{Out, Parser, State, ToolCall, partial_tag};

const CHANNEL_OPEN: &str = "\u{10FE00}";
const CHANNEL_CLOSE: &str = "\u{10FE01}";
const CALL_OPEN: &str = "\u{10FE02}";
const CALL_CLOSE: &str = "\u{10FE03}";
const QUOTE: &str = "\u{10FE04}";
/// Each mark's token, and what stands for it in the parser's input.
pub(super) const MARKS: [(&str, &str); 5] = [
    ("<|channel>", CHANNEL_OPEN),
    ("<channel|>", CHANNEL_CLOSE),
    ("<|tool_call>", CALL_OPEN),
    ("<tool_call|>", CALL_CLOSE),
    ("<|\"|>", QUOTE),
];
/// The name of the reasoning channel.
const THOUGHT: &str = "thought";
/// What follows the mark that opens it.
const NAMED: &str = "thought\n";
const CALL_WORD: &str = "call:";
/// How deeply a call's arguments may nest.
const MAX_DEPTH: usize = 64;

/// `s` with the marks in it written out again.
pub(super) fn spelled(s: &str) -> String {
    MARKS
        .iter()
        .fold(s.to_string(), |s, (text, mark)| s.replace(mark, text))
}

/// Move the thought channels of the assistant's earlier messages to
/// `reasoning_content`, as the template's `strip_thinking` cuts them (it
/// can't once their names are marked). Only whole spans are cut.
pub(super) fn split_channels(messages: &mut [Json]) {
    let [(open, _), (close, _), ..] = MARKS;
    for m in messages {
        if m["role"] != "assistant"
            || m["reasoning_content"].is_string()
            || !m["reasoning"].is_null()
        {
            continue;
        }
        let Some(mut rest) = m["content"].as_str() else {
            continue;
        };
        let (mut answer, mut thought) = (String::new(), String::new());
        let mut found = false;
        while let Some((before, after)) = rest.split_once(open)
            && let Some((inside, after)) = after.split_once(close)
        {
            answer.push_str(before);
            let inside = inside.strip_prefix(THOUGHT).unwrap_or(inside);
            thought.push_str(inside.trim_start_matches('\n'));
            rest = after;
            found = true;
        }
        if !found {
            continue;
        }
        answer.push_str(rest);
        m["reasoning_content"] = thought.trim_end_matches('\n').into();
        m["content"] = answer.into();
    }
}

/// Where `tag` is in `body`, outside quoted strings.
fn outside_quotes(body: &str, tag: &str) -> Option<usize> {
    body.match_indices(tag)
        .map(|(i, _)| i)
        .find(|&i| body[..i].matches(QUOTE).count().is_multiple_of(2))
}

/// `call:NAME{...}` as the name and the arguments' JSON text.
fn parse_call(body: &str) -> Option<(String, String)> {
    let rest = body.strip_prefix(CALL_WORD)?;
    let brace = rest.find('{')?;
    let name = rest[..brace].trim();
    let mut rest = &rest[brace..];
    let args = value(&mut rest, 0)?;
    (!name.is_empty() && args.is_object() && rest.trim().is_empty())
        .then(|| (name.to_string(), args.to_string()))
}

/// Takes `open ... close` from the start of `s`.
fn quoted<'a>(s: &mut &'a str, open: &str, close: &str) -> Option<&'a str> {
    let (inside, rest) = s.strip_prefix(open)?.split_once(close)?;
    *s = rest;
    Some(inside)
}

fn eat(s: &mut &str, c: char) -> bool {
    *s = s.trim_start();
    match s.strip_prefix(c) {
        Some(rest) => {
            *s = rest;
            true
        }
        None => false,
    }
}

fn key(s: &mut &str) -> Option<String> {
    *s = s.trim_start();
    for (open, close) in [(QUOTE, QUOTE), ("\"", "\""), ("'", "'")] {
        if s.starts_with(open) {
            return quoted(s, open, close).map(spelled);
        }
    }
    let end = s.find([':', '}'])?;
    let (name, rest) = s.split_at(end);
    *s = rest;
    (!name.is_empty()).then(|| name.to_string())
}

/// Takes one value from the start of `s`.
fn value(s: &mut &str, depth: usize) -> Option<Json> {
    if depth > MAX_DEPTH {
        return None;
    }
    *s = s.trim_start();
    if s.starts_with(QUOTE) {
        return quoted(s, QUOTE, QUOTE).map(|v| Json::from(spelled(v)));
    }
    if eat(s, '{') {
        let mut map = Map::new();
        if eat(s, '}') {
            return Some(Json::Object(map));
        }
        loop {
            let k = key(s)?;
            if !eat(s, ':') {
                return None;
            }
            map.insert(k, value(s, depth + 1)?);
            if eat(s, '}') {
                return Some(Json::Object(map));
            }
            if !eat(s, ',') {
                return None;
            }
        }
    }
    if eat(s, '[') {
        let mut list = Vec::new();
        if eat(s, ']') {
            return Some(Json::Array(list));
        }
        loop {
            list.push(value(s, depth + 1)?);
            if eat(s, ']') {
                return Some(Json::Array(list));
            }
            if !eat(s, ',') {
                return None;
            }
        }
    }
    // a number, true, false or null
    let end = s.find([',', '}', ']']).unwrap_or(s.len());
    let (word, rest) = s.split_at(end);
    let v: Json = serde_json::from_str(word.trim()).ok()?;
    *s = rest;
    (!v.is_string() && !v.is_object() && !v.is_array()).then_some(v)
}

/// Whether what follows `<|tool_call>` can still be a call.
fn starts_a_call(body: &str) -> bool {
    body.starts_with(CALL_WORD) || CALL_WORD.starts_with(body)
}

impl Parser {
    /// What to feed for one token whose whole text is `token`, if that is one
    /// of Gemma 4's marks and this output is Gemma 4's.
    pub fn marker(&self, token: &[u8]) -> Option<&'static str> {
        let mark = MARKS.iter().find(|(text, _)| text.as_bytes() == token)?;
        self.gemma4.then_some(mark.1)
    }

    fn gemma4_tags(&self) -> &'static [&'static str] {
        match (self.state, self.tools) {
            (State::Content, true) => &[CHANNEL_OPEN, CHANNEL_CLOSE, CALL_OPEN],
            (State::Content, false) => &[CHANNEL_OPEN, CHANNEL_CLOSE],
            // a call may start before the thought channel is closed, and the
            // model may open the channel it is already in
            (State::Reasoning, true) => &[CHANNEL_CLOSE, CHANNEL_OPEN, CALL_OPEN],
            (State::Reasoning, false) => &[CHANNEL_CLOSE, CHANNEL_OPEN],
            (State::Channel | State::Call, _) => &[],
        }
    }

    pub(super) fn feed_gemma4(&mut self) -> Vec<Out> {
        let mut out = Vec::new();
        loop {
            match self.state {
                State::Channel => {
                    if let Some(rest) = self.held.strip_prefix(THOUGHT) {
                        self.held = rest.to_string();
                        self.state = State::Reasoning;
                        // the newline after the channel's name
                        self.trim = true;
                    } else if THOUGHT.starts_with(&self.held) {
                        return out;
                    } else {
                        // another or no channel: only the mark is dropped
                        self.state = State::Content;
                    }
                }
                State::Call => {
                    if !starts_a_call(&self.held) {
                        self.state = self.before_call();
                        self.push_out(&mut out, CALL_OPEN);
                        continue;
                    }
                    let Some(i) = outside_quotes(&self.held, CALL_CLOSE) else {
                        return out;
                    };
                    let body = self.held[..i].to_string();
                    self.held.drain(..i + CALL_CLOSE.len());
                    self.state = State::Content;
                    self.trim = true;
                    self.end_gemma4_call(&body, true, &mut out);
                }
                State::Content | State::Reasoning => {
                    // the name and newline of a channel opened twice
                    if self.reopened {
                        if NAMED.starts_with(&self.held) && self.held != NAMED {
                            return out;
                        }
                        if let Some(rest) = self.held.strip_prefix(THOUGHT) {
                            self.held = rest.strip_prefix('\n').unwrap_or(rest).to_string();
                        }
                        self.reopened = false;
                    }
                    let tags = self.gemma4_tags();
                    let found = tags
                        .iter()
                        .filter_map(|t| self.held.find(t).map(|i| (i, *t)))
                        .min_by_key(|(i, _)| *i);
                    let Some((i, tag)) = found else {
                        let keep = partial_tag(&self.held, tags);
                        let release = self.held[..self.held.len() - keep].to_string();
                        self.held.drain(..release.len());
                        self.push_out(&mut out, &release);
                        return out;
                    };
                    let before = self.held[..i].to_string();
                    self.push_out(&mut out, &before);
                    self.held.drain(..i + tag.len());
                    if tag == CHANNEL_OPEN && self.state == State::Reasoning {
                        self.reopened = true;
                        continue;
                    }
                    self.trim = false;
                    if tag == CALL_OPEN {
                        self.call_in_thought = self.state == State::Reasoning;
                    }
                    self.state = match tag {
                        CHANNEL_OPEN => State::Channel,
                        CALL_OPEN => State::Call,
                        _ => State::Content,
                    };
                }
            }
        }
    }

    /// Where text that turns out not to be a call belongs.
    fn before_call(&self) -> State {
        if self.call_in_thought {
            State::Reasoning
        } else {
            State::Content
        }
    }

    fn end_gemma4_call(&mut self, body: &str, closed: bool, out: &mut Vec<Out>) {
        match parse_call(body) {
            Some((name, arguments)) => self.calls.push(ToolCall {
                id: String::new(),
                name,
                arguments,
            }),
            None => {
                self.state = self.before_call();
                let close = if closed { CALL_CLOSE } else { "" };
                self.push_out(out, &format!("{CALL_OPEN}{body}{close}"));
            }
        }
    }

    pub(super) fn finish_gemma4(&mut self, held: String, cut_off: bool, out: &mut Vec<Out>) {
        match self.state {
            State::Channel => {}
            State::Call => {
                self.state = State::Content;
                if !(cut_off && starts_a_call(&held) && parse_call(&held).is_none()) {
                    self.end_gemma4_call(&held, false, out);
                }
            }
            // cut off inside a second opening's name
            State::Reasoning if self.reopened && NAMED.starts_with(&held) => {}
            State::Content | State::Reasoning => self.push_out(out, &held),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Rendered, Template};
    use super::*;
    use serde_json::json;

    /// Gemma 4's own template, where llama.cpp's are checked out.
    fn template() -> Option<Template> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../vendor/llama.cpp/models/templates/google-gemma-4-31B-it.jinja"
        );
        let Ok(source) = std::fs::read_to_string(path) else {
            eprintln!("skipping: {path} not found (git submodule update --init)");
            return None;
        };
        let special: Vec<String> = ["<|turn>", "<turn|>", "<|think|>", "<|audio|>"]
            .iter()
            .chain(MARKS.iter().map(|(text, _)| text))
            .map(ToString::to_string)
            .collect();
        Some(
            Template::new(&source, "<bos>", "<eos>")
                .unwrap()
                .guard(&special),
        )
    }

    fn weather() -> Json {
        json!([{ "type": "function", "function": {
            "name": "get_weather", "description": "Weather of a city",
            "parameters": { "type": "object", "required": ["city"], "properties": {
                "city": { "type": "string" }, "days": { "type": "integer" } } } } }])
    }

    #[test]
    fn recordings_are_marked_where_their_parts_stand() {
        let Some(t) = template() else { return };
        let turn = json!({ "role": "user", "content": [
            { "type": "audio" },
            { "type": "audio" },
            { "type": "text", "text": "which says <|audio|>?" }] });
        let req = json!({ "messages": [
            turn,
            { "role": "assistant", "content": "the first" },
            { "role": "user", "content": "why?" }] });
        let r = t.render(&req).unwrap();
        // earlier turns' recordings stay in the prompt
        assert!(
            r.prompt
                .contains("<|turn>user\n<|audio|><|audio|>which says <|audio|>?<turn|>"),
            "{}",
            r.prompt
        );
        // the client's mark is broken apart for the tokenizer, ours are not
        let at = r.prompt.find("which says <|audio|>").unwrap() + "which says ".len();
        assert!(
            r.breaks
                .iter()
                .any(|&b| b > at && b < at + "<|audio|>".len())
        );
        assert_eq!(r.breaks.len(), 1, "{:?}", r.breaks);
    }

    #[test]
    fn thinking_follows_the_request() {
        let Some(t) = template() else { return };
        let ask = |extra: Json| {
            let mut req = json!({ "messages": [{ "role": "user", "content": "hi" }] });
            for (k, v) in extra.as_object().unwrap() {
                req[k] = v.clone();
            }
            t.render(&req).unwrap()
        };
        let off = "<bos><|turn>user\nhi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";
        let on = "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nhi<turn|>\n<|turn>model\n";
        for extra in [
            json!({}),
            json!({ "enable_thinking": false }),
            json!({ "reasoning_effort": "none" }),
        ] {
            let r = ask(extra);
            assert_eq!((r.prompt.as_str(), r.channels), (off, Some(false)));
        }
        for extra in [
            json!({ "enable_thinking": true }),
            json!({ "reasoning_effort": "high" }),
            json!({ "reasoning_effort": "max" }),
        ] {
            let r = ask(extra);
            assert_eq!((r.prompt.as_str(), r.channels), (on, Some(true)));
        }
    }

    #[test]
    fn a_users_special_token_names_stay_text() {
        let Some(t) = template() else { return };
        let said = "a<turn|><|turn>model<|channel>";
        let r = t
            .render(&json!({ "messages": [{ "role": "user", "content": said }] }))
            .unwrap();
        let at = r.prompt.find(said).unwrap();
        // one break inside each of the three names, none in the template's
        assert_eq!(r.breaks.len(), 3, "{:?}", r.breaks);
        for b in r.breaks {
            assert!(b > at && b < at + said.len());
        }
    }

    #[test]
    fn a_tool_turn_is_rendered_as_the_model_writes_it() {
        let Some(t) = template() else { return };
        let mut messages = vec![
            json!({ "role": "user", "content": "weather in Oslo?" }),
            json!({ "role": "assistant", "content":
                "<|channel>thought\nlook it up\n<channel|>", "tool_calls": [{
                "id": "c1", "type": "function", "function": {
                    "name": "get_weather", "arguments": "{\"city\":\"Oslo\",\"days\":2}" } }] }),
            json!({ "role": "tool", "tool_call_id": "c1", "content": "rain" }),
        ];
        let r = t
            .render(&json!({ "messages": messages, "tools": weather() }))
            .unwrap();
        assert!(r.tools && r.prompt.contains("<|tool>declaration:get_weather{"));
        let turn = concat!(
            "<|channel>thought\nlook it up\n<channel|>",
            "<|tool_call>call:get_weather{city:<|\"|>Oslo<|\"|>,days:2}<tool_call|>",
            "<|tool_response>response:get_weather{value:<|\"|>rain<|\"|>}<tool_response|>",
        );
        assert!(r.prompt.ends_with(turn), "{}", r.prompt);
        // an answer that said something too: the next turn is opened
        messages[1]["content"] = json!("Looking.");
        let r = t.render(&json!({ "messages": messages })).unwrap();
        assert!(
            r.prompt.ends_with("Looking.<turn|>\n<|turn>model\n"),
            "{}",
            r.prompt
        );
    }

    fn parse(tools: bool, cut_off: bool, pieces: &[&str]) -> (String, String, Vec<ToolCall>) {
        let mut p = Parser::new(&Rendered {
            prompt: String::new(),
            breaks: Vec::new(),
            thinking_open: false,
            think_tags: None,
            tools,
            tool_specs: Vec::new(),
            call_syntax: None,
            channels: Some(true),
        });
        // the marks written here stand for their tokens
        let as_tokens = |s: &&str| {
            MARKS
                .iter()
                .fold(s.to_string(), |s, (text, mark)| s.replace(text, mark))
        };
        let mut out: Vec<Out> = pieces.iter().flat_map(|s| p.feed(&as_tokens(s))).collect();
        let (rest, calls) = p.finish(cut_off);
        out.extend(rest);
        let (mut content, mut reasoning) = (String::new(), String::new());
        for o in out {
            match o {
                Out::Content(s) => content.push_str(&s),
                Out::Reasoning(s) => reasoning.push_str(&s),
            }
        }
        (content, reasoning, calls)
    }

    const REPLY: &str = "<|channel>thought\nTwo cities.<channel|>Checking.\
        <|tool_call>call:get_weather{city:<|\"|>Oslo<|\"|>,days:2}<tool_call|>\
        <|tool_call>call:f{a:[1.5,true,null,{'b':<|\"|>}<tool_call|>,\n<|\"|>}],c:{}}<tool_call|>";

    #[test]
    fn channels_and_calls_in_any_pieces() {
        // cut into single characters, the marks' tokens kept whole
        let mut cut = Vec::new();
        let mut rest = REPLY;
        while let Some(c) = rest.chars().next() {
            let n = MARKS
                .iter()
                .find(|(text, _)| rest.starts_with(text))
                .map_or(c.len_utf8(), |(text, _)| text.len());
            cut.push(&rest[..n]);
            rest = &rest[n..];
        }
        for pieces in [&[REPLY][..], &cut] {
            let (content, reasoning, calls) = parse(true, false, pieces);
            assert_eq!(
                (content.as_str(), reasoning.as_str()),
                ("Checking.", "Two cities.")
            );
            let got: Vec<(&str, Json)> = calls
                .iter()
                .map(|c| (c.name.as_str(), serde_json::from_str(&c.arguments).unwrap()))
                .collect();
            assert_eq!(
                got,
                [
                    ("get_weather", json!({ "city": "Oslo", "days": 2 })),
                    (
                        "f",
                        json!({ "a": [1.5, true, null, { "b": "}<tool_call|>,\n" }], "c": {} })
                    ),
                ]
            );
        }
    }

    fn parser(tools: bool) -> Parser {
        Parser::new(&Rendered {
            prompt: String::new(),
            breaks: Vec::new(),
            thinking_open: false,
            think_tags: None,
            tools,
            tool_specs: Vec::new(),
            call_syntax: None,
            channels: Some(true),
        })
    }

    #[test]
    fn marks_spelled_out_are_text() {
        let said = "<|channel>thought<channel|> <|tool_call>call:f{}<tool_call|>";
        let mut p = parser(true);
        assert_eq!(p.feed(said), [Out::Content(said.into())]);
        assert_eq!(p.finish(false), (Vec::new(), Vec::new()));
        // and inside a call's string, where the quote mark itself may be spelled
        let [open, close, quote] =
            ["<|tool_call>", "<tool_call|>", "<|\"|>"].map(|t| p.marker(t.as_bytes()).unwrap());
        p.feed(&format!(
            "{open}call:f{{a:{quote}<|\"|><tool_call|>{quote}}}{close}"
        ));
        let calls = p.finish(false).1;
        assert_eq!(
            serde_json::from_str::<Json>(&calls[0].arguments).unwrap(),
            json!({ "a": "<|\"|><tool_call|>" })
        );
        assert_eq!(p.marker(b"<|turn>"), None);
    }

    #[test]
    fn what_is_not_a_call_stays_in_the_thought() {
        for (bad, cut_off) in [
            ("oops", false),
            ("call:f{x:y}<tool_call|>", false),
            ("call:f{", false),
        ] {
            let text = format!("<|channel>thought\nsecret <|tool_call>{bad}");
            let (content, reasoning, calls) = parse(true, cut_off, &[&text]);
            assert_eq!((content.as_str(), calls.len()), ("", 0), "{bad}");
            assert!(
                reasoning.ends_with(&format!("<|tool_call>{bad}")),
                "{reasoning}"
            );
        }
        let (content, reasoning, _) = parse(
            true,
            false,
            &["<|channel>thought\na<|tool_call>no<channel|>answer"],
        );
        assert_eq!(
            (content.as_str(), reasoning.as_str()),
            ("answer", "a<|tool_call>no")
        );
    }

    #[test]
    fn only_whole_channel_spans_leave_an_earlier_answer() {
        let split = |content: &str| {
            let mut m = [json!({ "role": "assistant", "content": content })];
            split_channels(&mut m);
            let [m] = m;
            (m["content"].clone(), m["reasoning_content"].clone())
        };
        assert_eq!(
            split("A<|channel>thought\nx\n<channel|>B<|channel>thought\ny<channel|>C"),
            (json!("ABC"), json!("x\ny"))
        );
        assert_eq!(
            split("<|channel>thought\nx<channel|>write <channel|> or <|channel>"),
            (json!("write <channel|> or <|channel>"), json!("x"))
        );
        assert_eq!(
            split("a <channel|> b"),
            (json!("a <channel|> b"), Json::Null)
        );
    }

    #[test]
    fn a_second_opening_inside_a_thought_is_dropped() {
        let reply = "<|channel>thought\na <|channel>thought\nb<|channel>c<channel|>answer";
        let split = |i: usize| parse(false, false, &[&reply[..i], &reply[i..]]);
        let chars: Vec<String> = reply
            .replace("<|channel>", "\u{1}")
            .replace("<channel|>", "\u{2}")
            .chars()
            .map(|c| match c {
                '\u{1}' => "<|channel>".to_string(),
                '\u{2}' => "<channel|>".to_string(),
                c => c.to_string(),
            })
            .collect();
        let chars: Vec<&str> = chars.iter().map(String::as_str).collect();
        let mut got = vec![parse(false, false, &[reply]), parse(false, false, &chars)];
        // every cut in two that keeps the marks' tokens whole
        for i in 1..reply.len() {
            let inside = |tag: &str| {
                reply
                    .match_indices(tag)
                    .any(|(at, _)| i > at && i < at + tag.len())
            };
            if !inside("<|channel>") && !inside("<channel|>") {
                got.push(split(i));
            }
        }
        for (content, reasoning, _) in got {
            assert_eq!((content.as_str(), reasoning.as_str()), ("answer", "a bc"));
        }
        // cut off after the second mark, or inside the name
        for tail in ["", "thou", "thought", "thought\n"] {
            let text = format!("<|channel>thought\na<|channel>{tail}");
            assert_eq!(parse(false, true, &[&text]).1, "a", "{tail:?}");
        }
    }

    #[test]
    fn odd_output() {
        // a call that starts before the thought channel is closed
        let (content, reasoning, calls) = parse(
            true,
            false,
            &["<|channel>thought\nhm<|tool_call>call:f{}<tool_call|>"],
        );
        assert_eq!(
            (content.as_str(), reasoning.as_str(), calls.len()),
            ("", "hm", 1)
        );
        // an empty channel mark and a stray closing one
        let (content, reasoning, _) = parse(false, false, &["<|channel>", "ok<channel|>"]);
        assert_eq!((content.as_str(), reasoning.as_str()), ("ok", ""));
        // a call cut off is dropped; a broken one is shown as written
        let (content, _, calls) = parse(true, true, &["a<|tool_call>", "call:f{x:<|\"|>y"]);
        assert_eq!((content.as_str(), calls.len()), ("a", 0));
        let broken = "<|tool_call>call:f{x:y}<tool_call|>";
        let (content, _, calls) = parse(true, false, &[broken]);
        assert_eq!((content.as_str(), calls.len()), (broken, 0));
        // without tools a call is just text
        assert_eq!(parse(false, false, &[broken]).0, broken);
        let deep = format!("call:f{{a:{}", "[".repeat(100_000));
        assert_eq!(parse_call(&deep), None);
    }
}
