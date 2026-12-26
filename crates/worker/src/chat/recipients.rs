//! Output in the recipient protocol (Meta's Muse Glimmer): a turn is one or
//! more messages, `<|start|>assistant to=RECIPIENT<|message|>BODY`, ended by
//! `<|eom|>` when another follows and by the end-of-generation `<|eot|>`
//! when none does. `to=self` is reasoning, `to=user` (or no recipient) the
//! answer, and any other recipient a tool call:
//!
//! ```text
//! <atem:function_calls>
//! <atem:invoke name="RECIPIENT">
//! <atem:parameter name="KEY">VALUE</atem:parameter>
//! </atem:invoke>
//! </atem:function_calls>
//! ```
//!
//! The generation prompt ends at `<|start|>assistant`, so the output starts
//! at the first recipient. llama.cpp reads the same in
//! `common/parsers/muse-glimmer.cpp`.

use serde_json::{Map, Value as Json};

use super::{Out, ToolCall, partial_tag, typed_value};

const START: &str = "<|start|>assistant";
const MESSAGE: &str = "<|message|>";
const EOM: &str = "<|eom|>";
const TO: &str = " to=";
const CALLS_OPEN: &str = "<atem:function_calls>";
const CALLS_CLOSE: &str = "</atem:function_calls>";
const INVOKE_OPEN: &str = "<atem:invoke name=\"";
const INVOKE_CLOSE: &str = "</atem:invoke>";
const PARAMETER_OPEN: &str = "<atem:parameter name=\"";
const PARAMETER_CLOSE: &str = "</atem:parameter>";
/// The longest recipient a header is waited for.
const MAX_RECIPIENT: usize = 256;

/// The special tokens whose text the parser needs to see.
pub(super) const TAGS: &[&str] = &["<|start|>", MESSAGE, EOM];

/// How a template says it writes this protocol: by its source, as llama.cpp
/// tells it apart. Muse Spark's, which also has a `commentary` recipient and
/// escapes its markup differently, is not taken for it.
pub(super) fn detected(source: &str) -> bool {
    source.contains(CALLS_OPEN) && source.contains(EOM) && !source.contains("to=commentary")
}

enum At {
    /// Before a message's body: at its recipient.
    Header,
    Reasoning,
    Content,
    /// A message to this tool, buffered until it ends.
    Call(String),
}

enum Header<'a> {
    /// It may still become one.
    Partial,
    /// The recipient (empty: none said) and the header's length.
    Whole(&'a str, usize),
    No,
}

/// Read `[<|start|>assistant][ to=NAME]<|message|>` at the start of `s`.
fn header(s: &str) -> Header<'_> {
    if START.starts_with(s) {
        return Header::Partial;
    }
    let rest = s.strip_prefix(START).unwrap_or(s);
    let done = |name, after: &str| Header::Whole(name, s.len() - after.len());
    if let Some(after) = rest.strip_prefix(MESSAGE) {
        return done("", after);
    }
    let Some(to) = rest.strip_prefix(TO) else {
        return if MESSAGE.starts_with(rest) || TO.starts_with(rest) {
            Header::Partial
        } else {
            Header::No
        };
    };
    let end = to.find(|c: char| c == '<' || c.is_whitespace());
    let (name, after) = to.split_at(end.unwrap_or(to.len()));
    if name.len() > MAX_RECIPIENT {
        return Header::No;
    }
    if !name.is_empty()
        && let Some(body) = after.strip_prefix(MESSAGE)
    {
        return done(name, body);
    }
    if after.is_empty() || (!name.is_empty() && MESSAGE.starts_with(after)) {
        Header::Partial
    } else {
        Header::No
    }
}

/// The body of a message to the tool `name`: one complete invocation of it
/// and nothing else. A value is text unless the tool declares its parameter
/// as something else and the text parses as that.
fn parse_call(name: &str, body: &str, tools: &[Json]) -> Option<String> {
    let mut rest = body
        .trim_start()
        .strip_prefix(CALLS_OPEN)?
        .trim_start()
        .strip_prefix(INVOKE_OPEN)?
        .strip_prefix(name)?
        .strip_prefix("\">")?
        .trim_start();
    let mut args = Map::new();
    while let Some(after) = rest.strip_prefix(PARAMETER_OPEN) {
        let (key, after) = after.split_once("\">")?;
        if key.contains(['"', '<', '\n']) {
            return None;
        }
        // the value is exactly what is between the tags: nothing is trimmed
        let (value, after) = after.split_once(PARAMETER_CLOSE)?;
        args.insert(key.to_string(), typed_value(tools, name, key, value));
        rest = after.trim_start();
    }
    let end = rest
        .strip_prefix(INVOKE_CLOSE)?
        .trim_start()
        .strip_prefix(CALLS_CLOSE)?;
    end.trim()
        .is_empty()
        .then(|| Json::Object(args).to_string())
}

/// Splits this protocol's output into answer, reasoning and tool calls as
/// it comes.
pub(super) struct Recipients {
    at: At,
    held: String,
    tools: bool,
    tool_specs: Vec<Json>,
    calls: Vec<ToolCall>,
}

impl Recipients {
    pub(super) fn new(tools: bool, tool_specs: Vec<Json>) -> Recipients {
        Recipients {
            at: At::Header,
            held: String::new(),
            tools,
            tool_specs,
            calls: Vec::new(),
        }
    }

    pub(super) fn called(&self) -> bool {
        !self.calls.is_empty()
    }

    fn push_out(&self, out: &mut Vec<Out>, text: String) {
        if text.is_empty() {
            return;
        }
        out.push(match self.at {
            At::Reasoning => Out::Reasoning(text),
            _ => Out::Content(text),
        });
    }

    pub(super) fn feed(&mut self, text: &str) -> Vec<Out> {
        self.held.push_str(text);
        let mut out = Vec::new();
        loop {
            if let At::Header = self.at {
                match header(&self.held) {
                    Header::Partial => return out,
                    // no header where one belongs: it is all answer
                    Header::No => self.at = At::Content,
                    Header::Whole(name, len) => {
                        let name = name.to_string();
                        let written: String = self.held.drain(..len).collect();
                        self.at = match name.as_str() {
                            "" | "user" => At::Content,
                            "self" => At::Reasoning,
                            _ if self.tools => At::Call(name),
                            // no tools were offered: only text that looks
                            // like a call
                            _ => {
                                let written = written.strip_prefix(START).unwrap_or(&written);
                                out.push(Out::Content(written.to_string()));
                                At::Content
                            }
                        };
                    }
                }
                continue;
            }
            let end = self.held.find(EOM);
            if let At::Call(name) = &self.at {
                let Some(end) = end else {
                    return out;
                };
                let name = name.clone();
                let body: String = self.held.drain(..end).collect();
                self.held.drain(..EOM.len());
                self.end_call(name, &body, EOM, &mut out);
            } else {
                let release = match end {
                    Some(end) => end,
                    None => self.held.len() - partial_tag(&self.held, &[EOM]),
                };
                let text = self.held.drain(..release).collect();
                self.push_out(&mut out, text);
                if end.is_none() {
                    return out;
                }
                self.held.drain(..EOM.len());
            }
            self.at = At::Header;
        }
    }

    /// A message to a tool has ended, with `close` as written after it.
    fn end_call(&mut self, name: String, body: &str, close: &str, out: &mut Vec<Out>) {
        match parse_call(&name, body, &self.tool_specs) {
            // the API layer gives it a unique id
            Some(arguments) => self.calls.push(ToolCall {
                id: String::new(),
                name,
                arguments,
            }),
            // not a call after all: show it as it was written
            None => {
                self.at = At::Content;
                self.push_out(out, format!("{TO}{name}{MESSAGE}{body}{close}"));
            }
        }
    }

    /// The end of the output, as [`super::Parser::finish`].
    pub(super) fn finish(&mut self, cut_off: bool) -> (Vec<Out>, Vec<ToolCall>) {
        let held = std::mem::take(&mut self.held);
        let mut out = Vec::new();
        match std::mem::replace(&mut self.at, At::Header) {
            // a header that never finished is markup, not an answer
            At::Header if cut_off || START.starts_with(&held) => {}
            At::Call(name) if cut_off && parse_call(&name, &held, &self.tool_specs).is_none() => {}
            At::Call(name) => self.end_call(name, &held, "", &mut out),
            // the start of `<|eom|>` itself
            _ if cut_off && held.len() > 2 && EOM.starts_with(&held) => {}
            at => {
                self.at = at;
                self.push_out(&mut out, held);
            }
        }
        (out, std::mem::take(&mut self.calls))
    }
}
