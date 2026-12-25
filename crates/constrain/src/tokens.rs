//! The token mask: which of a model's tokens may come next.

use std::sync::Arc;

use aie_backend::{Constraint, Token};

use crate::calls::{CALL_CLOSE, CALL_OPEN, FUNCTION_OPEN};
use crate::matcher::{Matcher, State, step_all, takes_any_text};
use crate::schema::Schema;

const THINK_OPEN: &[u8] = b"<think>";
const THINK_CLOSE: &[u8] = b"</think>";

struct Sorted {
    token: Token,
    shared: u32,
    /// Whole UTF-8 with no quote, backslash or control byte.
    text: bool,
    /// Characters, if `text`.
    chars: u32,
    /// Has a `>`, so it may complete a tag a tool call's strings can't hold.
    closes: bool,
}

/// A model's tokens as the mask needs them. Built once per model.
pub struct Vocab {
    /// Bytes of each token as it appears in output; empty for control tokens
    /// and ids with no text.
    bytes: Vec<Vec<u8>>,
    eog: Vec<bool>,
    eog_ids: Vec<Token>,
    /// The tokens that may appear inside the JSON, sorted by their bytes,
    /// each with the length of the start it shares with the one before: a
    /// trie, flattened.
    sorted: Vec<Sorted>,
    think_open: Option<Token>,
    think_close: Option<Token>,
    call_open: Option<Token>,
    call_close: Option<Token>,
}

impl Vocab {
    /// The bytes of a token as it appears in output; `None` for an id
    /// outside the vocabulary.
    pub(crate) fn bytes(&self, token: Token) -> Option<&[u8]> {
        let i = usize::try_from(token).ok()?;
        self.bytes.get(i).map(Vec::as_slice)
    }

    pub(crate) fn len(&self) -> usize {
        self.bytes.len()
    }

    /// The model's `</think>` token, if it has one.
    pub(crate) fn think_close(&self) -> Option<Token> {
        self.think_close
    }

    /// `piece(t, special)` is [`aie_backend::Model::piece`].
    pub fn new(
        n_vocab: usize,
        piece: impl Fn(Token, bool) -> Vec<u8>,
        is_eog: impl Fn(Token) -> bool,
    ) -> Vocab {
        let mut bytes = Vec::with_capacity(n_vocab);
        let mut eog = Vec::with_capacity(n_vocab);
        let (mut think_open, mut think_close) = (None, None);
        let (mut call_open, mut call_close) = (None, None);
        let mut order = Vec::new();
        for t in 0..n_vocab as Token {
            let mut b = piece(t, false);
            let shown = if b.is_empty() {
                piece(t, true)
            } else {
                b.clone()
            };
            let tag = match shown.as_slice() {
                THINK_OPEN => Some(&mut think_open),
                THINK_CLOSE => Some(&mut think_close),
                x if x == CALL_OPEN.as_bytes() => Some(&mut call_open),
                x if x == CALL_CLOSE.as_bytes() => Some(&mut call_close),
                _ => None,
            };
            let is_tag = tag.is_some();
            if let Some(tag) = tag {
                *tag = Some(t);
                b = shown;
            }
            eog.push(is_eog(t));
            if !b.is_empty() && !is_tag && !is_eog(t) {
                order.push(t);
            }
            bytes.push(b);
        }
        order.sort_by(|&a, &b| bytes[a as usize].cmp(&bytes[b as usize]));
        let mut last: &[u8] = &[];
        let sorted = order
            .into_iter()
            .map(|t| {
                let b = &bytes[t as usize];
                let shared = last.iter().zip(b).take_while(|(a, b)| a == b).count();
                last = b;
                let text = std::str::from_utf8(b).is_ok()
                    && !b.iter().any(|&c| c < 0x20 || c == b'"' || c == b'\\');
                Sorted {
                    token: t,
                    shared: shared as u32,
                    text,
                    chars: b.iter().filter(|&&c| c & 0xc0 != 0x80).count() as u32,
                    closes: b.contains(&b'>'),
                }
            })
            .collect();
        let eog_ids = (0..n_vocab as Token).filter(|&t| eog[t as usize]).collect();
        Vocab {
            bytes,
            eog,
            eog_ids,
            sorted,
            think_open,
            think_close,
            call_open,
            call_close,
        }
    }
}

/// Where the output starts, from the rendered prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Start {
    /// Inside a `<think>` block the template opened: free until `</think>`.
    Reasoning,
    /// At the answer. With `may_think`, the model may still open `<think>`
    /// itself first (Qwen 3).
    Answer { may_think: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Reasoning,
    Answer,
    /// A tool call: not constrained.
    Call,
    /// Free answer, watched for the start of a tool call (the tag, then
    /// what the output parser reads as a call): it is held to the call
    /// grammar.
    Open,
}

/// The constraint for one generation.
pub struct TokenConstraint {
    vocab: Arc<Vocab>,
    matcher: Matcher,
    phase: Phase,
    may_think: bool,
    /// The request offers tools, so the answer may be a tool call instead.
    tools: bool,
    /// The answer must be tool calls, so their tags are part of the grammar.
    forced: bool,
    /// The grammar of the model's own calls, where some tool is `strict`.
    calls: Option<Schema>,
    /// The answer outside calls is held to a schema.
    structured: bool,
    /// Inside a call the model chose to make: the answer goes on after it.
    in_call: bool,
    /// Whether any byte of the answer but whitespace has been read.
    begun: bool,
    /// The end of the text so far, to find a tag across tokens.
    tail: Vec<u8>,
    /// The last walk over the vocabulary and the states it was for. The
    /// states stay the same from token to token inside a string, so a
    /// sampler that needs the whole mask (`top_k` 0) walks once per string.
    last: (Vec<State>, Vec<Token>),
    /// Buffers for the walk over the vocabulary, one per depth.
    walk: Vec<Vec<State>>,
}

impl TokenConstraint {
    pub fn new(vocab: Arc<Vocab>, schema: Schema, start: Start, tools: bool) -> TokenConstraint {
        TokenConstraint {
            vocab,
            matcher: Matcher::new(schema),
            phase: match start {
                Start::Reasoning => Phase::Reasoning,
                Start::Answer { .. } => Phase::Answer,
            },
            may_think: start == Start::Answer { may_think: true },
            tools,
            forced: false,
            calls: None,
            structured: true,
            in_call: false,
            begun: false,
            tail: Vec::new(),
            last: Default::default(),
            walk: Vec::new(),
        }
    }

    /// The constraint that makes the answer (after any reasoning) a call:
    /// `calls` is from [`Schema::tool_calls`].
    pub fn tool_calls(vocab: Arc<Vocab>, calls: Schema, start: Start) -> TokenConstraint {
        TokenConstraint {
            forced: true,
            ..TokenConstraint::new(vocab, calls, start, false)
        }
    }

    /// The constraint for an answer left to the model, except that a tool
    /// call it starts must be one `calls` (from [`Schema::tool_calls`], not
    /// parallel) takes; after it the answer is free again, and may call
    /// again.
    pub fn strict_calls(vocab: Arc<Vocab>, calls: Schema, start: Start) -> TokenConstraint {
        let mut c = TokenConstraint::new(vocab, calls.clone(), start, true).with_calls(calls);
        c.structured = false;
        if c.phase == Phase::Answer {
            c.phase = Phase::Open;
        }
        c
    }

    /// Hold the calls the model chooses to make to `calls`, beside what
    /// holds the rest of the answer.
    pub fn with_calls(mut self, calls: Schema) -> TokenConstraint {
        self.calls = Some(calls);
        self
    }

    /// A call has just been started: hold the rest of the call.
    fn enter_call(&mut self, rest: &[u8]) {
        let Some(calls) = &self.calls else {
            self.phase = Phase::Call;
            return;
        };
        self.matcher = Matcher::new(calls.clone());
        self.matcher.advance(CALL_OPEN.as_bytes());
        self.phase = Phase::Answer;
        self.forced = true;
        self.in_call = true;
        self.may_think = false;
        self.begun = true;
        self.tail.clear();
        // states of one grammar mean nothing in another
        self.last = Default::default();
        self.answer(rest);
    }

    /// Bytes of the held answer.
    fn answer(&mut self, bytes: &[u8]) {
        self.begun |= !bytes.trim_ascii().is_empty();
        self.matcher.advance(bytes);
        if self.in_call && self.matcher.finished() {
            self.in_call = false;
            self.forced = false;
            self.phase = Phase::Open;
            self.tail.clear();
        }
    }

    /// Bytes of the free answer: look for the call tag, or the start of
    /// reasoning.
    fn open(&mut self, bytes: &[u8]) {
        self.tail.extend_from_slice(bytes);
        if self.may_think
            && !self.begun
            && let Some(rest) = reasoning_start(&self.tail, &mut self.begun)
        {
            let rest = rest.to_vec();
            self.tail.clear();
            self.phase = Phase::Reasoning;
            self.reason(&rest);
            return;
        }
        match find_call(&self.tail) {
            Found::Call(at) => {
                let rest = self.tail[at..].to_vec();
                self.enter_call(&rest);
            }
            // the tag, and not yet enough to say what it is: keep both
            Found::Maybe(at) => {
                let mut rest = self.tail.split_off(at);
                // the grammar takes one newline there, so a longer run of
                // whitespace need not be kept to be refused
                let space = match std::str::from_utf8(&rest) {
                    Ok(s) => s.len() - s.trim_start().len(),
                    Err(_) => 0,
                };
                if space > 2 {
                    rest.splice(..space, *b"  ");
                }
                self.tail.drain(..at - CALL_OPEN.len());
                self.tail.extend(rest);
            }
            Found::Not(after) => {
                // whitespace before `<think>` doesn't matter
                let keep = self.tail.len().saturating_sub(CALL_OPEN.len() - 1);
                self.tail.drain(..keep.max(after));
            }
        }
    }

    /// Bytes of reasoning: look for its end.
    fn reason(&mut self, bytes: &[u8]) {
        if let Some(at) = reasoning_end(&mut self.tail, bytes) {
            self.may_think = false;
            // what the same token wrote after the tag is answer
            let rest = &bytes[at..];
            if self.structured {
                self.phase = Phase::Answer;
                self.answer(rest);
            } else {
                self.phase = Phase::Open;
                self.open(rest);
            }
        }
    }

    /// Whether the end of the free answer may be the start of the call tag.
    fn tag_begun(&self) -> bool {
        (1..CALL_OPEN.len()).any(|n| self.tail.ends_with(&CALL_OPEN.as_bytes()[..n]))
    }

    /// Whether the call tag was the last thing written, but for what may
    /// yet make it a call.
    fn tag_written(&self) -> bool {
        self.tail.starts_with(CALL_OPEN.as_bytes())
    }

    /// In the free answer: whether `bytes`, if they start a call, go on as
    /// one may.
    fn goes_on(&self, bytes: &[u8]) -> bool {
        // without the tag already, only a `>` can complete it
        if !self.tag_written() && !bytes.contains(&b'>') {
            return true;
        }
        let text = [&self.tail[..], bytes].concat();
        let (Found::Call(at), Some(calls)) = (find_call(&text), &self.calls) else {
            return true;
        };
        let mut m = Matcher::new(calls.clone());
        m.advance(CALL_OPEN.as_bytes()) && m.advance(&text[at..])
    }

    /// The tool call tags, which the walk over the vocabulary leaves out.
    fn call_tags(&self) -> impl Iterator<Item = Token> {
        [self.vocab.call_open, self.vocab.call_close]
            .into_iter()
            .flatten()
    }

    /// The tokens whose bytes the matcher takes.
    fn walk_vocab(&mut self) -> Vec<Token> {
        let vocab = self.vocab.clone();
        let compiled = self.matcher.compiled();
        let mut out = Vec::new();
        // walk[d] holds the states after d bytes of the current token
        let walk = &mut self.walk;
        if walk.is_empty() {
            walk.push(Vec::new());
        }
        walk[0].clear();
        walk[0].extend_from_slice(self.matcher.states());
        let mut valid = 0; // depths of `walk` that match the current token
        let mut dead = usize::MAX; // tokens sharing this many bytes fail too
        // the most characters of any text a state takes
        let room = walk[0]
            .iter()
            .filter_map(|s| takes_any_text(compiled, s))
            .max();
        for &Sorted {
            token: t,
            shared,
            text,
            chars,
            closes,
        } in &vocab.sorted
        {
            let shared = shared as usize;
            // inside a string, most tokens need no walk
            let known = text
                && room.is_some_and(|r| chars <= r)
                && !(closes && !compiled.forbidden.is_empty());
            valid = valid.min(shared);
            if shared >= dead && !known {
                continue;
            }
            if shared < dead {
                dead = usize::MAX;
            }
            if known {
                out.push(t);
                continue;
            }
            let bytes = &vocab.bytes[t as usize];
            while valid < bytes.len() {
                if walk.len() == valid + 1 {
                    walk.push(Vec::new());
                }
                let (done, rest) = walk.split_at_mut(valid + 1);
                step_all(compiled, &done[valid], bytes[valid], &mut rest[0]);
                if rest[0].is_empty() {
                    dead = valid + 1;
                    break;
                }
                valid += 1;
            }
            if valid == bytes.len() {
                out.push(t);
            }
        }
        // sorted before it is cached, so a repeat has nothing to sort
        out.sort_unstable();
        out
    }

    /// The tags the answer may open with instead of JSON.
    fn leading_tag(&self, t: Token) -> Option<Phase> {
        if self.begun {
            None
        } else if self.may_think && self.vocab.think_open == Some(t) {
            Some(Phase::Reasoning)
        } else if self.tools && self.vocab.call_open == Some(t) {
            Some(Phase::Call)
        } else {
            None
        }
    }
}

impl Constraint for TokenConstraint {
    fn active(&self) -> bool {
        match self.phase {
            Phase::Answer => true,
            // only where the token could end the tag, or start the call
            Phase::Open => self.tag_written() || self.tag_begun(),
            Phase::Reasoning | Phase::Call => false,
        }
    }

    fn finished(&self) -> bool {
        self.phase == Phase::Answer && !self.in_call && self.matcher.finished()
    }

    fn allows(&mut self, t: Token) -> bool {
        let Some(i) = usize::try_from(t)
            .ok()
            .filter(|&i| i < self.vocab.bytes.len())
        else {
            return false;
        };
        match self.phase {
            Phase::Answer => {}
            // reasoning goes on until it is closed, not until the model stops
            Phase::Reasoning => return !self.vocab.eog[i],
            Phase::Call => return true,
            Phase::Open => return self.vocab.eog[i] || self.goes_on(&self.vocab.bytes[i]),
        }
        if self.vocab.eog[i] {
            return self.matcher.complete();
        }
        if self.leading_tag(t).is_some() {
            return true;
        }
        let b = &self.vocab.bytes[i];
        let tag = [self.vocab.think_open, self.vocab.think_close].contains(&Some(t))
            || (!self.forced && self.call_tags().any(|c| c == t));
        !b.is_empty() && !tag && self.matcher.clone().advance(b)
    }

    fn allowed(&mut self) -> Vec<Token> {
        if self.phase != Phase::Answer {
            return (0..self.vocab.bytes.len() as Token)
                .filter(|&t| self.allows(t))
                .collect();
        }
        let mut out = if self.last.0 == self.matcher.states() {
            self.last.1.clone()
        } else {
            let out = self.walk_vocab();
            self.last = (self.matcher.states().to_vec(), out.clone());
            out
        };
        // end-of-generation tokens once the value is whole, and the tags the
        // answer may open with
        if self.matcher.complete() {
            out.extend_from_slice(&self.vocab.eog_ids);
        }
        if self.forced {
            let tags: Vec<Token> = self
                .call_tags()
                .filter(|&t| self.matcher.clone().advance(&self.vocab.bytes[t as usize]))
                .collect();
            out.extend(tags);
        }
        let tags = [self.vocab.think_open, self.vocab.call_open];
        out.extend(
            tags.into_iter()
                .flatten()
                .filter(|&t| self.leading_tag(t).is_some()),
        );
        out.sort_unstable();
        out
    }

    fn accept(&mut self, t: Token) {
        let vocab = self.vocab.clone();
        let Some(bytes) = usize::try_from(t).ok().and_then(|i| vocab.bytes.get(i)) else {
            return;
        };
        match self.phase {
            Phase::Call => {}
            Phase::Reasoning => self.reason(bytes),
            Phase::Open => self.open(bytes),
            Phase::Answer => match self.leading_tag(t) {
                Some(Phase::Call) => self.enter_call(b""),
                Some(phase) => {
                    self.phase = phase;
                    self.tail.clear();
                }
                None => self.answer(bytes),
            },
        }
    }
}

/// Whether the answer so far, `text`, opens reasoning: what follows the tag
/// if so. Else `begun` says that the answer has started and no longer can.
pub(crate) fn reasoning_start<'a>(text: &'a [u8], begun: &mut bool) -> Option<&'a [u8]> {
    let text = text.trim_ascii_start();
    let rest = text.strip_prefix(THINK_OPEN);
    if rest.is_none() {
        *begun = !text.is_empty() && !THINK_OPEN.starts_with(text);
    }
    rest
}

/// Read more reasoning, `bytes`, after `tail`, the end of what came before.
/// If it closes, where in `bytes` the text after the tag starts, and `tail`
/// is emptied; else `tail` keeps enough to find a tag across tokens.
pub(crate) fn reasoning_end(tail: &mut Vec<u8>, bytes: &[u8]) -> Option<usize> {
    let before = tail.len();
    tail.extend_from_slice(bytes);
    if let Some(at) = find(tail, THINK_CLOSE) {
        tail.clear();
        Some(at + THINK_CLOSE.len() - before)
    } else {
        let keep = tail.len().saturating_sub(THINK_CLOSE.len() - 1);
        tail.drain(..keep);
        None
    }
}

fn find(text: &[u8], tag: &[u8]) -> Option<usize> {
    text.windows(tag.len()).position(|w| w == tag)
}

/// What the free answer holds of a call.
enum Found {
    /// One starts: the tag ends here, and what follows reads as a call.
    Call(usize),
    /// The tag ends here, and it is too soon to say.
    Maybe(usize),
    /// None; tags that are only mentioned end by here.
    Not(usize),
}

/// Read `text` as the output parser does: the call tag is only text unless
/// `{` or `<function=` follows, after any whitespace.
fn find_call(text: &[u8]) -> Found {
    let mut from = 0;
    while let Some(i) = find(&text[from..], CALL_OPEN.as_bytes()) {
        let at = from + i + CALL_OPEN.len();
        let rest = &text[at..];
        let (valid, cut) = match std::str::from_utf8(rest) {
            Ok(s) => (s, false),
            Err(e) => (
                std::str::from_utf8(&rest[..e.valid_up_to()]).unwrap_or(""),
                // part of a character, which may be a space
                e.error_len().is_none(),
            ),
        };
        let body = valid.trim_start();
        let whole = valid.len() == rest.len();
        if body.starts_with('{') || body.starts_with(FUNCTION_OPEN) {
            return Found::Call(at);
        }
        if (whole && FUNCTION_OPEN.starts_with(body)) || (cut && body.is_empty()) {
            return Found::Maybe(at);
        }
        from = at;
    }
    Found::Not(from)
}
