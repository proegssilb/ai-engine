//! The token mask: which of a model's tokens may come next.

use std::sync::Arc;

use aie_backend::{Constraint, Token};

use crate::calls::{CALL_CLOSE, CALL_OPEN};
use crate::matcher::{Matcher, State, step_all, takes_any_text};
use crate::schema::Schema;

const THINK_OPEN: &[u8] = b"<think>";
const THINK_CLOSE: &[u8] = b"</think>";

struct Sorted {
    token: Token,
    shared: u32,
    /// Whole UTF-8 with no quote, backslash or control byte.
    text: bool,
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
    /// Whether any byte of the answer but whitespace has been read.
    begun: bool,
    /// The end of the reasoning so far, to find `</think>` across tokens.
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
        let any_text = walk[0].iter().any(|s| takes_any_text(compiled, s));
        for &Sorted {
            token: t,
            shared,
            text,
            closes,
        } in &vocab.sorted
        {
            let shared = shared as usize;
            // inside a string, most tokens need no walk
            let known = text && any_text && !(closes && !compiled.forbidden.is_empty());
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
        self.phase == Phase::Answer
    }

    fn finished(&self) -> bool {
        self.phase == Phase::Answer && self.matcher.finished()
    }

    fn allows(&mut self, t: Token) -> bool {
        let Some(i) = usize::try_from(t)
            .ok()
            .filter(|&i| i < self.vocab.bytes.len())
        else {
            return false;
        };
        if self.phase != Phase::Answer {
            // reasoning goes on until it is closed, not until the model stops
            return self.phase == Phase::Call || !self.vocab.eog[i];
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
        let Some(bytes) = usize::try_from(t)
            .ok()
            .and_then(|i| self.vocab.bytes.get(i))
        else {
            return;
        };
        match self.phase {
            Phase::Call => {}
            Phase::Reasoning => {
                let before = self.tail.len();
                self.tail.extend_from_slice(bytes);
                if let Some(at) = self
                    .tail
                    .windows(THINK_CLOSE.len())
                    .position(|w| w == THINK_CLOSE)
                {
                    self.phase = Phase::Answer;
                    self.may_think = false;
                    // what the same token wrote after the tag is answer
                    let rest = &bytes[at + THINK_CLOSE.len() - before..];
                    self.begun = !rest.trim_ascii().is_empty();
                    self.matcher.advance(rest);
                } else {
                    let keep = self.tail.len().saturating_sub(THINK_CLOSE.len() - 1);
                    self.tail.drain(..keep);
                }
            }
            Phase::Answer => {
                if let Some(phase) = self.leading_tag(t) {
                    self.phase = phase;
                    self.tail.clear();
                } else {
                    self.begun |= !bytes.trim_ascii().is_empty();
                    self.matcher.advance(bytes);
                }
            }
        }
    }
}
