//! The byte-level automaton: a pushdown automaton over JSON text, guided by
//! a compiled [`Schema`].
//!
//! Where a schema allows alternatives (`anyOf`, several types) the matcher
//! holds several [`State`]s at once and drops each when a byte rules it out.
//! A state's stack is a shared linked list, so copying a state to try a
//! token is cheap.

use std::sync::Arc;

use crate::schema::{Compiled, Kind, KindId, NodeId, Object, Schema, can_end};

/// Whitespace in a row: enough for indented JSON, too little for a model to
/// pad its output for ever.
const MAX_SPACE: u8 = 32;
/// Containers within containers.
const MAX_DEPTH: u16 = 100;
/// Bytes of one number.
const MAX_NUMBER: u8 = 40;
/// Alternatives held at once; any that survive are valid, so dropping some
/// only narrows the choice.
const MAX_STATES: usize = 64;

/// Where inside a string the text is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Text {
    Plain,
    Escape,
    /// `\u`: hex digits so far, and what they spell.
    Unicode(u8, Lead),
    /// After a high surrogate: how much of the `\uDxxx` that must follow has
    /// been read.
    Low(u8),
    /// Within a UTF-8 character: continuation bytes left, and the range the
    /// next one must be in.
    Utf8(u8, u8, u8),
}

/// The start of a `\u` escape, as far as surrogates care.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lead {
    /// `D` so far: the next digit says whether this is a surrogate.
    D,
    High,
    Other,
}

enum Str {
    Inside(Text),
    Closed,
    Invalid,
}

fn string_byte(t: Text, b: u8) -> Str {
    use Str::{Closed, Inside, Invalid};
    match t {
        Text::Plain => match b {
            b'"' => Closed,
            b'\\' => Inside(Text::Escape),
            0x20..=0x7f => Inside(Text::Plain),
            0xc2..=0xdf => Inside(Text::Utf8(1, 0x80, 0xbf)),
            0xe0 => Inside(Text::Utf8(2, 0xa0, 0xbf)),
            0xe1..=0xec | 0xee | 0xef => Inside(Text::Utf8(2, 0x80, 0xbf)),
            0xed => Inside(Text::Utf8(2, 0x80, 0x9f)),
            0xf0 => Inside(Text::Utf8(3, 0x90, 0xbf)),
            0xf1..=0xf3 => Inside(Text::Utf8(3, 0x80, 0xbf)),
            0xf4 => Inside(Text::Utf8(3, 0x80, 0x8f)),
            _ => Invalid,
        },
        Text::Escape => match b {
            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => Inside(Text::Plain),
            b'u' => Inside(Text::Unicode(0, Lead::Other)),
            _ => Invalid,
        },
        Text::Unicode(n, lead) => {
            let lead = match (n, lead) {
                (0, _) if matches!(b, b'd' | b'D') => Lead::D,
                (1, Lead::D) => match b {
                    b'0'..=b'7' => Lead::Other,
                    b'8' | b'9' | b'a' | b'b' | b'A' | b'B' => Lead::High,
                    // a low surrogate with no high one before it
                    _ => return Invalid,
                },
                (_, lead) => lead,
            };
            match (b.is_ascii_hexdigit(), n, lead) {
                (false, ..) => Invalid,
                (true, 3, Lead::High) => Inside(Text::Low(0)),
                (true, 3, _) => Inside(Text::Plain),
                _ => Inside(Text::Unicode(n + 1, lead)),
            }
        }
        Text::Low(n) => {
            let ok = match n {
                0 => b == b'\\',
                1 => b == b'u',
                2 => matches!(b, b'd' | b'D'),
                3 => matches!(b, b'c'..=b'f' | b'C'..=b'F'),
                _ => b.is_ascii_hexdigit(),
            };
            match (ok, n) {
                (false, _) => Invalid,
                (true, 5) => Inside(Text::Plain),
                _ => Inside(Text::Low(n + 1)),
            }
        }
        Text::Utf8(left, lo, hi) => {
            if b < lo || b > hi {
                Invalid
            } else if left == 1 {
                Inside(Text::Plain)
            } else {
                Inside(Text::Utf8(left - 1, 0x80, 0xbf))
            }
        }
    }
}

/// How much of a number has been read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Num {
    Minus,
    Zero,
    Int,
    Dot,
    Frac,
    E,
    Sign,
    Exp,
}

impl Num {
    fn next(self, b: u8, integer: bool) -> Option<Num> {
        use Num::*;
        let digit = b.is_ascii_digit();
        Some(match self {
            // `-0` is left out of integers: many parsers read it as a float
            Minus if b == b'0' && !integer => Zero,
            Minus if digit && b != b'0' => Int,
            Int if digit => Int,
            Zero | Int if b == b'.' && !integer => Dot,
            Zero | Int | Frac if (b == b'e' || b == b'E') && !integer => E,
            Dot | Frac if digit => Frac,
            E if b == b'+' || b == b'-' => Sign,
            E | Sign | Exp if digit => Exp,
            _ => return None,
        })
    }

    fn complete(self) -> bool {
        matches!(self, Num::Zero | Num::Int | Num::Frac | Num::Exp)
    }
}

/// Which properties an object already has.
type Seen = Vec<u64>;

fn has(seen: &Seen, i: usize) -> bool {
    seen.get(i / 64).is_some_and(|w| w & (1 << (i % 64)) != 0)
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ObjectAt {
    /// After `{`: a key or `}`.
    Open,
    /// After `,`: a key.
    NextKey,
    Key(Vec<u8>, Text),
    /// After a key: `:`, then the value of this schema.
    Colon(NodeId),
    /// After a value: `,` or `}`.
    After,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArrayAt {
    Open,
    Next,
    After,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Frame {
    /// Before a value's first byte.
    Value(NodeId),
    /// The first `pos` bytes of the literals `lo..hi` have been read.
    Literal {
        kind: KindId,
        lo: u32,
        hi: u32,
        pos: u32,
    },
    String(Text),
    Number {
        integer: bool,
        at: Num,
        len: u8,
    },
    Object {
        kind: KindId,
        at: ObjectAt,
        seen: Seen,
    },
    Array {
        kind: KindId,
        at: ArrayAt,
        count: u32,
    },
}

#[derive(Debug, PartialEq, Eq)]
struct Below {
    frame: Frame,
    next: Stack,
}

type Stack = Option<Arc<Below>>;

/// One way of reading the text so far.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct State {
    /// `None`: the value is complete.
    top: Option<Frame>,
    below: Stack,
    depth: u16,
    space: u8,
}

impl State {
    /// The top frame is finished: go back to the one below.
    fn pop(&mut self) {
        match self.below.take() {
            Some(b) => {
                (self.top, self.below) = match Arc::try_unwrap(b) {
                    Ok(b) => (Some(b.frame), b.next),
                    Err(shared) => (Some(shared.frame.clone()), shared.next.clone()),
                };
                self.depth -= 1;
            }
            None => self.top = None,
        }
    }

    fn push(&mut self, parent: Frame, child: Frame) {
        self.below = Some(Arc::new(Below {
            frame: parent,
            next: self.below.take(),
        }));
        self.top = Some(child);
        self.depth += 1;
    }

    /// Whether the text may stop here.
    fn complete(&self, c: &Compiled) -> bool {
        self.below.is_none()
            && match &self.top {
                None => true,
                Some(Frame::Number { at, .. }) => at.complete(),
                // `1`, where `10` is allowed too
                Some(Frame::Literal { kind, lo, pos, .. }) => matches!(
                    &c.kinds[*kind],
                    Kind::Literal(texts) if texts[*lo as usize].len() == *pos as usize
                ),
                _ => false,
            }
    }
}

fn add(out: &mut Vec<State>, s: State) {
    if out.len() < MAX_STATES && !out.contains(&s) {
        out.push(s);
    }
}

/// Whether the state is inside a string that takes any ordinary text: a
/// value, or a key that need not be a declared one. Such a state takes every
/// token that is whole UTF-8 with no quote, backslash or control byte, so
/// the walk over the vocabulary need not try those one by one.
pub(crate) fn takes_any_text(c: &Compiled, s: &State) -> bool {
    match &s.top {
        Some(Frame::String(Text::Plain)) => true,
        Some(Frame::Object {
            kind,
            at: ObjectAt::Key(_, Text::Plain),
            ..
        }) => matches!(
            &c.kinds[*kind],
            Kind::Object(o) if o.extra.is_some_and(|n| c.productive[n])
        ),
        _ => false,
    }
}

/// All the states after `b`, from all of `states`.
pub(crate) fn step_all(c: &Compiled, states: &[State], b: u8, out: &mut Vec<State>) {
    out.clear();
    for s in states {
        step(c, s.clone(), b, out);
    }
}

fn step(c: &Compiled, mut s: State, b: u8, out: &mut Vec<State>) {
    let Some(top) = s.top.take() else { return };
    let space = matches!(b, b' ' | b'\n' | b'\t' | b'\r');
    let between = match &top {
        Frame::Value(_) | Frame::Array { .. } => true,
        Frame::Object { at, .. } => !matches!(at, ObjectAt::Key(..)),
        _ => false,
    };
    if space && between {
        if s.space < MAX_SPACE {
            s.space += 1;
            s.top = Some(top);
            add(out, s);
        }
        return;
    }
    match top {
        Frame::Value(node) => {
            s.space = 0;
            for &k in &c.nodes[node] {
                start(c, s.clone(), k, b, out);
            }
        }
        Frame::Literal { kind, lo, hi, pos } => {
            let Kind::Literal(texts) = &c.kinds[kind] else {
                return;
            };
            let range = &texts[lo as usize..hi as usize];
            // sorted, and alike up to `pos`: a text that ends here comes first
            let at = pos as usize;
            let from = range.partition_point(|t| t.get(at).is_none_or(|&x| x < b));
            let to = range.partition_point(|t| t.get(at).is_none_or(|&x| x <= b));
            if from < to {
                let (lo, hi, pos) = (lo + from as u32, lo + to as u32, pos + 1);
                if hi - lo == 1 && texts[lo as usize].len() == pos as usize {
                    s.pop();
                } else {
                    s.top = Some(Frame::Literal { kind, lo, hi, pos });
                }
                add(out, s);
            } else if range.first().is_some_and(|t| t.len() == at) {
                // one number is a prefix of another (1, 10): it ended
                s.pop();
                step(c, s, b, out);
            }
        }
        Frame::String(t) => match string_byte(t, b) {
            Str::Inside(t) => {
                s.top = Some(Frame::String(t));
                add(out, s);
            }
            Str::Closed => {
                s.pop();
                add(out, s);
            }
            Str::Invalid => {}
        },
        Frame::Number { integer, at, len } => match at.next(b, integer) {
            Some(at) if len < MAX_NUMBER => {
                s.top = Some(Frame::Number {
                    integer,
                    at,
                    len: len + 1,
                });
                add(out, s);
            }
            _ if at.complete() => {
                s.pop();
                step(c, s, b, out);
            }
            _ => {}
        },
        Frame::Object { kind, at, seen } => {
            s.space = 0;
            object(c, s, kind, at, seen, b, out);
        }
        Frame::Array { kind, at, count } => {
            s.space = 0;
            let Kind::Array { items, min, max } = c.kinds[kind] else {
                return;
            };
            let parent = Frame::Array {
                kind,
                at: ArrayAt::After,
                count: count.saturating_add(1),
            };
            match at {
                ArrayAt::After if b == b',' && count < max && c.productive[items] => {
                    s.top = Some(Frame::Array {
                        kind,
                        at: ArrayAt::Next,
                        count,
                    });
                    add(out, s);
                }
                ArrayAt::After | ArrayAt::Open if b == b']' && count >= min => {
                    s.pop();
                    add(out, s);
                }
                ArrayAt::Open | ArrayAt::Next if count < max && c.productive[items] => {
                    s.push(parent, Frame::Value(items));
                    step(c, s, b, out);
                }
                _ => {}
            }
        }
    }
}

/// Begin a value of kind `k` with its first byte.
fn start(c: &Compiled, mut s: State, k: KindId, b: u8, out: &mut Vec<State>) {
    // never begin what could not be finished
    if !can_end(&c.kinds[k], &c.productive) {
        return;
    }
    match &c.kinds[k] {
        Kind::Literal(texts) => {
            s.top = Some(Frame::Literal {
                kind: k,
                lo: 0,
                hi: texts.len() as u32,
                pos: 0,
            });
            step(c, s, b, out);
        }
        Kind::String if b == b'"' => {
            s.top = Some(Frame::String(Text::Plain));
            add(out, s);
        }
        Kind::Number { integer } => {
            let at = match b {
                b'-' => Num::Minus,
                b'0' => Num::Zero,
                b'1'..=b'9' => Num::Int,
                _ => return,
            };
            s.top = Some(Frame::Number {
                integer: *integer,
                at,
                len: 1,
            });
            add(out, s);
        }
        Kind::Object(o) if b == b'{' && s.depth < MAX_DEPTH => {
            s.top = Some(Frame::Object {
                kind: k,
                at: ObjectAt::Open,
                seen: vec![0; o.props.len().div_ceil(64)],
            });
            add(out, s);
        }
        Kind::Array { .. } if b == b'[' && s.depth < MAX_DEPTH => {
            s.top = Some(Frame::Array {
                kind: k,
                at: ArrayAt::Open,
                count: 0,
            });
            add(out, s);
        }
        _ => {}
    }
}

/// Whether another key can still be written.
fn more_keys(c: &Compiled, o: &Object, seen: &Seen) -> bool {
    o.extra.is_some_and(|n| c.productive[n])
        || o.props
            .iter()
            .enumerate()
            .any(|(i, p)| !has(seen, i) && c.productive[p.1])
}

fn object(
    c: &Compiled,
    mut s: State,
    kind: KindId,
    at: ObjectAt,
    mut seen: Seen,
    b: u8,
    out: &mut Vec<State>,
) {
    let Kind::Object(o) = &c.kinds[kind] else {
        return;
    };
    let next = match at {
        ObjectAt::Open | ObjectAt::NextKey if b == b'"' && more_keys(c, o, &seen) => {
            ObjectAt::Key(Vec::new(), Text::Plain)
        }
        ObjectAt::Open | ObjectAt::After if b == b'}' => {
            let done = o
                .props
                .iter()
                .enumerate()
                .all(|(i, p)| !p.2 || has(&seen, i));
            if done {
                s.pop();
                add(out, s);
            }
            return;
        }
        ObjectAt::After if b == b',' && more_keys(c, o, &seen) => ObjectAt::NextKey,
        ObjectAt::Key(mut key, text) => {
            // \u and \/ would let a second spelling of a declared key pass
            // as an undeclared one
            if text == Text::Escape && matches!(b, b'u' | b'/') {
                return;
            }
            let extra = o.extra.filter(|&n| c.productive[n]);
            match string_byte(text, b) {
                Str::Inside(text) => {
                    key.push(b);
                    let declared =
                        o.props.iter().enumerate().any(|(i, p)| {
                            !has(&seen, i) && c.productive[p.1] && p.0.starts_with(&key)
                        });
                    if !declared && extra.is_none() {
                        return;
                    }
                    ObjectAt::Key(key, text)
                }
                Str::Closed => match o.props.iter().position(|p| p.0 == key) {
                    Some(i) if !has(&seen, i) && c.productive[o.props[i].1] => {
                        seen[i / 64] |= 1 << (i % 64);
                        ObjectAt::Colon(o.props[i].1)
                    }
                    Some(_) => return,
                    None => match extra {
                        Some(n) => ObjectAt::Colon(n),
                        None => return,
                    },
                },
                Str::Invalid => return,
            }
        }
        ObjectAt::Colon(node) if b == b':' => {
            let parent = Frame::Object {
                kind,
                at: ObjectAt::After,
                seen,
            };
            s.push(parent, Frame::Value(node));
            add(out, s);
            return;
        }
        _ => return,
    };
    s.top = Some(Frame::Object {
        kind,
        at: next,
        seen,
    });
    add(out, s);
}

/// The automaton for one output.
#[derive(Clone, Debug)]
pub struct Matcher {
    schema: Schema,
    states: Vec<State>,
}

impl Matcher {
    pub fn new(schema: Schema) -> Matcher {
        let root = State {
            top: Some(Frame::Value(schema.compiled().root)),
            below: None,
            depth: 0,
            space: 0,
        };
        Matcher {
            schema,
            states: vec![root],
        }
    }

    pub(crate) fn compiled(&self) -> &Compiled {
        self.schema.compiled()
    }

    pub(crate) fn states(&self) -> &[State] {
        &self.states
    }

    /// Read `bytes`, if the schema allows all of them; otherwise nothing
    /// changes and this is false.
    pub fn advance(&mut self, bytes: &[u8]) -> bool {
        let mut now = self.states.clone();
        let mut next = Vec::new();
        for &b in bytes {
            step_all(self.schema.compiled(), &now, b, &mut next);
            if next.is_empty() {
                return false;
            }
            std::mem::swap(&mut now, &mut next);
        }
        self.states = now;
        true
    }

    /// Whether the output so far is a whole value.
    pub fn complete(&self) -> bool {
        let c = self.schema.compiled();
        self.states.iter().any(|s| s.complete(c))
    }

    /// Whether it is whole and nothing can follow.
    pub fn finished(&self) -> bool {
        self.states.iter().all(|s| s.top.is_none())
    }
}
