//! The byte-level automaton: a pushdown automaton over JSON text, guided by
//! a compiled [`Schema`].
//!
//! Where a schema allows alternatives (`anyOf`, several types) the matcher
//! holds several [`State`]s at once and drops each when a byte rules it out.
//! A state's stack is a shared linked list, so copying a state to try a
//! token is cheap.

use std::sync::Arc;

use crate::calls::{FUNCTION_CLOSE, PARAMETER_CLOSE, PARAMETER_OPEN};
use crate::numbers::Digits;
use crate::schema::{Compiled, Kind, KindId, NodeId, Object, Schema, Then, can_end};
use crate::strings::{NO_MAX, Rule};

/// Bytes of a parameter's name, where any is taken.
const MAX_NAME: usize = 128;
/// The kind that is the literal newline, in a grammar of XML calls.
pub(crate) const NEWLINE: KindId = 0;
/// Containers within containers.
const MAX_DEPTH: u16 = 100;
/// Bytes of one number.
const MAX_NUMBER: u8 = 40;
/// Bytes of one integer: more would not fit 64 bits, and parsers read such
/// a number as a float.
const MAX_INTEGER: u8 = 18;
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

/// How much of each of [`Compiled::forbidden`] the text just read spells.
type Tags = [u8; 2];

/// Read `b` into `matched`; false if it completes one of `tags`, each of
/// which has its `<` only at the start.
fn avoids(tags: &[&str], matched: &mut Tags, b: u8) -> bool {
    tags.iter().zip(matched).all(|(tag, n)| {
        let tag = tag.as_bytes();
        *n = if tag.get(usize::from(*n)) == Some(&b) {
            *n + 1
        } else {
            u8::from(b == tag[0])
        };
        usize::from(*n) < tag.len()
    })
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
    String(Text, Tags),
    /// A string that keeps a [`Rule`]: the rule's state, the characters so
    /// far, and the one being written. `raw`: not a JSON string, but the
    /// text itself, up to a newline.
    Ruled {
        kind: KindId,
        q: u32,
        count: u32,
        text: Text,
        code: u32,
        raw: bool,
        tags: Tags,
    },
    /// A number within bounds.
    Bounded {
        kind: KindId,
        digits: Digits,
    },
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
    /// The first `pos` bytes of the opening texts `lo..hi` of a tool call
    /// have been read.
    Choice {
        kind: KindId,
        lo: u32,
        hi: u32,
        pos: u32,
    },
    /// After a tool call: the output may end, or another call follow.
    More {
        kind: KindId,
        newline: bool,
    },
    /// Between an XML call's parameters: `tag` is what has been read of the
    /// next one, or of the call's end.
    Params {
        kind: KindId,
        seen: Seen,
        tag: Vec<u8>,
    },
    /// A parameter's free text, up to and including `</parameter>`, of which
    /// `matched` bytes have just been read.
    Raw {
        matched: u8,
        text: Text,
        tags: Tags,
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
    /// Spaces in the whitespace just read.
    space: u8,
    /// The whitespace just read has a newline.
    newline: bool,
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

    /// The spaces that may follow a newline here: four for each open object
    /// or array, as the widest common indentation has.
    fn indent(&self) -> u8 {
        let mut open = 0u8;
        let mut frame = self.top.as_ref();
        let mut below = self.below.as_deref();
        while let Some(f) = frame {
            if matches!(f, Frame::Object { .. } | Frame::Array { .. }) {
                open = open.saturating_add(1);
            }
            frame = below.map(|b| &b.frame);
            below = below.and_then(|b| b.next.as_deref());
        }
        open.saturating_mul(4)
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
                None | Some(Frame::More { .. }) => true,
                Some(Frame::Number { at, .. }) => at.complete(),
                Some(Frame::Bounded { kind, digits }) => matches!(
                    &c.kinds[*kind],
                    Kind::Number { bounds: Some(b), .. } if b.complete(digits)
                ),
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

/// If the state is inside a string that takes any ordinary text (a value,
/// or a key that need not be a declared one), how many characters more.
/// Such a state takes every token that is whole UTF-8 with no quote,
/// backslash or control byte and no longer than that, so the walk over the
/// vocabulary need not try those one by one.
pub(crate) fn takes_any_text(c: &Compiled, s: &State) -> Option<u32> {
    let yes = match &s.top {
        // free text ends only with a tag, which takes a `>`
        Some(Frame::String(Text::Plain, _))
        | Some(Frame::Raw {
            text: Text::Plain, ..
        }) => true,
        Some(Frame::Ruled {
            kind,
            count,
            text: Text::Plain,
            ..
        }) => {
            return rule(c, *kind)
                .filter(|r| r.any_text())
                .map(|r| match r.max {
                    NO_MAX => NO_MAX,
                    max => max - count,
                });
        }
        Some(Frame::Object {
            kind,
            at: ObjectAt::Key(_, Text::Plain),
            ..
        }) => matches!(
            &c.kinds[*kind],
            Kind::Object(o) if o.extra.is_some_and(|n| c.productive[n])
        ),
        _ => false,
    };
    yes.then_some(NO_MAX)
}

fn rule(c: &Compiled, kind: KindId) -> Option<&Rule> {
    match &c.kinds[kind] {
        Kind::String(Some(r)) | Kind::Raw(r) => Some(r),
        _ => None,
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
    // Whitespace is only what indented or spaced JSON needs, so a model
    // can't spend its tokens on it: one space after a key's `:`; around `,`
    // and brackets, one space, or a newline and its indentation.
    let space = matches!(b, b' ' | b'\n' | b'\t' | b'\r');
    let (between, after_colon) = match &top {
        // none before the whole value
        Frame::Value(_) => {
            let keyed = matches!(
                s.below.as_deref(),
                Some(Below {
                    frame: Frame::Object { .. },
                    ..
                })
            );
            (keyed, keyed)
        }
        Frame::Array { .. } => (true, false),
        // and none before a key's `:`
        Frame::Object { at, .. } => (!matches!(at, ObjectAt::Key(..) | ObjectAt::Colon(_)), false),
        _ => (false, false),
    };
    if space && between {
        s.top = Some(top);
        let ok = match b {
            b'\n' if !after_colon && !s.newline && s.space == 0 => {
                s.newline = true;
                true
            }
            b' ' if s.space < if s.newline { s.indent() } else { 1 } => {
                s.space += 1;
                true
            }
            _ => false,
        };
        if ok {
            add(out, s);
        }
        return;
    }
    match top {
        Frame::Value(node) => {
            (s.space, s.newline) = (0, false);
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
        Frame::Ruled {
            kind,
            q,
            count,
            text,
            code,
            raw,
            tags,
        } => ruled(c, s, (kind, q, count), (text, code, raw, tags), b, out),
        Frame::Bounded { kind, digits } => {
            let Kind::Number {
                bounds: Some(bounds),
                ..
            } = &c.kinds[kind]
            else {
                return;
            };
            if let Some(digits) = bounds.step(digits, b) {
                s.top = Some(Frame::Bounded { kind, digits });
                add(out, s);
            } else if bounds.complete(&digits) {
                s.pop();
                step(c, s, b, out);
            }
        }
        Frame::String(t, mut tags) => match string_byte(t, b) {
            Str::Inside(t) if avoids(c.forbidden, &mut tags, b) => {
                s.top = Some(Frame::String(t, tags));
                add(out, s);
            }
            Str::Closed => {
                s.pop();
                add(out, s);
            }
            Str::Inside(_) | Str::Invalid => {}
        },
        Frame::Number { integer, at, len } => match at.next(b, integer) {
            // room is kept for the digit a `.` or an exponent still needs
            Some(at)
                if len + u8::from(!at.complete())
                    < if integer { MAX_INTEGER } else { MAX_NUMBER } =>
            {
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
            (s.space, s.newline) = (0, false);
            object(c, s, kind, at, seen, b, out);
        }
        Frame::Choice { kind, lo, hi, pos } => choice(c, s, kind, (lo, hi), pos, b, out),
        Frame::More { kind, newline } => match b {
            b'\n' if !newline => {
                s.top = Some(Frame::More {
                    kind,
                    newline: true,
                });
                add(out, s);
            }
            _ => start(c, s, kind, b, out),
        },
        Frame::Params { kind, seen, tag } => params(c, s, kind, seen, tag, b, out),
        Frame::Raw {
            matched,
            text,
            mut tags,
        } => {
            // the parameter's own tag ends the text; the call's may not be in it
            let call = &c.forbidden[..c.forbidden.len().min(1)];
            if !avoids(call, &mut tags, b) {
                return;
            }
            let text = match (text, b) {
                (Text::Plain, 0..0x80) => Text::Plain,
                _ => match string_byte(text, b) {
                    Str::Inside(t) => t,
                    _ => return,
                },
            };
            // `<` is only at the start of the closing tag
            let close = PARAMETER_CLOSE.as_bytes();
            let matched = if close.get(usize::from(matched)) == Some(&b) {
                matched + 1
            } else {
                u8::from(b == close[0])
            };
            if usize::from(matched) == close.len() {
                s.pop();
            } else {
                s.top = Some(Frame::Raw {
                    matched,
                    text,
                    tags,
                });
            }
            add(out, s);
        }
        Frame::Array { kind, at, count } => {
            (s.space, s.newline) = (0, false);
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
        Kind::String(None) if b == b'"' => {
            s.top = Some(Frame::String(Text::Plain, Tags::default()));
            add(out, s);
        }
        Kind::String(Some(_)) if b == b'"' => {
            s.top = Some(ruled_start(k, false));
            add(out, s);
        }
        Kind::Raw(_) => {
            s.top = Some(ruled_start(k, true));
            step(c, s, b, out);
        }
        Kind::Number {
            bounds: Some(bounds),
            ..
        } => {
            if let Some(digits) = bounds.step(Digits::default(), b) {
                s.top = Some(Frame::Bounded { kind: k, digits });
                add(out, s);
            }
        }
        Kind::Number { integer, .. } => {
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
        Kind::Calls { calls, .. } => {
            let all = (0, calls.len() as u32);
            choice(c, s, k, all, 0, b, out);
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

/// A string with a rule, nothing of it read.
fn ruled_start(kind: KindId, raw: bool) -> Frame {
    Frame::Ruled {
        kind,
        q: 0,
        count: 0,
        text: Text::Plain,
        code: 0,
        raw,
        tags: Tags::default(),
    }
}

/// One byte of a string that keeps a rule.
fn ruled(
    c: &Compiled,
    mut s: State,
    (kind, q, count): (KindId, u32, u32),
    (text, code, raw, mut tags): (Text, u32, bool, Tags),
    b: u8,
    out: &mut Vec<State>,
) {
    let Some(rule) = rule(c, kind) else { return };
    // raw text ends where a newline is, or goes on with it
    if raw && b == b'\n' && text == Text::Plain && rule.accepts(q, count) {
        let mut end = s.clone();
        end.pop();
        step(c, end, b, out);
    }
    if !avoids(c.forbidden, &mut tags, b) {
        return;
    }
    let mut push = |(q, count): (u32, u32), text: Text, code: u32| {
        s.top = Some(Frame::Ruled {
            kind,
            q,
            count,
            text,
            code,
            raw,
            tags,
        });
        add(out, s.clone());
    };
    match text {
        Text::Plain if !raw && b == b'"' => {
            if rule.accepts(q, count) {
                s.pop();
                add(out, s);
            }
        }
        Text::Plain if !raw && b == b'\\' => {
            if ESCAPED
                .iter()
                .any(|&(_, ch)| rule.step(q, count, ch.into()).is_some())
            {
                push((q, count), Text::Escape, 0);
            }
        }
        Text::Plain if b < 0x80 => {
            if (raw || b >= 0x20)
                && let Some(next) = rule.step(q, count, b.into())
            {
                push(next, Text::Plain, 0);
            }
        }
        Text::Escape => {
            if let Some(&(_, ch)) = ESCAPED.iter().find(|e| e.0 == b)
                && let Some(next) = rule.step(q, count, ch.into())
            {
                push(next, Text::Plain, 0);
            }
        }
        // a UTF-8 character: its first byte, or one more
        _ => {
            let code = match (text, b) {
                (Text::Plain, 0xc2..=0xdf) => u32::from(b & 0x1f),
                (Text::Plain, 0xe0..=0xef) => u32::from(b & 0x0f),
                (Text::Plain, _) => u32::from(b & 0x07),
                _ => code << 6 | u32::from(b & 0x3f),
            };
            match string_byte(text, b) {
                Str::Inside(Text::Plain) => {
                    if let Some(next) = rule.step(q, count, code) {
                        push(next, Text::Plain, 0);
                    }
                }
                Str::Inside(Text::Utf8(left, lo, hi)) => {
                    // the characters these first bytes can still become
                    let shift = 6 * u32::from(left - 1);
                    let first = (code << 6 | u32::from(lo & 0x3f)) << shift;
                    let last = (code << 6 | u32::from(hi & 0x3f)) << shift | ((1 << shift) - 1);
                    if rule.any_step(q, count, first, last) {
                        push((q, count), Text::Utf8(left, lo, hi), code);
                    }
                }
                _ => {}
            }
        }
    }
}

/// The short escapes, and what each writes. A string with a rule takes no
/// `\u` escapes.
const ESCAPED: &[(u8, u8)] = &[
    (b'"', b'"'),
    (b'\\', b'\\'),
    (b'/', b'/'),
    (b'b', 8),
    (b'f', 12),
    (b'n', b'\n'),
    (b'r', b'\r'),
    (b't', b'\t'),
];

/// A literal about to be read.
fn literal(kind: KindId) -> Frame {
    Frame::Literal {
        kind,
        lo: 0,
        hi: 1,
        pos: 0,
    }
}

/// The next byte of a tool call's opening text, and what follows the whole.
fn choice(
    c: &Compiled,
    mut s: State,
    kind: KindId,
    (lo, hi): (u32, u32),
    pos: u32,
    b: u8,
    out: &mut Vec<State>,
) {
    let Kind::Calls {
        ref calls,
        parallel,
    } = c.kinds[kind]
    else {
        return;
    };
    let range = &calls[lo as usize..hi as usize];
    let at = pos as usize;
    let from = range.partition_point(|t| t.0.get(at).is_none_or(|&x| x < b));
    let to = range.partition_point(|t| t.0.get(at).is_none_or(|&x| x <= b));
    if from >= to {
        return;
    }
    let (lo, hi, pos) = (lo + from as u32, lo + to as u32, pos + 1);
    let (text, then) = &calls[lo as usize];
    if hi - lo > 1 || text.len() != pos as usize {
        s.top = Some(Frame::Choice { kind, lo, hi, pos });
        return add(out, s);
    }
    // the call is named: stack what is left of it, last first
    let more = Frame::More {
        kind,
        newline: false,
    };
    let after = |s: &mut State, child: Frame| {
        if parallel {
            s.push(more.clone(), child);
        } else {
            s.top = Some(child);
        }
    };
    match *then {
        Then::Json { args, close } => {
            after(&mut s, literal(close));
            let close = s.top.take().expect("just set");
            s.push(close, Frame::Value(args));
        }
        Then::Xml { params } => after(
            &mut s,
            Frame::Params {
                kind: params,
                seen: Vec::new(),
                tag: Vec::new(),
            },
        ),
    }
    add(out, s);
}

fn params(
    c: &Compiled,
    mut s: State,
    kind: KindId,
    mut seen: Seen,
    mut tag: Vec<u8>,
    b: u8,
    out: &mut Vec<State>,
) {
    let Kind::Params {
        ref params,
        ref required,
        open,
    } = c.kinds[kind]
    else {
        return;
    };
    seen.resize(params.len().div_ceil(64), 0);
    tag.push(b);
    let end = FUNCTION_CLOSE.as_bytes();
    if end.starts_with(&tag) && required.iter().zip(&seen).all(|(r, s)| r & !s == 0) {
        if tag.len() == end.len() {
            s.pop();
        } else {
            s.top = Some(Frame::Params { kind, seen, tag });
        }
        return add(out, s);
    }
    // the tags that start with `tag` are together
    let from = params.partition_point(|p| p.tag < tag);
    // (one no value could satisfy is never begun)
    let declared = (from..params.len())
        .take_while(|&i| params[i].tag.starts_with(&tag))
        .find(|&i| !has(&seen, i) && params[i].value.is_none_or(|v| c.productive[v.0]));
    if let Some(i) = declared {
        let p = &params[i];
        if p.tag.len() > tag.len() {
            s.top = Some(Frame::Params { kind, seen, tag });
            return add(out, s);
        }
        seen[i / 64] |= 1 << (i % 64);
        let next = Frame::Params {
            kind,
            seen,
            tag: Vec::new(),
        };
        match p.value {
            Some((node, close)) => {
                s.push(next, literal(close));
                let close = s.top.take().expect("just pushed");
                s.push(close, Frame::Value(node));
            }
            None => raw(&mut s, next),
        }
        return add(out, s);
    }
    if !open {
        return;
    }
    // `<parameter=`, a name, `>` and a newline
    let start = PARAMETER_OPEN.as_bytes();
    let ok = match tag.strip_prefix(start) {
        None => start.starts_with(&tag),
        Some(name) => match name.iter().position(|&x| x == b'>') {
            None => name.len() <= MAX_NAME && !matches!(b, b'<' | b'\n'),
            Some(0) => false,
            Some(at) if at + 1 == name.len() => true,
            Some(_) if b == b'\n' => {
                let next = Frame::Params {
                    kind,
                    seen,
                    tag: Vec::new(),
                };
                raw(&mut s, next);
                return add(out, s);
            }
            Some(_) => false,
        },
    };
    if ok {
        s.top = Some(Frame::Params { kind, seen, tag });
        add(out, s);
    }
}

/// Free text, then the newline after `</parameter>`, then `next`.
fn raw(s: &mut State, next: Frame) {
    s.push(
        next,
        Frame::Literal {
            kind: NEWLINE,
            lo: 0,
            hi: 1,
            pos: 0,
        },
    );
    let newline = s.top.take().expect("just pushed");
    s.push(
        newline,
        Frame::Raw {
            matched: 0,
            text: Text::Plain,
            tags: Tags::default(),
        },
    );
}

/// Whether a key, as written, has a `\u` escape.
fn has_unicode_escape(key: &[u8]) -> bool {
    let mut bytes = key.iter();
    while let Some(&b) = bytes.next() {
        if b == b'\\' && bytes.next() == Some(&b'u') {
            return true;
        }
    }
    false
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
            // as an undeclared one; a `\u` is taken only as part of a
            // declared key that is written with one (a control character)
            if text == Text::Escape && b == b'/' {
                return;
            }
            let unicode = (text == Text::Escape && b == b'u') || has_unicode_escape(&key);
            let extra = o.extra.filter(|&n| c.productive[n] && !unicode);
            match string_byte(text, b) {
                Str::Inside(text) => {
                    key.push(b);
                    if c.forbidden.iter().any(|t| key.ends_with(t.as_bytes())) {
                        return;
                    }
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
            newline: false,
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

#[cfg(test)]
impl Matcher {
    /// Whether a search for a way to finish need try `b`: within a key or a
    /// parameter's tag, only what goes on with a required one (no other is
    /// ever needed to finish), or else what ends it soonest.
    pub(crate) fn worth_trying(&self, b: u8) -> bool {
        let c = self.schema.compiled();
        self.states.iter().any(|s| match &s.top {
            Some(Frame::Object {
                kind,
                at: ObjectAt::Key(key, text),
                seen,
            }) => {
                let Kind::Object(o) = &c.kinds[*kind] else {
                    return false;
                };
                let next = [&key[..], &[b]].concat();
                let props = || o.props.iter().enumerate();
                let wanted = || props().filter(|(i, p)| p.2 && !has(seen, *i)).map(|p| p.1);
                if wanted().any(|p| p.0.starts_with(key)) {
                    wanted().any(|p| p.0.starts_with(&next) || (b == b'"' && p.0 == *key))
                } else {
                    // in an escape or a character: whatever finishes it
                    let finish = match *text {
                        Text::Plain => b == b'"',
                        Text::Utf8(_, lo, _) => b == lo,
                        _ => b"n0u\\dc".contains(&b),
                    };
                    finish || props().any(|(_, p)| p.0.starts_with(&next))
                }
            }
            Some(Frame::Params { kind, seen, tag }) => {
                let Kind::Params {
                    params, required, ..
                } = &c.kinds[*kind]
                else {
                    return false;
                };
                let next = [&tag[..], &[b]].concat();
                let end = FUNCTION_CLOSE.as_bytes();
                let done = required
                    .iter()
                    .enumerate()
                    .all(|(i, r)| r & !seen.get(i).copied().unwrap_or(0) == 0);
                if done && end.starts_with(tag) {
                    return end.starts_with(&next);
                }
                let wanted = || {
                    let all = params.iter().enumerate();
                    all.filter(|(i, _)| has(required, *i) && !has(seen, *i))
                };
                if wanted().any(|(_, p)| p.tag.starts_with(tag)) {
                    wanted().any(|(_, p)| p.tag.starts_with(&next))
                } else {
                    // a declared one, or else the shortest name there is
                    params.iter().any(|p| p.tag.starts_with(&next))
                        || PARAMETER_OPEN.as_bytes().starts_with(&next)
                        || match tag.strip_prefix(PARAMETER_OPEN.as_bytes()) {
                            Some(name) => {
                                b == if name.is_empty() { b'a' } else { b'>' }
                                    || (b == b'\n' && name.ends_with(b">"))
                            }
                            None => false,
                        }
                }
            }
            _ => true,
        })
    }

    /// Containers open in the least nested state.
    pub(crate) fn depth(&self) -> u16 {
        self.states.iter().map(|s| s.depth).min().unwrap_or(0)
    }
}
