//! A small regular-expression engine for `pattern` and `format`: ECMA-262
//! syntax without lookarounds, backreferences, word boundaries or Unicode
//! property escapes, compiled to a DFA over code points.
//!
//! Written here rather than taken from `regex-automata`: that crate has
//! `unsafe` code in it, matches bytes of the text itself (ours is JSON with
//! escapes), and doesn't say which lengths can still be reached.

use std::collections::HashMap;

/// NFA states of one rule (bounded repetition is written out).
const MAX_NFA: usize = 8_192;
/// DFA states of one rule.
const MAX_DFA: usize = 4_096;
/// Distinct ranges of characters one rule tells apart.
const MAX_CLASSES: usize = 256;
/// Groups within groups.
const MAX_GROUPS: usize = 32;
/// The largest count in `{n,m}`.
const MAX_REPEAT: u32 = 4_096;

/// Inclusive ranges of code points.
type Set = Vec<(u32, u32)>;

/// What a string can be written with: no surrogates, and of the control
/// characters only those JSON has a short escape for.
const UNIVERSE: &[(u32, u32)] = &[(8, 10), (12, 13), (0x20, 0xd7ff), (0xe000, 0x10ffff)];

#[derive(Debug)]
enum Ast {
    Set(Set),
    Start,
    End,
    Concat(Vec<Ast>),
    Alt(Vec<Ast>),
    Repeat(Box<Ast>, u32, Option<u32>),
}

/// Sorted, merged.
fn normalize(mut s: Set) -> Set {
    s.sort_unstable();
    let mut out: Set = Vec::with_capacity(s.len());
    for (lo, hi) in s {
        match out.last_mut() {
            Some(last) if lo <= last.1.saturating_add(1) => last.1 = last.1.max(hi),
            _ => out.push((lo, hi)),
        }
    }
    out
}

fn negate(s: Set) -> Set {
    let mut out = Vec::new();
    let mut at = 0;
    for (lo, hi) in normalize(s) {
        if lo > at {
            out.push((at, lo - 1));
        }
        at = hi + 1;
    }
    if at <= 0x10ffff {
        out.push((at, 0x10ffff));
    }
    out
}

/// The part of `s` a string can be written with.
fn writable(s: Set) -> Set {
    let s = normalize(s);
    let mut out = Vec::new();
    for &(lo, hi) in &s {
        for &(a, b) in UNIVERSE {
            if lo.max(a) <= hi.min(b) {
                out.push((lo.max(a), hi.min(b)));
            }
        }
    }
    out
}

fn digit() -> Set {
    vec![(0x30, 0x39)]
}

fn word() -> Set {
    vec![(0x30, 0x39), (0x41, 0x5a), (0x5f, 0x5f), (0x61, 0x7a)]
}

fn space() -> Set {
    [
        (9, 13),
        (32, 32),
        (0xa0, 0xa0),
        (0x1680, 0x1680),
        (0x2000, 0x200a),
        (0x2028, 0x2029),
        (0x202f, 0x202f),
        (0x205f, 0x205f),
        (0x3000, 0x3000),
        (0xfeff, 0xfeff),
    ]
    .to_vec()
}

struct Parser<'a> {
    chars: std::iter::Peekable<std::str::Chars<'a>>,
    groups: usize,
}

/// One item of a class, or an escape: a single character can end a range.
enum Item {
    Char(u32),
    Set(Set),
}

impl Parser<'_> {
    fn alt(&mut self) -> Result<Ast, String> {
        let mut alts = vec![self.concat()?];
        while self.chars.next_if_eq(&'|').is_some() {
            alts.push(self.concat()?);
        }
        Ok(if alts.len() == 1 {
            alts.remove(0)
        } else {
            Ast::Alt(alts)
        })
    }

    fn concat(&mut self) -> Result<Ast, String> {
        let mut parts = Vec::new();
        while let Some(&c) = self.chars.peek() {
            if c == '|' || c == ')' {
                break;
            }
            self.chars.next();
            let atom = match c {
                '^' => Ast::Start,
                '$' => Ast::End,
                '.' => Ast::Set(negate(vec![(10, 10), (13, 13), (0x2028, 0x2029)])),
                '[' => Ast::Set(self.class()?),
                '(' => self.group()?,
                '\\' => match self.escape(false)? {
                    Item::Char(c) => Ast::Set(vec![(c, c)]),
                    Item::Set(s) => Ast::Set(s),
                },
                '*' | '+' | '?' => return Err(format!("nothing to repeat before '{c}'")),
                '{' if self.counts()?.is_some() => {
                    return Err("nothing to repeat before '{'".into());
                }
                c => Ast::Set(vec![(c.into(), c.into())]),
            };
            let repeat = match self.chars.peek() {
                Some('*') => Some((0, None)),
                Some('+') => Some((1, None)),
                Some('?') => Some((0, Some(1))),
                _ => None,
            };
            let repeat = match repeat {
                Some(r) => {
                    self.chars.next();
                    Some(r)
                }
                None if self.chars.peek() == Some(&'{') => {
                    let mut ahead = Parser {
                        chars: self.chars.clone(),
                        groups: 0,
                    };
                    ahead.chars.next();
                    let counts = ahead.counts()?;
                    if counts.is_some() {
                        self.chars = ahead.chars;
                    }
                    counts
                }
                None => None,
            };
            parts.push(match repeat {
                Some((min, max)) => {
                    if matches!(atom, Ast::Start | Ast::End) {
                        return Err("an anchor can't be repeated".into());
                    }
                    // lazy takes the same strings
                    self.chars.next_if_eq(&'?');
                    if matches!(self.chars.peek(), Some('*' | '+' | '?')) {
                        return Err("nothing to repeat".into());
                    }
                    Ast::Repeat(Box::new(atom), min, max)
                }
                None => atom,
            });
        }
        Ok(Ast::Concat(parts))
    }

    /// After `{`: `n}`, `n,}` or `n,m}`; anything else leaves `{` a plain
    /// character.
    fn counts(&mut self) -> Result<Option<(u32, Option<u32>)>, String> {
        let mut ahead = self.chars.clone();
        let number = |ahead: &mut std::iter::Peekable<std::str::Chars<'_>>| {
            let mut n: Option<u32> = None;
            while let Some(d) = ahead.peek().and_then(|c| c.to_digit(10)) {
                ahead.next();
                n = Some(n.unwrap_or(0).saturating_mul(10).saturating_add(d));
            }
            n
        };
        let Some(min) = number(&mut ahead) else {
            return Ok(None);
        };
        let max = if ahead.next_if_eq(&',').is_some() {
            number(&mut ahead)
        } else {
            Some(min)
        };
        if ahead.next() != Some('}') {
            return Ok(None);
        }
        if min > MAX_REPEAT || max.is_some_and(|m| m > MAX_REPEAT) {
            return Err(format!("a repeat count over {MAX_REPEAT}"));
        }
        if max.is_some_and(|m| m < min) {
            return Err("a repeat's counts are out of order".into());
        }
        self.chars = ahead;
        Ok(Some((min, max)))
    }

    fn group(&mut self) -> Result<Ast, String> {
        if self.chars.next_if_eq(&'?').is_some() {
            match self.chars.next() {
                Some(':') => {}
                Some('<') if !matches!(self.chars.peek(), Some('=' | '!')) => {
                    // a named group
                    if !self.chars.by_ref().any(|c| c == '>') {
                        return Err("a group name without '>'".into());
                    }
                }
                Some('=' | '!' | '<') => return Err("lookarounds aren't supported".into()),
                _ => return Err("this kind of group isn't supported".into()),
            }
        }
        self.groups += 1;
        if self.groups > MAX_GROUPS {
            return Err("groups are nested too deeply".into());
        }
        let inner = self.alt()?;
        self.groups -= 1;
        if self.chars.next() != Some(')') {
            return Err("a group without ')'".into());
        }
        Ok(inner)
    }

    fn hex(&mut self, n: usize) -> Result<u32, String> {
        let mut v = 0;
        for _ in 0..n {
            let d = self.chars.next().and_then(|c| c.to_digit(16));
            v = v * 16 + d.ok_or("a bad hex escape")?;
        }
        Ok(v)
    }

    fn escape(&mut self, in_class: bool) -> Result<Item, String> {
        let c = self.chars.next().ok_or("a trailing '\\'")?;
        Ok(Item::Char(match c {
            'd' => return Ok(Item::Set(digit())),
            'D' => return Ok(Item::Set(negate(digit()))),
            'w' => return Ok(Item::Set(word())),
            'W' => return Ok(Item::Set(negate(word()))),
            's' => return Ok(Item::Set(space())),
            'S' => return Ok(Item::Set(negate(space()))),
            'n' => 10,
            'r' => 13,
            't' => 9,
            'f' => 12,
            'v' => 11,
            '0' if !self.chars.peek().is_some_and(char::is_ascii_digit) => 0,
            'b' if in_class => 8,
            'b' | 'B' => return Err("word boundaries aren't supported".into()),
            '1'..='9' | 'k' => return Err("backreferences aren't supported".into()),
            'x' => self.hex(2)?,
            'u' => {
                let v = if self.chars.next_if_eq(&'{').is_some() {
                    let mut v = 0u32;
                    loop {
                        match self.chars.next() {
                            Some('}') => break v,
                            Some(c) => {
                                let d = c.to_digit(16).ok_or("a bad \\u{...} escape")?;
                                v = v.saturating_mul(16).saturating_add(d);
                            }
                            None => return Err("a bad \\u{...} escape".into()),
                        }
                    }
                } else {
                    self.hex(4)?
                };
                char::from_u32(v)
                    .ok_or("surrogate escapes aren't supported")?
                    .into()
            }
            c if c.is_ascii_alphanumeric() => {
                return Err(format!("the escape \\{c} isn't supported"));
            }
            c => c.into(),
        }))
    }

    /// After `[`.
    fn class(&mut self) -> Result<Set, String> {
        let negated = self.chars.next_if_eq(&'^').is_some();
        let mut set = Set::new();
        loop {
            let first = match self.chars.next().ok_or("a class without ']'")? {
                ']' => break,
                '\\' => self.escape(true)?,
                c => Item::Char(c.into()),
            };
            let lo = match first {
                Item::Set(s) => {
                    set.extend(s);
                    continue;
                }
                Item::Char(c) => c,
            };
            let mut ahead = self.chars.clone();
            if ahead.next() == Some('-') && !matches!(ahead.peek(), Some(']') | None) {
                self.chars.next();
                let hi = match self.chars.next().ok_or("a class without ']'")? {
                    '\\' => self.escape(true)?,
                    c => Item::Char(c.into()),
                };
                match hi {
                    Item::Char(hi) if hi >= lo => set.push((lo, hi)),
                    Item::Char(_) => return Err("a class range is out of order".into()),
                    Item::Set(s) => {
                        set.extend(s);
                        set.extend([(lo, lo), (0x2d, 0x2d)]);
                    }
                }
            } else {
                set.push((lo, lo));
            }
        }
        Ok(if negated { negate(set) } else { normalize(set) })
    }
}

fn parse(pattern: &str) -> Result<Ast, String> {
    let mut p = Parser {
        chars: pattern.chars().peekable(),
        groups: 0,
    };
    let ast = p.alt()?;
    match p.chars.next() {
        None => Ok(ast),
        Some(_) => Err("a ')' without '('".into()),
    }
}

#[derive(Debug)]
enum Op {
    Char(Set, usize),
    Split(usize, usize),
    Start(usize),
    End(usize),
    Match,
}

#[derive(Default)]
struct Nfa {
    ops: Vec<Op>,
    /// Which expression each state belongs to.
    part: Vec<usize>,
}

/// Work done compiling, so that no request can ask for too much of it.
pub(crate) fn spend(budget: &mut usize, n: usize) -> Result<(), String> {
    *budget = budget
        .checked_sub(n)
        .ok_or("the patterns and lengths are too costly to enforce")?;
    Ok(())
}

impl Nfa {
    fn push(&mut self, part: usize, op: Op) -> Result<usize, String> {
        if self.ops.len() >= MAX_NFA {
            return Err("the pattern is too large".into());
        }
        self.ops.push(op);
        self.part.push(part);
        Ok(self.ops.len() - 1)
    }

    /// The entry of `ast` followed by `next`.
    fn add(
        &mut self,
        part: usize,
        ast: &Ast,
        next: usize,
        budget: &mut usize,
    ) -> Result<usize, String> {
        spend(budget, 1)?;
        Ok(match ast {
            Ast::Set(s) => {
                spend(budget, s.len())?;
                self.push(part, Op::Char(writable(s.clone()), next))?
            }
            Ast::Start => self.push(part, Op::Start(next))?,
            Ast::End => self.push(part, Op::End(next))?,
            Ast::Concat(parts) => {
                let mut at = next;
                for p in parts.iter().rev() {
                    at = self.add(part, p, at, budget)?;
                }
                at
            }
            Ast::Alt(alts) => {
                let mut entry = None;
                for a in alts {
                    let e = self.add(part, a, next, budget)?;
                    entry = Some(match entry {
                        None => e,
                        Some(o) => self.push(part, Op::Split(o, e))?,
                    });
                }
                entry.unwrap_or(next)
            }
            Ast::Repeat(a, min, max) => {
                let mut at = next;
                match max {
                    None => {
                        let split = self.push(part, Op::Split(next, next))?;
                        let body = self.add(part, a, split, budget)?;
                        self.ops[split] = Op::Split(body, next);
                        at = split;
                    }
                    // nested, `(x(x)?)?`, so each state leads to few others
                    Some(max) => {
                        for _ in *min..*max {
                            let body = self.add(part, a, at, budget)?;
                            at = self.push(part, Op::Split(body, next))?;
                        }
                    }
                }
                for _ in 0..*min {
                    at = self.add(part, a, at, budget)?;
                }
                at
            }
        })
    }

    /// The states reading or ending something that `seeds` lead to without
    /// reading, sorted.
    fn closure(
        &self,
        seeds: Vec<usize>,
        start: bool,
        end: bool,
        seen: &mut [u32],
        round: &mut u32,
        budget: &mut usize,
    ) -> Result<Vec<usize>, String> {
        *round += 1;
        let mut todo = seeds;
        let mut out = Vec::new();
        let mut visits = 0;
        while let Some(s) = todo.pop() {
            visits += 1;
            if seen[s] == *round {
                continue;
            }
            seen[s] = *round;
            match self.ops[s] {
                Op::Split(a, b) => todo.extend([a, b]),
                Op::Start(n) if start => todo.push(n),
                Op::Start(_) => {}
                Op::End(n) => {
                    if end {
                        todo.push(n);
                    }
                    out.push(s);
                }
                Op::Char(..) | Op::Match => out.push(s),
            }
        }
        spend(budget, visits)?;
        out.sort_unstable();
        Ok(out)
    }
}

/// A DFA over code points. State 0 is the start.
#[derive(Debug)]
pub(crate) struct Dfa {
    /// Per state, sorted `(first, last, next)`.
    pub trans: Vec<Vec<(u32, u32, u32)>>,
    pub accept: Vec<bool>,
}

/// The DFA of the strings that match all of `parts`: each a pattern, and
/// whether it must match the whole string (else anywhere in it).
pub(crate) fn compile(parts: &[(&str, bool)], budget: &mut usize) -> Result<Dfa, String> {
    let mut nfa = Nfa::default();
    let mut entries = Vec::new();
    let mut matches = Vec::new();
    for (i, &(pattern, whole)) in parts.iter().enumerate() {
        spend(budget, pattern.len())?;
        let mut ast = parse(pattern)?;
        if !whole {
            let any = || Ast::Repeat(Box::new(Ast::Set(vec![(0, 0x10ffff)])), 0, None);
            ast = Ast::Concat(vec![any(), ast, any()]);
        }
        let end = nfa.push(i, Op::Match)?;
        matches.push(end);
        entries.push(nfa.add(i, &ast, end, budget)?);
    }

    // the ranges no state tells apart
    let mut bounds: Vec<u32> = Vec::new();
    for op in &nfa.ops {
        if let Op::Char(s, _) = op {
            spend(budget, s.len())?;
            bounds.extend(s.iter().flat_map(|&(lo, hi)| [lo, hi + 1]));
        }
    }
    bounds.sort_unstable();
    bounds.dedup();
    if bounds.len() > MAX_CLASSES {
        return Err("the pattern tells too many characters apart".into());
    }

    let mut seen = vec![0; nfa.ops.len()];
    let mut round = 0;
    // a part with no state left can never match
    let alive = |set: &[usize]| (0..parts.len()).all(|p| set.iter().any(|&s| nfa.part[s] == p));
    let start = nfa.closure(entries, true, false, &mut seen, &mut round, budget)?;
    let mut sets = vec![start.clone()];
    // the start is apart: only there does `^` hold
    let mut ids: HashMap<Vec<usize>, u32> = HashMap::new();
    let mut dfa = Dfa {
        trans: Vec::new(),
        accept: Vec::new(),
    };
    let mut at = 0;
    while at < sets.len() {
        let set = sets[at].clone();
        let ends = set
            .iter()
            .filter(|&&s| matches!(nfa.ops[s], Op::End(_)))
            .copied()
            .collect();
        let ended = nfa.closure(ends, at == 0, true, &mut seen, &mut round, budget)?;
        dfa.accept
            .push(matches.iter().all(|m| set.contains(m) || ended.contains(m)));
        let mut row: Vec<(u32, u32, u32)> = Vec::new();
        for w in bounds.windows(2) {
            let (lo, hi) = (w[0], w[1] - 1);
            spend(budget, set.len())?;
            let seeds: Vec<usize> = set
                .iter()
                .filter_map(|&s| match &nfa.ops[s] {
                    Op::Char(ranges, next) => {
                        let i = ranges.partition_point(|r| r.1 < lo);
                        ranges.get(i).is_some_and(|r| r.0 <= lo).then_some(*next)
                    }
                    _ => None,
                })
                .collect();
            if seeds.is_empty() {
                continue;
            }
            let next = nfa.closure(seeds, false, false, &mut seen, &mut round, budget)?;
            if !alive(&next) {
                continue;
            }
            let id = match ids.get(&next) {
                Some(&id) => id,
                None => {
                    if sets.len() >= MAX_DFA {
                        return Err("the pattern needs too many states".into());
                    }
                    spend(budget, next.len())?;
                    let id = sets.len() as u32;
                    sets.push(next.clone());
                    ids.insert(next, id);
                    id
                }
            };
            match row.last_mut() {
                Some(last) if last.2 == id && last.1 + 1 == lo => last.1 = hi,
                _ => row.push((lo, hi, id)),
            }
        }
        dfa.trans.push(row);
        at += 1;
    }
    Ok(dfa)
}
