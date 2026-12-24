//! What a string must be: `pattern`, `format`, `minLength` and `maxLength`,
//! and whether a string begun can still be finished within all of them.

use std::collections::HashMap;
use std::sync::Arc;

use crate::regex::{self, Dfa, spend};

/// No bound.
pub(crate) const NO_MAX: u32 = u32::MAX;
/// The largest `minLength` or `maxLength`.
pub(crate) const MAX_LENGTH: u32 = 1_000_000;
/// Entries (states times lengths) of the table of exact lengths.
const MAX_TABLE: usize = 1 << 20;
/// Longest `pattern`, in bytes.
const MAX_PATTERN: usize = 2_048;
/// The longest `email`, `hostname` and `uri`, and an email's local part.
const MAX_EMAIL: u32 = 254;
const MAX_HOSTNAME: u32 = 253;
const MAX_URI: u32 = 2_048;
const MAX_LOCAL: u32 = 64;
/// Compiling work for all the rules of one request.
const BUDGET: usize = 20_000_000;

/// Years 0001 to 9999: many parsers have no year 0.
const DATE: &str = r"(?:(?:000[1-9]|00[1-9]\d|0[1-9]\d\d|[1-9]\d{3})-(?:(?:0[13578]|1[02])-(?:0[1-9]|[12]\d|3[01])|(?:0[469]|11)-(?:0[1-9]|[12]\d|30)|02-(?:0[1-9]|1\d|2[0-8]))|(?:\d\d(?:0[48]|[2468][048]|[13579][26])|(?:0[48]|[2468][048]|[13579][26])00)-02-29)";
const TIME: &str =
    r"(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d(?:\.\d{1,9})?(?:[Zz]|[+-](?:[01]\d|2[0-3]):[0-5]\d)";
const IPV4: &str =
    r"(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)";
const LABEL: &str = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?";

/// The `format`s enforced, those of the hosted APIs. Others are annotations.
pub(crate) const FORMATS: &[&str] = &[
    "date-time",
    "date",
    "time",
    "duration",
    "email",
    "hostname",
    "uri",
    "ipv4",
    "ipv6",
    "uuid",
];

/// The most characters a string of this `format` may have, where its
/// expression alone doesn't say.
fn format_max(format: &str) -> u32 {
    match format {
        "email" => MAX_EMAIL,
        "hostname" => MAX_HOSTNAME,
        "uri" => MAX_URI,
        _ => NO_MAX,
    }
}

/// The expression a `format` stands for, matching the whole string. No run
/// of characters in one is without a limit, its own or [`format_max`]'s.
fn format_pattern(format: &str) -> String {
    match format {
        "date" => DATE.into(),
        "time" => TIME.into(),
        "date-time" => format!("{DATE}[Tt]{TIME}"),
        // RFC 3339 appendix A
        "duration" => {
            let n = r"\d{1,9}";
            let time = format!("T(?:{n}H(?:{n}M(?:{n}S)?)?|{n}M(?:{n}S)?|{n}S)");
            format!("P(?:{n}W|(?:{n}Y(?:{n}M(?:{n}D)?)?|{n}M(?:{n}D)?|{n}D)(?:{time})?|{time})")
        }
        // an unquoted local part, and a domain with a dot
        "email" => {
            let atom = r"[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+";
            format!(r"{atom}(?:\.{atom})*@(?:{LABEL}\.)+{LABEL}")
        }
        "hostname" => format!(r"{LABEL}(?:\.{LABEL})*"),
        // RFC 3986, absolute
        "uri" => {
            let pct = "%[0-9A-Fa-f]{2}";
            let plain = r"A-Za-z0-9\-._~!$&'()*+,;=";
            let segment = format!("(?:[{plain}:@]|{pct})*");
            let host = format!(r"(?:\[[0-9A-Fa-f:.]{{1,45}}\]|(?:[{plain}]|{pct})*)");
            let authority = format!(r"(?:(?:[{plain}:]|{pct})*@)?{host}(?::\d{{0,5}})?");
            let query = format!("(?:[{plain}:@/?]|{pct})*");
            format!(
                r"[A-Za-z][A-Za-z0-9+.-]*:(?://{authority}(?:/{segment})*|/?(?:(?:[{plain}:@]|{pct})+(?:/{segment})*)?)(?:\?{query})?(?:#{query})?"
            )
        }
        "ipv4" => IPV4.into(),
        // RFC 4291
        "ipv6" => {
            let h = "[0-9A-Fa-f]{1,4}";
            let last = format!("(?:{h}:{h}|{IPV4})");
            format!(
                "(?:(?:{h}:){{6}}{last}\
                 |::(?:{h}:){{5}}{last}\
                 |(?:{h})?::(?:{h}:){{4}}{last}\
                 |(?:(?:{h}:){{0,1}}{h})?::(?:{h}:){{3}}{last}\
                 |(?:(?:{h}:){{0,2}}{h})?::(?:{h}:){{2}}{last}\
                 |(?:(?:{h}:){{0,3}}{h})?::{h}:{last}\
                 |(?:(?:{h}:){{0,4}}{h})?::{last}\
                 |(?:(?:{h}:){{0,5}}{h})?::{h}\
                 |(?:(?:{h}:){{0,6}}{h})?::)"
            )
        }
        _ => "[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}".into(),
    }
}

/// The automaton of a `pattern` or `format`, and what can follow each state.
#[derive(Debug)]
struct Shape {
    dfa: Dfa,
    /// Characters to the nearest end; `NO_MAX` from a state with none.
    shortest: Vec<u32>,
    /// Characters to the farthest end; `NO_MAX` with no limit.
    longest: Vec<u32>,
    /// Where only an exact window of lengths will do: for each state and
    /// length `k`, the least length from `k` up that can end.
    table: Vec<u32>,
    /// Lengths per state in `table`.
    width: usize,
}

#[derive(Debug)]
pub(crate) struct Rule {
    /// `None`: any characters.
    shape: Option<Shape>,
    pub min: u32,
    pub max: u32,
}

impl Rule {
    /// Whether the rule is only one of length.
    pub fn any_text(&self) -> bool {
        self.shape.is_none()
    }

    /// Whether a string in state `q` with `count` characters can be ended.
    pub fn viable(&self, q: u32, count: u32) -> bool {
        if count > self.max {
            return false;
        }
        let least = self.min.saturating_sub(count);
        let most = if self.max == NO_MAX {
            NO_MAX
        } else {
            self.max - count
        };
        let Some(s) = &self.shape else {
            return least <= most;
        };
        let q = q as usize;
        if s.shortest[q] == NO_MAX {
            false
        } else if least == 0 {
            s.shortest[q] <= most
        } else if most == NO_MAX || (most - least) as usize >= s.dfa.accept.len() {
            // with a window as wide as the automaton, any longer path can be
            // cut down to fit in it
            s.longest[q] >= least
        } else {
            s.table[q * s.width + least as usize] <= most
        }
    }

    /// Whether the string may end here.
    pub fn accepts(&self, q: u32, count: u32) -> bool {
        count >= self.min
            && count <= self.max
            && self.shape.as_ref().is_none_or(|s| s.dfa.accept[q as usize])
    }

    /// The count after one more character: past `min` with no `max` it no
    /// longer matters.
    fn next_count(&self, count: u32) -> u32 {
        if self.max == NO_MAX {
            (count + 1).min(self.min)
        } else {
            count + 1
        }
    }

    /// The state and count after the character `c`, if the string can still
    /// be ended then.
    pub fn step(&self, q: u32, count: u32, c: u32) -> Option<(u32, u32)> {
        let next = match &self.shape {
            None => 0,
            Some(s) => {
                let row = &s.dfa.trans[q as usize];
                let t = row.get(row.partition_point(|t| t.1 < c))?;
                if t.0 > c {
                    return None;
                }
                t.2
            }
        };
        let count = self.next_count(count);
        self.viable(next, count).then_some((next, count))
    }

    /// Whether some character from `lo` to `hi` can be next.
    pub fn any_step(&self, q: u32, count: u32, lo: u32, hi: u32) -> bool {
        let count = self.next_count(count);
        match &self.shape {
            None => self.viable(0, count),
            Some(s) => {
                let row = &s.dfa.trans[q as usize];
                row[row.partition_point(|t| t.1 < lo)..]
                    .iter()
                    .take_while(|t| t.0 <= hi)
                    .any(|t| self.viable(t.2, count))
            }
        }
    }

    /// Whether `text` as a whole keeps the rule.
    pub fn matches(&self, text: &str) -> bool {
        let mut at = (0, 0);
        for c in text.chars() {
            match self.step(at.0, at.1, c.into()) {
                Some(n) => at = n,
                None => return false,
            }
        }
        self.accepts(at.0, at.1)
    }
}

fn shape(dfa: Dfa, min: u32, max: u32, budget: &mut usize) -> Result<Shape, String> {
    let n = dfa.accept.len();
    let mut before: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (q, row) in dfa.trans.iter().enumerate() {
        spend(budget, row.len() + 1)?;
        for &(_, _, next) in row {
            if before[next as usize].last() != Some(&q) {
                before[next as usize].push(q);
            }
        }
    }
    let mut shortest = vec![NO_MAX; n];
    let mut todo: std::collections::VecDeque<usize> = (0..n).filter(|&q| dfa.accept[q]).collect();
    for &q in &todo {
        shortest[q] = 0;
    }
    while let Some(q) = todo.pop_front() {
        for &p in &before[q] {
            if shortest[p] == NO_MAX {
                shortest[p] = shortest[q] + 1;
                todo.push_back(p);
            }
        }
    }
    // longest: settle a state once every state after it is; those never
    // settled reach a loop
    let live = |q: usize| shortest[q] != NO_MAX;
    let mut left = vec![0usize; n];
    for (q, list) in before.iter().enumerate() {
        if live(q) {
            for &p in list {
                left[p] += 1;
            }
        }
    }
    let mut longest = vec![NO_MAX; n];
    let mut best = vec![0u32; n];
    let mut todo: Vec<usize> = (0..n).filter(|&q| live(q) && left[q] == 0).collect();
    while let Some(q) = todo.pop() {
        longest[q] = best[q];
        for &p in &before[q] {
            best[p] = best[p].max(best[q] + 1);
            left[p] -= 1;
            if left[p] == 0 {
                todo.push(p);
            }
        }
    }
    let mut table = Vec::new();
    let mut width = 0;
    if max != NO_MAX && min > 0 && min <= max && ((max - min) as usize) < n {
        width = max as usize + 1;
        if n.saturating_mul(width) > MAX_TABLE {
            return Err("this pattern with these lengths is too large to enforce".into());
        }
        let edges: usize = dfa.trans.iter().map(Vec::len).sum();
        spend(budget, (n + edges).saturating_mul(width))?;
        // ends[k * n + q]: `q` can end after exactly `k` characters
        let mut ends = dfa.accept.clone();
        for k in 1..width {
            for row in &dfa.trans {
                let can = row.iter().any(|t| ends[(k - 1) * n + t.2 as usize]);
                ends.push(can);
            }
        }
        table = vec![NO_MAX; n * width];
        for q in 0..n {
            let mut least = NO_MAX;
            for k in (0..width).rev() {
                if ends[k * n + q] {
                    least = k as u32;
                }
                table[q * width + k] = least;
            }
        }
    }
    Ok(Shape {
        dfa,
        shortest,
        longest,
        table,
        width,
    })
}

type Key = (Option<String>, Option<&'static str>, u32, u32);

/// The rules compiled for one request, each once, within one budget.
pub(crate) struct Rules {
    made: HashMap<Key, Result<Arc<Rule>, String>>,
    budget: usize,
}

impl Default for Rules {
    fn default() -> Rules {
        Rules {
            made: HashMap::new(),
            budget: BUDGET,
        }
    }
}

impl Rules {
    pub fn rule(
        &mut self,
        pattern: Option<&str>,
        format: Option<&'static str>,
        min: u32,
        max: u32,
    ) -> Result<Arc<Rule>, String> {
        let key = (pattern.map(String::from), format, min, max);
        if let Some(r) = self.made.get(&key) {
            return r.clone();
        }
        let rule = self.build(pattern, format, min, max).map(Arc::new);
        self.made.insert(key, rule.clone());
        rule
    }

    fn build(
        &mut self,
        pattern: Option<&str>,
        format: Option<&'static str>,
        min: u32,
        max: u32,
    ) -> Result<Rule, String> {
        if pattern.is_some_and(|p| p.len() > MAX_PATTERN) {
            return Err(format!("the pattern is over {MAX_PATTERN} bytes"));
        }
        let cap = format.map_or(NO_MAX, format_max);
        if min > cap {
            return Err(format!("minLength is over the {cap} this format may have"));
        }
        let max = max.min(cap);
        // an email's local part has a limit of its own
        let local = (format == Some("email")).then(|| format!("[^@]{{1,{MAX_LOCAL}}}@[^@]*"));
        let format = format.map(format_pattern);
        let mut parts: Vec<(&str, bool)> = Vec::new();
        parts.extend(pattern.map(|p| (p, false)));
        parts.extend(format.as_deref().map(|f| (f, true)));
        parts.extend(local.as_deref().map(|l| (l, true)));
        let shape = if parts.is_empty() {
            None
        } else {
            let dfa = regex::compile(&parts, &mut self.budget)?;
            Some(shape(dfa, min, max, &mut self.budget)?)
        };
        Ok(Rule { shape, min, max })
    }
}
