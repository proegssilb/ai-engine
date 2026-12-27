//! `xn-ptts`'s `normalize_text` for English with the default rules (ptts
//! 0.4.1), by way of Ollama's Go port: typographic marks the tokenizer lacks
//! are folded to ASCII or dropped, symbols that are read aloud are spelled
//! out, then [`super::rewrite`] reads each word.
//!
//! The rules come from `xn-ptts` (<https://github.com/gradium-ai/xn-ptts>),
//! under its MIT license:
//!
//! Permission is hereby granted, free of charge, to any person obtaining a
//! copy of this software and associated documentation files (the "Software"),
//! to deal in the Software without restriction, including without limitation
//! the rights to use, copy, modify, merge, publish, distribute, sublicense,
//! and/or sell copies of the Software, and to permit persons to whom the
//! Software is furnished to do so, subject to the following conditions:
//!
//! The above copyright notice and this permission notice shall be included in
//! all copies or substantial portions of the Software.
//!
//! THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//! IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//! FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//! AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//! LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
//! FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
//! DEALINGS IN THE SOFTWARE.

use super::rewrite::{SLASH_UNITS, currency_of, rewrite_text};

const DOUBLE_QUOTES: &str = "»«‹›“”„‟″‶⹂❝❞❠〝〞〟＂";
const SINGLE_QUOTES: &str = "‘’‚‛′‵❛❜❟＇ʼʻʹ´`";

fn alphanumeric(c: Option<char>) -> bool {
    c.is_some_and(char::is_alphanumeric)
}

fn digit(c: Option<char>) -> bool {
    c.is_some_and(|c| c.is_ascii_digit())
}

fn space(c: Option<char>) -> bool {
    c.is_some_and(char::is_whitespace)
}

pub(crate) fn normalize(input: &str) -> String {
    let mut res = Appender::default();
    let chars: Vec<char> = input.chars().collect();
    let at = |i: usize| chars.get(i).copied();
    // the first character from i on that is not a space
    let after = |mut i: usize| {
        while space(at(i)) {
            i += 1;
        }
        at(i)
    };
    // where markup such as "<br>" or "</think>" that starts at i ends
    let tag = |i: usize| {
        let mut j = i + 1;
        if at(j) == Some('/') {
            j += 1;
        }
        if !at(j).is_some_and(|c| c.is_ascii_alphabetic()) {
            return None;
        }
        while at(j).is_some_and(|c| c.is_ascii_alphanumeric() || c == '-') {
            j += 1;
        }
        (at(j) == Some('>')).then_some(j)
    };
    let mut prev: Option<char> = None;
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        match c {
            c if DOUBLE_QUOTES.contains(c) => res.push('"'),
            c if SINGLE_QUOTES.contains(c) => res.push('\''),
            '‐' | '‑' | '‒' | '―' | '−' => res.push('-'),
            '★' | '☆' => {
                // a rating such as "★★★½☆"; a lone star is decoration
                let (mut full, mut empty, mut half) = (0, 0, false);
                while matches!(at(i), Some('★' | '☆')) || at(i) == Some('½') && !half {
                    match at(i) {
                        Some('★') => full += 1,
                        Some('☆') => empty += 1,
                        _ => half = true,
                    }
                    i += 1;
                }
                i -= 1;
                let (mut n, mut of) = (full.to_string(), full + empty);
                if half {
                    n.push_str(".5");
                    of += 1;
                }
                if of < 2 {
                    res.push_space();
                } else if empty > 0 {
                    res.push_spoken(&format!("{n} out of {of} stars"));
                } else {
                    res.push_spoken(&format!("{n} stars"));
                }
            }
            // "n°5" is the number sign, not "n degrees"
            '°' | 'º' if res.ends_with_n() => {
                if res.buf.last() == Some(&'.') {
                    res.buf.pop();
                }
                let word = if res.buf.pop() == Some('N') {
                    "Number"
                } else {
                    "number"
                };
                res.push_spoken(word);
            }
            '°' => {
                res.push_spoken(if res.ends_with_one() {
                    "degree"
                } else {
                    "degrees"
                });
                let scale = match at(i + 1) {
                    Some('C') => "Celsius",
                    Some('F') => "Fahrenheit",
                    _ => "",
                };
                if !scale.is_empty() && !alphanumeric(at(i + 2)) {
                    res.push_str(scale);
                    i += 1;
                }
            }
            c if subscript(c).is_some() => res.push(subscript(c).unwrap_or(c)),
            c if superscript(c).is_some() => {
                let mut n: String = superscript(c).into_iter().collect();
                while let Some(next) = at(i + 1).and_then(superscript) {
                    n.push(next);
                    i += 1;
                }
                if res.ends_with_footnote() {
                } else if alphanumeric(prev) || prev == Some(')') {
                    res.push_spoken(&power(&n));
                } else {
                    res.push_str(&n);
                }
            }
            // "2^10" is "2 to the power of 10"
            '^' if (alphanumeric(prev) || prev == Some(')'))
                && (digit(at(i + 1)) || at(i + 1) == Some('-') && digit(at(i + 2))) =>
            {
                let mut j = i + 2;
                while digit(at(j)) {
                    j += 1;
                }
                res.push_spoken(&power(&chars[i + 1..j].iter().collect::<String>()));
                i = j - 1;
            }
            '<' if tag(i).is_some() => {
                i = tag(i).unwrap_or(i);
                res.push_space();
            }
            // arrows: "->", "=>" and "<-"
            '-' | '=' if at(i + 1) == Some('>') => {
                i += 1;
                res.push_space();
            }
            '<' if at(i + 1) == Some('-') => {
                i += 1;
                res.push_space();
            }
            '<' if at(i + 1) == Some('=') => {
                i += 1;
                res.push_spoken("less than or equal to");
            }
            '>' if at(i + 1) == Some('=') => {
                i += 1;
                res.push_spoken("greater than or equal to");
            }
            // a quoted line in markdown
            '>' if prev.is_none() || prev == Some('\n') => res.push_space(),
            c if greek(c).is_some() => res.push_spoken(greek(c).unwrap_or("")),
            c if symbol(c).is_some() => res.push_spoken(symbol(c).unwrap_or("")),
            '±' => res.push_spoken("plus or minus"),
            '❤' | '♥' => {
                // "I ❤ NY" and "made with ❤." read "love"; a heart that does
                // not follow a word or lead into the sentence is decoration
                if at(i + 1) == Some('\u{fe0f}') {
                    i += 1;
                }
                let next = after(i + 1);
                if alphanumeric(res.last())
                    && (alphanumeric(next) || next.is_some_and(|c| ".!?,;:".contains(c)))
                {
                    res.push_spoken("love");
                } else {
                    res.push_space();
                }
            }
            '~' if digit(at(i + 1)) => res.push_spoken("about"),
            '*' if digit(res.last()) && digit(after(i + 1)) => res.push_spoken("times"),
            '*' if (prev.is_none() || space(prev)) && digit(at(i + 1)) => res.push_spoken("star"),
            // "#1" is "number 1" and "C#" "C sharp"; other hashes are markup
            '#' => {
                if digit(at(i + 1)) {
                    res.push_spoken("number");
                } else if alphanumeric(prev) && !alphanumeric(at(i + 1)) {
                    res.push_spoken("sharp");
                } else {
                    res.push_space();
                }
            }
            // "_word_" is emphasis; the '_' of "snake_case" is read out later
            '_' if !(alphanumeric(prev) && alphanumeric(at(i + 1))) => res.push_space(),
            // an en dash between amounts is a range: "2020–2021", "$10–$20"
            '–' if digit(prev)
                && (digit(at(i + 1)) || at(i + 1).and_then(currency_of).is_some()) =>
            {
                res.push_spoken("to")
            }
            c if "–*—[]{}•‣◦·→←↑↓➡➜|\\^~".contains(c) => res.push_space(),
            // "250 €" reads as "250€", unless the symbol leads the next amount
            c if currency_of(c).is_some() && res.ends_with_spaced_digit() && !digit(at(i + 1)) => {
                res.pop_space();
                res.push(c);
            }
            '…' => res.push('.'),
            '=' => res.push_spoken("equals"),
            ':' if prev.is_some() && !space(prev) && at(i + 1).is_some() && !space(at(i + 1)) => {
                res.push(c)
            }
            ';' | ':' | '(' | ')' => {
                res.pop_space();
                res.push(',');
                res.push_space();
            }
            c if is_emoji(c) || c.is_control() || c.is_whitespace() => res.push_space(),
            c => res.push(c),
        }
        prev = Some(c);
        i += 1;
    }
    res.pop_space();
    let text: String = res.buf.into_iter().collect();
    strip_closing_quote(&rewrite_text(&text)).to_string()
}

/// The reference `StringAppender`: whitespace collapses to one space, and a
/// '.' or ',' swallows the whitespace and punctuation before it.
#[derive(Default)]
pub(super) struct Appender {
    pub buf: Vec<char>,
}

impl Appender {
    pub fn push(&mut self, c: char) {
        if c == '.' || c == ',' {
            while let Some(&last) = self.buf.last() {
                if !last.is_whitespace() && (!last.is_ascii_punctuation() || self.keeps(last)) {
                    break;
                }
                self.buf.pop();
            }
        }
        self.buf.push(c);
    }

    fn push_str(&mut self, s: &str) {
        s.chars().for_each(|c| self.push(c));
    }

    /// Whether `last` stays before a '.' or ',': quotes, so that they stay
    /// balanced, '@' and '+', which are spelled out after the rules read them,
    /// the '$' of an amount ("5$."), and '%' and '&', which are read aloud.
    fn keeps(&self, last: char) -> bool {
        if last == '$' {
            return self.buf.len() >= 2 && self.buf[self.buf.len() - 2].is_ascii_digit();
        }
        "\"'@+%&".contains(last)
    }

    /// A symbol's spoken form, as a word of its own.
    pub fn push_spoken(&mut self, word: &str) {
        self.push_space();
        self.push_str(word);
        self.push_space();
    }

    fn push_space(&mut self) {
        if self.buf.last().is_some_and(|c| !c.is_whitespace()) {
            self.push(' ');
        }
    }

    fn trimmed(&self) -> &[char] {
        let mut b = self.buf.as_slice();
        while let [rest @ .., last] = b
            && last.is_whitespace()
        {
            b = rest;
        }
        b
    }

    pub fn pop_space(&mut self) {
        let len = self.trimmed().len();
        self.buf.truncate(len);
    }

    /// The last character before any trailing space.
    fn last(&self) -> Option<char> {
        self.trimmed().last().copied()
    }

    /// Whether a superscript here marks a footnote: after sentence
    /// punctuation, or after a word of three letters or more that is not a
    /// unit. "studies¹" is a footnote; "x²", "mc²" and "km²" are powers.
    fn ends_with_footnote(&self) -> bool {
        if self.buf.last().is_some_and(|&c| ".,;:!?\"'".contains(c)) {
            return true;
        }
        let letters = self
            .buf
            .iter()
            .rev()
            .take_while(|c| c.is_alphabetic())
            .count();
        if letters < 3 {
            return false;
        }
        let word: String = self.buf[self.buf.len() - letters..].iter().collect();
        !SLASH_UNITS.split(' ').any(|u| u == word)
    }

    /// Whether the text ends with the number 1, which takes "degree".
    fn ends_with_one(&self) -> bool {
        match self.trimmed() {
            [.., before, '1'] => !before.is_ascii_digit() && *before != '.' && *before != ',',
            ['1'] => true,
            _ => false,
        }
    }

    /// Whether the text ends with an "n" or "N" that is a word of its own,
    /// with or without a period.
    fn ends_with_n(&self) -> bool {
        let b = self.buf.strip_suffix(&['.']).unwrap_or(&self.buf);
        match b {
            [.., before, 'n' | 'N'] => !before.is_alphanumeric(),
            ['n' | 'N'] => true,
            _ => false,
        }
    }

    /// Whether the text ends with a digit and then whitespace.
    fn ends_with_spaced_digit(&self) -> bool {
        let b = self.trimmed();
        b.len() < self.buf.len() && b.last().is_some_and(char::is_ascii_digit)
    }
}

fn strip_closing_quote(text: &str) -> &str {
    let text = text.trim_end_matches('"');
    match text.strip_suffix('\'') {
        Some(rest) if rest.ends_with(['.', '!', '?', ',', ';']) => rest,
        _ => text,
    }
}

fn power(n: &str) -> String {
    match n {
        "2" => "squared".into(),
        "3" => "cubed".into(),
        _ => format!("to the power of {n}"),
    }
}

fn symbol(c: char) -> Option<&'static str> {
    Some(match c {
        '×' => "times",
        '÷' => "divided by",
        '≤' => "less than or equal to",
        '≥' => "greater than or equal to",
        '≠' => "is not equal to",
        '≈' => "approximately",
        '√' => "square root of",
        '∞' => "infinity",
        '∑' => "sigma",
        '‰' => "per mille",
        _ => return None,
    })
}

fn greek(c: char) -> Option<&'static str> {
    const NAMES: [&str; 24] = [
        "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa",
        "lambda", "mu", "nu", "xi", "omicron", "pi", "rho", "sigma", "tau", "upsilon", "phi",
        "chi", "psi", "omega",
    ];
    let from = |base: char| c as usize - base as usize;
    let index = match c {
        'Α'..='Ρ' => from('Α'),
        'Σ'..='Ω' => from('Α') - 1,
        'α'..='ρ' => from('α'),
        'ς' => 17,
        'σ'..='ω' => from('α') - 1,
        _ => return None,
    };
    NAMES.get(index).copied()
}

/// The pictograph blocks, and the variation selector and joiner that emoji
/// sequences leave.
fn is_emoji(c: char) -> bool {
    matches!(c, '\u{1f000}'..='\u{1faff}' | '\u{2600}'..='\u{27bf}' | '\u{2b00}'..='\u{2bff}' | '\u{fe0f}' | '\u{200d}')
}

fn pair(table: &str, c: char) -> Option<char> {
    let mut chars = table.chars();
    while let (Some(from), Some(to)) = (chars.next(), chars.next()) {
        if from == c {
            return Some(to);
        }
    }
    None
}

fn subscript(c: char) -> Option<char> {
    pair("₀0₁1₂2₃3₄4₅5₆6₇7₈8₉9₊+₋-ₐaₑeₒoₓxₕhₖkₗlₘmₙnₚpₛsₜtᵢiⱼj", c)
}

fn superscript(c: char) -> Option<char> {
    pair("⁰0¹1²2³3⁴4⁵5⁶6⁷7⁸8⁹9⁻-⁺+ⁿn", c)
}
