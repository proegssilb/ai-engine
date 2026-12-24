//! Numbers within bounds: `minimum`, `maximum`, their exclusive forms and,
//! for integers, `multipleOf`. All in decimal fixed point, so exact.
//!
//! A bounded number is written without an exponent, and with no more than 15
//! significant digits once it has a fraction, so that reading it as a double
//! doesn't move it past a bound.

use serde_json::Number;

/// Fraction digits a value is held in.
const PLACES: u32 = 18;
const ONE: i128 = 10i128.pow(PLACES);
/// Integer digits, as for any integer here.
const DIGITS: u32 = 18;
/// Significant digits of a number with a fraction.
const SIGNIFICANT: u32 = 15;
/// Beyond every value that can be written.
const LIMIT: i128 = 10i128.pow(DIGITS) * ONE;

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Bounds {
    pub integer: bool,
    /// Least and greatest value, scaled by [`ONE`].
    lo: i128,
    hi: i128,
    /// Every value is a multiple of this (integers), scaled.
    multiple: i128,
}

/// How much of a bounded number has been written.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Digits {
    negative: bool,
    /// The magnitude so far, scaled.
    value: i128,
    /// Integer digits.
    int: u8,
    /// Fraction digits, once there is a `.`.
    fraction: Option<u8>,
}

/// A JSON number scaled by [`ONE`], rounded down or up, and held within
/// [`LIMIT`].
fn scaled(n: &Number, up: bool) -> i128 {
    let text = n.to_string();
    let (negative, text) = match text.strip_prefix('-') {
        Some(t) => (true, t),
        None => (false, text.as_str()),
    };
    let (mantissa, exponent) = text.split_once(['e', 'E']).unwrap_or((text, "0"));
    let exponent: i64 = exponent.parse().unwrap_or(0);
    let (int, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    // the digits, and where the point is after scaling
    let digits: Vec<u8> = int.bytes().chain(fraction.bytes()).collect();
    let point = int.len() as i64 + exponent + i64::from(PLACES);
    let mut value: i128 = 0;
    let mut rest = false;
    for (i, d) in digits.iter().enumerate() {
        let d = i128::from(d - b'0');
        if (i as i64) < point {
            value = value.saturating_mul(10).saturating_add(d).min(LIMIT);
        } else {
            rest |= d != 0;
        }
    }
    for _ in digits.len() as i64..point {
        if value == 0 || value >= LIMIT {
            break;
        }
        value = (value * 10).min(LIMIT);
    }
    // away from zero when that is the way asked for
    if rest && up != negative {
        value += 1;
    }
    if negative { -value } else { value }
}

/// The multiple of `step` at or above `a`, for `a` not negative.
fn ceil(a: i128, step: i128) -> i128 {
    (a + step - 1) / step * step
}

impl Bounds {
    /// `lower` and `upper` each with whether the bound itself is allowed.
    pub fn new(
        integer: bool,
        lower: &[(&Number, bool)],
        upper: &[(&Number, bool)],
        multiple: Option<u64>,
    ) -> Bounds {
        let lo = lower
            .iter()
            .map(|&(n, inclusive)| scaled(n, true) + i128::from(!inclusive))
            .max()
            .unwrap_or(-LIMIT);
        let hi = upper
            .iter()
            .map(|&(n, inclusive)| scaled(n, false) - i128::from(!inclusive))
            .min()
            .unwrap_or(LIMIT);
        let multiple = i128::from(multiple.unwrap_or(1)).min(LIMIT / ONE) * ONE;
        Bounds {
            integer,
            lo,
            hi,
            multiple,
        }
    }

    /// The magnitudes a number of this sign may have; empty if `.0 > .1`.
    fn range(&self, negative: bool) -> (i128, i128) {
        if !negative {
            (self.lo.max(0), self.hi)
        } else if self.lo >= 0 {
            // no "-0" where nothing below zero is allowed
            (1, 0)
        } else {
            // nor "-0" as an integer: many parsers read it as a float
            let least = if self.integer { ONE } else { 0 };
            ((-self.hi).max(least), -self.lo)
        }
    }

    /// Fraction digits allowed after `int`, the integer part's magnitude.
    fn places(&self, int_digits: u32, int_is_zero: bool) -> u32 {
        if self.integer {
            0
        } else if int_is_zero {
            SIGNIFICANT
        } else {
            SIGNIFICANT.saturating_sub(int_digits)
        }
    }

    /// The gap between the values that `places` fraction digits can write.
    fn grid(&self, places: u32) -> i128 {
        if self.integer {
            self.multiple
        } else {
            10i128.pow(PLACES - places)
        }
    }

    /// Whether some number starting like this is within the bounds.
    fn viable(&self, d: &Digits) -> bool {
        let (lo, hi) = self.range(d.negative);
        let fits = |a: i128, b: i128, step: i128| {
            let (a, b) = (a.max(lo), b.min(hi));
            a <= b && ceil(a, step) <= b
        };
        if d.int == 0 {
            // a "-" alone: some digit must be able to follow
            return (b'0'..=b'9').any(|b| self.step(*d, b).is_some());
        }
        let int = u32::from(d.int);
        if let Some(n) = d.fraction {
            let whole = d.value / ONE;
            let places = self.places(int, whole == 0);
            let width = 10i128.pow(PLACES - u32::from(n));
            // a "." still needs a digit after it
            return places > 0 && fits(d.value, d.value + width - 1, self.grid(places));
        }
        if d.value == 0 {
            return fits(0, ONE - 1, self.grid(self.places(1, true)));
        }
        // the integer part may still grow
        (0..=DIGITS - int).any(|more| {
            let ten = 10i128.pow(more);
            let step = self.grid(self.places(int + more, false));
            fits(d.value * ten, (d.value + ONE) * ten - 1, step)
        })
    }

    /// The number with `b` added, if it can still be finished.
    pub fn step(&self, d: Digits, b: u8) -> Option<Digits> {
        let mut n = d;
        match b {
            b'-' if d == Digits::default() => n.negative = true,
            b'0'..=b'9' => {
                let digit = i128::from(b - b'0');
                match d.fraction {
                    Some(at) => {
                        let whole = d.value / ONE;
                        if u32::from(at) >= self.places(u32::from(d.int), whole == 0) {
                            return None;
                        }
                        n.fraction = Some(at + 1);
                        n.value += digit * 10i128.pow(PLACES - u32::from(at) - 1);
                    }
                    None => {
                        // no leading zeros
                        if u32::from(d.int) >= DIGITS || (d.int > 0 && d.value == 0) {
                            return None;
                        }
                        n.int += 1;
                        n.value = d.value * 10 + digit * ONE;
                    }
                }
            }
            b'.' if !self.integer && d.int > 0 && d.fraction.is_none() => n.fraction = Some(0),
            _ => return None,
        }
        self.viable(&n).then_some(n)
    }

    pub fn complete(&self, d: &Digits) -> bool {
        let (lo, hi) = self.range(d.negative);
        d.int > 0
            && d.fraction != Some(0)
            && d.value >= lo
            && d.value <= hi
            && (!self.integer || d.value % self.multiple == 0)
    }

    /// Whether any number at all is within the bounds.
    pub fn satisfiable(&self) -> bool {
        (b'0'..=b'9').any(|b| self.step(Digits::default(), b).is_some())
            || self
                .step(Digits::default(), b'-')
                .is_some_and(|d| (b'0'..=b'9').any(|b| self.step(d, b).is_some()))
    }

    /// Whether the value `n` is within the bounds (for `enum` and `const`).
    pub fn contains(&self, n: &Number) -> bool {
        let (down, up) = (scaled(n, false), scaled(n, true));
        down >= self.lo && up <= self.hi && (!self.integer || down % self.multiple == 0)
    }
}
