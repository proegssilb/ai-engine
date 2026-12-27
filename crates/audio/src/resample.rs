//! Resampling with a Kaiser-windowed sinc, fed a piece at a time.

use std::f64::consts::PI;

/// Zero crossings of the sinc on each side of its centre.
const ZEROS: f64 = 32.0;
/// The filter's cutoff, as a part of the lower of the two Nyquist rates.
const CUTOFF: f64 = 0.92;
/// Shape of the window: about 80 dB of stopband.
const BETA: f64 = 8.0;
/// The most positions between two input samples the filter is worked out for.
/// Common pairs of rates need far fewer and are exact.
const MAX_PHASES: u64 = 1024;

/// Mono samples from one rate to another, a piece at a time.
pub struct Resampler {
    from: u64,
    to: u64,
    phases: u64,
    /// Input samples the filter reaches on each side.
    half: usize,
    /// `phases` filters of `2 * half` taps; empty if the rates are equal.
    taps: Vec<f32>,
    /// Input not yet done with, starting at input sample `start` (which counts
    /// `half` zeros put before the first).
    pending: Vec<f32>,
    start: u64,
    /// Input samples given, and output samples made.
    read: u64,
    made: u64,
}

impl Resampler {
    /// Rates are in samples a second, above 0. Equal rates pass the samples
    /// through.
    pub fn new(from: u32, to: u32) -> Self {
        let (from, to) = (u64::from(from), u64::from(to));
        let mut this = Self {
            from,
            to,
            phases: (to / gcd(from, to)).min(MAX_PHASES),
            half: 0,
            taps: Vec::new(),
            pending: Vec::new(),
            start: 0,
            read: 0,
            made: 0,
        };
        if from == to {
            return this;
        }
        // cycles per input sample
        let cutoff = 0.5 * CUTOFF * (to as f64 / from as f64).min(1.0);
        let reach = ZEROS / (2.0 * cutoff);
        this.half = reach.ceil() as usize;
        this.pending = vec![0.0; this.half];
        for phase in 0..this.phases {
            let offset = phase as f64 / this.phases as f64;
            let first = this.taps.len();
            for k in 0..2 * this.half {
                let x = k as f64 - (this.half as f64 - 1.0) - offset;
                let r = x / reach;
                let tap = if r.abs() >= 1.0 {
                    0.0
                } else {
                    sinc(2.0 * cutoff * x) * bessel(BETA * (1.0 - r * r).sqrt())
                };
                this.taps.push(tap as f32);
            }
            // a steady level comes out as it went in
            let sum: f32 = this.taps[first..].iter().sum();
            this.taps[first..].iter_mut().for_each(|t| *t /= sum);
        }
        this
    }

    /// Take more input, and append the output it completes.
    pub fn push(&mut self, input: &[f32], output: &mut Vec<f32>) {
        self.read += input.len() as u64;
        if self.from == self.to {
            output.extend_from_slice(input);
            return;
        }
        self.pending.extend_from_slice(input);
        self.run(output);
    }

    /// Make the output still owed, taking silence to follow the input.
    pub fn finish(mut self, output: &mut Vec<f32>) {
        if self.from == self.to {
            return;
        }
        self.pending.resize(self.pending.len() + self.half + 1, 0.0);
        self.run(output);
    }

    fn run(&mut self, output: &mut Vec<f32>) {
        let width = 2 * self.half;
        loop {
            // output sample `made` falls at input position made * from / to
            let position = u128::from(self.made) * u128::from(self.from);
            let mut index = (position / u128::from(self.to)) as u64;
            if index >= self.read {
                break;
            }
            let rest = (position % u128::from(self.to)) as u64;
            let mut phase = (rest * self.phases + self.to / 2) / self.to;
            if phase == self.phases {
                (index, phase) = (index + 1, 0);
            }
            // the zeros before the input shift it by `half`; the filter
            // starts `half - 1` before the position
            let first = (index + 1 - self.start) as usize;
            let Some(window) = self.pending.get(first..first + width) else {
                break;
            };
            let filter = &self.taps[phase as usize * width..][..width];
            output.push(window.iter().zip(filter).map(|(a, b)| a * b).sum());
            self.made += 1;
        }
        // drop what no later output reaches back to
        let next = u128::from(self.made) * u128::from(self.from) / u128::from(self.to);
        let done = (next as u64 + 1).saturating_sub(self.start) as usize;
        let done = done.min(self.pending.len());
        self.pending.drain(..done);
        self.start += done as u64;
    }
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        (PI * x).sin() / (PI * x)
    }
}

/// The modified Bessel function of the first kind, order zero.
fn bessel(x: f64) -> f64 {
    let (mut sum, mut term) = (1.0, 1.0);
    for k in 1..50 {
        term *= (x / (2.0 * f64::from(k))).powi(2);
        sum += term;
        if term < sum * 1e-12 {
            break;
        }
    }
    sum
}
