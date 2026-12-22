//! The independent math check: every recorded kernel call
//! (`aie_kernels::probe`) evaluated again in f64, from the same f32 (or
//! quantized) inputs and weights, and compared with what the kernel gave.
//! The owned and reference paths share the kernels, so comparing them says
//! nothing about a wrong kernel; this does. It is written from each op's
//! formula, not from the kernel's order of operations.
//!
//! # The bound
//!
//! Each value carries an absolute error bound (running error analysis), with
//! `u = 2^-24`:
//!
//! - `+ - * /`, `sqrt`: the inputs' errors propagated, plus `u * |result|`;
//! - a sum of `n` terms: the terms' errors plus `(n - 1) * u * Σ|terms|`,
//!   which holds for any order of addition, a tree included, fused or not;
//! - `exp` and `rsqrt` 2 ulps (`4u` relative), `log1p` 1 ulp (`2u`): CUDA's
//!   documented errors;
//! - q8_1 (the activations' quantization) is done here as the format says;
//!   where an input's own bound reaches across a rounding of the scale or of
//!   a value, the bound covers both sides;
//! - f16 results must be a rounding of a value within the bound;
//! - attention's softmax: the bound of its scores, sums and division, plus
//!   `16u (1 + |max score|)` of the weighted `|v|` for the combining of the
//!   kernel's tiles.
//!
//! The inputs of a call are exact, so a bound is that call's own rounding,
//! never accumulated drift. A kernel that computes something else is off by
//! far more.

#![allow(dead_code)]

use aie_kernels::probe::{Record, Value};
use aie_kernels::qwen4::Op;
use half::f16;
use std::collections::BTreeMap;

const U: f64 = 1.0 / (1u64 << 24) as f64;
/// Slack for results around the subnormal range.
const TINY: f64 = 1e-35;
/// Values per q8_1 (and q8_0) block: one scale each.
const BLOCK: usize = 32;
/// Values of a q8_0 by q8_1 dot product that the kernels add as integers
/// (one lane's `int4` pair) before the one rounding of their float term.
const EXACT: usize = 8;

/// A value and a bound on how far a correct f32 evaluation may be from it.
#[derive(Clone, Copy, Debug)]
pub struct B {
    pub v: f64,
    pub e: f64,
}

impl B {
    pub fn exact(x: f32) -> B {
        B {
            v: f64::from(x),
            e: 0.0,
        }
    }

    /// The result `v` of an operation whose inputs' errors amount to `e`.
    fn rounded(v: f64, e: f64) -> B {
        B {
            v,
            e: e + U * (v.abs() + e) + TINY,
        }
    }

    fn add(self, o: B) -> B {
        B::rounded(self.v + o.v, self.e + o.e)
    }

    fn sub(self, o: B) -> B {
        B::rounded(self.v - o.v, self.e + o.e)
    }

    fn mul(self, o: B) -> B {
        let e = self.v.abs() * o.e + o.v.abs() * self.e + self.e * o.e;
        B::rounded(self.v * o.v, e)
    }

    fn div(self, o: B) -> B {
        let v = self.v / o.v;
        let room = o.v.abs() - o.e;
        let e = if room > 0.0 {
            (self.e + v.abs() * o.e) / room
        } else {
            f64::INFINITY
        };
        B::rounded(v, e)
    }

    /// A math function of `ulps` documented error.
    fn func(v: f64, propagated: f64, ulps: f64) -> B {
        B {
            v,
            e: propagated + 2.0 * ulps * U * (v.abs() + propagated) + TINY,
        }
    }

    fn exp(self) -> B {
        let v = self.v.exp();
        B::func(v, v * self.e.exp_m1(), 2.0)
    }

    fn ln_1p(self) -> B {
        let v = self.v.ln_1p();
        let room = 1.0 + self.v - self.e;
        let e = if room > 0.0 {
            self.e / room
        } else {
            f64::INFINITY
        };
        B::func(v, e, 1.0)
    }

    fn sqrt(self) -> B {
        let v = self.v.max(0.0).sqrt();
        let low = (self.v - self.e).max(0.0).sqrt();
        let high = (self.v + self.e).max(0.0).sqrt();
        B::rounded(v, (v - low).max(high - v))
    }

    fn rsqrt(self) -> B {
        let v = 1.0 / self.v.sqrt();
        let low = self.v - self.e;
        let e = if low > 0.0 {
            1.0 / low.sqrt() - v
        } else {
            f64::INFINITY
        };
        B::func(v, e, 2.0)
    }

    fn neg(self) -> B {
        B {
            v: -self.v,
            e: self.e,
        }
    }

    fn abs(self) -> B {
        B {
            v: self.v.abs(),
            e: self.e,
        }
    }

    fn at_least(self, floor: f64) -> B {
        B {
            v: self.v.max(floor),
            e: self.e,
        }
    }

    fn sigmoid(self) -> B {
        B::exact(1.0).div(B::exact(1.0).add(self.neg().exp()))
    }

    /// `x / (1 + exp(-x))`
    fn silu(self) -> B {
        self.div(B::exact(1.0).add(self.neg().exp()))
    }
}

/// The sum of `terms`, in any order.
fn sum(terms: impl IntoIterator<Item = B>) -> B {
    let (mut v, mut e, mut abs, mut n) = (0.0, 0.0, 0.0, 0usize);
    for t in terms {
        v += t.v;
        e += t.e;
        abs += t.v.abs() + t.e;
        n += 1;
    }
    B {
        v,
        e: e + n.saturating_sub(1) as f64 * U * abs + TINY,
    }
}

fn dot(a: impl IntoIterator<Item = B>, b: impl IntoIterator<Item = B>) -> B {
    sum(a.into_iter().zip(b).map(|(a, b)| a.mul(b)))
}

/// `w . x` over runs of `block` values, `w` and the values of `x` being such
/// that a run's sum is exact (quantized: integers times two scales), so that
/// each run rounds once. `block` 1 is a plain f32 dot product.
fn block_dot(w: &[f32], x: &[B], block: usize) -> B {
    let (mut v, mut e, mut abs, mut n) = (0.0, 0.0, 0.0, 0usize);
    for (w, x) in w.chunks(block).zip(x.chunks(block)) {
        let mut s = 0.0;
        for (&w, x) in w.iter().zip(x) {
            s += f64::from(w) * x.v;
            e += f64::from(w).abs() * x.e;
        }
        v += s;
        abs += s.abs();
        n += 1;
    }
    B {
        v,
        e: e + n as f64 * U * (abs + e) + TINY,
    }
}

/// `x` quantized to q8_1 and back, as the kernels' block format says: per 32
/// values, scale `d = amax / 127` in f32, stored in f16, and `round(x / d)`.
fn q8_1(x: &[B]) -> Vec<B> {
    let mut out = Vec::with_capacity(x.len());
    for block in x.chunks(BLOCK) {
        let amax = block.iter().fold(0.0f64, |m, x| m.max(x.v.abs()));
        let slack = block.iter().fold(0.0f64, |m, x| m.max(x.e));
        let d = |amax: f64| (amax.max(0.0) as f32) / 127.0;
        let scales = [d(amax), d(amax - slack), d(amax + slack)];
        let stored = scales.map(|d| f64::from(f16::from_f32(d).to_f32()));
        for x in block {
            if amax == 0.0 && slack == 0.0 {
                out.push(B::exact(0.0));
                continue;
            }
            let code = |x: f64, d: f32| {
                if d == 0.0 {
                    0.0
                } else {
                    f64::from((x as f32 / d).round().clamp(-127.0, 127.0))
                }
            };
            let v = code(x.v, scales[0]) * stored[0];
            let mut e = 0.0f64;
            if x.e > 0.0 || slack > 0.0 {
                for (&d, &s) in scales.iter().zip(&stored) {
                    for at in [x.v - x.e, x.v, x.v + x.e] {
                        e = e.max((code(at, d) * s - v).abs());
                    }
                }
            }
            out.push(B { v, e });
        }
    }
    out
}

/// A tensor argument's shape and values.
fn floats(v: &Value) -> Result<(&[usize], &[f32]), String> {
    match v {
        Value::F32(s, d) => Ok((s, d)),
        other => Err(format!("expected a float tensor, got {other:?}")),
    }
}

fn ints(v: &Value) -> Result<&[u32], String> {
    match v {
        Value::U32(_, d) => Ok(d),
        other => Err(format!("expected a u32 tensor, got {other:?}")),
    }
}

/// A weight matrix (or stack): shape, values, and the block size its sums
/// are exact over.
fn weights(v: &Value) -> Result<(&[usize], &[f32], usize), String> {
    match v {
        Value::Weights(s, d, ty) if ty == "Q8_0" => Ok((s, d, EXACT)),
        Value::Weights(s, d, ty) if ty == "F32" => Ok((s, d, 1)),
        Value::Weights(_, _, ty) => Err(format!("weights of type {ty} are not covered")),
        other => Err(format!("expected weights, got {other:?}")),
    }
}

fn num(v: &Value) -> Result<f64, String> {
    match v {
        Value::Num(x) => Ok(*x),
        other => Err(format!("expected a number, got {other:?}")),
    }
}

fn exact(x: &[f32]) -> Vec<B> {
    x.iter().map(|&x| B::exact(x)).collect()
}

/// What the checks found, per kernel: calls, values, and the largest
/// difference as a share of its bound.
#[derive(Default)]
pub struct Stats(pub BTreeMap<String, (usize, usize, f64)>);

impl std::fmt::Display for Stats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (name, (calls, values, worst)) in &self.0 {
            writeln!(
                f,
                "  {name:24} {calls:6} calls {values:9} values, worst difference {worst:.3} of its bound"
            )?;
        }
        Ok(())
    }
}

/// Collects one call's comparisons.
struct Call<'a> {
    name: String,
    seen: &'a mut (usize, usize, f64),
}

impl Call<'_> {
    fn close(&mut self, at: usize, got: f32, want: B) -> Result<(), String> {
        let diff = (f64::from(got) - want.v).abs();
        // the bounds are first order: a hair of room for the rest
        let bound = want.e * 1.001;
        if !got.is_finite() || !bound.is_finite() || diff > bound {
            return Err(format!(
                "{}: value {at} is {got:e}, f64 says {:e}, {diff:e} apart, bound {bound:e}",
                self.name, want.v
            ));
        }
        self.seen.1 += 1;
        self.seen.2 = self
            .seen
            .2
            .max(if diff == 0.0 { 0.0 } else { diff / bound });
        Ok(())
    }

    fn all(&mut self, got: &[f32], want: &[B]) -> Result<(), String> {
        if got.len() != want.len() {
            return Err(format!(
                "{}: {} values, expected {}",
                self.name,
                got.len(),
                want.len()
            ));
        }
        for (at, (&g, &w)) in got.iter().zip(want).enumerate() {
            self.close(at, g, w)?;
        }
        Ok(())
    }

    /// `got` is `want` rounded to f16.
    fn f16(&mut self, at: usize, got: f32, want: B) -> Result<(), String> {
        let round = |x: f64| f16::from_f32(x as f32).to_f32();
        let (low, high) = (round(want.v - want.e), round(want.v + want.e));
        if !(low..=high).contains(&got) {
            return Err(format!(
                "{}: f16 value {at} is {got:e}, expected {low:e}..={high:e}",
                self.name
            ));
        }
        self.seen.1 += 1;
        Ok(())
    }

    fn same(&mut self, what: &str, got: &[u32], want: &[u32]) -> Result<(), String> {
        if got != want {
            let at = got.iter().zip(want).position(|(a, b)| a != b);
            return Err(format!("{}: {what} differ at {at:?}", self.name));
        }
        self.seen.1 += got.len();
        Ok(())
    }
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|x| x.to_bits()).collect()
}

/// Check every recorded call, adding to `stats`.
pub fn check(records: &[Record], stats: &mut Stats) -> Result<(), String> {
    for r in records {
        let key = match r.args.first() {
            Some(Value::Elem(op)) => {
                let op = format!("{op:?}");
                format!("{} {}", r.name, op.split('(').next().unwrap_or(&op))
            }
            _ => r.name.to_string(),
        };
        let seen = stats.0.entry(key.clone()).or_default();
        seen.0 += 1;
        check_one(r, &mut Call { name: key, seen })?;
    }
    Ok(())
}

fn check_one(r: &Record, c: &mut Call<'_>) -> Result<(), String> {
    let a = &r.args;
    let out = |i: usize| floats(&r.out[i]);
    match r.name {
        "matvec" => {
            let (ws, w, block) = weights(&a[0])?;
            let (xs, x) = floats(&a[1])?;
            let (n, cols) = (ws[0], ws[1]);
            let mut want = Vec::new();
            for row in x.chunks(cols).take(xs[0]) {
                let row = exact(row);
                let row = if block > 1 { q8_1(&row) } else { row };
                want.extend((0..n).map(|i| block_dot(&w[i * cols..][..cols], &row, block)));
            }
            c.all(out(0)?.1, &want)
        }
        "rms_norm" => {
            let (xs, x) = floats(&a[0])?;
            let w = floats(&a[1])?.1;
            let eps = B::exact(num(&a[2])? as f32);
            let d = *xs.last().ok_or("rms_norm of a scalar")?;
            let mut want = Vec::new();
            for row in x.chunks(d) {
                let row = exact(row);
                let square = sum(row.iter().map(|&x| x.mul(x)));
                let inv = square.div(B::exact(d as f32)).add(eps).rsqrt();
                want.extend(
                    row.iter()
                        .zip(w)
                        .map(|(&x, &w)| x.mul(inv).mul(B::exact(w))),
                );
            }
            c.all(out(0)?.1, &want)
        }
        "elementwise" => {
            let Value::Elem(op) = a[0] else {
                return Err("elementwise without its op".into());
            };
            let x = floats(&a[1])?.1;
            let b = || floats(&a[2]).map(|t| t.1);
            let cc = || floats(&a[3]).map(|t| t.1);
            let mut want = Vec::with_capacity(x.len());
            for (i, &x) in x.iter().enumerate() {
                let x = B::exact(x);
                want.push(match op {
                    Op::SiluScaled(s) => x.mul(B::exact(s)).silu(),
                    Op::SigmoidScaled(s) => x.mul(B::exact(s)).sigmoid(),
                    Op::SiluMul => x.silu().mul(B::exact(b()?[i])),
                    Op::MulSigmoid => x.mul(B::exact(b()?[i]).sigmoid()),
                    Op::AddMulSigmoid => x.add(B::exact(b()?[i]).mul(B::exact(cc()?[0]).sigmoid())),
                    Op::SoftplusScale => {
                        let z = x.add(B::exact(b()?[i]));
                        let tail = z.abs().neg().exp().ln_1p();
                        z.at_least(0.0).add(tail).mul(B::exact(cc()?[i]))
                    }
                    Op::MulSignedSqrtGate(s) => {
                        let z = B::exact(cc()?[0]).mul(B::exact(s));
                        let root = z.abs().at_least(f64::from(1e-6f32)).sqrt();
                        let sign = if z.v == 0.0 { 0.0 } else { z.v.signum() };
                        let gate = root.mul(B::exact(sign as f32)).sigmoid();
                        let mut y = x.mul(gate);
                        // a z within its bound of 0 may have either sign
                        if z.v.abs() <= z.e {
                            y.e += x.v.abs() * 1e-3;
                        }
                        y
                    }
                });
            }
            c.all(out(0)?.1, &want)
        }
        "hc_pre" => {
            let (xs, xn) = floats(&a[0])?;
            let gate = floats(&a[1])?.1;
            let scale = B::exact(num(&a[2])? as f32);
            let (rows, streams, n) = (xs[0], xs[1], xs[2]);
            let mut want = Vec::new();
            for t in 0..rows {
                for i in 0..n {
                    let at = |h: usize| t * streams * n + h * n + i;
                    let s = sum((0..streams)
                        .map(|h| B::exact(xn[at(h)]).mul(B::exact(gate[at(h)]).sigmoid())));
                    want.push(scale.mul(s));
                }
            }
            c.all(out(0)?.1, &want)
        }
        "hc_post" => {
            let (ys, y) = floats(&a[0])?;
            let residual = floats(&a[1])?.1;
            let inject = floats(&a[2])?.1;
            let (gate_in, gate_out) = (num(&a[3])? as f32, num(&a[4])? as f32);
            let (rows, n) = (ys[0], ys[1]);
            let streams = inject.len() / rows;
            let mut want = Vec::new();
            for t in 0..rows {
                for h in 0..streams {
                    let gate = B::exact(inject[t * streams + h])
                        .mul(B::exact(gate_in))
                        .sigmoid()
                        .mul(B::exact(gate_out));
                    want.extend((0..n).map(|i| {
                        B::exact(y[t * n + i])
                            .mul(gate)
                            .add(B::exact(residual[(t * streams + h) * n + i]))
                    }));
                }
            }
            c.all(out(0)?.1, &want)
        }
        "conv_step" => {
            let x = floats(&a[0])?.1;
            let (ws, w) = floats(&a[1])?;
            let history = floats(&a[2])?.1;
            let dilation = num(&a[3])? as usize;
            let silu = num(&a[4])? != 0.0;
            let (channels, k) = (ws[0], ws[1]);
            let rows = (k - 1) * dilation;
            let mut want = Vec::new();
            for ch in 0..channels {
                let w = &w[ch * k..][..k];
                let taps = (0..k - 1).map(|t| history[t * dilation * channels + ch]);
                let taps = taps.chain([x[ch]]).map(B::exact);
                let s = dot(w.iter().map(|&w| B::exact(w)), taps);
                want.push(if silu { s.silu() } else { s });
            }
            c.all(out(0)?.1, &want)?;
            let mut shifted = history[channels..rows * channels].to_vec();
            shifted.extend_from_slice(x);
            c.same("history", &bits(floats(&r.after[2])?.1), &bits(&shifted))
        }
        "gdn" => {
            let (ks, q) = floats(&a[0])?;
            let k = floats(&a[1])?.1;
            let (vs, v) = floats(&a[2])?;
            let g = floats(&a[3])?.1;
            let beta = floats(&a[4])?.1;
            let state = floats(&a[5])?.1;
            let scale = B::exact(num(&a[6])? as f32);
            let (nk, nv, d) = (ks[0], vs[0], vs[1]);
            let mut read = Vec::new();
            let mut next = Vec::new();
            for h in 0..nv {
                let k = exact(&k[(h % nk) * d..][..d]);
                let q = exact(&q[(h % nk) * d..][..d]);
                let keep = B::exact(g[h]).exp();
                for col in 0..d {
                    let m = exact(&state[(h * d + col) * d..][..d]);
                    let old = dot(m.iter().copied(), k.iter().copied());
                    let delta = B::exact(v[h * d + col])
                        .sub(keep.mul(old))
                        .mul(B::exact(beta[h]));
                    let new: Vec<B> = m
                        .iter()
                        .zip(&k)
                        .map(|(&m, &k)| keep.mul(m).add(k.mul(delta)))
                        .collect();
                    read.push(dot(new.iter().copied(), q.iter().copied()).mul(scale));
                    next.extend(new);
                }
            }
            c.all(out(0)?.1, &read)?;
            c.all(floats(&r.after[5])?.1, &next)
        }
        "rope_partial" => {
            let (xs, x) = floats(&a[0])?;
            let cos = floats(&a[1])?.1;
            let sin = floats(&a[2])?.1;
            let rot = num(&a[3])? as usize;
            let (heads, d, half) = (xs[1], xs[2], rot / 2);
            let mut want = exact(x);
            for (i, head) in want.chunks_mut(d).enumerate() {
                let at = (i / heads) * half;
                rotate(head, &cos[at..at + half], &sin[at..at + half]);
            }
            c.all(out(0)?.1, &want)
        }
        "index_store" => {
            let key = floats(&a[0])?.1;
            let step = ints(&a[1])?;
            let norm = floats(&a[2])?.1;
            let (aux_s, aux) = floats(&r.after[3])?;
            let (pooled_s, pooled) = floats(&r.after[4])?;
            let ratio = num(&a[5])? as usize;
            let cos = floats(&a[6])?.1;
            let sin = floats(&a[7])?.1;
            let eps = B::exact(num(&a[8])? as f32);
            let d = aux_s[1];
            let slot = step[0] as usize;
            for (j, &k) in key.iter().enumerate() {
                c.f16(j, aux[slot * d + j], B::exact(k))?;
            }
            let row = step[1] as usize;
            if row >= pooled_s[0] {
                return Ok(());
            }
            let mean: Vec<B> = (0..d)
                .map(|j| {
                    let rows = step[2..2 + ratio].iter();
                    sum(rows.map(|&at| B::exact(aux[at as usize * d + j])))
                        .div(B::exact(ratio as f32))
                })
                .collect();
            let square = sum(mean.iter().map(|&m| m.mul(m)));
            let inv = square.div(B::exact(d as f32)).add(eps).rsqrt();
            let mut want: Vec<B> = mean
                .iter()
                .zip(norm)
                .map(|(&m, &w)| m.mul(inv).mul(B::exact(w)))
                .collect();
            rotate(&mut want, cos, sin);
            for (j, &w) in want.iter().enumerate() {
                c.f16(j, pooled[row * d + j], w)?;
            }
            Ok(())
        }
        "index_score" => {
            let (qs, q) = floats(&a[0])?;
            let pooled = floats(&a[1])?.1;
            let rows = ints(&a[2])?;
            let len = ints(&a[3])?[0] as usize;
            let n_blocks = num(&a[4])? as usize;
            let ratio = num(&a[5])? as usize;
            let stride = num(&a[6])? as usize;
            let (heads, d) = (qs[0], qs[1]);
            let scale = B::func(1.0 / (d as f64).sqrt(), 0.0, 0.5);
            let want: Vec<B> = (0..n_blocks)
                .map(|b| {
                    if b >= len / ratio {
                        return B::exact(0.0);
                    }
                    let row = rows[(b + 1) * ratio - 1] as usize / stride;
                    let k = exact(&pooled[row * d..][..d]);
                    sum((0..heads).map(|h| {
                        let q = exact(&q[h * d..][..d]);
                        dot(q, k.iter().copied()).at_least(0.0)
                    }))
                    .mul(scale)
                })
                .collect();
            c.all(out(0)?.1, &want)
        }
        "block_select" => {
            let scores = floats(&a[0])?.1;
            let rows = ints(&a[1])?;
            let len = (ints(&a[2])?[0] as usize).min(rows.len());
            let ratio = num(&a[3])? as usize;
            let slots = num(&a[4])? as usize;
            let complete = (len / ratio).min(scores.len());
            let mut order: Vec<usize> = (0..complete).collect();
            order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
            order.truncate(slots);
            order.sort_unstable();
            let mut kept: Vec<u32> = order
                .iter()
                .flat_map(|&b| rows[b * ratio..(b + 1) * ratio].iter().copied())
                .collect();
            kept.extend_from_slice(&rows[complete * ratio..len]);
            if kept.is_empty() && len > 0 {
                kept.push(rows[len - 1]);
            }
            let n = kept.len() as u32;
            kept.resize(slots * ratio + ratio - 1, 0);
            // the recorded rows come out as floats or u32 by their dtype
            c.same("chosen rows", ints(&r.out[0])?, &kept)?;
            c.same("their number", ints(&r.out[1])?, &[n])
        }
        "decode_attention" => attention(r, c),
        "topk_softmax" => {
            let (ls, logits) = floats(&a[0])?;
            let k = num(&a[1])? as usize;
            let normalize = num(&a[2])? != 0.0;
            let ids = ints(&r.out[0])?;
            let weights = out(1)?.1;
            let n_exp = ls[1];
            for (t, row) in logits.chunks(n_exp).enumerate() {
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let p: Vec<B> = row
                    .iter()
                    .map(|&l| B::exact(l).sub(B::exact(max)).exp())
                    .collect();
                let picked = &ids[t * k..][..k];
                let total = if normalize {
                    sum(picked.iter().map(|&e| p[e as usize]))
                } else {
                    sum(p.iter().copied())
                };
                // nothing left out beats a pick by more than rounding
                let least = picked
                    .iter()
                    .map(|&e| f64::from(row[e as usize]))
                    .fold(f64::INFINITY, f64::min);
                let slack = 4.0 * U * (1.0 + f64::from(max).abs());
                for (e, &l) in row.iter().enumerate() {
                    if !picked.contains(&(e as u32)) && f64::from(l) > least + slack {
                        return Err(format!("{}: token {t} left out expert {e}", c.name));
                    }
                }
                for (j, &e) in picked.iter().enumerate() {
                    c.close(t * k + j, weights[t * k + j], p[e as usize].div(total))?;
                }
            }
            Ok(())
        }
        "moe_ffn" => {
            let (xs, x) = floats(&a[0])?;
            let ids = ints(&a[1])?;
            let routed = floats(&a[2])?.1;
            let (gs, gate, block) = weights(&a[3])?;
            let up = weights(&a[4])?.1;
            let down = weights(&a[5])?.1;
            let (tokens, width) = (xs[0], xs[1]);
            let (n_exp, ff) = (gs[0], gs[1]);
            let k = ids.len() / tokens;
            if block != EXACT {
                return Err(format!("{}: experts that are not Q8_0", c.name));
            }
            let mut want = Vec::new();
            for (t, x) in x.chunks(width).enumerate() {
                let x = q8_1(&exact(x));
                // per pick, the quantized activations between the two layers
                let act: Vec<Vec<B>> = (0..k)
                    .map(|j| {
                        let e = ids[t * k + j] as usize;
                        assert!(e < n_exp, "an expert id out of range");
                        let act: Vec<B> = (0..ff)
                            .map(|row| {
                                let at = (e * ff + row) * width;
                                let g = block_dot(&gate[at..at + width], &x, EXACT);
                                let u = block_dot(&up[at..at + width], &x, EXACT);
                                g.silu().mul(u)
                            })
                            .collect();
                        q8_1(&act)
                    })
                    .collect();
                for row in 0..width {
                    want.push(sum((0..k).map(|j| {
                        let e = ids[t * k + j] as usize;
                        let at = (e * width + row) * ff;
                        block_dot(&down[at..at + ff], &act[j], EXACT)
                            .mul(B::exact(routed[t * k + j]))
                    })));
                }
            }
            c.all(out(0)?.1, &want)
        }
        other => Err(format!("no f64 check for the kernel {other}")),
    }
}

/// The partial rotation of one head (or key): value `j` pairs with `j +
/// cos.len()`, the values past both halves stay.
fn rotate(head: &mut [B], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    for j in 0..half {
        let (x0, x1) = (head[j], head[j + half]);
        let (c, s) = (B::exact(cos[j]), B::exact(sin[j]));
        head[j] = x0.mul(c).sub(x1.mul(s));
        head[j + half] = x0.mul(s).add(x1.mul(c));
    }
}

/// `decode_attention(q, k, v, rows, lens, max_len, scale, window)`.
fn attention(r: &Record, c: &mut Call<'_>) -> Result<(), String> {
    let a = &r.args;
    let (qs, q) = floats(&a[0])?;
    let (ks, k) = floats(&a[1])?;
    let v = floats(&a[2])?.1;
    let rows = ints(&a[3])?;
    let lens = ints(&a[4])?;
    let max_len = num(&a[5])? as usize;
    let scale = B::exact(num(&a[6])? as f32);
    let window = match &a[7] {
        Value::None => None,
        w => Some(num(w)? as usize),
    };
    let (n_head, d, n_kv) = (qs[1], qs[2], ks[1]);
    let group = n_head / n_kv;
    let mut want = Vec::new();
    for (b, &len) in lens.iter().enumerate() {
        let len = (len as usize).min(max_len);
        let live: Vec<usize> = (0..len)
            .filter(|p| window.is_none_or(|w| len - 1 - p < w))
            .map(|p| rows[b * max_len + p] as usize)
            .collect();
        for h in 0..n_head {
            let g = h / group;
            let qh = exact(&q[(b * n_head + h) * d..][..d]);
            let scores: Vec<B> = live
                .iter()
                .map(|&row| {
                    let kr = exact(&k[(row * n_kv + g) * d..][..d]);
                    dot(qh.iter().copied(), kr).mul(scale)
                })
                .collect();
            let max = scores.iter().fold(f64::NEG_INFINITY, |m, s| m.max(s.v));
            let p: Vec<B> = scores
                .iter()
                .map(|s| s.sub(B::exact(max as f32)).exp())
                .collect();
            let total = sum(p.iter().copied());
            for e in 0..d {
                let values = live.iter().map(|&row| v[(row * n_kv + g) * d + e]);
                let (mut terms, mut abs) = (Vec::with_capacity(live.len()), 0.0);
                for (&p, x) in p.iter().zip(values) {
                    abs += p.v * f64::from(x).abs();
                    terms.push(p.mul(B::exact(x)));
                }
                let mut y = sum(terms).div(total);
                y.e += 16.0 * U * (1.0 + max.abs()) * abs / total.v;
                want.push(y);
            }
        }
    }
    c.all(floats(&r.out[0])?.1, &want)
}
