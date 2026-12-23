//! The pass condition of the decode tests: on one GPU and one build, the
//! owned path and candle's path with the same kernels give the same bits.
//!
//! - **Restart every step.** Each decode step starts from the reference's
//!   state (KV rows, indexer caches, DeltaNet and convolution state, PLE's
//!   previous tokens, positions): the reference takes the step, the sequence
//!   goes back, the other run takes it, and so on; the sequence goes on from
//!   the reference's. A difference cannot accumulate, and is reported at its
//!   first step, layer and state.
//! - **`to_bits`** of the logits and of everything the step wrote. No
//!   tolerance.
//! - The reference against itself, the owned path by graph replay and by
//!   direct launches, and by graph replay twice.
//! - **Batches** run candle's own ops, not the kernels of the above, so they
//!   are not held to the reference's bits: the same batched step taken twice
//!   from the same state must give the same bits, and each sequence's logits
//!   must be nearer its own reference's than another sequence's. How far they
//!   are is printed.
//! - Kernels that decline are errors (`aie_kernels::probe::set_strict`).
//!
//! The arithmetic itself is checked apart from this (`f64check.rs`): two
//! paths on the same kernels agree on a wrong kernel too.
//!
//! **Across hardware** nothing here applies: see
//! [`cross_hardware_tolerance`].

#![allow(dead_code)]

use super::common::{argmax, compare};
use aie_backend::Token;
use aie_candle::{BatchSeq, Model, Session, StateBits, set_decode_reference};
use std::sync::Arc;

/// The most failures listed.
const SHOWN: usize = 12;

/// The bound for comparing with logits made on other hardware (another GPU
/// generation, another driver's compiler, the CPU), keyed on the GPU's name
/// and the driver's version. A placeholder: there is no such comparison yet,
/// so there is no entry. A new one records the GPU, the driver and the
/// attention split its bound was measured on. It is never used between two
/// runs on the same GPU and build, which must agree bit for bit.
pub fn cross_hardware_tolerance(_gpu: &str, _driver: &str) -> Option<f32> {
    None
}

/// The GPU's name and the driver's version, for the log.
pub fn gpu_and_driver() -> String {
    std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=name,driver_version", "--format=csv,noheader"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .trim()
                .replace('\n', "; ")
        })
        .unwrap_or_else(|| "unknown (no nvidia-smi)".into())
}

/// Turns strict kernels on until dropped.
pub struct Strict;

impl Strict {
    pub fn on() -> Strict {
        aie_kernels::probe::set_strict(true);
        Strict
    }
}

impl Drop for Strict {
    fn drop(&mut self) {
        aie_kernels::probe::set_strict(false);
    }
}

/// One step's results.
#[derive(Clone)]
pub struct Step {
    pub logits: Vec<f32>,
    pub state: StateBits,
}

/// Where `got` differs from `want`, bit for bit; `None` if nowhere. `kinds`
/// ([`Model::layer_kinds`]) names the blocks of the layers.
pub fn difference(kinds: &[Vec<&str>], got: &Step, want: &Step) -> Option<String> {
    let mut found = Vec::new();
    let names = |s: &Step| s.state.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>();
    if names(got) != names(want) {
        return Some(format!(
            "another state: {:?}, expected {:?}",
            names(got),
            names(want)
        ));
    }
    // the state is listed by layer, so the first is the earliest
    for ((name, a), (_, b)) in got.state.iter().zip(&want.state) {
        if a != b {
            let n = a.iter().zip(b).filter(|(a, b)| a != b).count();
            let at = a.iter().zip(b).position(|(a, b)| a != b).unwrap_or(0);
            let layer: Option<usize> = name
                .strip_prefix("blk.")
                .and_then(|r| r.split(' ').next())
                .and_then(|r| r.parse().ok());
            let block = layer
                .and_then(|l| kinds.get(l))
                .map_or(String::new(), |k| format!(" ({})", k.join(", ")));
            found.push(format!(
                "{name}{block}: {n} of {} values, first at {at}",
                a.len().max(b.len())
            ));
        }
    }
    let bits = |x: &[f32]| x.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    if bits(&got.logits) != bits(&want.logits) {
        let n = got
            .logits
            .iter()
            .zip(&want.logits)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let max = got
            .logits
            .iter()
            .zip(&want.logits)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        found.push(format!(
            "logits: {n} of {} differ, by up to {max:e}",
            want.logits.len()
        ));
    }
    if found.is_empty() {
        return None;
    }
    found.truncate(4);
    Some(found.join("; "))
}

/// A way to run a step, to be compared with the reference.
pub struct Path<'a> {
    pub name: &'a str,
    /// Set up the switches before the step.
    pub set: &'a dyn Fn(),
}

/// Runs the reference's step it is given, and checks it.
pub type Observe<'a> = dyn FnMut(&mut dyn FnMut()) -> Result<(), String> + 'a;

/// Feed `prompt`, then each of `tokens`, one decode step each, restarting
/// every path from the reference's state. `reference` sets the switches of
/// the reference path, `observe` runs around its step (the f64 check). After
/// the call the switches are the reference's. Returns the steps of the
/// reference, and what differed.
pub fn restart(
    model: &Arc<Model>,
    prompt: &[Token],
    tokens: &[Token],
    reference: &dyn Fn(),
    paths: &[Path<'_>],
    observe: &mut Observe<'_>,
) -> (Vec<Step>, Vec<String>) {
    let kinds = model.layer_kinds();
    let mut s = model.new_session((prompt.len() + tokens.len() + 16) as u32);
    reference();
    model
        .forward_logits(&mut s, prompt)
        .expect("the prompt runs");
    let take = |s: &mut Session, t: Token| {
        let logits = model.forward_logits(s, &[t]).expect("the step runs");
        let state = s.state_bits().expect("the state is read");
        Step { logits, state }
    };
    let (mut steps, mut failures) = (Vec::new(), Vec::new());
    for (i, &t) in tokens.iter().enumerate() {
        let len = s.checkpoint().expect("a checkpoint");
        reference();
        let mut first = None;
        if let Err(e) = observe(&mut || first = Some(take(&mut s, t))) {
            failures.push(format!("step {i} ({} keys): f64 check: {e}", len + 1));
        }
        let first = first.expect("observe runs the step");
        for path in paths {
            s.rewind(len).expect("back one step");
            s.checkpoint().expect("a checkpoint");
            (path.set)();
            let got = take(&mut s, t);
            if let Some(d) = difference(&kinds, &got, &first) {
                failures.push(format!("step {i} ({} keys): {}: {d}", len + 1, path.name));
            }
        }
        // the reference again, whose state the sequence goes on from
        s.rewind(len).expect("back one step");
        reference();
        let again = take(&mut s, t);
        if let Some(d) = difference(&kinds, &again, &first) {
            failures.push(format!(
                "step {i} ({} keys): the reference run to run: {d}",
                len + 1
            ));
        }
        steps.push(again);
        // one failing step says where to look; the rest only repeat it
        if failures.len() >= SHOWN {
            break;
        }
    }
    reference();
    (steps, failures)
}

/// The largest difference between two rows of logits.
fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()))
}

/// Decode `steps` tokens of each of `prompts` all at once (production:
/// candle's ops), twice over, and one sequence at a time on the reference
/// (our kernels), from the same prefills. The two batched runs must agree bit
/// for bit, and each sequence must be nearer its own reference than any other
/// sequence's, which a mixed-up row would not be; the distance to the
/// reference is printed. `token(i, at)` is sequence `i`'s token at position
/// `at`. Leaves the reference's switch on.
pub fn batch(
    model: &Arc<Model>,
    prompts: &[Vec<Token>],
    steps: usize,
    token: &dyn Fn(usize, usize) -> Token,
) -> Vec<String> {
    let kinds = model.layer_kinds();
    let n = prompts.len();
    let room: usize = prompts.iter().map(|p| p.len() + steps + 32).sum();
    // one run alone, two batched
    let mut runs: Vec<_> = (0..3)
        .map(|_| {
            let pool = model.new_batch_pool_for(room, n).expect("a pool");
            let seqs: Vec<BatchSeq> = prompts.iter().map(|_| BatchSeq::new()).collect();
            (pool, seqs)
        })
        .collect();
    set_decode_reference(false);
    for (pool, seqs) in &mut runs {
        for (seq, p) in seqs.iter_mut().zip(prompts) {
            model
                .forward_batch_logits(pool, &mut [(seq, p, false)])
                .expect("the prompt runs");
        }
    }
    let mut failures = Vec::new();
    let (mut own, mut reference) = (vec![Vec::new(); n], vec![Vec::new(); n]);
    let [alone, first, second] = &mut runs[..] else {
        unreachable!("three runs");
    };
    for step in 0..steps {
        let next: Vec<[Token; 1]> = prompts
            .iter()
            .enumerate()
            .map(|(i, p)| [token(i, p.len() + step)])
            .collect();
        set_decode_reference(false);
        let mut together = |(pool, seqs): &mut (_, Vec<BatchSeq>)| -> Vec<Step> {
            let mut work: Vec<_> = seqs
                .iter_mut()
                .zip(&next)
                .map(|(seq, t)| (seq, &t[..], true))
                .collect();
            let logits = model
                .forward_batch_logits(pool, &mut work)
                .expect("the batched step runs");
            logits
                .into_iter()
                .zip(seqs.iter())
                .map(|(l, seq)| Step {
                    logits: l.expect("logits"),
                    state: pool.state_bits(model, seq).expect("the state"),
                })
                .collect()
        };
        let got = together(first);
        let again = together(second);
        for (i, (got, again)) in got.iter().zip(&again).enumerate() {
            if let Some(d) = difference(&kinds, again, got) {
                failures.push(format!(
                    "step {step}, sequence {i}: a batch of {n} run to run: {d}"
                ));
            }
        }
        set_decode_reference(true);
        let (pool, seqs) = &mut *alone;
        let want: Vec<Vec<f32>> = seqs
            .iter_mut()
            .zip(&next)
            .map(|(seq, t)| {
                model
                    .forward_batch_logits(pool, &mut [(seq, t, true)])
                    .expect("the step runs")
                    .remove(0)
                    .expect("logits")
            })
            .collect();
        for (i, got) in got.into_iter().enumerate() {
            assert!(
                got.logits.iter().all(|x| x.is_finite()),
                "step {step}, sequence {i}: a batched logit is not finite"
            );
            let near = max_diff(&got.logits, &want[i]);
            if let Some(j) = (0..n).find(|&j| j != i && max_diff(&got.logits, &want[j]) <= near) {
                failures.push(format!(
                    "step {step}, sequence {i}: batched logits are nearer sequence {j}'s reference than its own"
                ));
            }
            own[i].push(got.logits);
            reference[i].push(want[i].clone());
        }
        if !failures.is_empty() {
            break;
        }
    }
    for (i, (a, b)) in own.iter().zip(&reference).enumerate() {
        eprintln!(
            "sequence {i}, batch of {n} (candle's ops) against alone (the reference): {}",
            compare(a, b)
        );
    }
    failures
}

/// Information only: where a run from its own history first differs from the
/// reference's steps.
pub fn first_divergence(reference: &[Step], run: &[Vec<f32>]) -> String {
    for (i, (r, x)) in reference.iter().zip(run).enumerate() {
        if r.logits
            .iter()
            .zip(x)
            .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            let miss = if argmax(&r.logits) != argmax(x) {
                ", top token too"
            } else {
                ""
            };
            return format!("first differs at step {i}{miss}");
        }
    }
    format!("no difference in {} steps", run.len().min(reference.len()))
}
