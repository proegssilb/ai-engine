//! A diagnostic of the decode tests, printed when `AIE_TEST_NUDGE_DIAG=1`;
//! it decides nothing (the pass condition is `bitexact.rs`). It runs the
//! reference a few times with every block input moved by one ulp
//! ([`aie_candle::Model::set_input_nudge`]) and tables where a candidate
//! misses the reference's top token and whether a nudged run misses it too:
//! how far rounding alone moves a model's answer.

#![allow(dead_code)]

use super::common::argmax;
use std::fmt::Write as _;

/// How many nudged runs: `AIE_NUDGE_VARIANTS`, 3 by default.
pub fn variants() -> u64 {
    match std::env::var("AIE_NUDGE_VARIANTS") {
        Ok(v) => {
            let k = v.parse().expect("AIE_NUDGE_VARIANTS is a number");
            assert!(k > 0, "AIE_NUDGE_VARIANTS is at least 1");
            k
        }
        Err(_) => 3,
    }
}

/// The reference run again with each nudge: `run` gives the logits per step.
pub fn nudged_runs(
    model: &aie_candle::Model,
    mut run: impl FnMut() -> Vec<Vec<f32>>,
) -> Vec<Vec<Vec<f32>>> {
    let runs = (1..=variants())
        .map(|seed| {
            model.set_input_nudge(seed);
            run()
        })
        .collect();
    model.set_input_nudge(0);
    runs
}

/// A step where a run's top token is not the reference's.
pub struct Miss {
    pub step: usize,
    /// How far below the reference's top its pick is, in the reference.
    pub gap: f32,
}

/// What [`judge`] found.
pub struct Verdict {
    /// The candidate's misses, each with the seeds of the nudged runs that
    /// miss the same step.
    pub misses: Vec<(Miss, Vec<usize>)>,
    /// Each nudged run's misses.
    pub nudges: Vec<Vec<Miss>>,
    /// The candidate's median per-step largest logit difference.
    pub median: f32,
    /// The same over all steps of all nudged runs.
    pub nudge_median: f32,
    /// Why the candidate fails; empty if it passes.
    pub failures: Vec<String>,
}

impl Verdict {
    /// The table printed for one prompt.
    pub fn table(&self, name: &str) -> String {
        let mut s = format!(
            "{name}: {} top-token misses, median logit difference {:.5} (nudged reference {:.5})\n",
            self.misses.len(),
            self.median,
            self.nudge_median
        );
        for (m, seeds) in &self.misses {
            let shared = if seeds.is_empty() {
                "NO nudge misses here".into()
            } else {
                format!("nudge seeds {seeds:?} miss here too")
            };
            let _ = writeln!(s, "  step {:4}  ref gap {:.4}  {shared}", m.step, m.gap);
        }
        for (k, misses) in self.nudges.iter().enumerate() {
            let list: Vec<String> = misses
                .iter()
                .map(|m| format!("{} ({:.4})", m.step, m.gap))
                .collect();
            let _ = writeln!(
                s,
                "  nudge seed {}: {} misses, step (ref gap): {}",
                k + 1,
                misses.len(),
                list.join(", ")
            );
        }
        s
    }
}

/// Per step: the largest logit difference, and the miss if there is one.
/// Says in `failures` which logits are not finite.
fn steps(
    name: &str,
    run: &[Vec<f32>],
    reference: &[Vec<f32>],
    failures: &mut Vec<String>,
) -> (Vec<f32>, Vec<Miss>) {
    if run.len() != reference.len() {
        failures.push(format!(
            "{name}: {} steps, the reference {}",
            run.len(),
            reference.len()
        ));
    }
    let (mut diffs, mut misses) = (Vec::new(), Vec::new());
    for (step, (x, y)) in run.iter().zip(reference).enumerate() {
        if x.len() != y.len() || !x.iter().chain(y).all(|v| v.is_finite()) {
            failures.push(format!(
                "{name}: step {step}: logits that are not finite (here or in the reference)"
            ));
            continue;
        }
        diffs.push(
            x.iter()
                .zip(y)
                .map(|(p, q)| (p - q).abs())
                .fold(0.0f32, f32::max),
        );
        let (tx, ty) = (argmax(x), argmax(y));
        if tx != ty {
            let gap = y[ty] - y[tx];
            misses.push(Miss { step, gap });
        }
    }
    (diffs, misses)
}

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(f32::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(0.0)
}

/// `candidate` against `reference` under the rule of the module docs, with
/// `nudged` the reference's nudged runs. All are logits per step.
pub fn judge(candidate: &[Vec<f32>], reference: &[Vec<f32>], nudged: &[Vec<Vec<f32>>]) -> Verdict {
    let mut failures = Vec::new();
    let (diffs, misses) = steps("candidate", candidate, reference, &mut failures);
    let mut nudge_diffs = Vec::new();
    let mut nudges = Vec::new();
    for (k, run) in nudged.iter().enumerate() {
        let name = format!("nudge seed {}", k + 1);
        let (diffs, misses) = steps(&name, run, reference, &mut failures);
        nudge_diffs.extend(diffs);
        nudges.push(misses);
    }
    let misses: Vec<(Miss, Vec<usize>)> = misses
        .into_iter()
        .map(|m| {
            let seeds = nudges
                .iter()
                .enumerate()
                .filter(|(_, n)| n.iter().any(|x| x.step == m.step))
                .map(|(k, _)| k + 1)
                .collect();
            (m, seeds)
        })
        .collect();
    for (m, seeds) in &misses {
        if seeds.is_empty() {
            failures.push(format!(
                "step {}: the top token missed (ref gap {:.4}) where no nudged reference misses",
                m.step, m.gap
            ));
        }
    }
    let (median, nudge_median) = (median(diffs), self::median(nudge_diffs));
    let bar = (3.0 * nudge_median).max(0.05);
    if median > bar {
        failures.push(format!("median logit difference {median} > {bar}"));
    }
    Verdict {
        misses,
        nudges,
        median,
        nudge_median,
        failures,
    }
}
