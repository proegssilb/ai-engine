//! Which experts the router really picks: decaying usage counts (phase 4d).
//!
//! One counter per (layer, expert). A layer's counters are bumped once per
//! forward step for every expert that got at least one token in that step
//! (not once per token: a long prefill is a handful of steps, a long chat
//! is thousands, so a prompt that touches every expert cannot look like a
//! habit). Every `halflife` steps of a layer, that layer's counters are
//! halved, so old habits fade at the pace the model is used.
//!
//! The counts feed two things: the cache's admission rule (`cache.rs`), and
//! the routing profile the daemon keeps per model (`aie_plan::candle`), which
//! the planner reads to pick the experts that stay in RAM.
//!
//! Counters are atomics, bumped from the thread that runs the layer. A bump
//! racing a halving may be lost or kept: the counts are statistics, nothing
//! depends on them being exact.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

/// A count of one step is this many units, so halving keeps some
/// resolution (a single use survives four halvings).
pub const UNIT: u32 = 16;

/// The default number of steps per halving (a decoded token is one step).
pub const DEFAULT_HALFLIFE: u64 = 2048;

struct LayerUsage {
    counts: Vec<AtomicU32>,
    steps: AtomicU64,
    /// Routing runs inside a GPU kernel that reports nothing to the host.
    uncounted: AtomicBool,
}

/// Decaying per-expert usage counts for a whole model.
pub struct Usage {
    layers: Vec<LayerUsage>,
    halflife: u64,
}

impl Usage {
    /// Counters for `n_layer` layers of `n_expert` experts, halved every
    /// `halflife` steps of a layer (0 = never).
    pub fn new(n_layer: usize, n_expert: usize, halflife: u64) -> Usage {
        Usage {
            layers: (0..n_layer)
                .map(|_| LayerUsage {
                    counts: (0..n_expert).map(|_| AtomicU32::new(0)).collect(),
                    steps: AtomicU64::new(0),
                    uncounted: AtomicBool::new(false),
                })
                .collect(),
            halflife,
        }
    }

    /// Start from earlier counts (`counts[layer][expert]`, in steps, as
    /// [`Usage::snapshot`] gives them). Rows that don't fit are skipped:
    /// the caller checks a profile against the model first.
    pub fn seed(&self, counts: &[Vec<f32>]) {
        for (layer, row) in self.layers.iter().zip(counts) {
            if row.len() != layer.counts.len() {
                continue;
            }
            for (c, v) in layer.counts.iter().zip(row) {
                let units = (v.max(0.0) * UNIT as f32).round();
                c.store(units.min(u32::MAX as f32) as u32, Ordering::Relaxed);
            }
        }
    }

    /// Say that `layer`'s routing is not seen (the fused GPU kernel picks the
    /// experts itself): its row is left out of [`Usage::snapshot`] (empty), so
    /// it is not mistaken for a layer whose experts are never used.
    pub fn mark_uncounted(&self, layer: usize) {
        if let Some(l) = self.layers.get(layer) {
            l.uncounted.store(true, Ordering::Relaxed);
        }
    }

    /// One forward step of `layer`: `experts` got tokens.
    pub fn record(&self, layer: usize, experts: impl IntoIterator<Item = usize>) {
        let Some(l) = self.layers.get(layer) else {
            return;
        };
        for e in experts {
            if let Some(c) = l.counts.get(e) {
                let _ = c.try_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                    Some(v.saturating_add(UNIT))
                });
            }
        }
        let step = l.steps.fetch_add(1, Ordering::Relaxed) + 1;
        if self.halflife > 0 && step % self.halflife == 0 {
            for c in &l.counts {
                let _ = c.try_update(Ordering::Relaxed, Ordering::Relaxed, |v| Some(v >> 1));
            }
        }
    }

    /// The count of an expert, in units (0 if there is no such expert).
    pub fn weight(&self, layer: usize, expert: usize) -> u32 {
        self.layers
            .get(layer)
            .and_then(|l| l.counts.get(expert))
            .map_or(0, |c| c.load(Ordering::Relaxed))
    }

    /// Every count, in steps: `[layer][expert]`. An uncounted layer's row is
    /// empty.
    pub fn snapshot(&self) -> Vec<Vec<f32>> {
        self.layers
            .iter()
            .map(|l| {
                if l.uncounted.load(Ordering::Relaxed) {
                    return Vec::new();
                }
                l.counts
                    .iter()
                    .map(|c| c.load(Ordering::Relaxed) as f32 / UNIT as f32)
                    .collect()
            })
            .collect()
    }

    /// The most steps any layer has run since the start.
    pub fn steps(&self) -> u64 {
        self.layers
            .iter()
            .map(|l| l.steps.load(Ordering::Relaxed))
            .max()
            .unwrap_or(0)
    }

    pub fn halflife(&self) -> u64 {
        self.halflife
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_uncounted_layer_has_an_empty_row() {
        let u = Usage::new(2, 3, 0);
        u.record(0, [1]);
        u.mark_uncounted(1);
        let s = u.snapshot();
        assert_eq!(s[0], vec![0.0, 1.0, 0.0]);
        assert!(s[1].is_empty());
        u.mark_uncounted(9); // no such layer: ignored
    }

    #[test]
    fn a_step_counts_once_per_expert() {
        let u = Usage::new(2, 4, 0);
        u.record(0, [1, 3]);
        u.record(0, [1]);
        assert_eq!(u.snapshot()[0], vec![0.0, 2.0, 0.0, 1.0]);
        assert_eq!(u.snapshot()[1], vec![0.0; 4]);
        assert_eq!((u.weight(0, 1), u.weight(0, 3)), (2 * UNIT, UNIT));
        assert_eq!(u.steps(), 2);
        // out of range is ignored, not a panic
        u.record(9, [0]);
        u.record(0, [99]);
        assert_eq!(u.weight(9, 0), 0);
    }

    #[test]
    fn counts_halve_every_halflife_steps_of_their_layer() {
        let u = Usage::new(2, 2, 4);
        for _ in 0..4 {
            u.record(0, [0]);
        }
        // the 4th step added the last unit and then halved: 4 -> 2
        assert_eq!(u.snapshot()[0][0], 2.0);
        // layer 1 has had no steps, so it did not decay
        u.record(1, [1]);
        assert_eq!(u.snapshot()[1][1], 1.0);
        // four more steps without expert 0: 2 -> 1
        for _ in 0..4 {
            u.record(0, []);
        }
        assert_eq!(u.snapshot()[0][0], 1.0);
        // a use fades away after enough halvings, and never goes below 0
        for _ in 0..4 * 8 {
            u.record(0, []);
        }
        assert_eq!(u.snapshot()[0][0], 0.0);
    }

    #[test]
    fn an_old_habit_loses_to_a_recent_one() {
        let u = Usage::new(1, 2, 10);
        for _ in 0..100 {
            u.record(0, [0]);
        }
        for _ in 0..100 {
            u.record(0, [1]);
        }
        let s = &u.snapshot()[0];
        assert!(s[1] > 4.0 * s[0], "{s:?}");
    }

    #[test]
    fn counts_saturate_and_seeds_round_trip() {
        let u = Usage::new(1, 3, 0);
        u.seed(&[vec![1.5, 0.0, 7.0]]);
        assert_eq!(u.snapshot(), vec![vec![1.5, 0.0, 7.0]]);
        // a row of the wrong length is skipped; negatives are zero
        u.seed(&[vec![1.0]]);
        assert_eq!(u.snapshot(), vec![vec![1.5, 0.0, 7.0]]);
        u.seed(&[vec![-3.0, f32::MAX, 0.0]]);
        let s = u.snapshot();
        assert_eq!(s[0][0], 0.0);
        u.record(0, [1]);
        assert!(u.weight(0, 1) >= u32::MAX - UNIT);
    }
}
