//! What the planner may learn from how a model has been used (phase 4d): the
//! routing profile, and the hints made from it.
//!
//! A [`RoutingProfile`] is the decayed count of how often each expert of each
//! layer got tokens (see `aie_candle::usage`). The daemon keeps one per model
//! file; the worker reads it when it plans. It is only a hint: it says which
//! experts to keep in RAM when there is room for some but not all. A profile
//! is **never trusted**: [`Hints::from_profile`] checks it against the model's
//! layer and expert counts, and every number must be a finite, sane count. A
//! profile that does not fit is refused with a reason and the planner uses its
//! own rule (the lowest expert numbers first).

use aie_anatomy::Anatomy;
use serde::{Deserialize, Serialize};

/// The version of the file format.
pub const PROFILE_VERSION: u32 = 1;

/// No count can honestly be this big (they are decayed and saturate far
/// below); a bigger one is a damaged file.
const MAX_COUNT: f32 = 1.0e9;

/// How often each expert was picked, by layer.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RoutingProfile {
    pub version: u32,
    pub n_layer: u32,
    pub n_expert: u32,
    /// Steps per halving of the counts, when they were made.
    pub halflife: u64,
    /// Forward steps counted in the run that wrote it (informational).
    #[serde(default)]
    pub steps: u64,
    /// `counts[layer][expert]`, in steps. A layer with no routed experts
    /// has an empty row.
    pub counts: Vec<Vec<f32>>,
}

impl RoutingProfile {
    /// Check the profile against a model of `n_layer` layers with `n_expert`
    /// routed experts per MoE layer.
    pub fn validate(&self, n_layer: u32, n_expert: u32) -> Result<(), String> {
        if self.version != PROFILE_VERSION {
            return Err(format!(
                "routing profile version {} (this build reads {PROFILE_VERSION})",
                self.version
            ));
        }
        if self.n_layer != n_layer || self.n_expert != n_expert {
            return Err(format!(
                "routing profile is for {} layers of {} experts, the model has {n_layer} of {n_expert}",
                self.n_layer, self.n_expert
            ));
        }
        if self.counts.len() != n_layer as usize {
            return Err(format!(
                "routing profile has {} rows for {n_layer} layers",
                self.counts.len()
            ));
        }
        for (l, row) in self.counts.iter().enumerate() {
            if !row.is_empty() && row.len() != n_expert as usize {
                return Err(format!(
                    "routing profile layer {l} has {} counts for {n_expert} experts",
                    row.len()
                ));
            }
            if row
                .iter()
                .any(|c| !c.is_finite() || *c < 0.0 || *c > MAX_COUNT)
            {
                return Err(format!(
                    "routing profile layer {l} has a count out of range"
                ));
            }
        }
        Ok(())
    }
}

/// What the planner is told about the model's use. Empty = none, and the
/// planner keeps the lowest expert numbers in RAM, layer by layer.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Hints {
    /// A profile that matches the model (only [`Hints::from_profile`] makes
    /// one).
    profile: Option<RoutingProfile>,
    /// The average count of the counted experts: what a layer with no counts
    /// is ranked at, so it is neither hottest nor coldest.
    neutral: f32,
}

impl Hints {
    /// Hints from a profile, if it fits the model `a`; else the reason it
    /// does not.
    pub fn from_profile(profile: RoutingProfile, a: &Anatomy) -> Result<Hints, String> {
        let moe = a.moe.ok_or("the model has no routed experts")?;
        profile.validate(a.layers, moe.experts)?;
        let (sum, n) = profile
            .counts
            .iter()
            .flatten()
            .fold((0.0f64, 0usize), |(s, n), c| (s + f64::from(*c), n + 1));
        let neutral = if n == 0 { 0.0 } else { (sum / n as f64) as f32 };
        Ok(Hints {
            profile: Some(profile),
            neutral,
        })
    }

    /// How much expert `expert` of layer `layer` was used. A layer whose
    /// usage was not counted (empty row) ranks at the average of the counted
    /// ones, so it is not taken for the coldest; 0 without a profile.
    pub fn use_of(&self, layer: usize, expert: usize) -> f32 {
        let Some(p) = &self.profile else {
            return 0.0;
        };
        match p.counts.get(layer) {
            Some(r) if r.is_empty() => self.neutral,
            Some(r) => r.get(expert).copied().unwrap_or(0.0),
            None => 0.0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.profile.is_none()
    }

    /// The profile these hints came from.
    pub fn profile(&self) -> Option<&RoutingProfile> {
        self.profile.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(n_layer: u32, n_expert: u32) -> RoutingProfile {
        RoutingProfile {
            version: PROFILE_VERSION,
            n_layer,
            n_expert,
            halflife: 100,
            steps: 5,
            counts: vec![vec![1.0; n_expert as usize]; n_layer as usize],
        }
    }

    #[test]
    fn a_matching_profile_validates() {
        assert_eq!(profile(3, 4).validate(3, 4), Ok(()));
        // a layer without experts has an empty row
        let mut p = profile(3, 4);
        p.counts[1] = vec![];
        assert_eq!(p.validate(3, 4), Ok(()));
    }

    #[test]
    fn a_profile_that_does_not_fit_is_refused_with_a_reason() {
        let bad = |f: &dyn Fn(&mut RoutingProfile)| {
            let mut p = profile(3, 4);
            f(&mut p);
            p.validate(3, 4).unwrap_err()
        };
        assert!(bad(&|p| p.version = 9).contains("version"));
        assert!(bad(&|p| p.n_layer = 2).contains("2 layers"));
        assert!(bad(&|p| p.n_expert = 8).contains("8 experts"));
        assert!(bad(&|p| p.counts.pop().map(drop).unwrap()).contains("rows"));
        assert!(bad(&|p| p.counts[2].push(1.0)).contains("layer 2"));
        assert!(bad(&|p| p.counts[0][1] = f32::NAN).contains("out of range"));
        assert!(bad(&|p| p.counts[0][1] = -1.0).contains("out of range"));
        assert!(bad(&|p| p.counts[0][1] = f32::INFINITY).contains("out of range"));
        assert!(bad(&|p| p.counts[0][1] = 1.0e12).contains("out of range"));
        // the model's shape is checked too
        assert!(profile(3, 4).validate(4, 4).is_err());
        assert!(profile(3, 4).validate(3, 5).is_err());
    }

    #[test]
    fn an_uncounted_layer_ranks_at_the_average_not_the_coldest() {
        let a = |counts| RoutingProfile {
            counts,
            ..profile(2, 2)
        };
        let p = a(vec![vec![], vec![1.0, 3.0]]);
        let h = Hints {
            neutral: 2.0,
            profile: Some(p),
        };
        assert_eq!(h.use_of(0, 0), 2.0);
        assert_eq!(h.use_of(1, 1), 3.0);
    }

    #[test]
    fn use_of_is_zero_for_anything_unknown() {
        let h = Hints::default();
        assert!(h.is_empty());
        assert_eq!(h.use_of(0, 0), 0.0);
    }
}
