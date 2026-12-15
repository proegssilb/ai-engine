//! The routing profile file (phase 4d): which experts of a model the router
//! picks most, kept by the daemon (one file per model, under its home) and
//! read by the worker when it plans.
//!
//! The format is `aie_plan::candle::RoutingProfile` as JSON, versioned. It is
//! written by whole-file replace (a temp file, then a rename), so a reader
//! sees the old file or the new one, never half of one. Reading never
//! trusts the file: it is size-limited, and the planner checks it against
//! the model before using it (`Hints::from_profile`).

use aie_plan::candle::{PROFILE_VERSION, RoutingProfile};
use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

/// A profile of a big model is a few hundred KiB (layers x experts counts);
/// a file far past that is not one.
const MAX_BYTES: u64 = 64 << 20;

/// Read a profile. An error says why the file can't be used.
pub fn load(path: &Path) -> Result<RoutingProfile, String> {
    let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut text = String::new();
    f.take(MAX_BYTES + 1)
        .read_to_string(&mut text)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if text.len() as u64 > MAX_BYTES {
        return Err(format!("{}: too big for a routing profile", path.display()));
    }
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// Write a profile, replacing the file.
pub fn save(path: &Path, profile: &RoutingProfile) -> Result<(), String> {
    let json = serde_json::to_vec(profile).map_err(|e| e.to_string())?;
    let dir = path.parent().ok_or("a profile needs a directory")?;
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    // unique per save, so concurrent saves of one model never share a file
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("json.tmp{}.{n}", std::process::id()));
    std::fs::write(&tmp, json).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("{}: {e}", path.display())
    })
}

/// The profile of the engine's counts, or `None` when there are none (no
/// routed experts) or they have no shape.
pub fn from_usage(u: &aie_candle::RoutingUsage) -> Option<RoutingProfile> {
    let n_expert = u32::try_from(u.counts.iter().map(Vec::len).max()?).ok()?;
    if n_expert == 0 {
        return None;
    }
    Some(RoutingProfile {
        version: PROFILE_VERSION,
        n_layer: u32::try_from(u.counts.len()).ok()?,
        n_expert,
        halflife: u.halflife,
        steps: u.steps,
        counts: u.counts.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> RoutingProfile {
        RoutingProfile {
            version: PROFILE_VERSION,
            n_layer: 2,
            n_expert: 3,
            halflife: 64,
            steps: 10,
            counts: vec![vec![0.0, 1.5, 7.0], vec![2.0, 0.0, 0.0625]],
        }
    }

    fn dir(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("aie-profile-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn a_profile_round_trips_through_its_file() {
        let d = dir("round");
        let path = d.join("profiles/abc.json");
        save(&path, &sample()).unwrap();
        assert_eq!(load(&path).unwrap(), sample());
        // saving again replaces it, and leaves no temp file behind
        let mut p = sample();
        p.steps = 99;
        save(&path, &p).unwrap();
        assert_eq!(load(&path).unwrap().steps, 99);
        assert_eq!(std::fs::read_dir(d.join("profiles")).unwrap().count(), 1);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn concurrent_saves_leave_a_valid_file() {
        let d = dir("conc");
        let path = d.join("profiles/abc.json");
        let threads: Vec<_> = (0..8u64)
            .map(|t| {
                let path = path.clone();
                std::thread::spawn(move || {
                    for i in 0..25 {
                        let mut p = sample();
                        p.steps = t * 100 + i;
                        save(&path, &p).unwrap();
                        load(&path).unwrap();
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(load(&path).unwrap().counts, sample().counts);
        assert_eq!(std::fs::read_dir(d.join("profiles")).unwrap().count(), 1);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_damaged_or_foreign_file_is_an_error_not_a_panic() {
        let d = dir("bad");
        std::fs::create_dir_all(&d).unwrap();
        for (name, text) in [
            ("empty", ""),
            ("junk", "not json"),
            ("shape", r#"{"version":1}"#),
            (
                "types",
                r#"{"version":1,"n_layer":"a","n_expert":1,"halflife":1,"counts":[]}"#,
            ),
        ] {
            let f = d.join(name);
            std::fs::write(&f, text).unwrap();
            assert!(load(&f).is_err(), "{name}");
        }
        assert!(load(&d.join("missing")).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn usage_becomes_a_profile_of_the_same_shape() {
        let u = aie_candle::RoutingUsage {
            counts: vec![vec![1.0, 2.0], vec![0.0, 3.0]],
            steps: 7,
            halflife: 100,
        };
        let p = from_usage(&u).unwrap();
        assert_eq!((p.n_layer, p.n_expert, p.steps), (2, 2, 7));
        assert_eq!(p.validate(2, 2), Ok(()));
        let none = aie_candle::RoutingUsage {
            counts: vec![],
            steps: 0,
            halflife: 0,
        };
        assert!(from_usage(&none).is_none());
    }
}
