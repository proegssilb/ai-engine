//! Small, GPU-free parts of the owned decode executor, kept apart so they
//! can be tested without a GPU (and compile, unused, without `cuda`).
#![cfg_attr(not(feature = "cuda"), allow(dead_code))]

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// The longest context the owned path's buffers are made for unless
/// `AIE_OWNED_MAX_CTX` says otherwise (for `qwen4exp`: unless the model's file
/// or that says otherwise); longer sequences run on candle's path.
const DEFAULT_MAX_CTX: usize = 32 * 1024;

/// That length, for a model whose file says `model_ctx`.
pub(crate) fn owned_max_keys(model_ctx: Option<usize>) -> usize {
    std::env::var("AIE_OWNED_MAX_CTX")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .or(model_ctx)
        .unwrap_or(DEFAULT_MAX_CTX)
        .max(1)
}

/// A map of at most `cap` entries that drops the least recently used one to
/// make room.
pub(crate) struct Lru<K, V> {
    cap: usize,
    tick: u64,
    map: HashMap<K, (V, u64)>,
}

impl<K: Hash + Eq + Copy, V> Lru<K, V> {
    pub(crate) fn new(cap: usize) -> Self {
        Lru {
            cap: cap.max(1),
            tick: 0,
            map: HashMap::new(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.map.len()
    }

    /// Drop every entry.
    pub(crate) fn clear(&mut self) {
        self.map.clear();
    }

    pub(crate) fn contains(&self, k: &K) -> bool {
        self.map.contains_key(k)
    }

    /// The entry, marked as just used.
    pub(crate) fn get(&mut self, k: &K) -> Option<&V> {
        self.tick += 1;
        let tick = self.tick;
        self.map.get_mut(k).map(|e| {
            e.1 = tick;
            &e.0
        })
    }

    /// Add an entry (as the most recently used), dropping the least recently
    /// used one if the map is full. Returns the key dropped, if any.
    pub(crate) fn insert(&mut self, k: K, v: V) -> Option<K> {
        self.tick += 1;
        let mut dropped = None;
        if !self.map.contains_key(&k) && self.map.len() >= self.cap {
            let oldest = self.map.iter().min_by_key(|(_, e)| e.1).map(|(k, _)| *k);
            if let Some(o) = oldest {
                self.map.remove(&o);
                dropped = Some(o);
            }
        }
        self.map.insert(k, (v, self.tick));
        dropped
    }
}

/// The CUDA graphs of this process, for the memory log: alive now, captured
/// so far, and dropped to make room.
pub(crate) static GRAPHS_LIVE: AtomicU64 = AtomicU64::new(0);
pub(crate) static GRAPHS_CAPTURED: AtomicU64 = AtomicU64::new(0);
pub(crate) static GRAPHS_EVICTED: AtomicU64 = AtomicU64::new(0);

/// The most graphs kept unless `AIE_OWNED_MAX_GRAPHS` says otherwise. A graph
/// holds GPU memory, and a missing one costs one capture per bucket (256
/// tokens of a generation), so few are needed. Measured on Qwen4 on a V100:
/// roughly 30 MiB per graph, so 8 graphs hold about 240 MiB.
pub(crate) const DEFAULT_MAX_GRAPHS: usize = 8;
/// What one graph holds, by that measurement.
pub(crate) const GRAPH_BYTES: u64 = 30 << 20;

/// How many graphs to keep: `asked` (`AIE_OWNED_MAX_GRAPHS`, at least 1) or
/// [`DEFAULT_MAX_GRAPHS`], and no more than there can be (`possible`).
pub(crate) fn graph_cap(possible: usize, asked: Option<&str>) -> usize {
    asked
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_MAX_GRAPHS)
        .min(possible)
        .max(1)
}

/// Failed captures in a row before captures are paused.
const MAX_CAPTURE_FAILURES: u32 = 3;
/// The first pause; each failed retry doubles it, up to the longest.
const FIRST_CAPTURE_PAUSE: Duration = Duration::from_secs(60);
const LONGEST_CAPTURE_PAUSE: Duration = Duration::from_secs(600);

/// When to try capturing a graph. A capture fails most likely for want of GPU
/// memory, which may come back, so giving up is never for good: after
/// [`MAX_CAPTURE_FAILURES`] in a row there is a pause, then one retry, and a
/// longer pause if that fails too. The caller passes the time in.
#[derive(Default)]
pub(crate) struct CaptureBackoff {
    failures: u32,
    /// The current pause's length and start.
    paused: Option<(Duration, Instant)>,
}

impl CaptureBackoff {
    /// Whether a capture may be tried at `now`.
    pub(crate) fn allows(&self, now: Instant) -> bool {
        self.paused
            .is_none_or(|(pause, since)| now.saturating_duration_since(since) >= pause)
    }

    /// Count a failed capture. Returns the pause it starts, if it starts one.
    pub(crate) fn failed(&mut self, now: Instant) -> Option<Duration> {
        self.failures = self.failures.saturating_add(1);
        if self.failures < MAX_CAPTURE_FAILURES {
            return None;
        }
        let pause = self.paused.map_or(FIRST_CAPTURE_PAUSE, |(last, _)| {
            (last * 2).min(LONGEST_CAPTURE_PAUSE)
        });
        self.paused = Some((pause, now));
        Some(pause)
    }

    /// Failed captures since the last reset.
    pub(crate) fn failures(&self) -> u32 {
        self.failures
    }

    /// Forget the failures (a capture succeeded, or memory was freed).
    /// Returns whether captures had been paused.
    pub(crate) fn reset(&mut self) -> bool {
        std::mem::take(self).paused.is_some()
    }
}

/// `Err` when a pool row index is outside a pool of `capacity` rows (the
/// kernel that stores through it would silently skip it).
pub(crate) fn check_slots(
    slots: impl IntoIterator<Item = u32>,
    capacity: usize,
) -> Result<(), String> {
    for s in slots {
        if s as usize >= capacity {
            return Err(format!(
                "owned decode: pool row {s} is outside the pool ({capacity} rows)"
            ));
        }
    }
    Ok(())
}

/// Decode attention's keys are padded to a multiple of this: the step's
/// bucket. The decode kernels' sums depend on it.
pub(crate) const BUCKET: usize = 256;

/// The most keys (the new one included) for which QSA's indexer keeps every
/// token, so that sparse attention is dense attention: a query sees the
/// `keys / ratio` complete blocks, keeps the best `top_k / ratio` of them and
/// the unfinished tail, so all of them while `keys / ratio <= top_k / ratio`.
pub(crate) fn qsa_dense_keys(ratio: usize, top_k: usize) -> usize {
    if ratio == 0 {
        return 0;
    }
    (top_k / ratio) * ratio + ratio - 1
}

/// Whether a feature is asked for: an override (0: follow the environment,
/// 1: off, 2: on) over a value read from the environment once.
pub(crate) struct Switch {
    over: AtomicU8,
    env: OnceLock<bool>,
}

impl Switch {
    pub(crate) const fn new() -> Self {
        Switch {
            over: AtomicU8::new(0),
            env: OnceLock::new(),
        }
    }

    pub(crate) fn set(&self, on: Option<bool>) {
        let v = match on {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        };
        self.over.store(v, Ordering::Relaxed);
    }

    /// `read_env` runs at most once.
    pub(crate) fn get(&self, read_env: impl FnOnce() -> bool) -> bool {
        match self.over.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => *self.env.get_or_init(read_env),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lru_drops_the_least_recently_used() {
        let mut l: Lru<u32, &str> = Lru::new(2);
        assert_eq!(l.insert(1, "a"), None);
        assert_eq!(l.insert(2, "b"), None);
        assert_eq!(l.get(&1), Some(&"a")); // 2 is now the oldest
        assert_eq!(l.insert(3, "c"), Some(2));
        assert!(l.contains(&1) && l.contains(&3) && !l.contains(&2));
        // replacing an entry drops nothing
        assert_eq!(l.insert(3, "d"), None);
        assert_eq!(l.len(), 2);
        assert_eq!(l.get(&3), Some(&"d"));
    }

    #[test]
    fn lru_cap_is_at_least_one() {
        let mut l: Lru<u32, u32> = Lru::new(0);
        l.insert(1, 1);
        assert_eq!(l.insert(2, 2), Some(1));
        assert_eq!(l.len(), 1);
    }

    #[test]
    fn the_graph_cap_is_bounded() {
        assert_eq!(graph_cap(4096, None), DEFAULT_MAX_GRAPHS);
        assert_eq!(graph_cap(8, None), 8);
        assert_eq!(graph_cap(4096, Some(" 100 ")), 100);
        assert_eq!(graph_cap(4096, Some("0")), DEFAULT_MAX_GRAPHS);
        assert_eq!(graph_cap(4096, Some("x")), DEFAULT_MAX_GRAPHS);
        assert_eq!(graph_cap(0, Some("5")), 1);
    }

    #[test]
    fn captures_pause_after_repeated_failures_and_the_pause_doubles() {
        let s = Duration::from_secs;
        let mut b = CaptureBackoff::default();
        let mut now = Instant::now();
        for _ in 1..MAX_CAPTURE_FAILURES {
            assert_eq!(b.failed(now), None);
            assert!(b.allows(now));
        }
        for pause in [60, 120, 240, 480, 600, 600] {
            assert_eq!(b.failed(now), Some(s(pause)));
            assert!(!b.allows(now));
            assert!(!b.allows(now + s(pause - 1)));
            now += s(pause);
            assert!(b.allows(now));
        }
    }

    #[test]
    fn a_reset_starts_the_capture_backoff_over() {
        let mut b = CaptureBackoff::default();
        let now = Instant::now();
        b.failed(now);
        assert!(!b.reset()); // nothing was paused
        for _ in 0..MAX_CAPTURE_FAILURES + 1 {
            b.failed(now);
        }
        assert!(b.reset());
        assert!(b.allows(now));
        assert_eq!(b.failures(), 0);
        for _ in 1..MAX_CAPTURE_FAILURES {
            assert_eq!(b.failed(now), None);
        }
        assert_eq!(b.failed(now), Some(FIRST_CAPTURE_PAUSE));
    }

    #[test]
    fn slots_outside_the_pool_are_an_error() {
        assert!(check_slots([0, 5, 9], 10).is_ok());
        let e = check_slots([0, 10], 10).unwrap_err();
        assert!(e.contains("row 10"), "{e}");
        assert!(check_slots(std::iter::empty(), 0).is_ok());
    }

    #[test]
    fn the_environment_is_read_once_and_the_override_wins() {
        let s = Switch::new();
        let mut reads = 0;
        assert!(s.get(|| {
            reads += 1;
            true
        }));
        assert!(s.get(|| panic!("read again")));
        assert_eq!(reads, 1);
        s.set(Some(false));
        assert!(!s.get(|| panic!("override ignored")));
        s.set(Some(true));
        assert!(s.get(|| panic!("override ignored")));
        s.set(None);
        assert!(s.get(|| panic!("read again")));
    }

    #[test]
    fn qsa_is_dense_up_to_the_budget_and_the_tail() {
        // Qwen4: 2048 keys of budget; with blocks of 4, the last all-dense
        // context is 2051 keys (512 complete blocks, then 3 of the tail)
        assert_eq!(qsa_dense_keys(4, 2048), 2051);
        for (ratio, top_k) in [(4usize, 2048usize), (4, 8), (16, 2048)] {
            let last = qsa_dense_keys(ratio, top_k);
            assert!(last / ratio <= top_k / ratio);
            assert!((last + 1) / ratio > top_k / ratio);
        }
    }
}
