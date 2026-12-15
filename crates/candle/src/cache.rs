//! The hot-expert cache: a bounded, least-recently-used set of experts read
//! from the GGUF file (phase 4b).
//!
//! Experts on disk ([`crate::Placement::on_disk`]) are read when a token
//! selects them. Without a cache, every selected expert is read every step.
//! With one, recently used experts stay in RAM, up to a byte budget. For
//! candle, the intent's `expert_ram_cache_bytes` is this budget (host RAM;
//! llama.cpp ignores it).
//!
//! - Entries are `Arc`s: evicting an entry drops the cache's reference only,
//!   so a running job keeps what it is computing with. Such a straggler is
//!   not counted in the budget (the engine's disk scratch estimate covers
//!   the experts of one step).
//! - **Single flight**: the first thread to miss on a key reads it; threads
//!   that miss on the same key meanwhile wait for that read instead of
//!   repeating it.
//! - **Admission** (with a [`Usage`]): when a read does not fit, the cache
//!   makes room by dropping the entries with the lowest decayed usage count
//!   (the oldest first among equals), but only if the new expert's count is
//!   at least theirs. Otherwise the read is handed to the caller and not kept,
//!   so an expert used once cannot push out one used all the time, and a
//!   scan over every expert flushes only what was no hotter than itself.
//!   Without usage counts the cache is a plain LRU.
//! - Budget 0, or an expert bigger than the whole budget, is not cached: the
//!   read runs and the bytes are handed to the caller only (phase 4a).
//!
//! # Blocking inside pool jobs
//!
//! [`ExpertCache::get_or_load`] is called from candle's barrier-pool jobs,
//! where a blocked thread holds up the whole job. A waiter only ever waits
//! for a *reader*, and a reader only does a file read (plus short, never
//! nested, cache-mutex sections): it needs no pool thread, no other lock, and
//! no other cache entry, so it always finishes, and then wakes the waiters. A
//! reader that fails or panics wakes them too (with an error), through a
//! guard. No thread waits while holding the cache's mutex. Nothing here
//! panics on a poisoned lock.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use crate::usage::Usage;

/// What an entry is: one matrix (gate, up or down) of one expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Key {
    pub layer: u32,
    /// 0 = gate, 1 = up, 2 = down.
    pub stack: u8,
    pub expert: u32,
}

/// What the cache has done so far. Counters only grow.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    /// The byte budget (0 = no cache).
    pub budget: u64,
    /// Bytes held now, and how many entries.
    pub resident_bytes: u64,
    pub entries: u64,
    /// Lookups served from the cache, including those that waited for
    /// another thread's read.
    pub hits: u64,
    /// Lookups that read the file (every lookup, with budget 0).
    pub misses: u64,
    pub evictions: u64,
    /// Reads that were not kept because the entries they would have pushed
    /// out were used more (admission).
    pub rejected: u64,
    /// Bytes read from the file, and the time that took (summed over
    /// threads, so it can exceed wall time).
    pub bytes_read: u64,
    pub read_ns: u64,
}

type Shared<V> = Result<Arc<V>, String>;

/// A read in progress: the result, once there is one.
struct Flight<V> {
    done: Mutex<Option<Shared<V>>>,
    cv: Condvar,
}

enum Slot<V> {
    Loading(Arc<Flight<V>>),
    Ready { value: Arc<V>, size: u64, tick: u64 },
}

struct State<V> {
    map: HashMap<Key, Slot<V>>,
    /// Ready entries by last use: the first is the least recently used.
    order: BTreeMap<u64, Key>,
    tick: u64,
    resident: u64,
}

/// A bounded LRU of `Arc<V>` with single-flight loading. See the module docs.
pub struct ExpertCache<V> {
    budget: u64,
    state: Mutex<State<V>>,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
    rejected: AtomicU64,
    bytes_read: AtomicU64,
    read_ns: AtomicU64,
    /// Usage counts for admission; none = least recently used.
    usage: Option<Arc<Usage>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Finishes a flight when its reader is done, or gone (an error or a panic).
struct Claim<'a, V> {
    cache: &'a ExpertCache<V>,
    key: Key,
    flight: Arc<Flight<V>>,
    finished: bool,
}

impl<V> Claim<'_, V> {
    fn finish(&mut self, result: Shared<V>, size: u64) {
        self.finished = true;
        {
            let mut st = lock(&self.cache.state);
            st.map.remove(&self.key);
            if let Ok(value) = &result
                && self.cache.admit(&mut st, self.key, size)
            {
                st.tick += 1;
                let tick = st.tick;
                st.map.insert(
                    self.key,
                    Slot::Ready {
                        value: value.clone(),
                        size,
                        tick,
                    },
                );
                st.order.insert(tick, self.key);
                st.resident += size;
                self.cache.evict(&mut st);
            }
        }
        *lock(&self.flight.done) = Some(result);
        self.flight.cv.notify_all();
    }
}

impl<V> Drop for Claim<'_, V> {
    fn drop(&mut self) {
        if !self.finished {
            self.finish(Err("the expert read was abandoned".into()), 0);
        }
    }
}

impl<V> ExpertCache<V> {
    /// A cache holding at most `budget` bytes.
    pub fn new(budget: u64) -> Self {
        Self::build(budget, None)
    }

    /// A cache that admits by `usage` (see the module docs).
    pub fn with_usage(budget: u64, usage: Arc<Usage>) -> Self {
        Self::build(budget, Some(usage))
    }

    fn build(budget: u64, usage: Option<Arc<Usage>>) -> Self {
        ExpertCache {
            usage,
            rejected: AtomicU64::new(0),
            budget,
            state: Mutex::new(State {
                map: HashMap::new(),
                order: BTreeMap::new(),
                tick: 0,
                resident: 0,
            }),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
            read_ns: AtomicU64::new(0),
        }
    }

    /// The usage count of what a key is a part of.
    fn score(&self, key: &Key) -> u32 {
        self.usage
            .as_ref()
            .map_or(0, |u| u.weight(key.layer as usize, key.expert as usize))
    }

    /// Whether a read of `size` bytes may go in. With usage counts, when it
    /// does not fit, the entries it would push out must all be no hotter
    /// than it; they are dropped here. Without counts, always: `evict`
    /// makes room, least recently used first.
    fn admit(&self, st: &mut State<V>, key: Key, size: u64) -> bool {
        if self.usage.is_none() || st.resident + size <= self.budget {
            return true;
        }
        let mine = self.score(&key);
        let entries: Vec<(u32, u64, Key, u64)> = st
            .order
            .iter()
            .filter_map(|(tick, k)| match st.map.get(k) {
                Some(Slot::Ready { size, .. }) => Some((self.score(k), *tick, *k, *size)),
                _ => None,
            })
            .collect();
        // a heap (O(n) to build) gives the coldest first, and only as many
        // are taken out as the bytes needed, instead of sorting them all
        let mut heap: BinaryHeap<(Reverse<(u32, u64)>, usize)> = entries
            .iter()
            .enumerate()
            .map(|(i, e)| (Reverse((e.0, e.1)), i))
            .collect();
        let mut resident = st.resident;
        let mut victims = Vec::new();
        while resident + size > self.budget {
            let Some((Reverse((score, tick)), i)) = heap.pop() else {
                break;
            };
            if score > mine {
                self.rejected.fetch_add(1, Ordering::Relaxed);
                return false;
            }
            let (_, _, k, sz) = entries[i];
            resident -= sz;
            victims.push((tick, k, sz));
        }
        for (tick, k, sz) in victims {
            st.order.remove(&tick);
            if st.map.remove(&k).is_some() {
                st.resident -= sz;
                self.evictions.fetch_add(1, Ordering::Relaxed);
            }
        }
        true
    }

    /// Drop least recently used entries until the budget holds.
    fn evict(&self, st: &mut State<V>) {
        while st.resident > self.budget {
            let Some((_, key)) = st.order.pop_first() else {
                break;
            };
            if let Some(Slot::Ready { size, .. }) = st.map.remove(&key) {
                st.resident -= size;
                self.evictions.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    pub fn stats(&self) -> CacheStats {
        let st = lock(&self.state);
        CacheStats {
            budget: self.budget,
            resident_bytes: st.resident,
            entries: st.order.len() as u64,
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            rejected: self.rejected.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            read_ns: self.read_ns.load(Ordering::Relaxed),
        }
    }

    /// Read through `load` and count it.
    fn read(&self, size: u64, load: impl FnOnce() -> Result<V, String>) -> Result<V, String> {
        let t0 = Instant::now();
        let v = load()?;
        self.read_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.bytes_read.fetch_add(size, Ordering::Relaxed);
        Ok(v)
    }

    /// The entry for `key` (of `size` bytes): from the cache, or from
    /// `load`, which runs on this thread unless another thread is already
    /// reading the same key (then this one waits for it). `load` must not
    /// call back into the cache.
    pub fn get_or_load(
        &self,
        key: Key,
        size: u64,
        load: impl FnOnce() -> Result<V, String>,
    ) -> Result<Arc<V>, String> {
        if self.budget == 0 || size > self.budget {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return self.read(size, load).map(Arc::new);
        }
        let flight = {
            let mut st = lock(&self.state);
            match st.map.get(&key) {
                Some(Slot::Ready { value, tick, .. }) => {
                    let (value, old) = (value.clone(), *tick);
                    st.tick += 1;
                    let tick = st.tick;
                    st.order.remove(&old);
                    st.order.insert(tick, key);
                    if let Some(Slot::Ready { tick: t, .. }) = st.map.get_mut(&key) {
                        *t = tick;
                    }
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    return Ok(value);
                }
                Some(Slot::Loading(f)) => Some(f.clone()),
                None => {
                    let f = Arc::new(Flight {
                        done: Mutex::new(None),
                        cv: Condvar::new(),
                    });
                    st.map.insert(key, Slot::Loading(f.clone()));
                    drop(st);
                    return self.lead(key, size, f, load);
                }
            }
        };
        // another thread is reading it: wait (no cache lock held)
        let Some(flight) = flight else {
            return Err("the expert cache lost a read".into());
        };
        let mut done = lock(&flight.done);
        while done.is_none() {
            done = flight.cv.wait(done).unwrap_or_else(PoisonError::into_inner);
        }
        let r = done
            .as_ref()
            .cloned()
            .unwrap_or_else(|| Err("the expert cache lost a read".into()));
        if r.is_ok() {
            self.hits.fetch_add(1, Ordering::Relaxed);
        }
        r
    }

    /// Be the reader of `key`.
    fn lead(
        &self,
        key: Key,
        size: u64,
        flight: Arc<Flight<V>>,
        load: impl FnOnce() -> Result<V, String>,
    ) -> Result<Arc<V>, String> {
        self.misses.fetch_add(1, Ordering::Relaxed);
        let mut claim = Claim {
            cache: self,
            key,
            flight,
            finished: false,
        };
        let r = self.read(size, load).map(Arc::new);
        claim.finish(r.clone(), size);
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    fn key(e: u32) -> Key {
        Key {
            layer: 0,
            stack: 0,
            expert: e,
        }
    }

    fn get(c: &ExpertCache<u32>, e: u32, size: u64) -> Arc<u32> {
        c.get_or_load(key(e), size, || Ok(e)).unwrap()
    }

    #[test]
    fn evicts_the_least_recently_used_first() {
        let c = ExpertCache::new(30);
        for e in 0..3 {
            get(&c, e, 10);
        }
        // touch 0: now 1 is the oldest
        get(&c, 0, 10);
        get(&c, 3, 10);
        let s = c.stats();
        assert_eq!((s.entries, s.resident_bytes, s.evictions), (3, 30, 1));
        let loads = AtomicUsize::new(0);
        let again = |e: u32| {
            c.get_or_load(key(e), 10, || {
                loads.fetch_add(1, Ordering::SeqCst);
                Ok(e)
            })
            .unwrap();
        };
        again(0);
        again(2);
        again(3);
        assert_eq!(loads.load(Ordering::SeqCst), 0, "0, 2 and 3 are cached");
        again(1);
        assert_eq!(loads.load(Ordering::SeqCst), 1, "1 was evicted");
    }

    #[test]
    fn the_budget_is_never_exceeded() {
        for budget in [0, 5, 10, 25, 100] {
            let c = ExpertCache::new(budget);
            for i in 0..200u32 {
                // sizes 1..=12, a mix of hot and cold keys
                let e = (i * 7) % 23;
                get(&c, e, u64::from(e % 12 + 1));
                assert!(c.stats().resident_bytes <= budget, "budget {budget}");
            }
        }
    }

    #[test]
    fn budget_zero_and_oversize_entries_are_not_cached() {
        let c = ExpertCache::new(0);
        get(&c, 1, 10);
        get(&c, 1, 10);
        let s = c.stats();
        assert_eq!((s.hits, s.misses, s.entries, s.bytes_read), (0, 2, 0, 20));
        let c = ExpertCache::new(10);
        get(&c, 1, 11);
        get(&c, 1, 11);
        assert_eq!((c.stats().misses, c.stats().entries), (2, 0));
    }

    #[test]
    fn counters_count_hits_misses_and_bytes() {
        let c = ExpertCache::new(100);
        get(&c, 1, 10);
        get(&c, 1, 10);
        get(&c, 2, 20);
        let s = c.stats();
        assert_eq!((s.hits, s.misses, s.bytes_read), (1, 2, 30));
    }

    #[test]
    fn an_evicted_entry_stays_alive_for_its_holder() {
        let c = ExpertCache::new(10);
        let held = get(&c, 1, 10);
        get(&c, 2, 10);
        assert_eq!(c.stats().evictions, 1);
        assert_eq!(*held, 1);
    }

    #[test]
    fn a_failed_read_is_an_error_and_is_retried() {
        let c: ExpertCache<u32> = ExpertCache::new(100);
        assert!(c.get_or_load(key(1), 10, || Err("boom".into())).is_err());
        assert_eq!(c.stats().entries, 0);
        assert_eq!(*get(&c, 1, 10), 1);
    }

    #[test]
    fn a_panicking_reader_does_not_strand_the_waiters() {
        let c: Arc<ExpertCache<u32>> = Arc::new(ExpertCache::new(100));
        let started = Arc::new(std::sync::Barrier::new(2));
        let reader = {
            let (c, started) = (c.clone(), started.clone());
            std::thread::spawn(move || {
                let _ = c.get_or_load(key(1), 10, || {
                    started.wait();
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    panic!("a failing read");
                });
            })
        };
        started.wait();
        // the reader holds the flight: this one waits, then gets an error
        let r = c.get_or_load(key(1), 10, || Ok(9));
        assert!(r.is_err());
        assert!(reader.join().is_err());
        // and the key can be read again
        assert_eq!(*get(&c, 1, 10), 1);
    }

    #[test]
    fn concurrent_misses_on_one_key_read_it_once() {
        let c: Arc<ExpertCache<u32>> = Arc::new(ExpertCache::new(100));
        let loads = Arc::new(AtomicUsize::new(0));
        let threads = 8;
        let go = Arc::new(std::sync::Barrier::new(threads));
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let (c, loads, go) = (c.clone(), loads.clone(), go.clone());
                std::thread::spawn(move || {
                    go.wait();
                    (0..20u32)
                        .map(|e| {
                            *c.get_or_load(key(e), 10, || {
                                loads.fetch_add(1, Ordering::SeqCst);
                                std::thread::sleep(std::time::Duration::from_millis(2));
                                Ok(e)
                            })
                            .unwrap()
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        for h in handles {
            assert_eq!(h.join().unwrap(), (0..20).collect::<Vec<_>>());
        }
        // 20 keys of 10 bytes in a budget of 100: some are evicted and read
        // again, but never twice at once, so the loads are the misses
        let s = c.stats();
        assert_eq!(loads.load(Ordering::SeqCst) as u64, s.misses);
        assert_eq!(s.hits + s.misses, (threads * 20) as u64);
        assert!(s.misses < (threads * 20) as u64, "the threads shared reads");
        assert!(s.resident_bytes <= 100);
    }

    #[test]
    fn a_big_enough_cache_reads_each_key_once_under_threads() {
        let c: Arc<ExpertCache<u32>> = Arc::new(ExpertCache::new(1000));
        let loads = Arc::new(AtomicUsize::new(0));
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    for e in 0..20u32 {
                        c.get_or_load(key(e), 10, || {
                            loads.fetch_add(1, Ordering::SeqCst);
                            std::thread::sleep(std::time::Duration::from_millis(1));
                            Ok(e)
                        })
                        .unwrap();
                    }
                });
            }
        });
        assert_eq!(loads.load(Ordering::SeqCst), 20);
        assert_eq!(c.stats().misses, 20);
        assert_eq!(c.stats().hits, 8 * 20 - 20);
    }

    fn counted(budget: u64, hot: &[(u32, usize)]) -> (ExpertCache<u32>, Arc<Usage>) {
        let u = Arc::new(Usage::new(1, 64, 0));
        for &(e, n) in hot {
            for _ in 0..n {
                u.record(0, [e as usize]);
            }
        }
        (ExpertCache::with_usage(budget, u.clone()), u)
    }

    #[test]
    fn a_one_off_expert_does_not_push_out_a_hot_one() {
        let (c, u) = counted(20, &[(1, 10), (2, 10)]);
        get(&c, 1, 10);
        get(&c, 2, 10);
        // expert 7 is used once and does not fit: it is read, not kept
        u.record(0, [7]);
        assert_eq!(*get(&c, 7, 10), 7);
        let s = c.stats();
        assert_eq!((s.entries, s.rejected, s.evictions), (2, 1, 0));
        let before = c.stats().hits;
        get(&c, 1, 10);
        get(&c, 2, 10);
        assert_eq!(c.stats().hits, before + 2);
    }

    #[test]
    fn an_expert_that_became_hotter_takes_the_place_of_the_coldest() {
        let (c, u) = counted(20, &[(1, 10), (2, 3)]);
        get(&c, 1, 10);
        get(&c, 2, 10);
        for _ in 0..5 {
            u.record(0, [3]);
        }
        get(&c, 3, 10);
        let s = c.stats();
        assert_eq!((s.entries, s.rejected, s.evictions), (2, 0, 1));
        let loads = AtomicUsize::new(0);
        for e in [1, 3] {
            c.get_or_load(key(e), 10, || {
                loads.fetch_add(1, Ordering::SeqCst);
                Ok(e)
            })
            .unwrap();
        }
        assert_eq!(
            loads.load(Ordering::SeqCst),
            0,
            "1 and 3 are cached, 2 left"
        );
    }

    #[test]
    fn a_scan_over_every_expert_keeps_the_hot_ones() {
        // 4 hot experts fit; a scan touches 40 others once each
        let hot: Vec<(u32, usize)> = (0..4).map(|e| (e, 20)).collect();
        let (c, u) = counted(40, &hot);
        for e in 0..4 {
            get(&c, e, 10);
        }
        for e in 10..50 {
            u.record(0, [e as usize]);
            get(&c, e, 10);
        }
        let loads = AtomicUsize::new(0);
        for e in 0..4 {
            c.get_or_load(key(e), 10, || {
                loads.fetch_add(1, Ordering::SeqCst);
                Ok(e)
            })
            .unwrap();
        }
        assert_eq!(loads.load(Ordering::SeqCst), 0, "the hot four survived");
        // the same scan through a plain LRU flushes them
        let lru = ExpertCache::new(40);
        for e in (0..4).chain(10..50) {
            get(&lru, e, 10);
        }
        assert_eq!(lru.stats().rejected, 0);
        let again = lru.stats().misses;
        get(&lru, 0, 10);
        assert_eq!(lru.stats().misses, again + 1);
    }

    #[test]
    fn equally_used_experts_make_room_oldest_first_and_the_budget_holds() {
        let (c, u) = counted(30, &[]);
        for e in 0..20u32 {
            u.record(0, [e as usize]);
            get(&c, e, 10);
            assert!(c.stats().resident_bytes <= 30);
        }
        let s = c.stats();
        assert_eq!((s.entries, s.rejected), (3, 0));
        // the newest three are the ones kept
        let misses = s.misses;
        for e in 17..20 {
            get(&c, e, 10);
        }
        assert_eq!(c.stats().misses, misses);
    }
}
