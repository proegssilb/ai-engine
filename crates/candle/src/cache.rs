//! The hot-expert cache: a bounded, least-recently-used set of experts read
//! from the GGUF file (phase 4b).
//!
//! Experts on disk ([`crate::Placement::on_disk`]) are read when a token
//! selects them. Without a cache, every selected expert is read every step.
//! With one, recently used experts stay in RAM, up to a byte budget. For
//! candle, the intent's `expert_cache_bytes` is this budget (host RAM; for
//! llama.cpp the same field is a GPU budget).
//!
//! - Entries are `Arc`s: evicting an entry drops the cache's reference only,
//!   so a running job keeps what it is computing with. Such a straggler is
//!   not counted in the budget (the engine's disk scratch estimate covers
//!   the experts of one step).
//! - **Single flight**: the first thread to miss on a key reads it; threads
//!   that miss on the same key meanwhile wait for that read instead of
//!   repeating it.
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

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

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
    bytes_read: AtomicU64,
    read_ns: AtomicU64,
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
            if let Ok(value) = &result {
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
        ExpertCache {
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
}
