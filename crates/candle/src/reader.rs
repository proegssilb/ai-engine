//! Disk reads for streamed experts (phase 4b): a small pool of reader threads
//! that does the syscalls, and the `fadvise` wrapper.
//!
//! Candle's pool jobs must not sit in `pread`: a blocked pool thread holds up
//! the whole barrier job. So the thread that misses in the cache sends a
//! request to a reader thread and waits on a channel for the bytes. Nothing a
//! reader does can wait on a pool thread, so the wait always ends:
//!
//! - a read that fails sends its error;
//! - a read that panics is caught and sent as an error (the thread lives on);
//! - if every reader is gone (or the pool is dropped with requests queued),
//!   the reply channel closes and the waiter gets an error.
//!
//! Single flight stays in the cache: only the first miss on a key reaches the
//! reader.

use crate::moe::ReadAt;
use std::fs::File;
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;

/// A file whose page-cache pages are dropped after each read (best effort).
/// The experts we read are cached by us, so the kernel copy would only be a
/// second one.
pub struct AdvisedFile {
    pub file: Arc<File>,
    pub drop_cache: bool,
}

impl ReadAt for AdvisedFile {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        std::os::unix::fs::FileExt::read_exact_at(&*self.file, buf, offset)?;
        if self.drop_cache {
            // a hint: ignore failure
            let _ = aie_sys::drop_page_cache(&self.file, offset, buf.len() as u64);
        }
        Ok(())
    }
}

type Job = Box<dyn FnOnce() + Send>;

/// The reader threads. Dropping it closes the queue and joins them.
pub struct ReaderPool {
    tx: Mutex<Option<Sender<Job>>>,
    threads: Mutex<Vec<JoinHandle<()>>>,
}

impl ReaderPool {
    /// `n` (at least 1) threads.
    pub fn new(n: usize) -> Arc<ReaderPool> {
        let (tx, rx) = channel::<Job>();
        let rx: Arc<Mutex<Receiver<Job>>> = Arc::new(Mutex::new(rx));
        let mut threads = Vec::new();
        for i in 0..n.max(1) {
            let rx = rx.clone();
            let t = std::thread::Builder::new()
                .name(format!("aie-expert-reader-{i}"))
                .spawn(move || {
                    loop {
                        // hold the lock only while waiting for a job
                        let job = rx.lock().unwrap_or_else(PoisonError::into_inner).recv();
                        match job {
                            Ok(job) => {
                                // a panic loses that one reply (its sender
                                // drops, so the waiter errors); the thread
                                // keeps serving
                                let _ = catch_unwind(AssertUnwindSafe(job));
                            }
                            Err(_) => break,
                        }
                    }
                });
            if let Ok(t) = t {
                threads.push(t);
            }
        }
        Arc::new(ReaderPool {
            tx: Mutex::new(Some(tx)),
            threads: Mutex::new(threads),
        })
    }

    /// Run `f` on a reader thread and wait for its result.
    pub fn run<T: Send + 'static>(
        &self,
        f: impl FnOnce() -> io::Result<T> + Send + 'static,
    ) -> io::Result<T> {
        let (rtx, rrx) = channel();
        let job: Job = Box::new(move || {
            let _ = rtx.send(f());
        });
        let sent = self
            .tx
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .map(|tx| tx.send(job).is_ok())
            .unwrap_or(false);
        if !sent {
            return Err(gone("the reader threads are gone"));
        }
        rrx.recv()
            .unwrap_or_else(|_| Err(gone("the reader thread failed before it replied")))
    }
}

fn gone(msg: &str) -> io::Error {
    io::Error::other(msg.to_string())
}

impl Drop for ReaderPool {
    fn drop(&mut self) {
        drop(
            self.tx
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take(),
        );
        let threads =
            std::mem::take(&mut *self.threads.lock().unwrap_or_else(PoisonError::into_inner));
        for t in threads {
            let _ = t.join();
        }
    }
}

/// A [`ReadAt`] whose reads run on the reader pool.
pub struct Threaded {
    pub inner: Arc<dyn ReadAt>,
    pub pool: Arc<ReaderPool>,
}

impl ReadAt for Threaded {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        let v = self.read_vec_at(buf.len(), offset)?;
        buf.copy_from_slice(&v);
        Ok(())
    }

    fn read_vec_at(&self, len: usize, offset: u64) -> io::Result<Vec<u8>> {
        let inner = self.inner.clone();
        self.pool.run(move || inner.read_vec_at(len, offset))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Mem(Vec<u8>);
    impl ReadAt for Mem {
        fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
            let o = offset as usize;
            let src = self
                .0
                .get(o..o + buf.len())
                .ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))?;
            buf.copy_from_slice(src);
            Ok(())
        }
    }

    fn threaded(data: Vec<u8>, n: usize) -> Threaded {
        Threaded {
            inner: Arc::new(Mem(data)),
            pool: ReaderPool::new(n),
        }
    }

    #[test]
    fn reads_run_on_a_reader_thread_and_return_the_bytes() {
        struct Who(AtomicUsize);
        impl ReadAt for Who {
            fn read_exact_at(&self, buf: &mut [u8], _: u64) -> io::Result<()> {
                let me = std::thread::current();
                if me
                    .name()
                    .is_some_and(|n| n.starts_with("aie-expert-reader"))
                {
                    self.0.fetch_add(1, Ordering::SeqCst);
                }
                buf.fill(5);
                Ok(())
            }
        }
        let who = Arc::new(Who(AtomicUsize::new(0)));
        let t = Threaded {
            inner: who.clone(),
            pool: ReaderPool::new(2),
        };
        assert_eq!(t.read_vec_at(4, 0).unwrap(), vec![5; 4]);
        let mut b = [0u8; 3];
        t.read_exact_at(&mut b, 0).unwrap();
        assert_eq!(b, [5; 3]);
        assert_eq!(who.0.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn an_error_comes_back_to_the_waiter() {
        let t = threaded(vec![1, 2, 3], 1);
        assert_eq!(t.read_vec_at(2, 1).unwrap(), vec![2, 3]);
        let e = t.read_vec_at(10, 0).unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn a_panicking_read_is_an_error_and_the_pool_keeps_working() {
        struct Boom;
        impl ReadAt for Boom {
            fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
                if offset == 13 {
                    panic!("a failing read");
                }
                buf.fill(1);
                Ok(())
            }
        }
        let t = Threaded {
            inner: Arc::new(Boom),
            pool: ReaderPool::new(1),
        };
        assert!(t.read_vec_at(1, 13).is_err());
        assert_eq!(t.read_vec_at(2, 0).unwrap(), vec![1, 1]);
    }

    #[test]
    fn requests_after_the_threads_are_gone_fail_instead_of_hanging() {
        let pool = ReaderPool::new(1);
        // closing the queue (as dropping does) leaves nobody to serve
        drop(pool.tx.lock().unwrap().take());
        let r = pool.run(|| Ok(1u8));
        assert!(r.is_err());
    }

    #[test]
    fn many_threads_share_the_pool() {
        let t = Arc::new(threaded((0..=255u8).collect(), 3));
        std::thread::scope(|s| {
            for i in 0..8usize {
                let t = t.clone();
                s.spawn(move || {
                    for k in 0..50usize {
                        let o = (i * 7 + k) % 200;
                        let v = t.read_vec_at(5, o as u64).unwrap();
                        assert_eq!(v[0] as usize, o);
                    }
                });
            }
        });
    }

    #[test]
    fn advised_file_reads_and_survives_the_hint() {
        use std::io::Write;
        let p = std::env::temp_dir().join(format!("aie-advised-{}", std::process::id()));
        let mut f = File::create(&p).unwrap();
        f.write_all(&(0..100u8).collect::<Vec<_>>()).unwrap();
        drop(f);
        let file = Arc::new(File::open(&p).unwrap());
        std::fs::remove_file(&p).unwrap();
        for drop_cache in [true, false] {
            let a = AdvisedFile {
                file: file.clone(),
                drop_cache,
            };
            assert_eq!(a.read_vec_at(3, 10).unwrap(), vec![10, 11, 12]);
            assert!(a.read_vec_at(3, 99).is_err(), "short read");
        }
    }
}
