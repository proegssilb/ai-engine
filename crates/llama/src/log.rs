//! llama.cpp's log, captured. llama.cpp logs through one process-global
//! callback; lines are kept in a bounded buffer and optionally echoed.
//!
//! Don't parse placement from these lines: they've been wrong before (D4).
//! Use [`crate::verify`].

use crate::sys;
use std::collections::VecDeque;
use std::ffi::{CStr, c_void};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, PoisonError};

const KEEP: usize = 4096;

static LINES: Mutex<VecDeque<String>> = Mutex::new(VecDeque::new());
/// Echo lines at this ggml level or above to stderr; [`ECHO_OFF`] echoes
/// nothing. (A separate value rather than 0, which is GGML_LOG_LEVEL_NONE.)
static ECHO_MIN: AtomicU32 = AtomicU32::new(ECHO_OFF);
const ECHO_OFF: u32 = u32::MAX;

thread_local! {
    /// The level of this thread's last line that wasn't a continuation.
    /// A continuation (`GGML_LOG_LEVEL_CONT`) comes from the thread that
    /// logged the line it continues, so tracking it per thread keeps lines
    /// that other threads log in between from changing its level.
    static LAST_LEVEL: LevelTracker = const { LevelTracker::new() };
}

/// Resolves continuation lines to the level of the line they continue.
struct LevelTracker(std::cell::Cell<u32>);

impl LevelTracker {
    const fn new() -> Self {
        LevelTracker(std::cell::Cell::new(
            sys::ggml_log_level_GGML_LOG_LEVEL_INFO,
        ))
    }

    /// The effective level of a line logged at `level`.
    fn resolve(&self, level: u32) -> u32 {
        if level == sys::ggml_log_level_GGML_LOG_LEVEL_CONT {
            self.0.get()
        } else {
            self.0.set(level);
            level
        }
    }
}

/// How important a log line is, as ggml rates it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Debug,
    Info,
    Warn,
    Error,
}

impl Level {
    fn ggml(self) -> u32 {
        match self {
            Level::Debug => sys::ggml_log_level_GGML_LOG_LEVEL_DEBUG,
            Level::Info => sys::ggml_log_level_GGML_LOG_LEVEL_INFO,
            Level::Warn => sys::ggml_log_level_GGML_LOG_LEVEL_WARN,
            Level::Error => sys::ggml_log_level_GGML_LOG_LEVEL_ERROR,
        }
    }
}
/// llama.cpp sends partial lines; this holds the unfinished one.
static PENDING: Mutex<String> = Mutex::new(String::new());

pub(crate) unsafe fn install() {
    // SAFETY: The callback is an `extern "C"` function with the signature ggml expects and no
    // user data; it stays valid for the whole process.
    unsafe { sys::llama_log_set(Some(callback), std::ptr::null_mut()) };
}

/// ggml's callback types are "C-unwind" (like all of llama.cpp's API here), so
/// a panic must not leave: unwinding into ggml's C frames isn't allowed. Any
/// panic is caught and ends the process instead.
unsafe extern "C-unwind" fn callback(
    level: sys::ggml_log_level,
    text: *const libc::c_char,
    _: *mut c_void,
) {
    if text.is_null() {
        return;
    }
    // SAFETY: ggml passes a NUL-terminated message that is valid for the duration of the
    // callback (non-null, checked); it is copied here, before returning.
    let s = unsafe { CStr::from_ptr(text) }
        .to_string_lossy()
        .into_owned();
    if std::panic::catch_unwind(|| record(level, &s)).is_err() {
        std::process::abort();
    }
}

/// Whether a line at (effective) ggml `level` is echoed with threshold `min`.
fn echoes(level: u32, min: u32) -> bool {
    min != ECHO_OFF && level >= min
}

fn record(level: u32, s: &str) {
    let level = LAST_LEVEL.with(|t| t.resolve(level));
    if echoes(level, ECHO_MIN.load(Ordering::Relaxed)) {
        // Not eprint!: it panics if stderr is closed, and a panic can't cross
        // back into C (it would abort the process).
        let _ = std::io::Write::write_all(&mut std::io::stderr(), s.as_bytes());
    }
    let mut pending = PENDING.lock().unwrap_or_else(PoisonError::into_inner);
    pending.push_str(s);
    while let Some(i) = pending.find('\n') {
        let line: String = pending.drain(..=i).collect();
        let mut lines = LINES.lock().unwrap_or_else(PoisonError::into_inner);
        if lines.len() == KEEP {
            lines.pop_front();
        }
        lines.push_back(line.trim_end().to_string());
    }
}

/// Echo llama.cpp's log to stderr as it arrives, every level.
pub fn set_echo(on: bool) {
    // 0 (GGML_LOG_LEVEL_NONE) too: the LLAMA_LOG/GGML_LOG macros log at it
    let min = if on { 0 } else { ECHO_OFF };
    ECHO_MIN.store(min, Ordering::Relaxed);
}

/// Echo llama.cpp's log lines at `min` or above to stderr as they arrive.
pub fn set_echo_level(min: Level) {
    ECHO_MIN.store(min.ggml(), Ordering::Relaxed);
}

/// The most recent captured lines (up to 4096).
pub fn recent() -> Vec<String> {
    LINES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .cloned()
        .collect()
}

/// Recent lines containing `needle`, newest last.
pub fn grep(needle: &str) -> Vec<String> {
    LINES
        .lock()
        .unwrap()
        .iter()
        .filter(|l| l.contains(needle))
        .cloned()
        .collect()
}

/// Last few lines, for error messages.
pub fn tail(n: usize) -> String {
    let lines = LINES.lock().unwrap_or_else(PoisonError::into_inner);
    let skip = lines.len().saturating_sub(n);
    lines
        .iter()
        .skip(skip)
        .cloned()
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONT: u32 = sys::ggml_log_level_GGML_LOG_LEVEL_CONT;

    #[test]
    fn echo_threshold_filters_by_level() {
        let info = Level::Info.ggml();
        assert!(!echoes(Level::Debug.ggml(), info));
        assert!(echoes(Level::Info.ggml(), info));
        assert!(echoes(Level::Error.ggml(), info));
        assert!(!echoes(Level::Error.ggml(), ECHO_OFF));
        // Debug is a real threshold, not "off".
        assert!(echoes(Level::Debug.ggml(), Level::Debug.ggml()));
    }

    #[test]
    fn continuations_take_the_level_of_the_line_they_continue() {
        let t = LevelTracker::new();
        assert_eq!(t.resolve(Level::Warn.ggml()), Level::Warn.ggml());
        assert_eq!(t.resolve(CONT), Level::Warn.ggml());
        assert_eq!(t.resolve(CONT), Level::Warn.ggml());
        assert_eq!(t.resolve(Level::Debug.ggml()), Level::Debug.ggml());
        assert_eq!(t.resolve(CONT), Level::Debug.ggml());
    }

    #[test]
    fn other_threads_dont_change_a_continuations_level() {
        LAST_LEVEL.with(|t| t.resolve(Level::Debug.ggml()));
        std::thread::spawn(|| LAST_LEVEL.with(|t| t.resolve(Level::Error.ggml())))
            .join()
            .unwrap();
        assert_eq!(LAST_LEVEL.with(|t| t.resolve(CONT)), Level::Debug.ggml());
    }
}
