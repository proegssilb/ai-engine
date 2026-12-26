//! Whose turn it is to do GPU work that needs much scratch memory.
//!
//! A piece of a prompt and a layer of the vision tower each need several
//! hundred MiB for a moment. Queued from two threads at once they need the
//! sum, and more: they leave holes in each other's memory. A model that fills
//! its GPU has no room for that, so they take turns, in the order they asked.
//! Decode steps need little and don't take part.
//!
//! Lock order: a turn here comes before the device gate (`weights::GATE`);
//! nothing that holds the gate waits for one.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, MutexGuard};

struct Queue {
    next: u64,
    waiting: VecDeque<u64>,
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue {
    next: 0,
    waiting: VecDeque::new(),
});
static MOVED: Condvar = Condvar::new();

fn queue() -> MutexGuard<'static, Queue> {
    QUEUE.lock().unwrap_or_else(|e| e.into_inner())
}

/// A place in the queue; dropping it lets the next one go.
#[derive(Debug)]
pub struct Turn(u64);

impl Turn {
    /// Queue up. It is this one's turn once [`has_come`](Self::has_come).
    pub fn ask() -> Turn {
        let mut q = queue();
        let id = q.next;
        q.next += 1;
        q.waiting.push_back(id);
        Turn(id)
    }

    pub fn has_come(&self) -> bool {
        queue().waiting.front() == Some(&self.0)
    }

    /// Sleep until it is this one's turn.
    pub fn wait(&self) {
        let mut q = queue();
        while q.waiting.front() != Some(&self.0) {
            q = MOVED.wait(q).unwrap_or_else(|e| e.into_inner());
        }
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        queue().waiting.retain(|id| *id != self.0);
        MOVED.notify_all();
    }
}
