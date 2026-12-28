//! Audio tokens to SNAC's codes, as `decoder.py` of the publisher's package
//! `orpheus-speech` reads them, and the windows a stream is decoded in.

use super::codec::CODES;

/// `<custom_token_0>`.
pub(super) const CUSTOM: i64 = 128_256;
/// The first audio token is `<custom_token_10>`.
pub(super) const FIRST_CODE: i64 = CUSTOM + 10;
/// Tokens a frame, each of its own range of [`CODES`] ids.
pub(super) const SLOTS: usize = 7;
/// Which level and place of its frame each token is.
const LAYOUT: [(usize, usize); SLOTS] = [(0, 0), (1, 0), (2, 0), (2, 1), (1, 1), (2, 2), (2, 3)];

/// The whole frames of one part, so far.
#[derive(Default)]
pub(super) struct Frames {
    /// Tokens that gave a code.
    seen: usize,
    frame: [u32; SLOTS],
    /// A code of this frame lies past its range.
    broken: bool,
    levels: [Vec<u32>; 3],
}

impl Frames {
    /// Takes the next token the model wrote. One that gives no code is
    /// dropped: text, or a code below its slot's range. (The package also
    /// drops code 0, after which every later token is read in the wrong
    /// slot; here it is a code like any other.) One past its range takes its
    /// place, and the frame it is in is left out, as the package can't decode
    /// it.
    pub fn push(&mut self, token: i32) {
        let slot = self.seen % SLOTS;
        let code = i64::from(token) - FIRST_CODE - (slot * CODES) as i64;
        if i64::from(token) < CUSTOM || code < 0 {
            return;
        }
        self.seen += 1;
        self.broken |= code >= CODES as i64;
        self.frame[slot] = code as u32;
        if slot + 1 < SLOTS {
            return;
        }
        if !std::mem::take(&mut self.broken) {
            // in slot order, a level's codes come in their own order
            for (code, (level, _)) in self.frame.iter().zip(LAYOUT) {
                self.levels[level].push(*code);
            }
        }
    }

    pub fn len(&self) -> usize {
        self.levels[0].len()
    }

    /// The codes of frames `from..to`, level by level.
    pub fn codes(&self, from: usize, to: usize) -> [&[u32]; 3] {
        let per = super::codec::PER_FRAME;
        std::array::from_fn(|l| &self.levels[l][from * per[l]..to * per[l]])
    }
}

/// The most frames handed out at once.
pub(super) const GROUP: usize = 16;

/// A stretch of frames to decode, and the frames of it to hand out.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Window {
    pub from: usize,
    pub to: usize,
    pub emit_from: usize,
    pub emit_to: usize,
}

/// The next window of a stream of which `emitted` frames are out and
/// `available` are there, for a codec whose frames read `(before, after)`
/// frames around them; `None` until there is enough (`ended`: no more
/// frames come). One frame goes out first, for an early start; then as many as
/// are out already, up to [`GROUP`], for less work on the context without
/// leaving a listener waiting.
pub(super) fn window(
    emitted: usize,
    available: usize,
    (before, after): (usize, usize),
    ended: bool,
) -> Option<Window> {
    let group = emitted.clamp(1, GROUP);
    if emitted >= available || (!ended && available < emitted + group + after) {
        return None;
    }
    let emit_to = available.min(emitted + group);
    Some(Window {
        from: emitted.saturating_sub(before),
        to: available.min(emit_to + after),
        emit_from: emitted,
        emit_to,
    })
}
