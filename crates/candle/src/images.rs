//! Pictures and recordings in a sequence: which rows take their embeddings
//! instead of the token's, and the rotation position of every token (M-RoPE).
//! A recording's tokens have ordinary positions.
//!
//! For text, a token's position is one number, its index in the sequence. An
//! image has three: time, height and width. An image of `rows x cols` tokens
//! that starts at position `p` puts its token `(r, c)` at `[p, p + r, p + c]`,
//! and the text after it goes on at `p + max(rows, cols)` (transformers'
//! `get_rope_index`). So after an image the rotation position is no longer
//! the index, for every later token, the generated ones included.
//!
//! Only the rotation uses these positions. The KV cache, the masks, the
//! indexer's blocks and PLE count tokens (indices), as without images.

use aie_backend::{EmbedSpan, SpanKind};
use candle_core::{Device, Result, Tensor};

/// An image the sequence holds (some of): what it takes to know positions,
/// and to tell whether a later prompt has the same picture here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Held {
    /// Index of its first token in the sequence.
    start: usize,
    kind: SpanKind,
    id: [u8; 32],
}

impl Held {
    fn of(s: &EmbedSpan) -> Held {
        Held {
            start: s.start,
            kind: s.kind,
            id: s.id,
        }
    }
}

/// The images of one sequence.
#[derive(Default)]
pub(crate) struct Images {
    /// Those that start before the sequence's length, in order. Cut with the
    /// sequence; kept while its cache is.
    held: Vec<Held>,
    /// The images of the prompt being fed, with their embeddings: in order,
    /// not overlapping (the batcher checks). Empty when no request runs.
    input: Vec<EmbedSpan>,
}

// (without the embeddings, which are large)
impl std::fmt::Debug for Images {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Images")
            .field("held", &self.held)
            .field("input", &self.input.len())
            .finish()
    }
}

impl Images {
    /// The images of the prompt that is fed from now on. Those the sequence
    /// already holds must be the same ([`reusable`](Self::reusable)).
    pub(crate) fn set_input(&mut self, input: Vec<EmbedSpan>) {
        self.input = input;
    }

    /// Forget the embeddings (the request ended).
    pub(crate) fn clear_input(&mut self) {
        self.input = Vec::new();
    }

    /// The sequence is about to reach `len` tokens: hold the input images
    /// that start before that.
    pub(crate) fn advance(&mut self, len: usize) {
        let after = self.held.last().map_or(0, |h| h.start + 1);
        let new = self
            .input
            .iter()
            .filter(|s| (after..len).contains(&s.start));
        self.held.extend(new.map(Held::of));
    }

    /// The sequence was cut back to `len` tokens.
    pub(crate) fn cut(&mut self, len: usize) {
        self.held.retain(|h| h.start < len);
    }

    /// The rotation position `[t, h, w]` of the token at `index`, which is
    /// below the length last given to [`advance`](Self::advance) or follows
    /// the images held.
    pub(crate) fn position(&self, index: usize) -> [usize; 3] {
        // how far positions lag behind indices, from the images passed
        let mut lag = 0;
        for h in &self.held {
            if index < h.start {
                break;
            }
            let SpanKind::Image { rows, cols } = h.kind else {
                continue;
            };
            let first = h.start - lag;
            let (at, tokens) = (index - h.start, rows * cols);
            if at < tokens {
                return [first, first + at / cols, first + at % cols];
            }
            // (at least as many tokens as the longer side)
            lag += tokens - rows.max(cols);
        }
        [index - lag; 3]
    }

    /// How long a start of the sequence a prompt with `images` may reuse, as
    /// far as images go: up to the first one that differs (in place, grid or
    /// picture) or that only one of the two has. The placeholder tokens of
    /// any two pictures are the same, so the tokens alone don't tell.
    pub(crate) fn reusable(&self, images: &[EmbedSpan]) -> usize {
        let mut held = self.held.iter().copied();
        let mut new = images.iter().map(Held::of);
        loop {
            match (held.next(), new.next()) {
                (None, None) => return usize::MAX,
                (Some(a), Some(b)) if a == b => {}
                (Some(a), Some(b)) => return a.start.min(b.start),
                (Some(a), None) => return a.start,
                (None, Some(b)) => return b.start,
            }
        }
    }

    /// Whether the token at `index` takes an image's embedding.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn takes_embedding(&self, index: usize) -> bool {
        self.input
            .iter()
            .any(|s| (s.start..s.start + s.tokens()).contains(&index))
    }

    /// `h`, `(n, n_embd)`, the token embeddings of positions `start..start +
    /// n` of the sequence, with the rows of input images replaced by their
    /// embeddings. `None` when no image is there.
    pub(crate) fn splice(&self, start: usize, h: &Tensor) -> Result<Option<Tensor>> {
        let (n, width) = h.dims2()?;
        let device: &Device = h.device();
        let mut parts = Vec::new();
        // rows of `h` taken so far
        let mut done = 0;
        for s in &self.input {
            let from = s.start.max(start);
            let to = (s.start + s.tokens()).min(start + n);
            if from >= to {
                continue;
            }
            let (row, rows) = (from - start, to - from);
            if row > done {
                parts.push(h.narrow(0, done, row - done)?);
            }
            let values = &s.embeddings[(from - s.start) * width..(to - s.start) * width];
            parts.push(Tensor::from_slice(values, (rows, width), device)?);
            done = row + rows;
        }
        if parts.is_empty() {
            return Ok(None);
        }
        if done < n {
            parts.push(h.narrow(0, done, n - done)?);
        }
        Tensor::cat(&parts, 0).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(start: usize, rows: usize, cols: usize, id: u8) -> EmbedSpan {
        EmbedSpan {
            start,
            kind: SpanKind::Image { rows, cols },
            id: [id; 32],
            embeddings: vec![f32::from(id); rows * cols * 2].into(),
        }
    }

    #[test]
    fn positions_follow_the_grid_and_text_goes_on_after_the_longer_side() {
        let mut im = Images::default();
        assert_eq!(im.position(7), [7; 3]);
        // 2 x 3 at index 2, 3 x 1 at index 10
        im.set_input(vec![span(2, 2, 3, 1), span(10, 3, 1, 2)]);
        im.advance(20);
        let got: Vec<_> = (0..15).map(|i| im.position(i)).collect();
        let want = [
            [0, 0, 0],
            [1, 1, 1],
            // the first image, at position 2
            [2, 2, 2],
            [2, 2, 3],
            [2, 2, 4],
            [2, 3, 2],
            [2, 3, 3],
            [2, 3, 4],
            // text goes on at 2 + 3
            [5, 5, 5],
            [6, 6, 6],
            // the second, at position 7
            [7, 7, 7],
            [7, 8, 7],
            [7, 9, 7],
            [10, 10, 10],
            [11, 11, 11],
        ];
        assert_eq!(got, want);
    }

    #[test]
    fn a_recording_has_ordinary_positions_and_its_content_is_compared() {
        let clip = |id: u8| EmbedSpan {
            start: 2,
            kind: SpanKind::Audio { tokens: 3 },
            id: [id; 32],
            embeddings: vec![0.0; 6].into(),
        };
        let mut im = Images::default();
        im.set_input(vec![clip(1)]);
        im.advance(8);
        assert_eq!(
            (0..8).map(|i| im.position(i)[2]).collect::<Vec<_>>(),
            [0, 1, 2, 3, 4, 5, 6, 7]
        );
        assert!(im.takes_embedding(4) && !im.takes_embedding(5));
        assert_eq!(im.reusable(&[clip(1)]), usize::MAX);
        assert_eq!(im.reusable(&[clip(2)]), 2);
    }

    #[test]
    fn a_cut_drops_the_images_from_there_on() {
        let mut im = Images::default();
        im.set_input(vec![span(2, 2, 3, 1), span(10, 3, 1, 2)]);
        im.advance(2);
        assert_eq!(im.held.len(), 0);
        im.advance(3);
        im.advance(11);
        assert_eq!(im.held.len(), 2);
        // inside the second: it stays
        im.cut(11);
        assert_eq!(im.held.len(), 2);
        im.cut(10);
        assert_eq!(im.held.len(), 1);
        assert_eq!(im.position(10), [7; 3]);
        im.cut(2);
        assert_eq!(im.held.len(), 0);
    }

    #[test]
    fn reuse_stops_at_the_first_picture_that_differs() {
        let mut im = Images::default();
        let held = [span(2, 2, 3, 1), span(10, 3, 1, 2)];
        im.set_input(held.to_vec());
        im.advance(20);
        assert_eq!(im.reusable(&held), usize::MAX);
        assert_eq!(im.reusable(&[]), 2);
        assert_eq!(im.reusable(&held[..1]), 10);
        assert_eq!(im.reusable(&[span(2, 2, 3, 9), span(10, 3, 1, 2)]), 2);
        assert_eq!(im.reusable(&[span(2, 3, 2, 1)]), 2);
        assert_eq!(im.reusable(&[held[0].clone(), span(9, 3, 1, 2)]), 9);
        let more = [held[0].clone(), held[1].clone(), span(17, 1, 1, 3)];
        assert_eq!(im.reusable(&more), 17);
        assert_eq!(Images::default().reusable(&held), 2);
    }

    #[test]
    fn splice_replaces_the_rows_of_the_images_only() {
        let mut im = Images::default();
        im.set_input(vec![span(2, 1, 2, 5), span(6, 2, 1, 7)]);
        let rows = |start: usize, n: usize| {
            let h = Tensor::zeros((n, 2), candle_core::DType::F32, &Device::Cpu).unwrap();
            im.splice(start, &h).unwrap().map(|h| {
                let h = h.to_vec2::<f32>().unwrap();
                h.iter().map(|r| r[0]).collect::<Vec<_>>()
            })
        };
        assert_eq!(rows(0, 2), None);
        assert_eq!(rows(4, 2), None);
        assert_eq!(
            rows(0, 9).unwrap(),
            [0.0, 0.0, 5.0, 5.0, 0.0, 0.0, 7.0, 7.0, 0.0]
        );
        // a chunk that starts and ends mid-image
        assert_eq!(rows(3, 4).unwrap(), [5.0, 0.0, 0.0, 7.0]);
        assert!(im.takes_embedding(3) && !im.takes_embedding(4) && im.takes_embedding(7));
    }
}
