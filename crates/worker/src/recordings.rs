//! Recordings in a chat: the samples come beside the request, the template
//! marks each one's place with the audio placeholder, and the place is
//! widened to `<|audio>`, one placeholder per frame, `<audio|>` (as
//! transformers' processor and llama.cpp write it). As with pictures, places
//! are found by token id, never by text.

use std::sync::Arc;

use aie_backend::{EmbedSpan, SpanKind, Token};
use sha2::{Digest, Sha256};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tonic::Status;

/// The most recordings one request may hold, earlier turns' included. With
/// [`MAX_SAMPLES`] each, their embeddings and samples stay bounded.
pub(crate) const MAX_CLIPS: usize = 16;

/// The longest recording: 30 s at 16 kHz (the model's card; 750 tokens, the
/// cap of transformers' processor).
pub(crate) const MAX_SAMPLES: usize = 30 * 16_000;

/// What this needs of an audio embedder; a trait so tests need no real one.
pub(crate) trait Embed: Send + Sync {
    fn tokens(&self, samples: usize) -> usize;
    /// A row of embeddings per token.
    fn embed(&self, samples: &[f32]) -> Result<Vec<f32>, String>;
}

impl Embed for aie_candle::audio::Embedder {
    fn tokens(&self, samples: usize) -> usize {
        aie_candle::audio::Embedder::tokens(self, samples)
    }

    fn embed(&self, samples: &[f32]) -> Result<Vec<f32>, String> {
        aie_candle::audio::Embedder::embed(self, samples).map_err(|e| e.to_string())
    }
}

/// The ids of `<|audio>`, `<|audio|>` and `<audio|>`.
#[derive(Clone, Copy)]
pub(crate) struct Marks {
    pub(crate) begin: Token,
    pub(crate) placeholder: Token,
    pub(crate) end: Token,
}

struct Ready {
    embedder: Arc<dyn Embed>,
    marks: Marks,
    /// One request at a time is encoded.
    busy: Arc<tokio::sync::Mutex<()>>,
    /// The tokens whose embeddings requests may hold at once: two requests
    /// of [`MAX_CLIPS`] full recordings. Others wait with their samples.
    room: Arc<Semaphore>,
}

/// A request's recordings, placed in its prompt and not yet encoded.
pub(crate) struct Pending {
    clips: Vec<Vec<u8>>,
    /// Where each starts in the prompt, and its tokens.
    places: Vec<(usize, usize)>,
}

impl Pending {
    pub(crate) fn tokens(&self) -> usize {
        self.places.iter().map(|p| p.1).sum()
    }
}

/// What the worker knows about recordings.
pub(crate) struct Recordings {
    /// Or why they can't be taken, as the client is told.
    ready: Result<Ready, String>,
}

impl Recordings {
    pub(crate) fn unavailable(why: impl Into<String>) -> Recordings {
        Recordings {
            ready: Err(why.into()),
        }
    }

    pub(crate) fn new(embedder: Arc<dyn Embed>, marks: Marks) -> Recordings {
        let room = 2 * MAX_CLIPS * embedder.tokens(MAX_SAMPLES);
        Recordings {
            ready: Ok(Ready {
                embedder,
                marks,
                busy: Default::default(),
                room: Arc::new(Semaphore::new(room)),
            }),
        }
    }

    /// An error saying why, if recordings can't be taken.
    pub(crate) fn check(&self) -> Result<(), Status> {
        self.ready().map(drop)
    }

    fn ready(&self) -> Result<&Ready, Status> {
        self.ready
            .as_ref()
            .map_err(|why| Status::invalid_argument(why.clone()))
    }

    /// Widen each placeholder of `tokens` to its recording (`clips`: 16 kHz
    /// mono, f32 little-endian), if a context of `n_ctx` tokens has room.
    pub(crate) fn layout(
        &self,
        tokens: Vec<Token>,
        clips: Vec<Vec<u8>>,
        n_ctx: u32,
    ) -> Result<(Vec<Token>, Pending), Status> {
        let r = self.ready()?;
        let marked = tokens.iter().filter(|&&t| t == r.marks.placeholder).count();
        if marked != clips.len() {
            return Err(Status::invalid_argument(format!(
                "the model's chat template marked {marked} places for {} recordings: it doesn't \
                 take audio in these messages",
                clips.len()
            )));
        }
        if clips.len() > MAX_CLIPS {
            return Err(Status::invalid_argument(format!(
                "{} recordings in one request, earlier messages included; the most is {MAX_CLIPS}",
                clips.len()
            )));
        }
        let mut lengths = Vec::with_capacity(clips.len());
        for (i, clip) in clips.iter().enumerate() {
            let samples = clip.len() / size_of::<f32>();
            if samples == 0 || samples > MAX_SAMPLES || !clip.len().is_multiple_of(4) {
                return Err(Status::invalid_argument(format!(
                    "recording {}: it must be up to 30 seconds of samples",
                    i + 1
                )));
            }
            lengths.push(r.embedder.tokens(samples));
        }
        // each place gains its frames and two marks
        let added: usize = lengths.iter().map(|n| n + 1).sum();
        if let Some(e) = crate::context_overflow(tokens.len() + added, n_ctx) {
            return Err(e);
        }
        let mut out = Vec::with_capacity(tokens.len() + added);
        let mut starts = Vec::with_capacity(clips.len());
        let mut next = lengths.iter();
        for t in tokens {
            match (t == r.marks.placeholder).then(|| next.next()).flatten() {
                Some(&n) => {
                    out.push(r.marks.begin);
                    starts.push((out.len(), n));
                    out.resize(out.len() + n, t);
                    out.push(r.marks.end);
                }
                None => out.push(t),
            }
        }
        Ok((
            out,
            Pending {
                clips,
                places: starts,
            },
        ))
    }

    /// Encode a request's recordings, once there is room for their
    /// embeddings. The permit must be kept as long as they are.
    ///
    /// Dropping the future gives up the wait; an encoding that has started
    /// is finished first, and then gives its room back.
    pub(crate) async fn encode(
        &self,
        pending: Pending,
    ) -> Result<(Vec<EmbedSpan>, OwnedSemaphorePermit), Status> {
        let r = self.ready()?;
        let internal = |e: &dyn std::fmt::Display| Status::internal(format!("audio: {e}"));
        let tokens = u32::try_from(pending.tokens()).map_err(|e| internal(&e))?;
        let room = r.room.clone().acquire_many_owned(tokens).await;
        let room = room.map_err(|e| internal(&e))?;
        let busy = r.busy.clone().lock_owned().await;
        let embedder = r.embedder.clone();
        tokio::task::spawn_blocking(move || {
            let _busy = busy;
            let spans = pending
                .clips
                .iter()
                .zip(pending.places)
                .map(|(clip, (start, tokens))| {
                    let samples: Vec<f32> = clip
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&b| f32::from_le_bytes(b))
                        .collect();
                    Ok(EmbedSpan {
                        start,
                        kind: SpanKind::Audio { tokens },
                        id: Sha256::digest(clip).into(),
                        embeddings: embedder.embed(&samples)?.into(),
                    })
                })
                .collect::<Result<Vec<_>, String>>()?;
            Ok::<_, String>((spans, room))
        })
        .await
        .map_err(|e| internal(&e))?
        .map_err(|e| internal(&e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A token per 4 samples, its one value the frame's first sample.
    struct Fake;

    impl Embed for Fake {
        fn tokens(&self, samples: usize) -> usize {
            samples.div_ceil(4)
        }

        fn embed(&self, samples: &[f32]) -> Result<Vec<f32>, String> {
            Ok(samples.chunks(4).map(|f| f[0]).collect())
        }
    }

    fn clip(samples: &[f32]) -> Vec<u8> {
        samples.iter().flat_map(|s| s.to_le_bytes()).collect()
    }

    async fn place(
        r: &Recordings,
        tokens: Vec<Token>,
        clips: Vec<Vec<u8>>,
        n_ctx: u32,
    ) -> Result<(Vec<Token>, Vec<EmbedSpan>), Status> {
        let (tokens, pending) = r.layout(tokens, clips, n_ctx)?;
        Ok((tokens, r.encode(pending).await?.0))
    }

    #[tokio::test]
    async fn requests_past_the_room_wait_with_their_samples() {
        let marks = Marks {
            begin: 1,
            placeholder: 2,
            end: 3,
        };
        let mut r = Recordings::new(Arc::new(Fake), marks);
        // room for 3 tokens
        if let Ok(ready) = &mut r.ready {
            ready.room = Arc::new(Semaphore::new(3));
        }
        let pending = |samples| r.layout(vec![2], vec![clip(&vec![0.5; samples])], 64);
        let (_, first) = r.encode(pending(8).unwrap().1).await.unwrap();
        let waiting = r.encode(pending(8).unwrap().1);
        tokio::pin!(waiting);
        let soon = std::time::Duration::from_millis(50);
        assert!(tokio::time::timeout(soon, &mut waiting).await.is_err());
        // the first request ends
        drop(first);
        let (spans, second) = waiting.await.unwrap();
        assert_eq!(spans.len(), 1);

        // one that gives up leaves the queue and takes nothing
        let gone = r.encode(pending(8).unwrap().1);
        assert!(tokio::time::timeout(soon, gone).await.is_err());
        drop(second);
        drop(r.encode(pending(12).unwrap().1).await.unwrap());
    }

    #[tokio::test]
    async fn places_are_widened_between_their_marks() {
        let marks = Marks {
            begin: 1,
            placeholder: 2,
            end: 3,
        };
        let r = Recordings::new(Arc::new(Fake), marks);
        let clips = vec![clip(&[0.5; 9]), clip(&[-0.5; 4])];
        let (tokens, spans) = place(&r, vec![7, 2, 8, 2, 9], clips.clone(), 64)
            .await
            .unwrap();
        assert_eq!(tokens, [7, 1, 2, 2, 2, 3, 8, 1, 2, 3, 9]);
        let got: Vec<_> = spans.iter().map(|s| (s.start, s.kind)).collect();
        let audio = |tokens| SpanKind::Audio { tokens };
        assert_eq!(got, [(2, audio(3)), (8, audio(1))]);
        assert_eq!(*spans[0].embeddings, [0.5; 3]);
        assert_ne!(spans[0].id, spans[1].id);

        // equal length, other content
        let (_, other) = place(&r, vec![2], vec![clip(&[0.25; 9])], 64)
            .await
            .unwrap();
        assert_ne!(other[0].id, spans[0].id);

        let e = place(&r, vec![7, 2], clips.clone(), 64)
            .await
            .err()
            .unwrap();
        assert!(e.message().contains("marked 1 places for 2"), "{e}");
        let e = place(&r, vec![2, 2], clips, 8).await.err().unwrap();
        assert!(e.message().contains("context"), "{e}");
        for bad in [clip(&[]), vec![0; 3], vec![0; 4 * (MAX_SAMPLES + 1)]] {
            assert!(place(&r, vec![2], vec![bad], 64).await.is_err());
        }
    }
}
