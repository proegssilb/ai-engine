//! Recordings in a chat: the samples come beside the request, the template
//! marks each one's place with the audio placeholder, and the place is
//! widened to `<|audio>`, one placeholder per frame, `<audio|>` (as
//! transformers' processor and llama.cpp write it). As with pictures, places
//! are found by token id, never by text.

use std::sync::Arc;

use aie_backend::{EmbedSpan, SpanKind, Token};
use sha2::{Digest, Sha256};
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
        Recordings {
            ready: Ok(Ready {
                embedder,
                marks,
                busy: Default::default(),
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

    /// Widen each placeholder of `tokens` to its recording and encode the
    /// recordings (`clips`: 16 kHz mono, f32 little-endian). Nothing is
    /// encoded if the prompt leaves no room in a context of `n_ctx` tokens.
    pub(crate) async fn place(
        &self,
        tokens: Vec<Token>,
        clips: Vec<Vec<u8>>,
        n_ctx: u32,
    ) -> Result<(Vec<Token>, Vec<EmbedSpan>), Status> {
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
        let busy = r.busy.clone().lock_owned().await;
        let embedder = r.embedder.clone();
        let spans = tokio::task::spawn_blocking(move || {
            let _busy = busy;
            clips
                .iter()
                .zip(starts)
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
                .collect::<Result<Vec<_>, String>>()
        })
        .await
        .map_err(|e| Status::internal(format!("processing audio: {e}")))?
        .map_err(|e| Status::internal(format!("encoding audio: {e}")))?;
        Ok((out, spans))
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

    #[tokio::test]
    async fn places_are_widened_between_their_marks() {
        let marks = Marks {
            begin: 1,
            placeholder: 2,
            end: 3,
        };
        let r = Recordings::new(Arc::new(Fake), marks);
        let clips = vec![clip(&[0.5; 9]), clip(&[-0.5; 4])];
        let (tokens, spans) = r
            .place(vec![7, 2, 8, 2, 9], clips.clone(), 64)
            .await
            .unwrap();
        assert_eq!(tokens, [7, 1, 2, 2, 2, 3, 8, 1, 2, 3, 9]);
        let got: Vec<_> = spans.iter().map(|s| (s.start, s.kind)).collect();
        let audio = |tokens| SpanKind::Audio { tokens };
        assert_eq!(got, [(2, audio(3)), (8, audio(1))]);
        assert_eq!(*spans[0].embeddings, [0.5; 3]);
        assert_ne!(spans[0].id, spans[1].id);

        // equal length, other content
        let (_, other) = r.place(vec![2], vec![clip(&[0.25; 9])], 64).await.unwrap();
        assert_ne!(other[0].id, spans[0].id);

        let e = r.place(vec![7, 2], clips.clone(), 64).await.err().unwrap();
        assert!(e.message().contains("marked 1 places for 2"), "{e}");
        let e = r.place(vec![2, 2], clips, 8).await.err().unwrap();
        assert!(e.message().contains("context"), "{e}");
        for bad in [clip(&[]), vec![0; 3], vec![0; 4 * (MAX_SAMPLES + 1)]] {
            assert!(r.place(vec![2], vec![bad], 64).await.is_err());
        }
    }
}
