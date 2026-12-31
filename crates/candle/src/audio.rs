//! The audio embedders of `mmproj` GGUF files. There is no audio encoder:
//! 16 kHz mono samples are cut into frames (the last padded with zeros), each
//! frame is RMS-normalised and one matrix projects it to the text model's
//! width. Each frame is one token.
//!
//! Whether a model takes audio is a property of its `mmproj` file's projector,
//! never of its text architecture: a remix of any supported architecture that
//! ships a projector here works with no per-architecture code change. What
//! remains are arch-independent runtime gates: the projector's output width
//! equals the text model's `n_embd`, the tokenizer holds the audio placeholder
//! tokens as special, and the engine is the batched owned path (span
//! substitution).

use crate::vision::MmprojFile;
use crate::{Model, err};
use aie_backend::Result;
use aie_gguf::Gguf;
use candle_core::{DType, Device, Tensor};
use std::path::Path;

/// The norm's epsilon: not reliably in the file (llama.cpp hardcodes it too).
const EPS: f32 = 1e-6;

/// The kind of audio projector an `mmproj` file holds. A new projector is one
/// variant here plus its math in [`Embedder::load`]; unknown ones are refused
/// by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioProjector {
    /// Gemma 4's unified audio embedder (`gemma4ua`, transformers'
    /// `Gemma4UnifiedMultimodalEmbedder`): frames projected by one matrix
    /// (`mm.a.input_projection.weight`). No encoder runs, so the file's
    /// `clip.has_audio_encoder` flag is not consulted.
    Gemma4Ua,
}

impl AudioProjector {
    /// The projector `g`'s metadata names, if it names one this engine runs.
    pub fn from_mmproj(g: &Gguf) -> Option<Self> {
        (g.architecture() == Some("clip")
            && matches!(g.get_str("clip.audio.projector_type"), Some("gemma4ua")))
        .then_some(AudioProjector::Gemma4Ua)
    }

    /// The name the file writes it under, for messages.
    pub fn name(self) -> &'static str {
        match self {
            AudioProjector::Gemma4Ua => "gemma4ua",
        }
    }
}

/// Whether an `mmproj` file holds audio weights this can run.
pub fn in_file(g: &Gguf) -> bool {
    AudioProjector::from_mmproj(g).is_some()
}

/// The host memory [`Embedder::load`] takes for the file with header `g`.
pub fn weight_bytes(g: &Gguf) -> Option<u64> {
    let values = g
        .tensor("mm.a.input_projection.weight")?
        .dims
        .iter()
        .product::<u64>();
    values.checked_mul(size_of::<f32>() as u64)
}

pub struct Embedder {
    /// `[frame, width]`, on the host.
    weight_t: Tensor,
    frame: usize,
    width: usize,
}

impl Embedder {
    /// Load the embedder in `path` for `model`, whose embedding width it must
    /// give. The projector the file names decides the math; errors name it.
    pub fn load(path: &Path, model: &Model) -> Result<Embedder> {
        let f = MmprojFile::open(path)?;
        if f.gguf.architecture() != Some("clip") {
            return Err(f.error("not an mmproj file"));
        }
        let kind = match f.gguf.get_str("clip.audio.projector_type") {
            None => return Err(f.error("it has no audio projector")),
            Some("gemma4ua") => AudioProjector::Gemma4Ua,
            Some(other) => {
                return Err(f.error(format!(
                    "its audio projector {other:?} isn't one this engine runs (only gemma4ua)"
                )));
            }
        };
        match kind {
            AudioProjector::Gemma4Ua => Self::gemma4ua(f, model),
        }
    }

    fn gemma4ua(mut f: MmprojFile<'_>, model: &Model) -> Result<Embedder> {
        let width = f.number("clip.audio.projection_dim", 1 << 16)?;
        if Some(width) != model.audio_width() {
            return Err(f.error(format!(
                "it gives audio embeddings {width} wide, which the text model doesn't take"
            )));
        }
        // (`clip.audio.num_mel_bins` is wrong in converted files)
        let frame = f.number("clip.audio.embedding_length", 1 << 14)?;
        let weight = f.tensor("mm.a.input_projection.weight", &[width, frame])?;
        let weight_t = weight
            .to_dtype(DType::F32)
            .and_then(|w| w.t()?.contiguous())
            .map_err(err)?;
        Ok(Embedder {
            weight_t,
            frame,
            width,
        })
    }

    /// How many tokens a clip of `samples` samples is.
    pub fn tokens(&self, samples: usize) -> usize {
        samples.div_ceil(self.frame)
    }

    /// The host memory the weights take.
    pub fn host_bytes(&self) -> u64 {
        (self.frame * self.width * size_of::<f32>()) as u64
    }

    /// The frames of `samples` as the matrix takes them: `[tokens, frame]`.
    #[doc(hidden)]
    pub fn frames(&self, samples: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0; self.tokens(samples.len()) * self.frame];
        for (to, &s) in out.iter_mut().zip(samples) {
            // a float WAV can hold anything
            *to = if s.is_finite() { s } else { 0.0 };
        }
        for frame in out.chunks_mut(self.frame) {
            let mean = frame.iter().map(|x| x * x).sum::<f32>() / frame.len() as f32;
            let scale = (mean + EPS).sqrt().recip();
            frame.iter_mut().for_each(|x| *x *= scale);
        }
        out
    }

    /// A row of embeddings per token of `samples` (16 kHz mono).
    pub fn embed(&self, samples: &[f32]) -> Result<Vec<f32>> {
        let tokens = self.tokens(samples.len());
        let frames = Tensor::from_vec(self.frames(samples), (tokens, self.frame), &Device::Cpu);
        frames
            .and_then(|x| x.matmul(&self.weight_t))
            .and_then(|x| x.flatten_all()?.to_vec1())
            .map_err(err)
    }
}
