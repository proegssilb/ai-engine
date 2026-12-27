//! Speech to text, whatever the model: 16 kHz mono samples in, segments out.

use crate::error::Result;
use crate::parakeet::{self, Parakeet};
use crate::weights::Memory;
use crate::whisper::Transcriber;
use crate::{Options, Segment, Transcript};
use candle_core::Device;
use std::path::Path;

/// Rate of the audio every model is given.
pub const SAMPLE_RATE: u32 = 16_000;

/// A loaded speech-to-text model.
pub trait SpeechToText: Send + Sync {
    /// Whether this model can do what `options` ask, without any audio: the
    /// [`Error::Request`](crate::Error::Request)s of
    /// [`SpeechToText::transcribe`] that don't depend on the recording.
    fn check(&self, options: &Options) -> Result<()>;

    /// Transcribes a whole recording. `on_segment` sees each segment as soon
    /// as it is final, in order; `cancelled` is polled often (every encoder
    /// layer and decoder step).
    fn transcribe(
        &self,
        samples: &[f32],
        options: &Options,
        cancelled: &dyn Fn() -> bool,
        on_segment: &mut dyn FnMut(&Segment),
    ) -> Result<Transcript>;
}

/// The families of speech-to-text models, by `config.json`'s `model_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Listener {
    Whisper,
    Parakeet,
}

impl Listener {
    pub fn from_model_type(model_type: &str) -> Option<Listener> {
        match model_type {
            "whisper" => Some(Listener::Whisper),
            "parakeet_tdt" => Some(Listener::Parakeet),
            _ => None,
        }
    }

    pub fn model_type(self) -> &'static str {
        match self {
            Listener::Whisper => "whisper",
            Listener::Parakeet => "parakeet_tdt",
        }
    }

    /// What `dir`'s model takes in RAM or, with `on_gpu`, on a GPU. Fails as
    /// [`Listener::load`] would on a missing or misshapen tensor.
    pub fn memory(self, dir: &Path, on_gpu: bool) -> Result<Memory> {
        match self {
            Listener::Whisper => Transcriber::memory(dir, on_gpu),
            Listener::Parakeet => Parakeet::memory(dir, on_gpu),
        }
    }

    /// Whether its weights are F16 on a GPU (Parakeet's small decoder stays
    /// F32 there); else F32, as they are in RAM.
    pub fn f16_on_gpu(self) -> bool {
        match self {
            Listener::Whisper | Listener::Parakeet => true,
        }
    }

    /// The first of `options` that no model of the family can follow, by the
    /// request field's name, and why: known before a model is loaded. A
    /// family whose models differ says so in [`SpeechToText::check`] alone.
    pub fn refusal(self, options: &Options) -> Option<(&'static str, String)> {
        match self {
            Listener::Whisper => None,
            Listener::Parakeet => parakeet::refusal(options),
        }
    }

    pub fn load(self, dir: &Path, device: &Device) -> Result<Box<dyn SpeechToText>> {
        Ok(match self {
            Listener::Whisper => Box::new(Transcriber::load(dir, device)?),
            Listener::Parakeet => Box::new(Parakeet::load(dir, device)?),
        })
    }
}

/// The mean square at -70 dBFS RMS: below it there is nothing to hear.
const SILENCE_MEAN_SQUARE: f64 = 1e-7;
/// The samples judged at a time: half a second. A model is not run on a
/// stretch only if every such block of it is silent, as one mean over 30 s
/// would lose a short quiet word.
const SILENCE_BLOCK: usize = SAMPLE_RATE as usize / 2;

/// Whether `samples` are digital silence or near it.
pub(crate) fn is_silent(samples: &[f32]) -> bool {
    samples.chunks(SILENCE_BLOCK).all(|block| {
        let energy: f64 = block.iter().map(|&s| f64::from(s).powi(2)).sum();
        energy <= SILENCE_MEAN_SQUARE * block.len() as f64
    })
}

/// zlib's compression ratio of the text: high for repetitive output.
pub(crate) fn compression_ratio(text: &str) -> f32 {
    text.len() as f32 / compressed_len(text.as_bytes()) as f32
}

/// The size zlib compresses `bytes` to. zlib writes each block with fixed or
/// its own Huffman codes, whichever is shorter; miniz_oxide does one or the
/// other, which for a short text is nearly twice the size. So: both.
fn compressed_len(bytes: &[u8]) -> usize {
    use miniz_oxide::deflate::core::{
        CompressionStrategy, CompressorOxide, TDEFLFlush, compress_to_output,
        create_comp_flags_from_zip_params,
    };
    [CompressionStrategy::Default, CompressionStrategy::Fixed]
        .into_iter()
        .map(|strategy| {
            let flags = create_comp_flags_from_zip_params(6, 15, strategy as i32);
            let mut len = 0;
            compress_to_output(
                &mut CompressorOxide::new(flags),
                bytes,
                TDEFLFlush::Finish,
                |out| {
                    len += out.len();
                    true
                },
            );
            len
        })
        .min()
        .unwrap_or_default()
        .max(1)
}

#[cfg(test)]
mod compression_tests {
    /// Against Python's `len(zlib.compress(text))`.
    #[test]
    fn texts_compress_to_zlibs_size() {
        for (text, zlib) in [
            (" on".repeat(20), 14),
            (" on".repeat(40), 14),
            ("Sous-titrage ST' 501 ".repeat(5), 32),
            (
                "And so, my fellow Americans, ask not what your country can do for you, \
                 ask what you can do for your country."
                    .into(),
                80,
            ),
        ] {
            assert_eq!(
                super::compressed_len(text.trim().as_bytes()),
                zlib,
                "{text}"
            );
        }
    }
}

#[cfg(test)]
mod silence_tests {
    use super::*;

    #[test]
    fn a_short_quiet_word_is_not_silence() {
        let second = SAMPLE_RATE as usize;
        let mut samples = vec![0.0f32; 30 * second];
        assert!(is_silent(&samples));
        // half a second at -55 dBFS: under -70 dBFS as a mean over 30 s
        samples[second..][..SILENCE_BLOCK].fill(0.00178);
        assert!(!is_silent(&samples));
        // and across two blocks
        samples.fill(0.0);
        samples[second + SILENCE_BLOCK / 2..][..SILENCE_BLOCK].fill(0.00178);
        assert!(!is_silent(&samples));
    }
}
