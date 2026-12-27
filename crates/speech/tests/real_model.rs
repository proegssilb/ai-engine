//! A real model on real speech; not run in CI (no network, no weights).
//!
//! ```text
//! AIE_WHISPER_DIR=/path/to/whisper-small AIE_WHISPER_PCM=/path/to/speech.f32 \
//! AIE_WHISPER_EXPECT="a phrase it says" \
//!     cargo test --release -p aie-speech --test real_model -- --ignored --nocapture
//! ```
//!
//! The audio is raw 16 kHz mono f32 little-endian
//! (`ffmpeg -i speech.mp3 -ac 1 -ar 16000 -f f32le speech.f32`).

use aie_speech::{Options, Transcriber};
use candle_core::Device;
use std::path::PathBuf;

#[test]
#[ignore = "needs a real model and speech (AIE_WHISPER_DIR, AIE_WHISPER_PCM)"]
fn real_model_hears_the_phrase() {
    let var = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("set {name}"));
    let dir = PathBuf::from(var("AIE_WHISPER_DIR"));
    let bytes = std::fs::read(var("AIE_WHISPER_PCM")).unwrap();
    let samples: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let t = Transcriber::load(&dir, &Device::Cpu).unwrap();
    let options = Options {
        word_times: true,
        ..Options::default()
    };
    let out = t
        .transcribe(&samples, &options, &|| false, &mut |s| println!("{s:?}"))
        .unwrap();
    println!("{:?} {:?}\n{:?}", out.language, out.timings, out.text);
    let plain = |s: &str| {
        s.to_lowercase()
            .chars()
            .filter(|c| c.is_alphanumeric() || *c == ' ')
            .collect::<String>()
    };
    assert!(plain(&out.text).contains(&plain(&var("AIE_WHISPER_EXPECT"))));
    assert!(out.segments.iter().any(|s| !s.words.is_empty()));
}
