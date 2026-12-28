//! Speaks a text with a Phonon model and times it.
//!
//! ```text
//! cargo run --release -p aie-speech [--features cuda] --example speak -- \
//!     <model dir> <text> [--voice NAME] [--out speech.wav] [--device cpu|cuda:N]
//! ```

use aie_speech::{SpeakOptions, Speaker};
use candle_core::Device;
use std::path::PathBuf;
use std::time::Instant;

const USAGE: &str =
    "usage: speak <model dir> <text> [--voice NAME] [--out speech.wav] [--device cpu|cuda:N]";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut positional = Vec::new();
    let mut device = "cpu".to_string();
    let mut options = SpeakOptions::default();
    let mut out = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--device" => device = args.next().ok_or(USAGE)?,
            "--voice" => options.voice = Some(args.next().ok_or(USAGE)?),
            "--out" => out = Some(PathBuf::from(args.next().ok_or(USAGE)?)),
            _ if arg.starts_with("--") => return Err(USAGE.into()),
            _ => positional.push(arg),
        }
    }
    let [model, text] = positional.as_slice() else {
        return Err(USAGE.into());
    };
    let model = PathBuf::from(model);
    let device = match device.strip_prefix("cuda:") {
        Some(n) => Device::new_cuda(n.parse()?)?,
        None if device == "cpu" => Device::Cpu,
        None => return Err(USAGE.into()),
    };

    let memory = Speaker::memory(&model, !device.is_cpu())?;
    let started = Instant::now();
    let speaker = Speaker::load(&model, &device)?;
    let load = started.elapsed();
    speaker.check(text, &options)?;

    let mut audio = Vec::new();
    let mut first = None;
    let started = Instant::now();
    let spoken = speaker.speak(text, &options, &|| false, &mut |samples| {
        first.get_or_insert_with(|| started.elapsed());
        audio.extend_from_slice(samples);
    })?;
    let total = started.elapsed();

    let seconds = spoken.samples as f64 / f64::from(speaker.sample_rate());
    println!(
        "voices: {} (default {:?})",
        speaker.voices().join(", "),
        speaker.default_voice()
    );
    println!(
        "{} input tokens, {} parts, {} output tokens, {seconds:.2} s of audio{}",
        spoken.input_tokens,
        spoken.parts,
        spoken.output_tokens,
        if spoken.capped > 0 {
            ", cut off by the length limit"
        } else {
            ""
        }
    );
    println!(
        "weights {} MiB, working {} MiB (estimates)",
        memory.weights_bytes >> 20,
        memory.working_bytes >> 20
    );
    let t = spoken.timings;
    println!(
        "load {load:.2?}, voice {:.2?}, prompt {:.2?}, generate {:.2?}, Mimi {:.2?}",
        t.voice, t.prompt, t.generate, t.decode
    );
    println!(
        "first audio {:.2?}, total {total:.2?}, real-time factor {:.3}",
        first.unwrap_or(total),
        total.as_secs_f64() / seconds
    );
    if let Some(path) = out {
        let samples = u32::try_from(audio.len()).ok();
        let mut wav = aie_audio::wav_header(speaker.sample_rate(), samples).to_vec();
        aie_audio::pcm16(&audio, &mut wav);
        std::fs::write(path, wav)?;
    }
    Ok(())
}
