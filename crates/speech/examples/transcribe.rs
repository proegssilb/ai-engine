//! Transcribes a 16 kHz WAV file and times the stages.
//!
//! ```text
//! cargo run --release -p aie-speech [--features cuda] --example transcribe -- \
//!     <model dir> <audio.wav> [--device cpu|cuda:N] [--language CODE] [--words] [--verbose]
//! ```
//!
//! `--verbose` shows the rejected attempts of every dropped window, to check
//! that no speech was lost.

use aie_speech::{Options, Transcriber};
use candle_core::Device;
use std::path::PathBuf;
use std::time::Instant;

const USAGE: &str = "usage: transcribe <model dir> <16 kHz wav> [--device cpu|cuda:N] [--language CODE] [--words] [--verbose]";

/// 16-bit PCM or 32-bit float WAV, channels averaged.
fn read_wav(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a WAV file".into());
    }
    let u16_at = |b: &[u8], i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
    let mut format = None;
    let mut rest = &bytes[12..];
    while rest.len() >= 8 {
        let size = u32::from_le_bytes([rest[4], rest[5], rest[6], rest[7]]) as usize;
        let body = &rest[8..8 + size.min(rest.len() - 8)];
        match &rest[..4] {
            b"fmt " if body.len() >= 16 => {
                let mut tag = u16_at(body, 0);
                if tag == 0xfffe && body.len() >= 26 {
                    tag = u16_at(body, 24); // WAVE_FORMAT_EXTENSIBLE
                }
                let rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
                format = Some((tag, u16_at(body, 2) as usize, rate, u16_at(body, 14)));
            }
            b"data" => {
                let (tag, channels, rate, bits) = format.ok_or("data before fmt")?;
                if rate != 16_000 || channels == 0 {
                    return Err(format!("need 16 kHz audio, not {rate} Hz"));
                }
                let samples: Vec<f32> = match (tag, bits) {
                    (1, 16) => body
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|b| f32::from(i16::from_le_bytes(*b)) / 32768.0)
                        .collect(),
                    (3, 32) => body
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| f32::from_le_bytes(*b))
                        .collect(),
                    _ => return Err("need 16-bit PCM or 32-bit float".into()),
                };
                return Ok(samples
                    .chunks_exact(channels)
                    .map(|c| c.iter().sum::<f32>() / channels as f32)
                    .collect());
            }
            _ => {}
        }
        // chunks are padded to an even length
        rest = &rest[(8 + size + (size & 1)).min(rest.len())..];
    }
    Err("no data chunk".into())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut paths = Vec::new();
    let mut device = "cpu".to_string();
    let mut options = Options::default();
    let mut verbose = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--device" => device = args.next().ok_or(USAGE)?,
            "--language" => options.language = Some(args.next().ok_or(USAGE)?),
            "--words" => options.word_times = true,
            "--verbose" => verbose = true,
            _ if arg.starts_with("--") => return Err(USAGE.into()),
            _ => paths.push(PathBuf::from(arg)),
        }
    }
    let [model, audio] = paths.as_slice() else {
        return Err(USAGE.into());
    };
    let device = match device.strip_prefix("cuda:") {
        Some(n) => Device::new_cuda(n.parse()?)?,
        None if device == "cpu" => Device::Cpu,
        None => return Err(USAGE.into()),
    };
    let samples = read_wav(&std::fs::read(audio)?)?;

    let memory = Transcriber::memory(model, !device.is_cpu())?;
    let started = Instant::now();
    let transcriber = Transcriber::load(model, &device)?;
    let load = started.elapsed();

    let started = Instant::now();
    let out = transcriber.transcribe(&samples, &options, &|| false, &mut |s| {
        println!(
            "[{:8.2} -> {:8.2}] (t={}, logprob {:.2}, no speech {:.2}){}",
            s.start,
            s.end,
            s.temperature,
            s.avg_logprob,
            s.no_speech_prob.unwrap_or(0.0),
            s.text
        );
        for w in &s.words {
            println!(
                "    {:8.2} {:8.2} {:.2} {}",
                w.start, w.end, w.probability, w.word
            );
        }
    })?;
    let total = started.elapsed();

    println!(
        "\nlanguage: {}\ntext: {}",
        out.language.unwrap_or("unknown"),
        out.text
    );
    println!("dropped windows: {}", out.dropped_windows.len());
    if verbose {
        for d in &out.dropped_windows {
            println!("[{:8.2} -> {:8.2}]", d.start, d.end);
            for a in &d.attempts {
                println!(
                    "    t={} logprob {:.2}, compression {:.2}, no speech {:.2}: {:?}",
                    a.temperature, a.avg_logprob, a.compression_ratio, a.no_speech_prob, a.text
                );
            }
        }
    }
    println!(
        "\naudio {:.1} s; weights {} MiB, working {} MiB (estimates)",
        out.duration,
        memory.weights_bytes >> 20,
        memory.working_bytes >> 20
    );
    let t = out.timings;
    println!(
        "load {load:.2?}, mel {:.2?}, encode {:.2?}, decode {:.2?}, word times {:.2?}, total {total:.2?}",
        t.features, t.encode, t.decode, t.align
    );
    Ok(())
}
