//! What the encoders write, read back by the decoders.

use aie_audio::{Encoder, Format, decode, pcm16, wav_header};

const RATE: u32 = 24_000;
const FORMATS: [Format; 5] = [
    Format::Wav,
    Format::Pcm,
    Format::Flac,
    Format::Mp3,
    Format::Opus,
];

/// A voiced sound with a moving pitch, loud and quiet in turns.
fn tone(n: usize) -> Vec<f32> {
    let mut phase = 0.0f32;
    (0..n)
        .map(|i| {
            let t = i as f32 / RATE as f32;
            phase += std::f32::consts::TAU * (140.0 + 40.0 * (2.5 * t).sin()) / RATE as f32;
            let voice: f32 = (1..20).map(|k| (k as f32 * phase).sin() / k as f32).sum();
            voice * (0.15 + 0.1 * (9.0 * t).sin())
        })
        .collect()
}

fn encode(format: Format, samples: &[f32], piece: usize) -> Vec<u8> {
    let mut encoder = Encoder::new(format, RATE).unwrap();
    let mut out = Vec::new();
    for chunk in samples.chunks(piece) {
        encoder.push(chunk, &mut out).unwrap();
    }
    encoder.finish(&mut out).unwrap();
    out
}

/// Signal to noise in dB at the delay that fits best, and that delay.
fn snr(original: &[f32], decoded: &[f32]) -> (f64, usize) {
    let energy = |v: &[f32]| v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
    (0..3000.min(decoded.len()))
        .map(|lag| {
            let noise: f64 = original
                .iter()
                .zip(&decoded[lag..])
                .map(|(&a, &b)| f64::from(a - b).powi(2))
                .sum();
            let n = original.len().min(decoded.len() - lag);
            (10.0 * (energy(&original[..n]) / noise).log10(), lag)
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .unwrap()
}

#[test]
fn headers_and_samples() {
    let header = wav_header(RATE, Some(3));
    assert_eq!(&header[..4], b"RIFF");
    assert_eq!(header[4..8], 42u32.to_le_bytes());
    assert_eq!(header[40..], 6u32.to_le_bytes());
    for unknown in [wav_header(RATE, None), wav_header(RATE, Some(u32::MAX))] {
        assert_eq!(unknown[4..8], [0xff; 4]);
        assert_eq!(unknown[40..], [0xff; 4]);
    }
    let mut out = Vec::new();
    pcm16(
        &[0.0, 0.5, 1.0, -1.0, 2.0, -2.0, f32::NAN, f32::INFINITY],
        &mut out,
    );
    let values: Vec<i16> = out
        .chunks(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]))
        .collect();
    assert_eq!(values, [0, 16384, 32767, -32768, 32767, -32768, 0, 32767]);
}

#[test]
fn lossless_formats_give_the_samples_back() {
    let mut noise = 1u32;
    let mut samples = tone(5000);
    // silence, full-scale steps and noise, for each kind of FLAC subframe
    samples.extend([0.0; 4000]);
    samples.extend((0..4000).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }));
    samples.extend((0..4001).map(|_| {
        noise ^= noise << 13;
        noise ^= noise >> 17;
        noise ^= noise << 5;
        f32::from((noise >> 16) as i16) / 32768.0
    }));
    let expected: Vec<f32> = samples
        .iter()
        .map(|&s| f32::from((s * 32768.0).round() as i16) / 32768.0)
        .collect();
    for format in [Format::Wav, Format::Flac] {
        for piece in [1, 777, 1920, samples.len()] {
            let bytes = encode(format, &samples, piece);
            let decoded = decode(bytes, RATE, 60.0).unwrap();
            assert_eq!(decoded, expected, "{format:?} in pieces of {piece}");
        }
    }
    assert_eq!(encode(Format::Pcm, &samples, 100).len(), 2 * samples.len());
}

/// Lengths around the edges of FLAC's blocks of 1920 samples: none, less
/// than the shortest block a predictor is tried on, one, and several.
#[test]
fn flac_keeps_every_length() {
    let whole = tone(5760);
    for len in [0, 1, 31, 63, 64, 65, 1919, 1920, 1921, 3840, 3841, 5760] {
        let samples = &whole[..len];
        let expected: Vec<f32> = samples
            .iter()
            .map(|&s| f32::from((s * 32768.0).round() as i16) / 32768.0)
            .collect();
        let at_once = encode(Format::Flac, samples, len.max(1));
        assert_eq!(&at_once[..4], b"fLaC", "{len}");
        // shortest and longest block 1920; frame sizes, length and MD5 unknown
        assert_eq!(at_once[8..18], [7, 128, 7, 128, 0, 0, 0, 0, 0, 0], "{len}");
        assert_eq!(at_once[22..42], [0; 20], "{len}");
        for piece in [1, 7] {
            assert_eq!(encode(Format::Flac, samples, piece), at_once, "{len}");
        }
        if len > 0 {
            assert_eq!(decode(at_once, RATE, 60.0).unwrap(), expected, "{len}");
        }
    }
}

/// A push ends its page, so tiny pushes make more pages than one big one,
/// holding the same audio.
#[test]
fn opus_sounds_the_same_however_it_is_pushed() {
    let samples = tone(RATE as usize * 2 + 100);
    let at_once = decode(encode(Format::Opus, &samples, samples.len()), RATE, 60.0).unwrap();
    for piece in [1, 481, 1920] {
        let decoded = decode(encode(Format::Opus, &samples, piece), RATE, 60.0).unwrap();
        assert_eq!(decoded, at_once, "pieces of {piece}");
    }
}

#[test]
fn flac_is_smaller_than_what_it_holds() {
    let samples = tone(48_000);
    assert!(encode(Format::Flac, &samples, 1920).len() < samples.len() * 3 / 2);
}

#[test]
fn lossy_formats_keep_the_sound() {
    let samples = tone(RATE as usize * 2);
    for (format, least) in [(Format::Mp3, 25.0), (Format::Opus, 12.0)] {
        let bytes = encode(format, &samples, 1920);
        assert!(bytes.len() < samples.len() / 2, "{format:?}");
        let decoded = decode(bytes, RATE, 60.0).unwrap();
        assert!(decoded.len() + 16 >= samples.len(), "{format:?}");
        let (snr, delay) = snr(&samples, &decoded);
        println!(
            "{format:?}: {snr:.1} dB at {delay}, {} decoded",
            decoded.len()
        );
        assert!(snr > least, "{format:?}: {snr} dB at {delay}");
    }
}

#[test]
fn bytes_come_out_as_samples_go_in() {
    let samples = tone(RATE as usize);
    for format in FORMATS {
        let mut encoder = Encoder::new(format, RATE).unwrap();
        let mut out = Vec::new();
        encoder
            .push(&samples[..RATE as usize / 2], &mut out)
            .unwrap();
        assert!(out.len() > 1000, "{format:?} gave {}", out.len());
    }
}

#[test]
fn odd_input_is_encoded() {
    let loud: Vec<f32> = (0..9000)
        .map(|i| if (i / 7) % 2 == 0 { 1e30 } else { -1e30 })
        .collect();
    let broken = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.1].repeat(700);
    let inputs: [&[f32]; 6] = [&[], &[0.5], &[0.0; 480], &[1.0; 4000], &loud, &broken];
    for format in FORMATS {
        for input in inputs {
            for piece in [1, 481, 100_000] {
                let bytes = encode(format, input, piece);
                if input.len() > 1 && format != Format::Pcm {
                    decode(bytes, RATE, 60.0)
                        .unwrap_or_else(|e| panic!("{format:?} of {}: {e}", input.len()));
                }
            }
        }
    }
}

#[test]
fn rates_a_format_has_not_are_refused() {
    assert!(Encoder::new(Format::Opus, 22_050).is_err());
    assert!(Encoder::new(Format::Mp3, 96_000).is_err());
    assert!(Encoder::new(Format::Flac, 700_000).is_err());
    assert!(Encoder::new(Format::Wav, 0).is_err());
}
