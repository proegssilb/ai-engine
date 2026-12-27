//! WAV files are made here; the files in `fixtures` were made once with
//! ffmpeg 6.1 from its `sine` source (440 Hz, 0.8 s), for example
//! `ffmpeg -f lavfi -i sine=frequency=440:sample_rate=48000:duration=0.8
//! -c:a libopus -b:a 24k tone.webm`. `silk.ogg` and `hybrid.webm` are Opus
//! speech modes (`-application voip -cutoff 8000` and `12000`).

use aie_audio::{AudioError, decode};
use std::f64::consts::TAU;

const TARGET: u32 = 16_000;

#[derive(Clone, Copy, Debug)]
enum Format {
    U8,
    I16,
    I24,
    I32,
    F32,
}

/// A WAV file of interleaved `samples`.
fn wav(format: Format, rate: u32, channels: u16, samples: &[f64]) -> Vec<u8> {
    let (tag, width): (u16, u16) = match format {
        Format::U8 => (1, 1),
        Format::I16 => (1, 2),
        Format::I24 => (1, 3),
        Format::I32 => (1, 4),
        Format::F32 => (3, 4),
    };
    let mut data = Vec::new();
    for &s in samples {
        match format {
            Format::U8 => data.push((128.0 + s * 127.0).round() as u8),
            Format::I16 => data.extend(((s * 32767.0).round() as i16).to_le_bytes()),
            Format::I24 => {
                data.extend(&((s * 8_388_607.0).round() as i32).to_le_bytes()[..3]);
            }
            Format::I32 => data.extend(((s * 2_147_483_647.0).round() as i32).to_le_bytes()),
            Format::F32 => data.extend((s as f32).to_le_bytes()),
        }
    }
    let mut out = b"RIFF".to_vec();
    out.extend((36 + data.len() as u32).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(tag.to_le_bytes());
    out.extend(channels.to_le_bytes());
    out.extend(rate.to_le_bytes());
    let block = channels.wrapping_mul(width);
    out.extend(rate.wrapping_mul(u32::from(block)).to_le_bytes());
    out.extend(block.to_le_bytes());
    out.extend((width * 8).to_le_bytes());
    out.extend(b"data");
    out.extend((data.len() as u32).to_le_bytes());
    out.extend(data);
    out
}

fn sine(rate: u32, hz: f64, amplitude: f64, seconds: f64) -> Vec<f64> {
    (0..(f64::from(rate) * seconds) as usize)
        .map(|i| amplitude * (TAU * hz * i as f64 / f64::from(rate)).sin())
        .collect()
}

/// The amplitude of the `hz` tone in `samples`, and the rms of what is left
/// without it. The ends are left out, where filters ring.
fn tone(samples: &[f32], rate: u32, hz: f64) -> (f64, f64) {
    let middle = &samples[400..samples.len() - 400];
    let angle = |i: usize| TAU * hz * (i + 400) as f64 / f64::from(rate);
    let (mut s, mut c) = (0.0, 0.0);
    for (i, &x) in middle.iter().enumerate() {
        s += f64::from(x) * angle(i).sin();
        c += f64::from(x) * angle(i).cos();
    }
    let n = middle.len() as f64;
    let (s, c) = (2.0 * s / n, 2.0 * c / n);
    let left: f64 = middle
        .iter()
        .enumerate()
        .map(|(i, &x)| (f64::from(x) - s * angle(i).sin() - c * angle(i).cos()).powi(2))
        .sum();
    (s.hypot(c), (left / n).sqrt())
}

fn rms(samples: &[f32]) -> f64 {
    (samples.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / samples.len() as f64).sqrt()
}

#[test]
fn every_wav_sample_format_and_rate() {
    for format in [
        Format::U8,
        Format::I16,
        Format::I24,
        Format::I32,
        Format::F32,
    ] {
        for rate in [8_000, 16_000, 44_100, 48_000] {
            let file = wav(format, rate, 1, &sine(rate, 1000.0, 0.5, 1.0));
            let out = decode(file, TARGET, 10.0).unwrap();
            assert_eq!(out.len(), TARGET as usize, "{format:?} {rate}");
            let (amplitude, rest) = tone(&out, TARGET, 1000.0);
            assert!((amplitude - 0.5).abs() < 0.006, "{format:?} {rate}");
            let limit = if matches!(format, Format::U8) {
                0.006
            } else {
                0.0002
            };
            assert!(rest < limit, "{format:?} {rate}: {rest}");
        }
    }
}

#[test]
fn upsampling_and_odd_rates() {
    for (from, to) in [
        (8_000, 48_000),
        (44_101, 16_000),
        (11_025, 22_050),
        (384_000, 16_000),
    ] {
        let file = wav(Format::F32, from, 1, &sine(from, 700.0, 0.5, 0.5));
        let out = decode(file, to, 10.0).unwrap();
        assert!(out.len().abs_diff(to as usize / 2) <= 1, "{from} {to}");
        let (amplitude, rest) = tone(&out, to, 700.0);
        assert!((amplitude - 0.5).abs() < 0.005, "{from} {to}: {amplitude}");
        assert!(rest < 0.001, "{from} {to}: {rest}");
    }
}

#[test]
fn downsampling_does_not_alias() {
    for hz in [8_300.0, 12_000.0, 20_000.0] {
        let file = wav(Format::F32, 48_000, 1, &sine(48_000, hz, 0.8, 1.0));
        let out = decode(file, TARGET, 10.0).unwrap();
        let level = rms(&out[400..out.len() - 400]);
        assert!(level < 0.0005, "{hz} Hz came through at {level}");
    }
}

#[test]
fn channels_are_averaged() {
    let both: Vec<f64> = sine(TARGET, 500.0, 0.6, 0.5)
        .iter()
        .flat_map(|&s| [s, s / 3.0])
        .collect();
    let out = decode(wav(Format::I16, TARGET, 2, &both), TARGET, 1.0).unwrap();
    let (amplitude, rest) = tone(&out, TARGET, 500.0);
    assert!((amplitude - 0.4).abs() < 0.001 && rest < 0.001);
}

#[test]
fn samples_that_are_not_numbers() {
    let odd = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e30, 0.25];
    let out = decode(wav(Format::F32, TARGET, 1, &odd), TARGET, 1.0).unwrap();
    assert_eq!(out, [0.0, 1.0, -1.0, 1.0, 0.25]);
}

#[test]
fn the_duration_limit() {
    let file = wav(Format::I16, 8_000, 1, &sine(8_000, 300.0, 0.5, 2.0));
    assert_eq!(decode(file.clone(), TARGET, 2.0).unwrap().len(), 32_000);
    for limit in [1.999, 0.0, -1.0, f64::NAN] {
        assert!(matches!(
            decode(file.clone(), TARGET, limit),
            Err(AudioError::TooLong { .. })
        ));
    }
    // a minute of silence in a few kilobytes
    let bomb = include_bytes!("fixtures/silence-60s.flac").to_vec();
    assert!(bomb.len() < 32_000);
    assert_eq!(
        decode(bomb, TARGET, 5.0),
        Err(AudioError::TooLong { limit_seconds: 5.0 })
    );
}

#[test]
fn headers_that_lie() {
    let good = wav(Format::I16, TARGET, 1, &sine(TARGET, 300.0, 0.5, 0.5));
    let patched = |at: usize, value: &[u8]| {
        let mut file = good.clone();
        file[at..at + value.len()].copy_from_slice(value);
        decode(file, TARGET, 10.0)
    };
    // lengths of 4 GB
    for at in [4, 40] {
        if let Ok(out) = patched(at, &u32::MAX.to_le_bytes()) {
            assert!(out.len() <= 8_000);
        }
    }
    for rate in [0u32, 1, 999, 400_000, u32::MAX] {
        assert!(patched(24, &rate.to_le_bytes()).is_err(), "rate {rate}");
    }
    for channels in [0u16, 9, 1000, u16::MAX] {
        assert!(patched(22, &channels.to_le_bytes()).is_err(), "{channels}");
    }
    for target in [0, 1, u32::MAX] {
        assert!(decode(good.clone(), target, 10.0).is_err());
    }
}

#[test]
fn what_is_not_audio() {
    assert_eq!(decode(Vec::new(), TARGET, 1.0), Err(AudioError::Empty));
    let png = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR".to_vec();
    for file in [png, b"hello".to_vec(), vec![0; 10_000]] {
        assert!(matches!(
            decode(file, TARGET, 1.0),
            Err(AudioError::Unsupported(_))
        ));
    }
    for start in [&b"OggS"[..], b"fLaC", b"ID3", b"\xff\xfb\x90\x00"] {
        let mut file = start.to_vec();
        file.resize(3_000, 0x55);
        assert!(decode(file, TARGET, 1.0).is_err());
    }
    assert!(decode(wav(Format::I16, TARGET, 1, &[]), TARGET, 1.0).is_err());
}

#[test]
fn cut_off_and_trailing_garbage() {
    let file = wav(Format::I16, TARGET, 1, &sine(TARGET, 300.0, 0.5, 1.0));
    let half = decode(file[..44 + 16_000].to_vec(), TARGET, 2.0).unwrap();
    assert!(half.len().abs_diff(8_000) < 1_200, "{}", half.len());

    for (name, file) in FIXTURES {
        let whole = decode(file.to_vec(), TARGET, 2.0).unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut longer = file.to_vec();
        longer.extend((0..2_000u32).map(|i| (i * 31 + 7) as u8));
        let out = decode(longer, TARGET, 2.0).unwrap_or_else(|e| panic!("{name} + garbage: {e}"));
        assert!(out.len().abs_diff(whole.len()) < 2_000, "{name}");
    }
    // the second half of a browser recording is missing
    let webm = include_bytes!("fixtures/tone.webm");
    let out = decode(webm[..webm.len() / 2].to_vec(), TARGET, 2.0).unwrap();
    assert!((3_000..10_000).contains(&out.len()), "{}", out.len());
}

const FIXTURES: [(&str, &[u8]); 10] = [
    ("tone.mp3", include_bytes!("fixtures/tone.mp3")),
    ("tone.m4a", include_bytes!("fixtures/tone.m4a")),
    ("tone.ogg", include_bytes!("fixtures/tone.ogg")),
    ("tone.flac", include_bytes!("fixtures/tone.flac")),
    ("tone.webm", include_bytes!("fixtures/tone.webm")),
    ("tone-opus.ogg", include_bytes!("fixtures/tone-opus.ogg")),
    ("tone-opus.mp4", include_bytes!("fixtures/tone-opus.mp4")),
    ("silk.ogg", include_bytes!("fixtures/silk.ogg")),
    ("hybrid.webm", include_bytes!("fixtures/hybrid.webm")),
    (
        "tone-vorbis.webm",
        include_bytes!("fixtures/tone-vorbis.webm"),
    ),
];

#[test]
fn compressed_formats() {
    for (name, file) in FIXTURES {
        let out = decode(file.to_vec(), TARGET, 2.0).unwrap_or_else(|e| panic!("{name}: {e}"));
        // AAC's priming and WebM's end padding stay in
        let extra = out.len() as i64 - 12_800;
        assert!((-32..=600).contains(&extra), "{name}: {extra} extra");
        let (amplitude, rest) = tone(&out[..12_800], TARGET, 440.0);
        // ffmpeg's tone is an eighth of full scale, and it puts a mono
        // source into two channels at 1 / sqrt(2) each
        let expected = if matches!(name, "tone.ogg" | "tone-opus.ogg") {
            0.125 * std::f64::consts::FRAC_1_SQRT_2
        } else {
            0.125
        };
        assert!(
            (amplitude / expected - 1.0).abs() < 0.1,
            "{name}: amplitude {amplitude}"
        );
        // correlation with the pure tone
        let found = amplitude / std::f64::consts::SQRT_2;
        let correlation = found / found.hypot(rest);
        assert!(correlation > 0.98, "{name}: {correlation}");
        // and in step with it, where encoder delay is known
        if name != "tone.m4a" {
            let original = sine(TARGET, 440.0, expected, 0.8);
            let error: Vec<f32> = out[800..12_000]
                .iter()
                .zip(&original[800..12_000])
                .map(|(&a, &b)| a - b as f32)
                .collect();
            assert!(rms(&error) < 0.3 * expected, "{name}: {}", rms(&error));
        }
    }
}

/// Every input gives audio within the limit or an error, and never panics.
fn survives(file: Vec<u8>) {
    if let Ok(out) = decode(file, TARGET, 1.0) {
        assert!(!out.is_empty() && out.len() <= TARGET as usize + 1);
        assert!(out.iter().all(|s| s.is_finite()));
    }
}

fn damaged_files() -> Vec<Vec<u8>> {
    let mut files: Vec<Vec<u8>> = FIXTURES.iter().map(|(_, f)| f.to_vec()).collect();
    files.push(wav(Format::I24, 8_000, 2, &sine(8_000, 300.0, 0.5, 0.05)));
    files
}

#[test]
fn every_truncation() {
    for file in damaged_files() {
        let step = (file.len() / 300).max(1);
        for end in (0..file.len()).step_by(step).chain(0..file.len().min(200)) {
            survives(file[..end].to_vec());
        }
    }
}

#[test]
fn random_damage() {
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut random = move |below: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % below as u64) as usize
    };
    for file in damaged_files() {
        for round in 0..150 {
            let mut bad = file.clone();
            // half the rounds hit the headers
            let span = if round % 2 == 0 {
                bad.len().min(200)
            } else {
                bad.len()
            };
            for _ in 0..1 + random(8) {
                let at = random(span);
                match random(3) {
                    0 => bad[at] ^= 1 << random(8),
                    1 => bad[at] = 0xff,
                    _ => bad[at] = random(256) as u8,
                }
            }
            survives(bad);
        }
    }
}

/// `ogg` under another serial number and, with `rate`, another Vorbis sample
/// rate, its pages' checksums made right again.
fn relink(ogg: &[u8], serial: u32, rate: u32) -> Vec<u8> {
    fn crc(page: &[u8]) -> u32 {
        page.iter().fold(0, |crc, &b| {
            (0..8).fold(crc ^ (u32::from(b) << 24), |c, _| {
                (c << 1) ^ if c >> 31 == 1 { 0x04c1_1db7 } else { 0 }
            })
        })
    }
    let mut out = ogg.to_vec();
    let mut at = 0;
    while at < out.len() {
        let segments = usize::from(out[at + 26]);
        let body: usize = out[at + 27..at + 27 + segments]
            .iter()
            .map(|&n| usize::from(n))
            .sum();
        let data = at + 27 + segments;
        let page = &mut out[at..data + body];
        if page[27 + segments..].starts_with(b"\x01vorbis") {
            let field = 27 + segments + 12;
            page[field..field + 4].copy_from_slice(&rate.to_le_bytes());
        }
        page[14..18].copy_from_slice(&serial.to_le_bytes());
        page[22..26].fill(0);
        let sum = crc(page);
        page[22..26].copy_from_slice(&sum.to_le_bytes());
        at = data + body;
    }
    out
}

#[test]
fn a_chained_stream_keeps_what_came_before_a_refused_link() {
    let first = include_bytes!("fixtures/tone.ogg");
    let alone = decode(first.to_vec(), TARGET, 10.0).unwrap();
    // the second link's rate is one that is refused
    let mut chain = first.to_vec();
    chain.extend(relink(first, 7, 500));
    let out = decode(chain, TARGET, 10.0).unwrap();
    assert!(out.len().abs_diff(alone.len()) <= 100, "{}", out.len());
    // with nothing before it, the refusal is the answer
    let refused = decode(relink(first, 7, 500), TARGET, 10.0).unwrap_err();
    assert!(matches!(refused, AudioError::Unsupported(_)), "{refused}");
}
