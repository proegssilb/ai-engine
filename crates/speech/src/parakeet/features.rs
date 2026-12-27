//! transformers' `ParakeetFeatureExtractor`: pre-emphasis, a symmetric Hann
//! window of 400 samples centred in 512, the power spectrum through a Slaney
//! mel filterbank, the natural log, and each bin normalised over the audio.

use super::check;
use crate::error::{Error, Result};
use realfft::RealFftPlanner;

// JOIN: the crate's shared sample rate.
pub(super) const SAMPLE_RATE: usize = 16_000;
pub(super) const HOP: usize = 160;
pub(super) const N_FFT: usize = 512;
pub(super) const WIN: usize = 400;
pub(super) const PREEMPHASIS: f64 = 0.97;
const BINS: usize = N_FFT / 2 + 1;
const LOG_GUARD: f64 = 1.0 / (1u32 << 24) as f64;
const EPSILON: f64 = 1e-5;
/// Frames between two looks at `cancelled`.
const CHECK_EVERY: usize = 1000;

// JOIN: the same scale as Whisper's mel.rs, whose filters are for 400 points.
fn hz_to_mel(hz: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    if hz < 1000.0 {
        hz / f_sp
    } else {
        1000.0 / f_sp + (hz / 1000.0).ln() / (6.4f64.ln() / 27.0)
    }
}

fn mel_to_hz(mel: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let log_start = 1000.0 / f_sp;
    if mel < log_start {
        mel * f_sp
    } else {
        1000.0 * ((6.4f64.ln() / 27.0) * (mel - log_start)).exp()
    }
}

/// The valid frames of `samples` samples. transformers makes one more, which
/// its attention mask hides; every layer then reads zeros there, as the
/// convolutions' own padding does, so it is left out here.
pub(super) fn frames(samples: usize) -> usize {
    samples / HOP
}

/// `[frames, bins]`, row by row. Needs at least two frames (the deviation
/// divides by one less).
pub(super) fn features(
    samples: &[f32],
    bins: usize,
    cancelled: &dyn Fn() -> bool,
) -> Result<Vec<f32>> {
    let frames = frames(samples.len());
    let top = hz_to_mel(SAMPLE_RATE as f64 / 2.0);
    let points: Vec<f64> = (0..bins + 2)
        .map(|i| mel_to_hz(top * i as f64 / (bins + 1) as f64))
        .collect();
    // each filter's first bin and its weights from there
    let filters: Vec<(usize, Vec<f32>)> = points
        .windows(3)
        .map(|p| {
            let norm = 2.0 / (p[2] - p[0]);
            let row: Vec<f32> = (0..BINS)
                .map(|k| {
                    let f = k as f64 * SAMPLE_RATE as f64 / N_FFT as f64;
                    let up = (f - p[0]) / (p[1] - p[0]);
                    let down = (p[2] - f) / (p[2] - p[1]);
                    (up.min(down).max(0.0) * norm) as f32
                })
                .collect();
            let first = row.iter().position(|&w| w != 0.0).unwrap_or(0);
            let last = row.iter().rposition(|&w| w != 0.0).map_or(0, |i| i + 1);
            (first, row[first..last.max(first)].to_vec())
        })
        .collect();

    // pre-emphasis, then half a transform of zeros at each end
    let mut audio = vec![0f32; samples.len() + N_FFT];
    let mut before = 0.0;
    for (out, &x) in audio[N_FFT / 2..].iter_mut().zip(samples) {
        *out = x - PREEMPHASIS as f32 * before;
        before = x;
    }
    let pad = (N_FFT - WIN) / 2;
    let window: Vec<f64> = (0..WIN)
        .map(|i| 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / (WIN - 1) as f64).cos())
        .collect();

    let fft = RealFftPlanner::<f64>::new().plan_fft_forward(N_FFT);
    let mut input = fft.make_input_vec();
    let mut spectrum = fft.make_output_vec();
    let mut scratch = fft.make_scratch_vec();
    let mut power = [0f64; BINS];
    // F64 until normalised: a log near -10 is coarse in F32
    let mut logs = vec![0f64; frames * bins];
    for (t, row) in logs.chunks_exact_mut(bins).enumerate() {
        if t % CHECK_EVERY == 0 {
            check(cancelled)?;
        }
        input.fill(0.0);
        let from = &audio[t * HOP + pad..][..WIN];
        for ((x, &s), &w) in input[pad..].iter_mut().zip(from).zip(&window) {
            *x = f64::from(s) * w;
        }
        // the lengths are the planner's own, so this cannot fail
        fft.process_with_scratch(&mut input, &mut spectrum, &mut scratch)
            .map_err(|e| Error::Model(e.to_string()))?;
        for (p, c) in power.iter_mut().zip(&spectrum) {
            *p = c.norm_sqr();
        }
        for (value, (first, weights)) in row.iter_mut().zip(&filters) {
            let energy: f64 = weights
                .iter()
                .zip(&power[*first..])
                .map(|(&w, &p)| f64::from(w) * p)
                .sum();
            *value = (energy + LOG_GUARD).ln();
        }
    }

    let mut out = vec![0f32; frames * bins];
    for bin in 0..bins {
        let column = || logs.iter().skip(bin).step_by(bins);
        let mean = column().sum::<f64>() / frames as f64;
        let variance = column().map(|v| (v - mean).powi(2)).sum::<f64>() / (frames - 1) as f64;
        let scale = 1.0 / (variance.sqrt() + EPSILON);
        for (o, v) in out.iter_mut().skip(bin).step_by(bins).zip(column()) {
            *o = ((v - mean) * scale) as f32;
        }
    }
    Ok(out)
}
