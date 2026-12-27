//! librosa's Slaney mel filterbank, which both families' features use.

use crate::SAMPLE_RATE;

/// librosa's Slaney scale: linear below 1 kHz, logarithmic above.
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

/// `librosa.filters.mel(sr=16000, n_fft=n_fft, n_mels=bins)`, row by row:
/// triangles with Slaney's area normalisation.
pub(crate) fn filters(bins: usize, n_fft: usize) -> Vec<f32> {
    let top = hz_to_mel(f64::from(SAMPLE_RATE) / 2.0);
    let points: Vec<f64> = (0..bins + 2)
        .map(|i| mel_to_hz(top * i as f64 / (bins + 1) as f64))
        .collect();
    let width = n_fft / 2 + 1;
    let mut out = Vec::with_capacity(bins * width);
    for m in 0..bins {
        let (low, centre, high) = (points[m], points[m + 1], points[m + 2]);
        let norm = 2.0 / (high - low);
        for k in 0..width {
            let f = k as f64 * f64::from(SAMPLE_RATE) / n_fft as f64;
            let up = (f - low) / (centre - low);
            let down = (high - f) / (high - centre);
            out.push((up.min(down).max(0.0) * norm) as f32);
        }
    }
    out
}
