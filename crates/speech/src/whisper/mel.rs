//! openai-whisper's log-mel spectrogram (`audio.py`): a periodic Hann window
//! of 400 samples every 160, the power spectrum through librosa's Slaney mel
//! filterbank, log10, clamped to 8 below the maximum and rescaled.

use super::model::check;
use crate::error::Result;
use realfft::RealFftPlanner;

pub(crate) const SAMPLE_RATE: usize = crate::SAMPLE_RATE as usize;
const N_FFT: usize = 400;
pub(crate) const HOP: usize = 160;
const BINS: usize = N_FFT / 2 + 1;
/// Frames between two looks at `cancelled`.
const CHECK_EVERY: usize = 1000;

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

/// `librosa.filters.mel(sr=16000, n_fft=400, n_mels=bins)`, row by row:
/// triangles with Slaney's area normalisation.
pub(crate) fn filters(bins: usize) -> Vec<f32> {
    let top = hz_to_mel(SAMPLE_RATE as f64 / 2.0);
    let points: Vec<f64> = (0..bins + 2)
        .map(|i| mel_to_hz(top * i as f64 / (bins + 1) as f64))
        .collect();
    let mut out = Vec::with_capacity(bins * BINS);
    for m in 0..bins {
        let (low, centre, high) = (points[m], points[m + 1], points[m + 2]);
        let norm = 2.0 / (high - low);
        for k in 0..BINS {
            let f = k as f64 * SAMPLE_RATE as f64 / N_FFT as f64;
            let up = (f - low) / (centre - low);
            let down = (high - f) / (high - centre);
            out.push((up.min(down).max(0.0) * norm) as f32);
        }
    }
    out
}

/// A spectrogram of `bins` rows and `frames` columns.
pub(crate) struct Mel {
    pub bins: usize,
    pub frames: usize,
    data: Vec<f32>,
}

impl Mel {
    /// The log-mel spectrogram of `samples` followed by `padding` zeros, as
    /// `log_mel_spectrogram(audio, n_mels, padding)`.
    pub fn new(
        samples: &[f32],
        padding: usize,
        bins: usize,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Mel> {
        let len = samples.len() + padding;
        let frames = len / HOP;
        let at = |i: usize| f64::from(samples.get(i).copied().unwrap_or(0.0));
        // torch.stft(center=True) mirrors half a window at each end
        let reflected = |i: isize| {
            let n = len as isize;
            let period = 2 * (n - 1).max(1);
            let mut i = i.rem_euclid(period);
            if i >= n {
                i = period - i;
            }
            at(i as usize)
        };
        let window: Vec<f64> = (0..N_FFT)
            .map(|i| 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / N_FFT as f64).cos())
            .collect();
        let filters = filters(bins);
        // each filter's nonzero range
        let spans: Vec<(usize, usize)> = filters
            .chunks(BINS)
            .map(|row| {
                let first = row.iter().position(|&w| w != 0.0).unwrap_or(0);
                let last = row.iter().rposition(|&w| w != 0.0).map_or(0, |i| i + 1);
                (first, last.max(first))
            })
            .collect();
        let fft = RealFftPlanner::<f64>::new().plan_fft_forward(N_FFT);
        let mut input = fft.make_input_vec();
        let mut spectrum = fft.make_output_vec();
        let mut scratch = fft.make_scratch_vec();
        let mut power = [0f64; BINS];
        let mut data = vec![0f32; bins * frames];
        for t in 0..frames {
            if t % CHECK_EVERY == 0 {
                check(cancelled)?;
            }
            let start = (t * HOP) as isize - (N_FFT / 2) as isize;
            for (i, x) in input.iter_mut().enumerate() {
                *x = reflected(start + i as isize) * window[i];
            }
            // the lengths are the planner's own, so this cannot fail
            fft.process_with_scratch(&mut input, &mut spectrum, &mut scratch)
                .map_err(|e| crate::Error::Model(e.to_string()))?;
            for (p, c) in power.iter_mut().zip(&spectrum) {
                *p = c.norm_sqr();
            }
            for (m, &(first, last)) in spans.iter().enumerate() {
                let row = &filters[m * BINS..(m + 1) * BINS];
                let energy: f64 = row[first..last]
                    .iter()
                    .zip(&power[first..last])
                    .map(|(&w, &p)| f64::from(w) * p)
                    .sum();
                data[m * frames + t] = energy.max(1e-10).log10() as f32;
            }
        }
        let floor = data.iter().copied().fold(f32::NEG_INFINITY, f32::max) - 8.0;
        for v in &mut data {
            *v = (v.max(floor) + 4.0) / 4.0;
        }
        Ok(Mel { bins, frames, data })
    }

    /// `len` frames from `start` (only the first `keep` of them taken from
    /// the spectrogram), zero-padded to `width` frames, bin by bin.
    pub fn window(&self, start: usize, keep: usize, width: usize) -> Vec<f32> {
        let start = start.min(self.frames);
        let keep = keep.min(width).min(self.frames - start);
        let mut out = vec![0f32; self.bins * width];
        for (m, row) in out.chunks_mut(width).enumerate() {
            row[..keep].copy_from_slice(&self.data[m * self.frames + start..][..keep]);
        }
        out
    }

    #[cfg(test)]
    pub fn data(&self) -> &[f32] {
        &self.data
    }
}
