//! openai-whisper's log-mel spectrogram (`audio.py`): a periodic Hann window
//! of 400 samples every 160, the power spectrum through librosa's Slaney mel
//! filterbank, log10, clamped to 8 below the maximum and rescaled.

use crate::error::{Result, check};
use crate::slaney;
use realfft::RealFftPlanner;

pub(crate) const SAMPLE_RATE: usize = crate::SAMPLE_RATE as usize;
const N_FFT: usize = 400;
pub(crate) const HOP: usize = 160;
const BINS: usize = N_FFT / 2 + 1;
/// Frames between two looks at `cancelled`.
const CHECK_EVERY: usize = 1000;

/// [`slaney::filters`] for this transform.
pub(crate) fn filters(bins: usize) -> Vec<f32> {
    slaney::filters(bins, N_FFT)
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
