//! Resampling with rubato's FFT resampler, fed a piece at a time.

use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Fft, FixedSync, Resampler as _};

/// The fewest samples a block has at the lower of the two rates. The longer
/// the block, the closer the filter cuts to half that rate.
const BLOCK: u64 = 1024;

/// Mono samples from one rate to another, a piece at a time.
pub struct Resampler {
    from: u64,
    to: u64,
    /// `None` if the rates are equal.
    fft: Option<Fft<f32>>,
    /// Input not yet a whole block.
    pending: Vec<f32>,
    /// One block of output.
    block: Vec<f32>,
    /// Output samples still to drop: the filter's delay.
    skip: usize,
    /// Input samples given, and output samples made.
    read: u64,
    made: u64,
}

impl Resampler {
    /// Rates are in samples a second, above 0. Equal rates pass the samples
    /// through. The memory and the time to set up grow with `from / gcd(from, to)`,
    /// so both rates must be in a bounded range.
    pub fn new(from: u32, to: u32) -> Self {
        let (from, to) = (u64::from(from), u64::from(to));
        let fft = (from != to).then(|| {
            // A block holds a whole number of the shortest run of input that
            // makes a whole number of output samples; an even number of them,
            // so that the delay (half a block) is a whole number of samples.
            let run = from / gcd(from, to);
            let wanted = BLOCK * from.max(to).div_ceil(to);
            let size = wanted.div_ceil(2 * run) * 2 * run;
            Fft::new_custom(
                from as usize,
                to as usize,
                size as usize,
                1,
                1,
                rubato::WindowFunction::BlackmanHarris2,
                FixedSync::Both,
            )
            .expect("rates and block size are not zero")
        });
        let (block, skip) = fft
            .as_ref()
            .map_or((0, 0), |fft| (fft.output_frames_next(), fft.output_delay()));
        Self {
            from,
            to,
            fft,
            pending: Vec::new(),
            block: vec![0.0; block],
            skip,
            read: 0,
            made: 0,
        }
    }

    pub fn push(&mut self, input: &[f32], output: &mut Vec<f32>) {
        self.read += input.len() as u64;
        if self.fft.is_none() {
            output.extend_from_slice(input);
            return;
        }
        self.pending.extend_from_slice(input);
        self.run(output);
    }

    /// Make the output still owed, taking silence to follow the input.
    pub fn finish(mut self, output: &mut Vec<f32>) {
        let Some(fft) = &self.fft else {
            return;
        };
        let size = fft.input_frames_next();
        // output sample k is at time k / to, so it is owed if k / to < read / from
        let owed = (u128::from(self.read) * u128::from(self.to)).div_ceil(u128::from(self.from));
        while u128::from(self.made) < owed {
            self.pending.resize(size, 0.0);
            self.run(output);
        }
        // the last block ran past the end of the input
        output.truncate(output.len() - (u128::from(self.made) - owed) as usize);
    }

    /// Resample the whole blocks in `pending`.
    fn run(&mut self, output: &mut Vec<f32>) {
        let Some(fft) = &mut self.fft else {
            return;
        };
        let size = fft.input_frames_next();
        let mut used = 0;
        for chunk in self.pending.chunks_exact(size) {
            let input = InterleavedSlice::new(chunk, 1, size).expect("one channel of `size`");
            let frames = self.block.len();
            let mut out = InterleavedSlice::new_mut(&mut self.block, 1, frames)
                .expect("one channel of `frames`");
            fft.process_into_buffer(&input, &mut out, None)
                .expect("buffers of the sizes the resampler asks for");
            let skipped = self.skip.min(frames);
            self.skip -= skipped;
            output.extend_from_slice(&self.block[skipped..]);
            self.made += (frames - skipped) as u64;
            used += size;
        }
        self.pending.drain(..used);
    }
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(from: u32, to: u32, input: &[f32], pieces: usize) -> Vec<f32> {
        let mut resampler = Resampler::new(from, to);
        let mut output = Vec::new();
        for piece in input.chunks(pieces) {
            resampler.push(piece, &mut output);
        }
        resampler.finish(&mut output);
        output
    }

    #[test]
    fn length_and_timing_do_not_depend_on_the_pieces() {
        for (from, to) in [(44_100, 16_000), (16_000, 44_100), (47_999, 16_000)] {
            let tone = |rate: u32, i: usize| {
                (std::f64::consts::TAU * 440.0 * i as f64 / f64::from(rate)).sin() as f32 * 0.5
            };
            let input: Vec<f32> = (0..50_001).map(|i| tone(from, i)).collect();
            let whole = run(from, to, &input, input.len());
            let owed = (input.len() as u64 * u64::from(to)).div_ceil(u64::from(from));
            assert_eq!(whole.len() as u64, owed, "{from} {to}");
            // no delay: sample k is the tone at time k / to. The ends are left
            // out, where a sharp filter rings.
            for (k, &sample) in whole.iter().enumerate().take(whole.len() - 2000).skip(2000) {
                assert!((sample - tone(to, k)).abs() < 1e-4, "{from} {to} at {k}");
            }
            for pieces in [1, 7, 1152, 20_000] {
                assert_eq!(run(from, to, &input, pieces), whole, "{from} {to} {pieces}");
            }
        }
    }
}
