//! Bicubic resizing as transformers does it for Qwen-VL: torchvision's
//! antialiased bicubic on bytes (itself Pillow's method), to the bit.
//!
//! The `image` crate's `CatmullRom` filter has the same kernel but keeps the
//! intermediate picture in floating point, unclipped, and comes out up to 19
//! levels away at hard edges. `fast_image_resize`'s `CatmullRom` also came
//! out up to 19 levels away on this crate's test pictures (measured with
//! 6.2.0).
//!
//! Width is resampled first, then height, each output byte a weighted sum of
//! the input bytes near it, in fixed point.

const CHANNELS: usize = 3;

/// What one output position reads: inputs from `first` on, times `weights`.
struct Window {
    first: usize,
    weights: Vec<i32>,
}

/// Every output position's window along one axis, and the fixed-point shift.
struct Axis {
    windows: Vec<Window>,
    shift: u32,
}

/// The cubic convolution kernel with `a = -0.5`.
fn cubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

fn axis(from: usize, to: usize) -> Axis {
    let scale = from as f64 / to as f64;
    // shrinking widens the kernel, so that every input counts (antialiasing)
    let width = scale.max(1.0);
    let support = 2.0 * width;
    let exact: Vec<(usize, Vec<f64>)> = (0..to)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            // casts truncate towards zero, as in the original
            let first = ((center - support + 0.5) as i64).max(0) as usize;
            let end = ((center + support + 0.5) as i64).min(from as i64) as usize;
            let mut weights: Vec<f64> = (first..end)
                .map(|x| cubic((x as f64 - center + 0.5) / width))
                .collect();
            let sum: f64 = weights.iter().sum();
            if sum != 0.0 {
                weights.iter_mut().for_each(|w| *w /= sum);
            }
            (first, weights)
        })
        .collect();
    // the most fraction bits with which the largest weight fits in 16 bits
    let largest = exact
        .iter()
        .flat_map(|(_, w)| w)
        .fold(0.0f64, |a, &w| a.max(w));
    let mut shift = 0;
    while shift < 22 && ((0.5 + largest * f64::from(1u32 << (shift + 1))) as i64) < (1 << 15) {
        shift += 1;
    }
    let fixed = |w: f64| (w * f64::from(1u32 << shift) + 0.5f64.copysign(w)) as i32;
    let windows = exact
        .into_iter()
        .map(|(first, weights)| Window {
            first,
            weights: weights.into_iter().map(fixed).collect(),
        })
        .collect();
    Axis { windows, shift }
}

/// The weighted sum of the bytes `at(0)`, `at(1)`, …, rounded and clipped.
fn sum(weights: &[i32], shift: u32, at: impl Fn(usize) -> u8) -> u8 {
    let mut total: i64 = (1 << shift) >> 1;
    for (i, &w) in weights.iter().enumerate() {
        total += i64::from(w) * i64::from(at(i));
    }
    (total >> shift).clamp(0, 255) as u8
}

/// `rgb` (`from`: width, height) resized to `to`.
pub fn bicubic(mut rgb: Vec<u8>, from: (usize, usize), to: (usize, usize)) -> Vec<u8> {
    let height = from.1;
    if from.0 != to.0 {
        let a = axis(from.0, to.0);
        let mut out = Vec::with_capacity(to.0 * height * CHANNELS);
        for row in rgb.chunks_exact(from.0 * CHANNELS) {
            for w in &a.windows {
                for c in 0..CHANNELS {
                    out.push(sum(&w.weights, a.shift, |i| {
                        row[(w.first + i) * CHANNELS + c]
                    }));
                }
            }
        }
        rgb = out;
    }
    if height != to.1 {
        let a = axis(height, to.1);
        let stride = to.0 * CHANNELS;
        let mut out = Vec::with_capacity(stride * to.1);
        for w in &a.windows {
            for x in 0..stride {
                out.push(sum(&w.weights, a.shift, |i| {
                    rgb[(w.first + i) * stride + x]
                }));
            }
        }
        rgb = out;
    }
    rgb
}
