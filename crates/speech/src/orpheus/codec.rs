//! SNAC's decoder (MIT, Copyright (c) 2024 Hubert Siuzdak): codes of three
//! levels to samples, as the `snac` package's `decode` does it. The encoder
//! is not loaded.
//!
//! candle-transformers has a `snac`, but it computes each channel of a
//! grouped convolution on its own, which at SNAC's 24 kHz shape took two
//! thirds of the audio's length to compute here even in long stretches, and
//! its noise can't be seeded. Activations are `[time, channels]`: a 1x1
//! convolution is a matrix product, a depthwise one
//! a sum over taps of shifted rows, and a transposed one a matrix product of
//! each input row and the one before it. On the CPU the sums over taps and
//! the activation are loops of our own (candle's took most of the time, a
//! pass over memory for each step of each); on a GPU they are candle's.
//!
//! The noise the decoder adds is a function of the seed and the position in
//! the whole stream, so a window of a stream is computed exactly as the whole
//! stream is.

use crate::error::{Result, check, model_err};
use crate::rng::Rng;
use crate::weights::{Weights, read_json};
use candle_core::{DType, Device, Tensor};
use rayon::prelude::*;
use serde_json::Value;
use std::path::Path;

use super::pickle::Checkpoint;

pub(super) const SAMPLE_RATE: u32 = 24_000;
/// Codes a level holds for each frame: strides 4, 2, 1 of the latent.
pub(super) const PER_FRAME: [usize; 3] = [1, 2, 4];
pub(super) const CODES: usize = 4096;
/// Latent steps in a frame.
const STEPS: usize = 4;
const DILATIONS: [usize; 3] = [1, 3, 9];
const KERNEL: usize = 7;

struct Config {
    decoder_dim: usize,
    rates: Vec<usize>,
    latent: usize,
    codebook_dim: usize,
    noise: bool,
}

impl Config {
    fn load(dir: &Path) -> Result<Config> {
        let Some(json) = read_json(&dir.join("config.json"))? else {
            return model_err("the codec has no config.json");
        };
        let number = |v: &Value, max: usize| {
            v.as_u64()
                .filter(|&n| n >= 1 && n <= max as u64)
                .map(|n| n as usize)
        };
        let field = |key: &str, max: usize| {
            json.get(key)
                .and_then(|v| number(v, max))
                .map_or_else(|| model_err(format!("config.json: bad {key}")), Ok)
        };
        let list = |key: &str| {
            json.get(key)
                .and_then(Value::as_array)
                .filter(|a| !a.is_empty() && a.len() <= 6)
                .and_then(|a| a.iter().map(|v| number(v, 16)).collect::<Option<Vec<_>>>())
                .map_or_else(|| model_err(format!("config.json: bad {key}")), Ok)
        };
        let is = |key: &str, want: Value| {
            if json.get(key) == Some(&want) {
                Ok(())
            } else {
                model_err(format!("config.json: {key} must be {want}"))
            }
        };
        is("sampling_rate", SAMPLE_RATE.into())?;
        is("codebook_size", CODES.into())?;
        is("vq_strides", serde_json::json!([4, 2, 1]))?;
        is("attn_window_size", Value::Null)?;
        is("depthwise", true.into())?;
        let (encoder, rates) = (list("encoder_rates")?, list("decoder_rates")?);
        let decoder_dim = field("decoder_dim", 2048)?;
        let latent = field("encoder_dim", 256)? << encoder.len();
        let hop = |r: &[usize]| r.iter().try_fold(1usize, |p, &r| p.checked_mul(r));
        if hop(&rates) != hop(&encoder) || hop(&rates).is_none_or(|h| h > 4096) {
            return model_err("config.json: the encoder's and decoder's rates differ");
        }
        if latent > 4096 || !decoder_dim.is_multiple_of(1 << rates.len()) {
            return model_err("config.json: unsupported widths");
        }
        let Some(noise) = json.get("noise").and_then(Value::as_bool) else {
            return model_err("config.json: bad noise");
        };
        Ok(Config {
            decoder_dim,
            rates,
            latent,
            codebook_dim: field("codebook_dim", 64)?,
            noise,
        })
    }
}

enum File {
    Safetensors(Weights),
    Pickle(Checkpoint),
}

/// Reads the tensors; with `plan`, only checks them and counts their bytes.
struct Source<'a> {
    file: File,
    device: &'a Device,
    plan: bool,
    /// Whether the loops of our own are used.
    native: bool,
    bytes: u64,
}

impl Source<'_> {
    fn shape(&self, name: &str) -> Option<&[usize]> {
        match &self.file {
            File::Safetensors(w) => w.shape(name),
            File::Pickle(c) => c.shape(name),
        }
    }

    fn read(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        if self.shape(name) != Some(shape) {
            return model_err(format!(
                "tensor {name} is missing or not of shape {shape:?}"
            ));
        }
        match &self.file {
            File::Safetensors(w) => {
                w.check(name, shape)?;
                if self.plan {
                    return Ok(Vec::new());
                }
                let t = w.load(name, shape, DType::F32, &Device::Cpu)?;
                Ok(t.flatten_all()?.to_vec1()?)
            }
            File::Pickle(_) if self.plan => Ok(Vec::new()),
            File::Pickle(c) => c.read(name),
        }
    }

    fn keep(&mut self, values: Vec<f32>, shape: &[usize]) -> Result<Tensor> {
        self.bytes += 4 * shape.iter().product::<usize>() as u64;
        Ok(if self.plan {
            Tensor::zeros(0, DType::F32, &Device::Cpu)?
        } else {
            Tensor::from_vec(values, shape, self.device)?
        })
    }

    /// `[rows, channels]` for [`Values`].
    fn values(&mut self, values: Vec<f32>, shape: &[usize]) -> Result<Values> {
        Ok(if self.native {
            self.bytes += 4 * shape.iter().product::<usize>() as u64;
            Values::Slice(values)
        } else {
            Values::Tensor(self.keep(values, shape)?)
        })
    }

    fn tensor(&mut self, name: &str, shape: &[usize]) -> Result<Tensor> {
        let values = self.read(name, shape)?;
        self.keep(values, shape)
    }

    /// A weight-normed kernel `[first, second, k]`, folded: `g v / |v|`, the
    /// norm over all but the first axis. The files name the two either way.
    fn kernel(&mut self, name: &str, [first, second, k]: [usize; 3]) -> Result<Vec<f32>> {
        let (mut g, mut v) = (
            format!("{name}.parametrizations.weight.original0"),
            format!("{name}.parametrizations.weight.original1"),
        );
        if self.shape(&g).is_none() {
            (g, v) = (format!("{name}.weight_g"), format!("{name}.weight_v"));
        }
        let g = self.read(&g, &[first, 1, 1])?;
        let mut v = self.read(&v, &[first, second, k])?;
        for (row, g) in v.chunks_mut(second * k).zip(&g) {
            let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            row.iter_mut().for_each(|x| *x *= g / norm);
        }
        if v.iter().any(|x| !x.is_finite()) {
            return model_err(format!("{name}: its weights are not numbers"));
        }
        Ok(v)
    }
}

/// A 1x1 convolution.
struct Pointwise {
    /// `[inputs, outputs]`
    weight: Tensor,
    bias: Option<Tensor>,
}

impl Pointwise {
    fn load(s: &mut Source, name: &str, i: usize, o: usize, bias: bool) -> Result<Pointwise> {
        let w = s.kernel(name, [o, i, 1])?;
        let mut t = vec![0.0; w.len()];
        for (at, x) in w.into_iter().enumerate() {
            t[(at % i) * o + at / i] = x;
        }
        let weight = s.keep(t, &[i, o])?;
        let bias = bias
            .then(|| s.tensor(&format!("{name}.bias"), &[o]))
            .transpose()?;
        Ok(Pointwise { weight, bias })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = x.matmul(&self.weight)?;
        Ok(match &self.bias {
            Some(b) => y.broadcast_add(b)?,
            None => y,
        })
    }
}

/// `x` with `n` rows of zeros before and after.
fn padded(x: &Tensor, n: usize) -> Result<Tensor> {
    let zeros = Tensor::zeros((n, x.dim(1)?), DType::F32, x.device())?;
    Ok(Tensor::cat(&[&zeros, x, &zeros], 0)?)
}

/// A layer's small weights, as the path that reads them takes them.
enum Values {
    Slice(Vec<f32>),
    Tensor(Tensor),
}

/// The rows of a `[rows, channels]` tensor, one after the other.
fn values(x: &Tensor) -> Result<Vec<f32>> {
    Ok(x.flatten_all()?.to_vec1()?)
}

/// Rows a thread takes at a time.
const ROWS: usize = 256;

/// A convolution of [`KERNEL`] taps that keeps the length: of each channel
/// on its own, or (`sum`) of all channels into one.
struct Taps {
    /// `[1, channels]` for each tap.
    taps: Vec<Values>,
    bias: Values,
    channels: usize,
    dilation: usize,
    sum: bool,
}

impl Taps {
    fn load(
        s: &mut Source,
        name: &str,
        channels: usize,
        dilation: usize,
        sum: bool,
    ) -> Result<Taps> {
        let (first, second) = if sum { (1, channels) } else { (channels, 1) };
        let w = s.kernel(name, [first, second, KERNEL])?;
        let mut taps = Vec::with_capacity(KERNEL);
        for k in 0..KERNEL {
            let tap = w.iter().skip(k).step_by(KERNEL).copied().collect();
            taps.push(s.values(tap, &[1, channels])?);
        }
        let bias = s.read(&format!("{name}.bias"), &[first])?;
        let bias = s.values(bias, &[first])?;
        Ok(Taps {
            taps,
            bias,
            channels,
            dilation,
            sum,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match &self.bias {
            Values::Slice(bias) => self.loops(x, bias),
            Values::Tensor(bias) => self.tensors(x, bias),
        }
    }

    fn loops(&self, x: &Tensor, bias: &[f32]) -> Result<Tensor> {
        let (rows, c) = x.dims2()?;
        debug_assert_eq!(c, self.channels);
        let x_values = values(x)?;
        let taps: Vec<&[f32]> = self
            .taps
            .iter()
            .filter_map(|t| match t {
                Values::Slice(t) => Some(t.as_slice()),
                Values::Tensor(_) => None,
            })
            .collect();
        let width = if self.sum { 1 } else { c };
        let mut out = vec![0.0f32; rows * width];
        out.par_chunks_mut(width)
            .with_min_len(ROWS)
            .enumerate()
            .for_each(|(t, out)| {
                if !self.sum {
                    out.copy_from_slice(bias);
                }
                let mut total = 0.0;
                for (k, tap) in taps.iter().enumerate() {
                    // the row this tap reads; none past the ends
                    let at = (t + k * self.dilation).checked_sub(KERNEL / 2 * self.dilation);
                    let Some(at) = at.filter(|&at| at < rows) else {
                        continue;
                    };
                    let row = &x_values[at * c..(at + 1) * c];
                    if self.sum {
                        total += row.iter().zip(*tap).map(|(x, w)| x * w).sum::<f32>();
                    } else {
                        for ((out, x), w) in out.iter_mut().zip(row).zip(*tap) {
                            *out += x * w;
                        }
                    }
                }
                if self.sum {
                    out[0] = total + bias[0];
                }
            });
        Ok(Tensor::from_vec(out, (rows, width), x.device())?)
    }

    fn tensors(&self, x: &Tensor, bias: &Tensor) -> Result<Tensor> {
        let rows = x.dim(0)?;
        let x = padded(x, KERNEL / 2 * self.dilation)?;
        let mut y: Option<Tensor> = None;
        for (k, tap) in self.taps.iter().enumerate() {
            let Values::Tensor(tap) = tap else {
                return model_err("a tap of the other path");
            };
            let term = x.narrow(0, k * self.dilation, rows)?.broadcast_mul(tap)?;
            y = Some(match y {
                Some(y) => (y + term)?,
                None => term,
            });
        }
        let mut y = y.expect("seven taps");
        if self.sum {
            y = y.sum_keepdim(1)?;
        }
        Ok(y.broadcast_add(bias)?)
    }
}

/// `sin(z)^2`, to about 1e-7, in a form the compiler vectorises.
#[inline]
fn sin_squared(z: f32) -> f32 {
    use std::f32::consts::{FRAC_1_PI, PI};
    // what PI as an f32 leaves off
    const REST: f32 = -8.742_278e-8;
    // adding and taking 1.5 * 2^23 rounds to a whole number
    const ROUND: f32 = 12_582_912.0;
    let k = (z * FRAC_1_PI + ROUND) - ROUND;
    // the sign is lost by squaring: sin(z - k PI) will do
    let r = (z - k * PI) - k * REST;
    let r2 = r * r;
    let s = -1.0 / 39_916_800.0;
    let s = 1.0 / 362_880.0 + r2 * s;
    let s = -1.0 / 5_040.0 + r2 * s;
    let s = 1.0 / 120.0 + r2 * s;
    let s = -1.0 / 6.0 + r2 * s;
    let s = r * (1.0 + r2 * s);
    s * s
}

/// `x + sin(a x)^2 / a`.
struct Snake {
    alpha: Values,
    reciprocal: Values,
}

impl Snake {
    fn load(s: &mut Source, name: &str, channels: usize) -> Result<Snake> {
        let alpha = s.read(&format!("{name}.alpha"), &[1, channels, 1])?;
        let reciprocal = alpha.iter().map(|a| (a + 1e-9).recip()).collect();
        Ok(Snake {
            alpha: s.values(alpha, &[1, channels])?,
            reciprocal: s.values(reciprocal, &[1, channels])?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match (&self.alpha, &self.reciprocal) {
            (Values::Slice(alpha), Values::Slice(reciprocal)) => {
                let (rows, c) = x.dims2()?;
                let mut y = values(x)?;
                y.par_chunks_mut(c * ROWS).for_each(|rows| {
                    for row in rows.chunks_exact_mut(c) {
                        for ((x, a), r) in row.iter_mut().zip(alpha).zip(reciprocal) {
                            *x += sin_squared(a * *x) * r;
                        }
                    }
                });
                Ok(Tensor::from_vec(y, (rows, c), x.device())?)
            }
            (Values::Tensor(alpha), Values::Tensor(reciprocal)) => {
                // sin(z)^2 = (1 - cos 2z) / 2
                let cos = x.broadcast_mul(&(alpha * 2.0)?)?.cos()?;
                let square = cos.affine(-0.5, 0.5)?;
                Ok((x + square.broadcast_mul(reciprocal)?)?)
            }
            _ => model_err("an activation of both paths"),
        }
    }
}

struct Residual {
    snake1: Snake,
    depthwise: Taps,
    snake2: Snake,
    pointwise: Pointwise,
}

impl Residual {
    fn load(s: &mut Source, name: &str, c: usize, dilation: usize) -> Result<Residual> {
        Ok(Residual {
            snake1: Snake::load(s, &format!("{name}.block.0"), c)?,
            depthwise: Taps::load(s, &format!("{name}.block.1"), c, dilation, false)?,
            snake2: Snake::load(s, &format!("{name}.block.2"), c)?,
            pointwise: Pointwise::load(s, &format!("{name}.block.3"), c, c, true)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.depthwise.forward(&self.snake1.forward(x)?)?;
        let y = self.pointwise.forward(&self.snake2.forward(&y)?)?;
        Ok((x + y)?)
    }
}

/// One upsampling stage.
struct Block {
    snake: Snake,
    /// The transposed convolution of kernel `2 * rate`, as `[2 inputs,
    /// rate * outputs]`: its first and second half of the taps.
    up: Tensor,
    up_bias: Tensor,
    rate: usize,
    noise: Option<Pointwise>,
    residuals: Vec<Residual>,
}

impl Block {
    fn load(
        s: &mut Source,
        name: &str,
        i: usize,
        o: usize,
        rate: usize,
        noise: bool,
    ) -> Result<Block> {
        let snake = Snake::load(s, &format!("{name}.block.0"), i)?;
        let conv = format!("{name}.block.1");
        let w = s.kernel(&conv, [i, o, 2 * rate])?;
        let mut up = vec![0.0; w.len()];
        for (at, x) in w.into_iter().enumerate() {
            let (input, output, tap) = (at / (o * 2 * rate), at / (2 * rate) % o, at % (2 * rate));
            let row = input + i * (tap / rate);
            up[row * rate * o + (tap % rate) * o + output] = x;
        }
        let up = s.keep(up, &[2 * i, rate * o])?;
        let up_bias = s.tensor(&format!("{conv}.bias"), &[o])?;
        let mut at = 2;
        let noise = if noise {
            let name = format!("{name}.block.{at}.linear");
            at += 1;
            Some(Pointwise::load(s, &name, o, o, false)?)
        } else {
            None
        };
        let residuals = DILATIONS
            .iter()
            .enumerate()
            .map(|(n, &d)| Residual::load(s, &format!("{name}.block.{}", at + n), o, d))
            .collect::<Result<_>>()?;
        Ok(Block {
            snake,
            up,
            up_bias,
            rate,
            noise,
            residuals,
        })
    }

    /// `[t, inputs]` to `[t * rate, outputs]`.
    fn upsample(&self, x: &Tensor) -> Result<Tensor> {
        let t = x.dim(0)?;
        let zero = Tensor::zeros((1, x.dim(1)?), DType::F32, x.device())?;
        let now = Tensor::cat(&[x, &zero], 0)?;
        let before = Tensor::cat(&[&zero, x], 0)?;
        let full = Tensor::cat(&[&now, &before], 1)?.matmul(&self.up)?;
        let o = self.up_bias.dim(0)?;
        let full = full.reshape(((t + 1) * self.rate, o))?;
        let y = full.narrow(0, self.rate.div_ceil(2), t * self.rate)?;
        Ok(y.broadcast_add(&self.up_bias)?)
    }
}

/// The noise at positions `from..from + n` of one stage's stream.
fn noise(key: u64, from: u64, n: usize) -> Vec<f32> {
    (from..from + n as u64)
        .map(|at| {
            // two draws a position, from splitmix's stream of `key`
            let mut rng = Rng::new(key.wrapping_add(at.wrapping_mul(0x3c6e_f372_fe94_f82a)));
            let radius = (-2.0 * (1.0 - rng.uniform()).ln()).sqrt();
            (radius * (std::f64::consts::TAU * rng.uniform()).cos()) as f32
        })
        .collect()
}

/// A seed of its own for `stream` under `seed`.
pub(super) fn derive_seed(seed: u64, stream: u64) -> u64 {
    let mixed = (Rng::new(seed).uniform() * (1u64 << 53) as f64) as u64;
    (Rng::new(mixed.wrapping_add(stream)).uniform() * (1u64 << 53) as f64) as u64
}

pub(super) struct Codec {
    device: Device,
    codebooks: Vec<Tensor>,
    projections: Vec<Pointwise>,
    first: Taps,
    widen: Pointwise,
    blocks: Vec<Block>,
    snake: Snake,
    last: Taps,
    rates: Vec<usize>,
    /// The widest stage's values for each frame.
    widest: usize,
}

pub(super) fn build(dir: &Path, device: &Device, plan: bool, native: bool) -> Result<(Codec, u64)> {
    let cfg = Config::load(dir)?;
    let safetensors = dir.join("model.safetensors");
    let file = if safetensors.exists() {
        File::Safetensors(Weights::open_file(&safetensors)?)
    } else {
        File::Pickle(Checkpoint::open(&dir.join("pytorch_model.bin"))?)
    };
    let mut s = Source {
        file,
        device,
        plan,
        native,
        bytes: 0,
    };
    let s = &mut s;
    let (mut codebooks, mut projections) = (Vec::new(), Vec::new());
    for i in 0..PER_FRAME.len() {
        let name = format!("quantizer.quantizers.{i}");
        codebooks.push(s.tensor(
            &format!("{name}.codebook.weight"),
            &[CODES, cfg.codebook_dim],
        )?);
        projections.push(Pointwise::load(
            s,
            &format!("{name}.out_proj"),
            cfg.codebook_dim,
            cfg.latent,
            true,
        )?);
    }
    let first = Taps::load(s, "decoder.model.0", cfg.latent, 1, false)?;
    let mut channels = cfg.decoder_dim;
    let widen = Pointwise::load(s, "decoder.model.1", cfg.latent, channels, true)?;
    let mut blocks = Vec::new();
    let mut steps = STEPS;
    let mut widest = STEPS * cfg.latent.max(channels);
    for (n, &rate) in cfg.rates.iter().enumerate() {
        let name = format!("decoder.model.{}", n + 2);
        blocks.push(Block::load(
            s,
            &name,
            channels,
            channels / 2,
            rate,
            cfg.noise,
        )?);
        // the transposed convolution's input and output
        widest = widest.max(steps * 2 * channels);
        channels /= 2;
        steps *= rate;
        widest = widest.max(steps * channels);
    }
    let at = cfg.rates.len() + 2;
    let snake = Snake::load(s, &format!("decoder.model.{at}"), channels)?;
    let last = Taps::load(s, &format!("decoder.model.{}", at + 1), channels, 1, true)?;
    let codec = Codec {
        device: device.clone(),
        codebooks,
        projections,
        first,
        widen,
        blocks,
        snake,
        last,
        rates: cfg.rates,
        widest,
    };
    Ok((codec, s.bytes))
}

impl Codec {
    /// The codec and the bytes its weights hold.
    pub fn load(dir: &Path, device: &Device) -> Result<(Codec, u64)> {
        build(dir, device, false, device.is_cpu())
    }

    /// The bytes [`Codec::load`] would hold, and the most that decoding a
    /// window of `group` frames and their context allocates at once: the input
    /// and output of the widest step and the sums beside them. Fails as load
    /// would on a missing or misshapen tensor.
    pub fn plan(dir: &Path, group: usize) -> Result<(u64, u64)> {
        let (codec, bytes) = build(dir, &Device::Cpu, true, false)?;
        let (before, after) = codec.context();
        Ok((
            bytes,
            (8 * 4 * (before + group + after) * codec.widest) as u64,
        ))
    }

    /// Samples a frame makes.
    pub fn frame_samples(&self) -> usize {
        STEPS * self.rates.iter().product::<usize>()
    }

    /// The frames before and after a frame that its samples depend on.
    pub fn context(&self) -> (usize, usize) {
        let samples = self.frame_samples() as i64;
        // the samples of one frame far from the start, traced back to the
        // latent steps they read
        let at = 1000;
        let (mut low, mut high) = (at * samples, (at + 1) * samples - 1);
        let reach = (KERNEL / 2) as i64;
        (low, high) = (low - reach, high + reach);
        let residual = reach * DILATIONS.iter().sum::<usize>() as i64;
        for &rate in self.rates.iter().rev() {
            let rate = rate as i64;
            let pad = (rate + 1) / 2;
            (low, high) = (low - residual, high + residual);
            low = (low + pad).div_euclid(rate) - 1;
            high = (high + pad).div_euclid(rate);
        }
        (low, high) = (low - reach, high + reach);
        let steps = STEPS as i64;
        (
            (at - low.div_euclid(steps)) as usize,
            (high.div_euclid(steps) - at) as usize,
        )
    }

    /// The samples of `codes`' frames, which start at frame `start` of a
    /// stream whose noise `seed` gives. `codes` holds [`PER_FRAME`] codes a
    /// frame at each level, all below [`CODES`].
    pub fn decode(
        &self,
        codes: [&[u32]; 3],
        start: usize,
        seed: u64,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>> {
        let frames = codes[0].len();
        let mut latent: Option<Tensor> = None;
        for (level, codes) in codes.iter().enumerate() {
            debug_assert_eq!(codes.len(), frames * PER_FRAME[level]);
            // each code holds for its stride of latent steps
            let stride = STEPS / PER_FRAME[level];
            let ids: Vec<u32> = codes
                .iter()
                .flat_map(|&c| std::iter::repeat_n(c, stride))
                .collect();
            let ids = Tensor::from_vec(ids, frames * STEPS, &self.device)?;
            let chosen = self.codebooks[level].index_select(&ids, 0)?;
            let y = self.projections[level].forward(&chosen)?;
            latent = Some(match latent {
                Some(sum) => (sum + y)?,
                None => y,
            });
        }
        let latent = latent.expect("three levels");
        let mut x = self.widen.forward(&self.first.forward(&latent)?)?;
        let mut position = (start * STEPS) as u64;
        for (n, block) in self.blocks.iter().enumerate() {
            check(cancelled)?;
            x = block.upsample(&block.snake.forward(&x)?)?;
            position *= block.rate as u64;
            if let Some(linear) = &block.noise {
                let rows = x.dim(0)?;
                let drawn = noise(derive_seed(seed, n as u64), position, rows);
                let drawn = Tensor::from_vec(drawn, (rows, 1), &self.device)?;
                x = (&x + linear.forward(&x)?.broadcast_mul(&drawn)?)?;
            }
            for residual in &block.residuals {
                check(cancelled)?;
                x = residual.forward(&x)?;
            }
        }
        let y = self.last.forward(&self.snake.forward(&x)?)?.tanh()?;
        let samples: Vec<f32> = y.flatten_all()?.to_vec1()?;
        if samples.iter().any(|s| !s.is_finite()) {
            return model_err("the codec produced samples that are not numbers");
        }
        Ok(samples)
    }
}
