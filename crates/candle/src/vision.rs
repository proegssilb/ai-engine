//! The vision tower: a picture to embeddings, from an `mmproj` GGUF file.
//!
//! This is Qwen3-VL's vision transformer, which Qwen4 uses unchanged, computed
//! as Hugging Face transformers computes it (`Qwen4MoeVisionModel`):
//!
//! 1. Cut the picture into patches, ordered block by block: the `merge x merge`
//!    patches that become one token stay together.
//! 2. Embed each patch and add a learned position embedding, resampled from its
//!    square grid to the picture's.
//! 3. Run the blocks (attention over all patches with a 2D rotary embedding,
//!    then an MLP).
//! 4. Merge each block of patches into one token of the text model's width.
//!
//! **Memory.** The text model leaves little room on its GPU, so the weights
//! stay in host memory and only one layer's are on the device at a time, and
//! attention and the MLP work on a bounded number of rows at once. See
//! [`Vision::scratch_bytes`].

use crate::scratch;
use crate::weights::{GATE, let_steps_go, step_waits};
use crate::{Engine, Model, Place, err};
use aie_backend::{Error, Result};
use aie_gguf::{GgmlType, Gguf, TensorInfo, Value};
use aie_image::{Params, Prepared};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::LayerNorm;
use std::cell::Cell;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::{Arc, RwLockReadGuard};
use std::time::{Duration, Instant};

/// The most tokens a picture becomes: llama.cpp's limit for Qwen-VL (the
/// model itself would take four times as many). The fewest are those of
/// Qwen4's own preprocessor, which scales smaller pictures up.
const MAX_TOKENS: usize = 4096;
const MIN_TOKENS: usize = 64;
/// Base of the vision rotary embedding's frequencies. Fixed in the reference
/// implementations, and not written to the file.
const ROPE_THETA: f64 = 10000.0;
/// The most memory one piece of the attention score matrix takes.
const SCORE_BYTES: usize = 64 << 20;
/// Rows the other matrix products work on at once.
const CHUNK_ROWS: usize = 1024;
/// How long the tower works on the GPU before waiting steps of replies go
/// first, and how long it lets them: about two steps' time, so that replies
/// go on while a picture is encoded, and the other way round.
const SLICE: Duration = Duration::from_millis(30);
/// After how many chunks the tower looks at the clock. It must wait for the
/// GPU to do so, and waiting after every one made a picture take up to half
/// again as long; so many of the largest take about 20 ms.
const CHUNKS_PER_LOOK: usize = 8;
/// The widest `smart_resize` lets a picture be.
const MAX_ASPECT: usize = 200;

/// A linear layer's weights in host memory, as stored: `[out, in]` and `[out]`.
struct Linear {
    weight: Tensor,
    bias: Tensor,
}

/// A linear layer on the device, in f32, ready to multiply with.
struct DeviceLinear {
    /// `[in, out]`.
    weight_t: Tensor,
    bias: Tensor,
}

impl Linear {
    fn upload(&self, device: &Device) -> candle_core::Result<DeviceLinear> {
        Ok(DeviceLinear {
            weight_t: upload(&self.weight, device)?.t()?.contiguous()?,
            bias: upload(&self.bias, device)?,
        })
    }
}

impl DeviceLinear {
    /// `x` is `[rows, in]`.
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        x.matmul(&self.weight_t)?.broadcast_add(&self.bias)
    }

    /// The `i`th of `n` equal parts of the outputs.
    fn part(&self, i: usize, n: usize) -> candle_core::Result<DeviceLinear> {
        let width = self.bias.dim(0)? / n;
        Ok(DeviceLinear {
            weight_t: self.weight_t.narrow(1, i * width, width)?.contiguous()?,
            bias: self.bias.narrow(0, i * width, width)?.contiguous()?,
        })
    }
}

struct Norm {
    weight: Tensor,
    bias: Tensor,
}

impl Norm {
    fn upload(&self, device: &Device, eps: f64) -> candle_core::Result<LayerNorm> {
        Ok(LayerNorm::new(
            upload(&self.weight, device)?,
            upload(&self.bias, device)?,
            eps,
        ))
    }
}

struct Block {
    ln1: Norm,
    qkv: Linear,
    attn_out: Linear,
    ln2: Norm,
    up: Linear,
    down: Linear,
}

/// `t` (in host memory, as stored) on `device` in f32.
fn upload(t: &Tensor, device: &Device) -> candle_core::Result<Tensor> {
    t.to_device(device)?.to_dtype(DType::F32)
}

/// Where the patches of one picture are, computed on the host.
struct Patches {
    /// `[patches, 3 * patch * patch]`, normalised.
    pixels: Tensor,
    /// `[patches, hidden]`.
    positions: Tensor,
    /// Rotary tables, `[patches, head_dim]`.
    cos: Tensor,
    sin: Tensor,
}

/// What the golden tests compare, each flattened.
#[doc(hidden)]
pub struct Trace {
    /// The preprocessed pixels in block order, `[patches, 3 * patch * patch]`.
    pub pixels: Vec<f32>,
    /// Each block's output, `[patches, hidden]`.
    pub blocks: Vec<Vec<f32>>,
    /// The result, as [`Vision::encode`] gives it.
    pub out: Vec<f32>,
}

/// A loaded vision tower. Its weights stay in host memory; a layer is on the
/// GPU only while it runs.
pub struct Vision {
    params: Params,
    model: Arc<Model>,
    /// The model's first GPU, else the CPU.
    device: Device,
    /// That GPU's number.
    gpu: Option<usize>,
    hidden: usize,
    ffn: usize,
    heads: usize,
    out: usize,
    eps: f64,
    /// Side of the square grid of learned position embeddings.
    position_side: usize,
    /// The two temporal slices of the patch convolution, `[hidden, 3, p, p]`.
    patch_weights: [Tensor; 2],
    patch_bias: Tensor,
    /// `[position_side^2, hidden]`.
    positions: Tensor,
    blocks: Vec<Block>,
    post_norm: Norm,
    merger_in: Linear,
    merger_out: Linear,
    host_bytes: u64,
}

/// The tower's hold on the GPU, shared with candle's other work but never with
/// an owned step (see [`GATE`]). On the CPU it is nothing.
struct Turn<'a> {
    device: &'a Device,
    gate: Cell<Option<RwLockReadGuard<'static, ()>>>,
    since: Cell<Instant>,
    /// Chunks queued since the last look at the clock.
    chunks: Cell<usize>,
}

impl<'a> Turn<'a> {
    fn start(device: &'a Device) -> Turn<'a> {
        let gate = device
            .is_cuda()
            .then(|| GATE.read().unwrap_or_else(|e| e.into_inner()));
        Turn {
            device,
            gate: Cell::new(gate),
            since: Cell::new(Instant::now()),
            chunks: Cell::new(0),
        }
    }

    /// Between two chunks: [`pause`](Self::pause), every so many of them.
    fn chunk_done(&self) -> candle_core::Result<()> {
        self.chunks.set(self.chunks.get() + 1);
        if self.chunks.get() < CHUNKS_PER_LOOK {
            return Ok(());
        }
        self.chunks.set(0);
        self.pause()
    }

    /// Between two pieces of work: when this turn has taken [`SLICE`], let
    /// steps that wait go first. Everything allocated stays, and nothing may
    /// be queued or freed on the GPU during the pause.
    fn pause(&self) -> candle_core::Result<()> {
        if !self.device.is_cuda() {
            return Ok(());
        }
        // the work is only queued: wait for it, or its time isn't known
        self.device.synchronize()?;
        if self.since.get().elapsed() >= SLICE
            && step_waits()
            && let Some(gate) = self.gate.take()
        {
            self.gate.set(Some(let_steps_go(gate, SLICE)));
            self.since.set(Instant::now());
        }
        Ok(())
    }
}

/// The `mmproj` file being loaded.
pub(crate) struct MmprojFile<'a> {
    path: &'a Path,
    pub(crate) gguf: Gguf,
    file: File,
    /// Bytes of the tensors read so far.
    bytes: u64,
}

impl<'a> MmprojFile<'a> {
    pub(crate) fn open(path: &'a Path) -> Result<Self> {
        let at = |e: &dyn std::fmt::Display| Error(format!("{}: {e}", path.display()));
        Ok(MmprojFile {
            path,
            gguf: Gguf::open(path).map_err(|e| at(&e))?,
            file: File::open(path).map_err(|e| at(&e))?,
            bytes: 0,
        })
    }

    pub(crate) fn error(&self, what: impl std::fmt::Display) -> Error {
        Error(format!("{}: {what}", self.path.display()))
    }

    pub(crate) fn value(&self, key: &str) -> Result<&Value> {
        self.gguf
            .get(key)
            .ok_or_else(|| self.error(format!("no {key} in the metadata")))
    }

    /// A positive number no larger than `max`.
    pub(crate) fn number(&self, key: &str, max: u64) -> Result<usize> {
        match self.value(key)?.as_u64() {
            Some(n) if n > 0 && n <= max => Ok(n as usize),
            _ => Err(self.error(format!("{key} must be a number from 1 to {max}"))),
        }
    }

    fn three_floats(&self, key: &str) -> Result<[f32; 3]> {
        let values: Option<Vec<f32>> = self
            .value(key)?
            .as_array()
            .and_then(|a| a.iter().map(|v| v.as_f64().map(|f| f as f32)).collect());
        values
            .and_then(|v| <[f32; 3]>::try_from(v).ok())
            .ok_or_else(|| self.error(format!("{key} must be three numbers")))
    }

    /// The tensor `name`, which must have `shape` (outermost first, as in
    /// PyTorch), in host memory as it is stored.
    pub(crate) fn tensor(&mut self, name: &str, shape: &[usize]) -> Result<Tensor> {
        let info: &TensorInfo = self
            .gguf
            .tensor(name)
            .ok_or_else(|| self.error(format!("tensor {name} is missing")))?;
        // GGUF lists dimensions innermost first
        let found: Vec<u64> = info.dims.iter().rev().copied().collect();
        if found.len() != shape.len() || found.iter().zip(shape).any(|(&a, &b)| a != b as u64) {
            return Err(self.error(format!(
                "tensor {name} has shape {found:?}, expected {shape:?}"
            )));
        }
        let dtype = match info.ty {
            GgmlType::F32 => DType::F32,
            GgmlType::F16 => DType::F16,
            GgmlType::BF16 => DType::BF16,
            ty => {
                return Err(self.error(format!(
                    "tensor {name} is {}; only f32, f16 and bf16 are supported",
                    ty.name().unwrap_or("of an unknown type")
                )));
            }
        };
        let mut data = vec![0u8; info.size as usize];
        self.file
            .read_exact_at(&mut data, self.gguf.file_offset(info))
            .map_err(|e| self.error(format!("tensor {name}: {e}")))?;
        self.bytes += info.size;
        Tensor::from_raw_buffer(&data, dtype, shape, &Device::Cpu).map_err(err)
    }

    fn linear(&mut self, name: &str, inputs: usize, outputs: usize) -> Result<Linear> {
        Ok(Linear {
            weight: self.tensor(&format!("{name}.weight"), &[outputs, inputs])?,
            bias: self.tensor(&format!("{name}.bias"), &[outputs])?,
        })
    }

    fn norm(&mut self, name: &str, width: usize) -> Result<Norm> {
        Ok(Norm {
            weight: self.tensor(&format!("{name}.weight"), &[width])?,
            bias: self.tensor(&format!("{name}.bias"), &[width])?,
        })
    }
}

impl Vision {
    /// Load the tower in `path` for `model`, whose embedding width it must give.
    pub fn load(path: &Path, model: &Arc<Model>) -> Result<Vision> {
        let mut f = MmprojFile::open(path)?;

        if f.gguf.architecture() != Some("clip")
            || f.gguf.get("clip.has_vision_encoder") != Some(&Value::Bool(true))
        {
            return Err(f.error("not a vision (mmproj) file"));
        }
        let projector = f.gguf.get_str("clip.projector_type");
        if projector != Some("qwen3vl_merger") {
            return Err(f.error(format!(
                "projector type {} is not supported, only qwen3vl_merger",
                projector.unwrap_or("(none)")
            )));
        }
        let deepstack = f
            .gguf
            .get("clip.vision.is_deepstack_layers")
            .and_then(Value::as_array)
            .is_some_and(|a| a.iter().any(|v| *v != Value::Bool(false)));
        if deepstack {
            return Err(f.error("deepstack layers are not supported"));
        }

        // the limits only keep a broken file from asking for absurd sizes
        let out = f.number("clip.vision.projection_dim", 1 << 16)?;
        if out != model.cfg.n_embd {
            return Err(f.error(format!(
                "it gives embeddings {out} wide, but the model's are {} wide",
                model.cfg.n_embd
            )));
        }
        let patch = f.number("clip.vision.patch_size", 64)?;
        let merge = f.number("clip.vision.spatial_merge_size", 8)?;
        let hidden = f.number("clip.vision.embedding_length", 1 << 14)?;
        let ffn = f.number("clip.vision.feed_forward_length", 1 << 16)?;
        let layers = f.number("clip.vision.block_count", 256)?;
        let heads = f.number("clip.vision.attention.head_count", 1 << 10)?;
        // a quarter of a head's width is rotated by each of height and width,
        // in pairs
        if hidden % heads != 0 || (hidden / heads) % 4 != 0 {
            return Err(f.error(format!(
                "a width of {hidden} can't be split into {heads} heads of a multiple of 4"
            )));
        }
        let eps = f
            .value("clip.vision.attention.layer_norm_epsilon")?
            .as_f64()
            .ok_or_else(|| f.error("the layer norm epsilon is not a number"))?;
        let mean = f.three_floats("clip.vision.image_mean")?;
        let std = f.three_floats("clip.vision.image_std")?;

        let table = f
            .gguf
            .tensor("v.position_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .ok_or_else(|| f.error("tensor v.position_embd.weight is missing"))?;
        let position_side = (table as usize).isqrt();
        if position_side * position_side != table as usize {
            return Err(f.error(format!("{table} position embeddings are not a square grid")));
        }
        let positions = f.tensor("v.position_embd.weight", &[table as usize, hidden])?;
        let conv = [hidden, 3, patch, patch];
        let patch_weights = [
            f.tensor("v.patch_embd.weight", &conv)?,
            f.tensor("v.patch_embd.weight.1", &conv)?,
        ];
        let patch_bias = f.tensor("v.patch_embd.bias", &[hidden])?;
        let blocks = (0..layers)
            .map(|i| {
                let name = |part: &str| format!("v.blk.{i}.{part}");
                Ok(Block {
                    ln1: f.norm(&name("ln1"), hidden)?,
                    qkv: f.linear(&name("attn_qkv"), hidden, 3 * hidden)?,
                    attn_out: f.linear(&name("attn_out"), hidden, hidden)?,
                    ln2: f.norm(&name("ln2"), hidden)?,
                    up: f.linear(&name("ffn_up"), hidden, ffn)?,
                    down: f.linear(&name("ffn_down"), ffn, hidden)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let merged = hidden * merge * merge;
        let post_norm = f.norm("v.post_ln", hidden)?;
        let merger_in = f.linear("mm.0", merged, merged)?;
        let merger_out = f.linear("mm.2", merged, out)?;

        let (gpu, device) = match &model.engine {
            Engine::Own(w) => match w.first_gpu() {
                Some((n, device)) => (Some(n), device.clone()),
                None => (None, Device::Cpu),
            },
            // upstream's models are on one device
            Engine::Upstream(_) => {
                let places = model.allocated().places();
                let gpu = places.into_iter().find_map(|p| match p {
                    Place::Cuda(n) => Some(n),
                    Place::Cpu => None,
                });
                (gpu, model.device.clone())
            }
        };
        let token_pixels = (patch * merge).pow(2);
        Ok(Vision {
            params: Params {
                patch,
                merge,
                min_pixels: MIN_TOKENS * token_pixels,
                max_pixels: MAX_TOKENS * token_pixels,
                mean,
                std,
            },
            model: model.clone(),
            device,
            gpu,
            hidden,
            ffn,
            heads,
            out,
            eps,
            position_side,
            patch_weights,
            patch_bias,
            positions,
            blocks,
            post_norm,
            merger_in,
            merger_out,
            host_bytes: f.bytes,
        })
    }

    /// How pictures must be prepared for [`encode`](Self::encode).
    pub fn params(&self) -> &Params {
        &self.params
    }

    /// Make pictures at most `tokens` tokens large (between 64 and the default,
    /// 4096), which also lowers [`scratch_bytes`](Self::scratch_bytes).
    pub fn lower_max_tokens(&mut self, tokens: usize) {
        let side = self.params.patch * self.params.merge;
        self.params.max_pixels = tokens.clamp(MIN_TOKENS, MAX_TOKENS) * side * side;
    }

    /// The GPU that encodes pictures: that of the model's first layer on one.
    /// `None` when no layer is on a GPU, and the CPU encodes.
    pub fn gpu(&self) -> Option<usize> {
        self.gpu
    }

    /// The embeddings of one picture: a row per token of its grid, row by row.
    pub fn encode(&self, picture: &Prepared) -> Result<Vec<f32>> {
        match self.encode_once(picture) {
            Err(e) if e.is_out_of_memory() => {
                // free what the engine can make again, then try once more
                self.model.free_for_retry();
                self.encode_once(picture)
            }
            result => result,
        }
    }

    fn encode_once(&self, picture: &Prepared) -> Result<Vec<f32>> {
        self.check(picture)?;
        if self.device.is_cuda() {
            // Not on the model's thread pool: a pool thread waiting for work
            // of its own may run another job, which could take the gate this
            // thread holds.
            self.forward(picture, |_, _| Ok(()))
        } else {
            self.model.run(|| self.forward(picture, |_, _| Ok(())))
        }
    }

    fn check(&self, picture: &Prepared) -> Result<()> {
        let side = self.params.patch * self.params.merge;
        let (w, h) = (picture.width, picture.height);
        if w == 0 || h == 0 || w % side != 0 || h % side != 0 {
            return Err(Error(format!(
                "a picture of {w}x{h} pixels was not prepared for blocks of {side} pixels"
            )));
        }
        let (rows, cols) = picture.grid(&self.params);
        if rows.saturating_mul(cols) > token_limit(&self.params) {
            return Err(Error(format!(
                "a picture of {w}x{h} pixels is larger than this vision tower takes"
            )));
        }
        if picture.rgb.len() != w * h * 3 {
            return Err(Error("a picture's pixels don't match its size".into()));
        }
        Ok(())
    }

    /// The patches in block order: for each token, its `merge x merge` patches.
    fn patch_places(&self, rows: usize, cols: usize) -> Vec<(usize, usize)> {
        let m = self.params.merge;
        let mut places = Vec::with_capacity(rows * cols);
        for block_row in 0..rows / m {
            for block_col in 0..cols / m {
                for row in 0..m {
                    for col in 0..m {
                        places.push((block_row * m + row, block_col * m + col));
                    }
                }
            }
        }
        places
    }

    /// Everything about the patches that is computed on the host.
    fn patches(&self, picture: &Prepared) -> candle_core::Result<Patches> {
        let p = self.params.patch;
        let (rows, cols) = (picture.height / p, picture.width / p);
        let places = self.patch_places(rows, cols);
        let n = places.len();

        // channel by channel within a patch, as the convolution's weights are
        let mut pixels = Vec::with_capacity(n * 3 * p * p);
        for &(row, col) in &places {
            for channel in 0..3 {
                let (mean, std) = (self.params.mean[channel], self.params.std[channel]);
                for y in row * p..(row + 1) * p {
                    for x in col * p..(col + 1) * p {
                        let v = picture.rgb[(y * picture.width + x) * 3 + channel];
                        pixels.push((f32::from(v) / 255.0 - mean) / std);
                    }
                }
            }
        }

        // the learned grid, resampled bilinearly with its corners kept
        // (`align_corners=True`)
        let side = self.position_side;
        let table = self.positions.to_dtype(DType::F32)?;
        let table: Vec<f32> = table.flatten_all()?.to_vec1()?;
        // the two neighbours of position `i` of `size`, with their weights
        let taps = |i: usize, size: usize| {
            let at = (i * (side - 1)) as f32 / (size - 1).max(1) as f32;
            let low = at.floor();
            let frac = at - low;
            let low = (low as usize).min(side - 1);
            [(low, 1.0 - frac), ((low + 1).min(side - 1), frac)]
        };
        let mut positions = vec![0f32; n * self.hidden];
        for (&(row, col), out) in places.iter().zip(positions.chunks_exact_mut(self.hidden)) {
            for (y, wy) in taps(row, rows) {
                for (x, wx) in taps(col, cols) {
                    let from = &table[(y * side + x) * self.hidden..][..self.hidden];
                    for (o, &v) in out.iter_mut().zip(from) {
                        *o += wy * wx * v;
                    }
                }
            }
        }

        // 2D rotary embedding: the first quarter of a head turns with the row,
        // the second with the column, and the other half repeats them
        let head_dim = self.hidden / self.heads;
        let spatial = head_dim / 2;
        let mut cos = Vec::with_capacity(n * head_dim);
        let mut sin = Vec::with_capacity(n * head_dim);
        for &(row, col) in &places {
            let angles: Vec<f32> = [row, col]
                .iter()
                .flat_map(|&at| {
                    (0..spatial).step_by(2).map(move |i| {
                        let freq = 1.0 / ROPE_THETA.powf(i as f64 / spatial as f64);
                        at as f32 * freq as f32
                    })
                })
                .collect();
            for _ in 0..2 {
                cos.extend(angles.iter().map(|a| a.cos()));
                sin.extend(angles.iter().map(|a| a.sin()));
            }
        }

        let cpu = &Device::Cpu;
        Ok(Patches {
            pixels: Tensor::from_vec(pixels, (n, 3 * p * p), cpu)?,
            positions: Tensor::from_vec(positions, (n, self.hidden), cpu)?,
            cos: Tensor::from_vec(cos, (n, head_dim), cpu)?,
            sin: Tensor::from_vec(sin, (n, head_dim), cpu)?,
        })
    }

    /// Run `f`, which does all its device work and frees what it uploaded,
    /// without any owned decode step running at the same time, except where
    /// it calls [`Turn::chunk_done`], and without a piece of a prompt (see
    /// [`scratch`]).
    fn on_device<T>(&self, f: impl FnOnce(&Turn) -> candle_core::Result<T>) -> Result<T> {
        // declared first, so dropped last
        let scratch = self.device.is_cuda().then(scratch::Turn::ask);
        if let Some(turn) = &scratch {
            turn.wait();
        }
        let turn = Turn::start(&self.device);
        // what the prompt's piece freed goes back to the driver
        self.device.synchronize().map_err(err)?;
        let result = f(&turn);
        // wait, so what was freed is free before the next one allocates
        let waited = turn.pause();
        let value = result.map_err(err)?;
        waited.map_err(err)?;
        Ok(value)
    }

    /// The patches' embeddings with their positions: the blocks' input.
    fn embed(&self, patches: &Patches) -> candle_core::Result<Tensor> {
        let device = &self.device;
        // a still picture is both of the two frames the convolution takes, so
        // their weights add up
        let weight =
            (upload(&self.patch_weights[0], device)? + upload(&self.patch_weights[1], device)?)?;
        let weight_t = weight.flatten_from(1)?.t()?.contiguous()?;
        patches
            .pixels
            .to_device(device)?
            .matmul(&weight_t)?
            .broadcast_add(&upload(&self.patch_bias, device)?)?
            + patches.positions.to_device(device)?
    }

    /// One block's output for `x`, `[patches, hidden]`.
    fn run_block(
        &self,
        block: &Block,
        x: Tensor,
        patches: &Patches,
        turn: &Turn,
    ) -> candle_core::Result<Tensor> {
        // moved into the sums, so each old `x` is freed as soon as it can be
        let attended = self.attention(block, &x, patches, turn)?;
        let x = (x + attended)?;
        let normed = block.ln2.upload(&self.device, self.eps)?.forward(&x)?;
        let up = block.up.upload(&self.device)?;
        let down = block.down.upload(&self.device)?;
        let mlp = in_chunks(turn, &normed, CHUNK_ROWS, 0, |_, rows| {
            down.forward(&up.forward(rows)?.gelu()?)
        })?;
        x + mlp
    }

    fn attention(
        &self,
        block: &Block,
        x: &Tensor,
        patches: &Patches,
        turn: &Turn,
    ) -> candle_core::Result<Tensor> {
        let device = &self.device;
        let (n, _) = x.dims2()?;
        let heads = self.heads;
        let head_dim = self.hidden / heads;
        let normed = block.ln1.upload(device, self.eps)?.forward(x)?;
        let (q, k, v) = {
            let qkv = block.qkv.upload(device)?;
            (qkv.part(0, 3)?, qkv.part(1, 3)?, qkv.part(2, 3)?)
        };
        let out = block.attn_out.upload(device)?;
        let cos = patches.cos.to_device(device)?;
        let sin = patches.sin.to_device(device)?;

        // `[rows, hidden]` to `[heads, rows, head_dim]`
        let split = |t: Tensor| -> candle_core::Result<Tensor> {
            let rows = t.dim(0)?;
            t.reshape((rows, heads, head_dim))?
                .transpose(0, 1)?
                .contiguous()
        };
        let rotate = |t: Tensor, start: usize| -> candle_core::Result<Tensor> {
            let rows = t.dim(0)?;
            let t = t.reshape((rows, heads, head_dim))?;
            let half = head_dim / 2;
            let turned = Tensor::cat(
                &[&t.narrow(2, half, half)?.neg()?, &t.narrow(2, 0, half)?],
                2,
            )?;
            let cos = cos.narrow(0, start, rows)?.unsqueeze(1)?;
            let sin = sin.narrow(0, start, rows)?.unsqueeze(1)?;
            let rotated = (t.broadcast_mul(&cos)? + turned.broadcast_mul(&sin)?)?;
            rotated.reshape((rows, heads * head_dim))
        };

        let values = in_chunks(turn, &normed, CHUNK_ROWS, 1, |_, rows| {
            split(v.forward(rows)?)
        })?;
        // `[heads, head_dim, patches]`
        let keys_t = in_chunks(turn, &normed, CHUNK_ROWS, 1, |start, rows| {
            split(rotate(k.forward(rows)?, start)?)
        })?
        .transpose(1, 2)?
        .contiguous()?;

        // as many query rows at once as keep the scores small
        let rows = (SCORE_BYTES / (heads * n * 4)).clamp(1, CHUNK_ROWS);
        let scale = 1.0 / (head_dim as f64).sqrt();
        in_chunks(turn, &normed, rows, 0, |start, rows| {
            let queries = split((rotate(q.forward(rows)?, start)? * scale)?)?;
            let weights = candle_nn::ops::softmax_last_dim(&queries.matmul(&keys_t)?)?;
            let attended = weights
                .matmul(&values)?
                .transpose(0, 1)?
                .contiguous()?
                .reshape((rows.dim(0)?, heads * head_dim))?;
            out.forward(&attended)
        })
    }

    /// The tower's output: each block of patches merged into one token.
    fn merge(&self, x: Tensor) -> candle_core::Result<Tensor> {
        let device = &self.device;
        let x = self.post_norm.upload(device, self.eps)?.forward(&x)?;
        // the patches of a token are next to each other
        let group = self.params.merge * self.params.merge;
        let x = x.reshape((x.dim(0)? / group, group * self.hidden))?;
        let x = self.merger_in.upload(device)?.forward(&x)?.gelu_erf()?;
        self.merger_out.upload(device)?.forward(&x)
    }

    /// The forward pass, giving `see` the output of every block.
    fn forward(
        &self,
        picture: &Prepared,
        mut see: impl FnMut(usize, &Tensor) -> candle_core::Result<()>,
    ) -> Result<Vec<f32>> {
        let patches = self.patches(picture).map_err(err)?;
        let mut x = self.on_device(|_| self.embed(&patches))?;
        for (i, block) in self.blocks.iter().enumerate() {
            x = self.on_device(|turn| {
                let y = self.run_block(block, x, &patches, turn)?;
                see(i, &y)?;
                Ok(y)
            })?;
        }
        self.on_device(|_| self.merge(x)?.flatten_all()?.to_vec1())
    }

    /// For the golden tests: the pass with what lies between.
    #[doc(hidden)]
    pub fn trace(&self, picture: &Prepared) -> Result<Trace> {
        self.check(picture)?;
        let pixels = self
            .patches(picture)
            .and_then(|p| p.pixels.flatten_all()?.to_vec1())
            .map_err(err)?;
        let mut blocks = Vec::new();
        let out = self.forward(picture, |_, y| {
            blocks.push(y.flatten_all()?.to_vec1()?);
            Ok(())
        })?;
        Ok(Trace {
            pixels,
            blocks,
            out,
        })
    }

    /// Host memory its weights take.
    pub fn host_bytes(&self) -> u64 {
        self.host_bytes
    }

    /// The most device memory [`encode`](Self::encode) uses at a time, for
    /// the largest picture [`params`](Self::params) allows.
    ///
    /// Each stage holds one layer's weights (as uploaded, and twice in f32:
    /// widened, and transposed) and its activations. With `n` patches and
    /// `u = n * hidden * 4` bytes:
    ///
    /// * attention: the input, the normed input, values, keys and either a
    ///   second copy of the keys while transposing or the output (5 `u`), one
    ///   piece of the scores and its softmax, and some rows of queries;
    /// * MLP: 4 `u` and one chunk of the wide layer, twice;
    /// * merger: 4 `u` and the output.
    ///
    /// It does not count what the driver and cuBLAS keep for themselves.
    pub fn scratch_bytes(&self) -> u64 {
        let token_patches = self.params.merge * self.params.merge;
        let tokens = token_limit(&self.params);
        let n = tokens * token_patches;
        let (hidden, ffn) = (self.hidden, self.ffn);
        let u = n * hidden * 4;
        let chunk = n.min(CHUNK_ROWS);

        let row_of_scores = self.heads * n * 4;
        let score = SCORE_BYTES
            .max(row_of_scores)
            .min(row_of_scores.saturating_mul(n));
        let rope = 2 * n * (hidden / self.heads) * 4;
        let attention = 5 * u + 2 * score + 6 * chunk * hidden * 4 + rope;
        let mlp = 4 * u + chunk * (2 * ffn + hidden) * 4;
        let merger = 4 * u + tokens * self.out * 4;

        let weights = |parts: &[&Tensor]| -> usize {
            parts
                .iter()
                .map(|t| t.elem_count() * (t.dtype().size_in_bytes() + 2 * 4))
                .sum()
        };
        let block = self.blocks.first().map_or(0, |b| {
            weights(&[
                &b.qkv.weight,
                &b.attn_out.weight,
                &b.up.weight,
                &b.down.weight,
            ])
        });
        let embed = 2 * u
            + 3 * n * self.params.patch.pow(2) * 4
            + weights(&[&self.patch_weights[0], &self.patch_weights[1]]);
        let last = merger + weights(&[&self.merger_in.weight, &self.merger_out.weight]);
        (block + attention.max(mlp)).max(embed).max(last) as u64
    }
}

/// The most tokens `smart_resize` can give any picture with these `params`.
///
/// The maximum is not enough, as neither side goes under one token. In tokens,
/// with `min` and `max` the fewest and most of `params`, and sides at most 200
/// to 1 (`smart_resize` refuses others):
///
/// * a size that only needed rounding is within `min..=max`;
/// * a picture scaled down has at most `max`, unless its short side is held at
///   one token; the long side is then under `sqrt(200 * max)`;
/// * a picture scaled up has sides `s` and `min / s`, both rounded *up*. With
///   `s <= 1` that is one row of under `sqrt(200 * min)`. With `s > 1` it is
///   most for `s` just over 1: 2 rows of `min`. Floating point may round the
///   long side up once more, hence `min + 1`.
#[doc(hidden)]
pub fn token_limit(params: &Params) -> usize {
    let side = params.patch * params.merge;
    let min = params.min_pixels / (side * side);
    let max = params.max_pixels / (side * side);
    // `sqrt(200 * max)` covers `sqrt(200 * min)`
    max.max((MAX_ASPECT * max).isqrt() + 1).max(2 * (min + 1))
}

/// `f` on `x`'s rows, `rows` at a time (with the first row's index), the
/// results joined along `dim`. Replies' steps may run between the chunks.
///
/// Each result is copied into its place in one tensor made at the start,
/// rather than kept for a join at the end: small results left between the
/// large scratch buffers keep the driver from reusing the memory around them.
fn in_chunks(
    turn: &Turn,
    x: &Tensor,
    rows: usize,
    dim: usize,
    mut f: impl FnMut(usize, &Tensor) -> candle_core::Result<Tensor>,
) -> candle_core::Result<Tensor> {
    let n = x.dim(0)?;
    let mut joined: Option<Tensor> = None;
    for start in (0..n).step_by(rows) {
        let part = f(start, &x.narrow(0, start, rows.min(n - start))?)?;
        let all = match &joined {
            Some(all) => all,
            None => {
                let mut shape = part.dims().to_vec();
                shape[dim] = n;
                joined.insert(Tensor::zeros(shape, part.dtype(), part.device())?)
            }
        };
        all.slice_set(&part.contiguous()?, dim, start)?;
        drop(part);
        turn.chunk_done()?;
    }
    joined.ok_or_else(|| candle_core::Error::msg("no rows to work on"))
}
