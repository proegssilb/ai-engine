//! Test hooks of the decode tests: the state a decode step writes, as bits,
//! and going back one step, so that two paths can each run the same step from
//! the very same state.

use crate::blocks::qsa::Qsa;
use crate::weights::Weights;
use crate::{BatchPool, BatchSeq, Engine, Error, Result, Session, err, kv};
use candle_core::{DType, Tensor};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

/// Everything a step wrote, by name, as bits. The names say the layer.
pub type StateBits = Vec<(String, Vec<u32>)>;

/// The GPU gate, as in `recurrent.rs` (not held while calling the pool).
fn gate() -> std::sync::RwLockReadGuard<'static, ()> {
    crate::weights::GATE
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn ratios(w: &Weights) -> Vec<usize> {
    w.layers()
        .iter()
        .map(|l| l.find::<Qsa>().map_or(0, |q| q.compress_ratio))
        .collect()
}

fn weights(engine: &Engine) -> Result<&Weights> {
    match engine {
        Engine::Own(w) => Ok(w),
        Engine::Upstream(_) => Err(Error("test hooks need the engine's own model code".into())),
    }
}

/// The rows the step that ended at `seq`'s length wrote, and the recurrent
/// state.
fn bits(w: &Weights, pool: &kv::BlockPool, seq: &kv::SeqKv) -> Result<StateBits> {
    let _gate = gate();
    let pos = seq.len().checked_sub(1);
    let mut out = vec![("sequence length".to_string(), vec![seq.len() as u32])];
    if let Some(pos) = pos {
        for (name, t) in pool.written_rows(seq, pos, &ratios(w)).map_err(err)? {
            let values: Vec<f32> = t
                .to_dtype(DType::F32)
                .and_then(|t| t.flatten_all()?.to_vec1())
                .map_err(err)?;
            out.push((name, values.iter().map(|x| x.to_bits()).collect()));
        }
    }
    out.extend(pool.state_values(seq).map_err(err)?);
    Ok(out)
}

impl Session {
    /// What the last step wrote, see [`StateBits`].
    #[doc(hidden)]
    pub fn state_bits(&self) -> Result<StateBits> {
        let w = weights(&self.model.engine)?;
        let Some(pool) = &self.pool else {
            return Err(Error("the session has not run".into()));
        };
        bits(w, pool, &self.seq)
    }

    /// Keep what [`rewind`](Self::rewind) needs, and give the length now.
    #[doc(hidden)]
    pub fn checkpoint(&mut self) -> Result<usize> {
        self.snapshot()?;
        Ok(self.cached.len())
    }

    /// Back to the `len` of a [`checkpoint`](Self::checkpoint): the recurrent
    /// state as it was, and the rows the next step will write filled with NaN,
    /// so that a path that does not write one of them is found out.
    #[doc(hidden)]
    pub fn rewind(&mut self, len: usize) -> Result<()> {
        if self.keep(len) != len {
            return Err(Error(format!("could not go back to {len} tokens")));
        }
        let w = weights(&self.model.engine)?;
        let Some(pool) = &mut self.pool else {
            return Err(Error("the session has not run".into()));
        };
        pool.reserve(&mut self.seq, len + 1).map_err(err)?;
        let _gate = gate();
        for (_, t) in pool.written_rows(&self.seq, len, &ratios(w)).map_err(err)? {
            Tensor::full(f32::NAN, t.shape(), t.device())
                .and_then(|nan| t.slice_set(&nan.to_dtype(t.dtype())?, 0, 0))
                .map_err(err)?;
        }
        Ok(())
    }
}

impl BatchPool {
    /// [`Session::state_bits`] for a sequence of a batch.
    #[doc(hidden)]
    pub fn state_bits(&self, model: &crate::Model, seq: &BatchSeq) -> Result<StateBits> {
        bits(weights(&model.engine)?, &self.pool, &seq.0)
    }
}

/// The places where llama.cpp's CPU maths differs from ours in a way all its
/// variants share, as switches of [`set_ggml_rounding`].
#[doc(hidden)]
pub mod ggml {
    /// GELU through ggml's table: f16 in, f16 out, cut off at -10 and 10.
    pub const GELU: u8 = 1;
    /// RMS norm with the squares summed in f64.
    pub const RMS: u8 = 2;
    /// Queries stay f32: only the cached keys and values are f16.
    pub const F32_QUERIES: u8 = 4;
    /// Keys and values stay f32 too. Not ggml's default: for a comparison
    /// with llama.cpp run with an f32 cache and flash attention off.
    pub const F32_CACHE: u8 = 8;
}

static ROUNDING: AtomicU8 = AtomicU8::new(0);
static CAPTURE: AtomicBool = AtomicBool::new(false);
static CAPTURED: Mutex<Vec<Vec<f32>>> = Mutex::new(Vec::new());

/// Test hook: do the sums named by `flags` (see [`ggml`]) as llama.cpp's CPU
/// code does them. For the whole process; 0, the default, is production.
#[doc(hidden)]
pub fn set_ggml_rounding(flags: u8) {
    ROUNDING.store(flags, Ordering::Relaxed);
}

pub(crate) fn ggml_rounding(flag: u8) -> bool {
    ROUNDING.load(Ordering::Relaxed) & flag != 0
}

/// Test hook: keep, for each forward pass from now on, the last token's row
/// after the embedding and after every layer. Turning it on forgets the rows.
#[doc(hidden)]
pub fn capture_layers(on: bool) {
    CAPTURED.lock().unwrap_or_else(|e| e.into_inner()).clear();
    CAPTURE.store(on, Ordering::Relaxed);
}

/// The rows of the last pass: the embedding, then one per layer.
#[doc(hidden)]
pub fn captured_layers() -> Vec<Vec<f32>> {
    CAPTURED.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// `at` is `None` for the embedding, which starts a pass.
pub(crate) fn capture(h: &Tensor, rows: usize, at: Option<usize>) -> candle_core::Result<()> {
    if !CAPTURE.load(Ordering::Relaxed) {
        return Ok(());
    }
    let row = h.narrow(0, rows - 1, 1)?.to_dtype(DType::F32)?;
    let row = row.flatten_all()?.to_vec1()?;
    let mut all = CAPTURED.lock().unwrap_or_else(|e| e.into_inner());
    if at.is_none() {
        all.clear();
    }
    all.push(row);
    Ok(())
}
