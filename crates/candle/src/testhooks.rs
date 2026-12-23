//! Test hooks of the decode tests: the state a decode step writes, as bits,
//! and going back one step, so that two paths can each run the same step from
//! the very same state.

use crate::blocks::qsa::Qsa;
use crate::weights::Weights;
use crate::{BatchPool, BatchSeq, Engine, Error, Result, Session, err, kv};
use candle_core::{DType, Tensor};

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
