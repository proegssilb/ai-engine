//! PLE: per-layer embeddings from hashed n-grams (`qwen4exp`).
//!
//! The previous tokens of each position (an n-gram, restarted after the
//! end-of-text token) are hashed into rows of one huge table
//! (`per_layer_token_embd`: `head_dim` wide, a few hundred million rows). The
//! rows are mixed with a short causal convolution and the layer's key/value
//! projections and added to the residual streams of the layers listed in
//! `ple.layers`.
//!
//! **The table never goes on a GPU and is never read whole.** A step reads a
//! few rows per token, so the loader keeps a [`PleTable`] (the file, an
//! offset, a type, a size) and nothing else; the bytes stay in the file and
//! the page cache. The table is counted as [`Allocated::table_disk`], not as
//! weights. The small tensors (key, value, convolution, norms) load as usual.
//!
//! [`Allocated::table_disk`]: crate::accounting::Allocated::table_disk

// The weights are read once the forward pass is written (milestone 2x).
#![allow(dead_code)]

use super::step::StepCx;
use super::{Block, StateNeed, not_implemented};
use crate::config::PleConfig;
use crate::recurrent::StateBuf;
use candle_core::quantized::{GgmlDType, QMatMul};
use candle_core::{Result, Tensor, bail};
use std::any::Any;
use std::fs::File;
use std::sync::Arc;

/// Rows of the n-gram table, read from the file when needed.
pub(crate) struct PleTable {
    pub(crate) file: Arc<File>,
    /// For error messages: the file and the tensor.
    pub(crate) label: String,
    /// Absolute offset of the first byte of the table in the file.
    pub(crate) offset: u64,
    pub(crate) dtype: GgmlDType,
    pub(crate) n_rows: usize,
    /// Values per row.
    pub(crate) width: usize,
}

impl PleTable {
    /// Bytes of one row (a row is whole blocks: checked when it was opened).
    pub(crate) fn row_bytes(&self) -> usize {
        self.width / self.dtype.block_size().max(1) * self.dtype.type_size()
    }

    /// The stored bytes of row `row` (not decoded) into `buf`, which must be
    /// [`row_bytes`](Self::row_bytes) long.
    #[allow(dead_code)] // the forward pass will be its user
    pub(crate) fn read_row(&self, row: usize, buf: &mut [u8]) -> Result<()> {
        if row >= self.n_rows {
            bail!("{}: row {row} of {}", self.label, self.n_rows);
        }
        if buf.len() != self.row_bytes() {
            bail!(
                "{}: a buffer of {} bytes for a row of {}",
                self.label,
                buf.len(),
                self.row_bytes()
            );
        }
        let at = self.offset + (row * self.row_bytes()) as u64;
        std::os::unix::fs::FileExt::read_exact_at(&*self.file, buf, at)
            .map_err(|e| candle_core::Error::msg(format!("{}: {e}", self.label)))
    }
}

/// The PLE weights of one layer.
pub(crate) struct Ple {
    pub(crate) table: Arc<PleTable>,
    /// `(streams * n_embd, n_embd)`.
    pub(crate) key: QMatMul,
    /// `(n_embd, n_embd)`.
    pub(crate) value: QMatMul,
    /// The depthwise convolution over `streams * n_embd` channels, as stored
    /// (`conv_kernel` taps per channel, in the file's order).
    pub(crate) conv1d: Tensor,
    /// `streams * n_embd` gammas each, as f32.
    pub(crate) norm_conv: Tensor,
    pub(crate) norm_key: Tensor,
    pub(crate) norm_query: Tensor,
    /// The hash's parameters, the sizes of the table's heads, the token ids.
    pub(crate) params: PleConfig,
}

impl Ple {
    /// What one sequence keeps, given the model's `ple.*` settings and the
    /// width of the streams (`hc_streams * n_embd`, the convolution's channels):
    ///
    /// - `ple_conv`: the convolution's history, `(conv_kernel - 1) * ngram_size`
    ///   columns (its taps are dilated by the n-gram size, llama.cpp's `hist`)
    ///   of `hc_dim` channels;
    /// - `ple_prev`: the last `ngram_size - 1` token ids, which the hash needs
    ///   (llama.cpp reads them from the KV cells; there is no KV here). State
    ///   buffers are f32 only, and a token id is exact in f32 up to 2^24
    ///   (vocabulary: 248320), so ids are stored as f32 and cast back. Zeros
    ///   at the start: the block treats a sequence shorter than the window by
    ///   its length, not by the stored values.
    pub(crate) fn state_buffers(p: &PleConfig, hc_dim: usize) -> Vec<StateBuf> {
        vec![
            StateBuf::f32("ple_conv", (p.conv_kernel - 1) * p.ngram_size * hc_dim),
            StateBuf::f32("ple_prev", p.ngram_size - 1),
        ]
    }
}

impl Block for Ple {
    fn kind(&self) -> &'static str {
        "ple"
    }

    fn state(&self) -> StateNeed {
        StateNeed::Recurrent {
            buffers: Self::state_buffers(
                &self.params,
                self.conv1d.elem_count() / self.params.conv_kernel,
            ),
        }
    }

    fn forward(&self, _x: &Tensor, _cx: &mut StepCx<'_, '_>) -> Result<Tensor> {
        Err(not_implemented(self.kind()))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// A row is read from where the table's bytes are, and nowhere else.
    #[test]
    fn rows_are_read_from_the_file() {
        let path = std::env::temp_dir().join(format!("aie-ple-table-{}", std::process::id()));
        // 5 junk bytes, then 3 rows of 4 f32
        let mut f = File::create(&path).unwrap();
        f.write_all(&[9; 5]).unwrap();
        for v in 0..12u32 {
            f.write_all(&(v as f32).to_le_bytes()).unwrap();
        }
        drop(f);
        let table = PleTable {
            file: Arc::new(File::open(&path).unwrap()),
            label: "test".into(),
            offset: 5,
            dtype: GgmlDType::F32,
            n_rows: 3,
            width: 4,
        };
        assert_eq!(table.row_bytes(), 16);
        let mut buf = [0u8; 16];
        table.read_row(2, &mut buf).unwrap();
        let row: Vec<f32> = buf
            .chunks(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(row, [8.0, 9.0, 10.0, 11.0]);
        assert!(table.read_row(3, &mut buf).is_err());
        assert!(table.read_row(0, &mut buf[..8]).is_err());
        let _ = std::fs::remove_file(&path);
    }
}
