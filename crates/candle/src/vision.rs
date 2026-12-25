//! The vision tower: a picture to embeddings, from an `mmproj` GGUF file.

use crate::Model;
use aie_backend::{Error, Result};
use aie_image::{Params, Prepared};
use std::path::Path;
use std::sync::Arc;

/// A loaded vision tower. Its weights stay in host memory; a layer is on the
/// GPU only while it runs.
pub struct Vision {
    params: Params,
}

impl Vision {
    /// Load the tower in `path` for `model`, whose embedding width it must give.
    pub fn load(_path: &Path, _model: &Arc<Model>) -> Result<Vision> {
        Err(Error("not implemented yet".into()))
    }

    /// How pictures must be prepared for [`encode`](Self::encode).
    pub fn params(&self) -> &Params {
        &self.params
    }

    /// The embeddings of one picture: a row per token of its grid, row by row.
    pub fn encode(&self, _picture: &Prepared) -> Result<Vec<f32>> {
        Err(Error("not implemented yet".into()))
    }

    /// Host memory its weights take.
    pub fn host_bytes(&self) -> u64 {
        0
    }

    /// The most device memory [`encode`](Self::encode) uses at a time.
    pub fn scratch_bytes(&self) -> u64 {
        0
    }
}
