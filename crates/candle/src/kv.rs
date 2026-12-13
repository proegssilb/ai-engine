//! The key/value cache of one layer.

use candle_core::{DType, Device, Result, Tensor};

/// Room is added in steps of this many tokens, so a long conversation grows
/// the buffers a few times instead of copying them on every token.
const GROW_STEP: usize = 256;

/// One layer's keys and values for the tokens seen so far.
///
/// The buffers have shape `(1, n_kv_head, capacity, head_dim)`; the first
/// `len` positions along the third axis are filled. Dropping the tail
/// ([`truncate`](LayerCache::truncate)) just lowers `len`: the stale values
/// stay in the buffer and are overwritten by later appends.
pub struct LayerCache {
    k: Tensor,
    v: Tensor,
    len: usize,
}

impl LayerCache {
    pub fn new(n_kv_head: usize, head_dim: usize, device: &Device) -> Result<LayerCache> {
        let empty = || Tensor::zeros((1, n_kv_head, 0, head_dim), DType::F32, device);
        Ok(LayerCache {
            k: empty()?,
            v: empty()?,
            len: 0,
        })
    }

    /// How many positions are filled.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Keep the first `n` positions.
    pub fn truncate(&mut self, n: usize) {
        self.len = self.len.min(n);
    }

    /// Add `k` and `v`, both `(1, n_kv_head, n_new, head_dim)`, after the
    /// filled positions; `max_len` is the most the context can ever hold.
    /// Returns views of all filled positions, new ones included.
    pub fn append(&mut self, k: &Tensor, v: &Tensor, max_len: usize) -> Result<(Tensor, Tensor)> {
        let n_new = k.dim(2)?;
        let need = self.len + n_new;
        if need > self.k.dim(2)? {
            self.grow(need.div_ceil(GROW_STEP) * GROW_STEP, max_len.max(need))?;
        }
        self.k.slice_set(k, 2, self.len)?;
        self.v.slice_set(v, 2, self.len)?;
        self.len = need;
        Ok((self.k.narrow(2, 0, need)?, self.v.narrow(2, 0, need)?))
    }

    /// Reallocate with room for `want` positions (at most `max_len`, but not
    /// less than the filled ones), keeping what is filled.
    fn grow(&mut self, want: usize, max_len: usize) -> Result<()> {
        let cap = want.min(max_len);
        let (_, n_kv_head, _, head_dim) = self.k.dims4()?;
        let device = self.k.device().clone();
        let new_k = Tensor::zeros((1, n_kv_head, cap, head_dim), DType::F32, &device)?;
        let new_v = Tensor::zeros((1, n_kv_head, cap, head_dim), DType::F32, &device)?;
        if self.len > 0 {
            new_k.slice_set(&self.k.narrow(2, 0, self.len)?, 2, 0)?;
            new_v.slice_set(&self.v.narrow(2, 0, self.len)?, 2, 0)?;
        }
        self.k = new_k;
        self.v = new_v;
        Ok(())
    }
}
