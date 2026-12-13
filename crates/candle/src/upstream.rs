//! The model code of `candle-transformers`, wrapped so that a session can
//! drive it like our own.
//!
//! Upstream models keep their KV cache inside the model and can only drop all
//! of it, so a session owns a private copy of the model (the weights are
//! shared, only the cache is new).

use crate::config::Arch;
use candle_core::quantized::gguf_file::{self, Value};
use candle_core::{DType, Device, Result, Tensor, bail};
use candle_transformers::models::{
    quantized_gemma3, quantized_llama, quantized_qwen3, quantized_qwen3_moe,
};
use std::fs::File;
use std::path::Path;

pub enum Upstream {
    Qwen3(quantized_qwen3::ModelWeights),
    Llama(quantized_llama::ModelWeights),
    Gemma3(quantized_gemma3::ModelWeights),
    /// CUDA only. Not `Clone`: a session loads its own.
    Qwen3Moe(Box<quantized_qwen3_moe::GGUFQWenMoE>),
}

impl Upstream {
    pub fn load(arch: Arch, path: &Path, device: &Device) -> Result<Upstream> {
        let mut file = File::open(path)?;
        let mut content = gguf_file::Content::read(&mut file)?;
        let r = &mut file;
        Ok(match arch {
            Arch::Qwen3 => {
                // quantized_qwen3 builds its rotation tables in f16 unless the
                // file says `general.dtype` is f32 (position numbers beyond
                // 2048 are not exact in f16): ask for f32.
                content
                    .metadata
                    .entry("general.dtype".into())
                    .or_insert(Value::U32(0));
                Upstream::Qwen3(quantized_qwen3::ModelWeights::from_gguf(
                    content, r, device,
                )?)
            }
            Arch::Llama => Upstream::Llama(quantized_llama::ModelWeights::from_gguf(
                content, r, device,
            )?),
            Arch::Gemma3 => Upstream::Gemma3(quantized_gemma3::ModelWeights::from_gguf(
                content, r, device,
            )?),
            Arch::Qwen3Moe => {
                if device.is_cpu() {
                    bail!(
                        "candle-transformers' Qwen 3 MoE needs CUDA (its fused expert \
                         kernel has no CPU version): use ModelCode::Own on the CPU"
                    );
                }
                Upstream::Qwen3Moe(Box::new(quantized_qwen3_moe::GGUFQWenMoE::from_gguf(
                    content,
                    r,
                    device,
                    DType::F16,
                )?))
            }
        })
    }

    /// A model with the same weights and an empty cache, for a new session.
    pub fn fresh(&self, arch: Arch, path: &Path, device: &Device) -> Result<Upstream> {
        Ok(match self {
            Upstream::Qwen3(m) => Upstream::Qwen3(m.clone()),
            Upstream::Llama(m) => Upstream::Llama(m.clone()),
            Upstream::Gemma3(m) => Upstream::Gemma3(m.clone()),
            Upstream::Qwen3Moe(_) => Upstream::load(arch, path, device)?,
        })
    }

    /// Whether `forward` of a run of tokens may follow single-token steps.
    /// quantized_qwen3 keeps two copies of the cache on the CPU, and a
    /// single-token step only updates one of them.
    pub fn batch_after_single_steps(&self, device: &Device) -> bool {
        !(matches!(self, Upstream::Qwen3(_)) && device.is_cpu())
    }

    /// Drop the whole cache. The models that have no way to do that are
    /// replaced by `fresh` by the caller.
    pub fn clear(&mut self) -> bool {
        match self {
            Upstream::Qwen3(m) => m.clear_kv_cache(),
            Upstream::Llama(m) => m.clear_kv_cache(),
            _ => return false,
        }
        true
    }

    /// Run `ids` after `offset` cached tokens; the logits for the last one.
    pub fn forward(&mut self, ids: &[u32], offset: usize, device: &Device) -> Result<Vec<f32>> {
        let x = Tensor::from_slice(ids, (1, ids.len()), device)?;
        let out = match self {
            Upstream::Qwen3(m) => m.forward(&x, offset)?,
            Upstream::Llama(m) => m.forward(&x, offset)?,
            Upstream::Gemma3(m) => m.forward(&x, offset)?,
            Upstream::Qwen3Moe(m) => m.forward(&x, offset)?,
        };
        // (1, vocab) in practice; take whatever holds just the one row
        out.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
    }
}
