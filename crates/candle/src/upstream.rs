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
use std::sync::Mutex;

pub enum Upstream {
    Qwen3(quantized_qwen3::ModelWeights),
    Llama(quantized_llama::ModelWeights),
    Gemma3(quantized_gemma3::ModelWeights),
    /// CUDA only. Not `Clone`, and a second copy would be the model's whole
    /// weights again on the GPU, so the copy is handed over: the model's
    /// template gives it to the first session (leaving the slot empty). Any
    /// later request for a fresh copy loads the file again, so a second
    /// session alive at the same time holds a second copy on the GPU, and a
    /// session that must drop its cache (upstream has no way to clear this
    /// model's) reloads from disk. This code is only used when asked for
    /// (`ModelCode::Upstream`); the worker runs one session.
    Qwen3Moe(Mutex<Option<Box<quantized_qwen3_moe::GGUFQWenMoE>>>),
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
            Arch::Gemma4 => {
                bail!("candle-transformers has no Gemma 4: use ModelCode::Own")
            }
            Arch::Qwen4Exp => {
                bail!("candle-transformers has no Qwen 4: use ModelCode::Own")
            }
            Arch::MuseGlimmer => {
                bail!("candle-transformers has no Muse-Glimmer: use ModelCode::Own")
            }
            Arch::Flint => bail!("candle-transformers has no Flint: use ModelCode::Own"),
            Arch::Qwen3Moe => {
                if device.is_cpu() {
                    bail!(
                        "candle-transformers' Qwen 3 MoE needs CUDA (its fused expert \
                         kernel has no CPU version): use ModelCode::Own on the CPU"
                    );
                }
                // F16: the fused expert kernel takes no other type on a V100
                let m =
                    quantized_qwen3_moe::GGUFQWenMoE::from_gguf(content, r, device, DType::F16)?;
                Upstream::Qwen3Moe(Mutex::new(Some(Box::new(m))))
            }
        })
    }

    /// A model with the same weights and an empty cache, for a new session.
    pub fn fresh(&self, arch: Arch, path: &Path, device: &Device) -> Result<Upstream> {
        Ok(match self {
            Upstream::Qwen3(m) => Upstream::Qwen3(m.clone()),
            Upstream::Llama(m) => Upstream::Llama(m.clone()),
            Upstream::Gemma3(m) => Upstream::Gemma3(m.clone()),
            Upstream::Qwen3Moe(slot) => {
                let taken = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
                match taken {
                    Some(m) => Upstream::Qwen3Moe(Mutex::new(Some(m))),
                    None => Upstream::load(arch, path, device)?,
                }
            }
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
            Upstream::Qwen3Moe(slot) => match slot.get_mut().unwrap_or_else(|e| e.into_inner()) {
                Some(m) => m.forward(&x, offset)?,
                None => bail!("this Qwen 3 MoE copy was handed to a session"),
            },
        };
        // (1, vocab) in practice; take whatever holds just the one row
        out.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
    }
}
