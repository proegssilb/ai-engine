//! Whether this engine can run a model, asked of its files' headers before
//! anything is loaded.

use crate::accounting::{Role, required_tensors, role};
use crate::config::{Arch, Config};
use crate::weights::{
    LoadType, cuda_matrix_type, gpu_expert_type, load_type, refused_tensor, tensor_index,
};
use aie_gguf::Shard;
use aie_tokenizer::Tokenizer;

/// `Ok` if the model in `shards` (all of its files, as
/// [`aie_gguf::open_shards`] gives them) can be loaded and computes what the
/// file describes, else why not, in a sentence for the user.
///
/// Reads no tensor data. It asks what [`Model::load`](crate::Model::load)
/// asks of the headers, with the same code where there is some: the config,
/// the tokenizer (built and thrown away), the tensors the loader refuses,
/// their types and that none is missing. It is **stricter** than the loader
/// in one way: a tensor the loader would pass over without a word makes the
/// model unsupported, unless it is known to be harmless ([`harmless`]),
/// because a model with such a tensor may compute something else here.
/// **Not** checked: tensor shapes, and what depends on the placement or the
/// devices (for the types a GPU takes, [`gpu_support`]).
pub fn support(shards: &[Shard]) -> Result<(), String> {
    let cfg = loadable_config(shards)?;
    let index = tensor_index(shards)?;
    for name in required_tensors(&cfg) {
        if !index.contains_key(name.as_str()) {
            return Err(format!("the file has no tensor {name:?}"));
        }
    }
    for t in shards.iter().flat_map(|s| &s.gguf.tensors) {
        if role(&cfg, &t.name).is_none() && !harmless(&cfg, &t.name) {
            return Err(format!(
                "the file has a tensor this engine would leave out ({:?})",
                t.name
            ));
        }
    }
    let header = &shards.first().ok_or("the model has no files")?.gguf;
    let tokenizer = Tokenizer::from_gguf(header).map_err(|e| e.0)?;
    // the matrix's dimensions are listed innermost first: (width, rows)
    let rows = index
        .get("token_embd.weight")
        .and_then(|&i| shards[i].gguf.tensor("token_embd.weight"))
        .and_then(|t| t.dims.get(1).copied())
        .ok_or("token_embd.weight isn't a matrix")?;
    crate::check_vocab(tokenizer.n_vocab(), rows as usize)
}

/// `Ok` if the loader refuses none of the tensors there are, else why: the
/// part of [`support`] that holds for a model with no other engine to go to,
/// an embedding model.
pub fn loadable(shards: &[Shard]) -> Result<(), String> {
    loadable_config(shards).map(drop)
}

fn loadable_config(shards: &[Shard]) -> Result<Config, String> {
    let header = &shards.first().ok_or("the model has no files")?.gguf;
    let cfg = Config::from_gguf(header)?;
    let embeds = aie_gguf::embeds(header);
    for t in shards.iter().flat_map(|s| &s.gguf.tensors) {
        if let Some(why) = refused_tensor(&cfg, embeds, &t.name) {
            return Err(why);
        }
    }
    // the loader never looks at the type of a tensor it doesn't read
    for t in shards.iter().flat_map(|s| &s.gguf.tensors) {
        if role(&cfg, &t.name).is_some() && load_type(&t.name, t.ty).is_none() {
            return Err(format!(
                "the tensor type {} isn't supported (tensor {:?})",
                t.ty.to_string().to_uppercase(),
                t.name
            ));
        }
    }
    Ok(cfg)
}

/// The tensors the loader doesn't read that change nothing it computes.
///
/// `rope_freqs.weight` needs no entry: the loader applies it where llama.cpp
/// does (the `llama` architecture), and anywhere else it is not known to be
/// harmless.
fn harmless(cfg: &Config, name: &str) -> bool {
    // Gemma 4's per-expert down scale: the converter folds the router's
    // `per_expert_scale` into `ffn_down_exps.scale`, but the vendored
    // llama.cpp never reads it for a non-quantized file (it is folded into the
    // NVFP4 weight scales instead), so leaving it out computes what the
    // reference does
    if cfg.arch == Arch::Gemma4 && name.ends_with(".ffn_down_exps.scale") {
        return true;
    }
    // Gemma 4's KV-shared layers compute queries only, and the loader leaves
    // their keys, values and key norm out; llama.cpp tolerates a file that
    // still carries them the same way — it requests exactly those tensors
    // TENSOR_NOT_REQUIRED (`gemma4.cpp`'s `kv_flags`) and never reads them —
    // so both engines compute what the file describes without them
    if cfg.arch == Arch::Gemma4
        && cfg.n_kv_shared > 0
        && name
            .strip_prefix("blk.")
            .and_then(|rest| rest.split_once('.'))
            .is_some_and(|(layer, base)| {
                layer
                    .parse::<usize>()
                    .ok()
                    .is_some_and(|l| l >= cfg.kv_shared_from())
                    && matches!(
                        base,
                        "attn_k.weight" | "attn_v.weight" | "attn_k_norm.weight"
                    )
            })
    {
        return true;
    }
    // The multi-token-prediction blocks of `qwen4exp` (`blk.<n>` past the
    // model's own layers, `nextn.*` among them): a drafting head for
    // speculative decoding. llama.cpp leaves them out of generation too.
    let mtp = cfg.qwen4.as_ref().map_or(0, |q| q.n_mtp_layers);
    cfg.arch == Arch::Qwen4Exp
        && name
            .strip_prefix("blk.")
            .and_then(|rest| rest.split_once('.'))
            .and_then(|(layer, _)| layer.parse::<usize>().ok())
            .is_some_and(|l| l >= cfg.n_layer && l < cfg.n_layer + mtp)
}

/// `Ok` if the GPU can compute with every tensor `on_gpu` says will be on
/// one, else why not. `on_gpu` is asked by tensor name, `output.weight` also
/// for a tied model's output head (which is the embedding matrix). Only for
/// models [`support`] accepts.
pub fn gpu_support(shards: &[Shard], on_gpu: impl Fn(&str) -> bool) -> Result<(), String> {
    let header = &shards.first().ok_or("the model has no files")?.gguf;
    let cfg = Config::from_gguf(header)?;
    let tied = !shards
        .iter()
        .any(|s| s.gguf.tensor("output.weight").is_some());
    for t in shards.iter().flat_map(|s| &s.gguf.tensors) {
        // the embeddings are read on the host; as a tied head they are not
        let name = match t.name.as_str() {
            "token_embd.weight" if tied => "output.weight",
            "token_embd.weight" => continue,
            name => name,
        };
        // norms, routers and tables are read into f32
        let expert = name.ends_with("_exps.weight");
        if !matches!(role(&cfg, &t.name), Some(Role::Matrix)) || !on_gpu(name) {
            continue;
        }
        let ok = match load_type(&t.name, t.ty) {
            Some(LoadType::Candle(d)) if expert => gpu_expert_type(d),
            Some(LoadType::Candle(d)) => cuda_matrix_type(d),
            // loaded as F16
            Some(LoadType::Iq4Nl) => true,
            None => false,
        };
        if !ok {
            return Err(format!(
                "the tensor type {} isn't supported {} a GPU (tensor {:?})",
                t.ty.to_string().to_uppercase(),
                if expert { "for experts on" } else { "on" },
                t.name
            ));
        }
    }
    Ok(())
}
