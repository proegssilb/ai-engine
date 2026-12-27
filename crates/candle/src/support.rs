//! Whether this engine can run a model, asked of its files' headers before
//! anything is loaded.

use crate::accounting::{required_tensors, role};
use crate::config::Config;
use crate::weights::{LoadType, gpu_expert_type, load_type, refused_tensor, tensor_index};
use aie_gguf::{Shard, TensorInfo};
use aie_tokenizer::Tokenizer;

/// Where the routed experts of a mixture-of-experts model are going to be
/// computed: a GPU takes fewer tensor types than the CPU does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertsOn {
    /// All of them on the CPU.
    Cpu,
    /// Any of them on a GPU.
    Gpu,
}

/// `Ok` if the model in `shards` (all of its files, as
/// [`aie_gguf::open_shards`] gives them) can be loaded, else why not, in a
/// sentence for the user.
///
/// Reads no tensor data. It asks what [`Model::load`](crate::Model::load)
/// asks of the headers, with the same code where there is some: the config,
/// the tokenizer (built and thrown away), the tensors the loader refuses,
/// their types and that none is missing. **Not** checked: tensor shapes, and
/// what depends on the placement or the devices.
pub fn support(shards: &[Shard], experts: ExpertsOn) -> Result<(), String> {
    let header = &shards.first().ok_or("the model has no files")?.gguf;
    let cfg = Config::from_gguf(header)?;
    let index = tensor_index(shards)?;
    let embeds = aie_gguf::embeds(header);
    for t in shards.iter().flat_map(|s| &s.gguf.tensors) {
        if let Some(why) = refused_tensor(&cfg, embeds, &t.name) {
            return Err(why);
        }
    }
    let find = |name: &str| -> Option<&TensorInfo> { shards[*index.get(name)?].gguf.tensor(name) };
    // the tensors the loader reads; it never looks at the type of another
    let mut required = Vec::new();
    for name in required_tensors(&cfg) {
        if find(&name).is_none() {
            return Err(format!("the file has no tensor {name:?}"));
        }
        required.push(name);
    }
    let optional = ["output.weight", "rope_freqs.weight"]
        .map(String::from)
        .into_iter()
        .filter(|n| role(&cfg, n).is_some())
        .collect::<Vec<_>>();
    for t in required.iter().chain(&optional).filter_map(|n| find(n)) {
        let ty = || t.ty.to_string().to_uppercase();
        let Some(loaded) = load_type(&t.name, t.ty) else {
            return Err(format!(
                "the tensor type {} isn't supported (tensor {:?})",
                ty(),
                t.name
            ));
        };
        if experts == ExpertsOn::Gpu
            && t.name.ends_with("_exps.weight")
            && matches!(loaded, LoadType::Candle(d) if !gpu_expert_type(d))
        {
            return Err(format!(
                "the tensor type {} isn't supported for experts on a GPU (tensor {:?})",
                ty(),
                t.name
            ));
        }
    }
    let tokenizer = Tokenizer::from_gguf(header).map_err(|e| e.0)?;
    // the matrix's dimensions are listed innermost first: (width, rows)
    let rows = find("token_embd.weight")
        .and_then(|t| t.dims.get(1).copied())
        .ok_or("token_embd.weight isn't a matrix")?;
    crate::check_vocab(tokenizer.n_vocab(), rows as usize)
}
