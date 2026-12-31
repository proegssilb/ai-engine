//! The model's weights and the forward pass.

use crate::MoeMode;
use crate::accounting::{self, Allocated};
use crate::blocks::attention::{Attention, Qkv, fused_qkv_enabled};
use crate::blocks::delta_net::DeltaNet;
use crate::blocks::dense_ffn::DenseFfn;
use crate::blocks::gemma4_moe::Gemma4Moe;
use crate::blocks::hyper::{HyperHead, HyperMix, Inject};
use crate::blocks::moe::{FusedMoeFfn, MoeFfn, MoePlusShared};
use crate::blocks::moe_shared::MoeShared;
use crate::blocks::per_layer_embd;
use crate::blocks::ple::{IQ4_NL_BYTES, IQ4_NL_VALUES, Ple, PleTable, RowType, dequantize_iq4_nl};
use crate::blocks::probe::StateProbe;
use crate::blocks::qsa::{self, Indexer, Qsa};
use crate::blocks::step::{
    DecodeGroup, DecodeKeys, DecodeTables, Phase, SeqTables, Span, StepCx, StepTiming, Tables,
};
use crate::blocks::{Block, Layer, Residual, RmsNorm, StateNeed, Sublayer};
use crate::cache::CacheStats;
use crate::config::{Arch, Config};
use crate::fused::FusedMoe;
use crate::kv::{BLOCK_SIZE, BlockPool, SeqKv, Slide, window_start};
use crate::moe::{ChunkedMat, DiskCache, GpuStack, Moe, StackSource, split_experts};
use crate::nudge;
use crate::ops;
use crate::owned_steps;
use crate::placement::{Devices, Place, Placement};
use crate::reader::{AdvisedFile, ReaderPool, Threaded};
use crate::recurrent::{StateBuf, StateLayout};
use crate::usage::Usage;
use aie_gguf::{GgmlType, Shard, TensorInfo};
use candle_core::quantized::{GgmlDType, QMatMul, QTensor, ggml_file::qtensor_from_ggml};
use candle_core::{DType, Device, Error, Result, Tensor, bail};
use candle_nn::Linear;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering, Ordering::SeqCst};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::{Duration, Instant};

#[cfg(feature = "cuda")]
#[path = "owned.rs"]
mod owned;
#[cfg(feature = "cuda")]
pub use owned::{
    owned_decode_steps, owned_graph_memory, owned_graph_replays, set_owned_decode, set_owned_graphs,
};

/// Reads tensors from the model's files, by name, onto the place the
/// placement gives them, and counts what it allocates.
///
/// A model may be split over several files; each has its own tensor table
/// and data offset (in its `aie_gguf` header), and `index` says which file a
/// tensor is in. candle's own GGUF reader is not used: it refuses a whole
/// file over one tensor of a type it lacks, such as IQ4_NL.
struct Loader<'a> {
    /// The files of `shards`, opened, in the same order.
    files: Vec<Arc<File>>,
    shards: &'a [Shard],
    /// Tensor name -> index of the file that has it.
    index: HashMap<&'a str, usize>,
    placement: &'a Placement,
    devices: &'a Devices,
    /// What has been loaded so far, by place.
    alloc: Allocated,
    /// How streamed experts are read; `None` = plain reads on the caller.
    disk: Option<DiskReads>,
}

/// How the experts on disk are read (see `reader.rs`).
struct DiskReads {
    pool: Arc<ReaderPool>,
    drop_page_cache: bool,
}

/// The disk side of [`Weights::load`].
#[derive(Clone, Copy, Debug)]
pub struct DiskOptions {
    /// RAM for the hot-expert cache, in bytes.
    pub ram_cache_bytes: u64,
    /// `posix_fadvise(DONTNEED)` on each range read.
    pub drop_page_cache: bool,
    /// Reader threads.
    pub reader_threads: usize,
}

/// The expert usage counts of [`Weights::load`].
#[derive(Clone, Copy, Debug)]
pub struct UsageOptions<'a> {
    /// Steps per halving (0 = never).
    pub halflife: u64,
    /// Counts to start from.
    pub seed: Option<&'a [Vec<f32>]>,
}

/// `moe`, counting its picks when the model keeps counts.
fn counted(moe: Moe, il: usize, usage: &Option<Arc<Usage>>) -> Moe {
    match usage {
        Some(u) => moe.with_usage(il, u.clone()),
        None => moe,
    }
}

/// A tensor's dimensions as candle lists them: rows first (a GGUF table
/// lists the innermost first).
fn dims_of(info: &TensorInfo) -> Vec<usize> {
    info.dims.iter().rev().map(|&d| d as usize).collect()
}

/// How the loader reads a tensor's type.
#[derive(Clone, Copy, Debug)]
pub(crate) enum LoadType {
    Candle(GgmlDType),
    /// candle lacks it: decoded here, and only for the tables whose rows are
    /// read.
    Iq4Nl,
}

/// The one table of the tensor types the loader takes, for the tensor `name`
/// of type `ty`; `None` if it can't load it. [`support`](crate::support())
/// asks this too.
pub(crate) fn load_type(name: &str, ty: GgmlType) -> Option<LoadType> {
    Some(LoadType::Candle(match ty.0 {
        0 => GgmlDType::F32,
        1 => GgmlDType::F16,
        2 => GgmlDType::Q4_0,
        3 => GgmlDType::Q4_1,
        6 => GgmlDType::Q5_0,
        7 => GgmlDType::Q5_1,
        8 => GgmlDType::Q8_0,
        9 => GgmlDType::Q8_1,
        10 => GgmlDType::Q2K,
        11 => GgmlDType::Q3K,
        12 => GgmlDType::Q4K,
        13 => GgmlDType::Q5K,
        14 => GgmlDType::Q6K,
        15 => GgmlDType::Q8K,
        30 => GgmlDType::BF16,
        _ if ty == GgmlType::IQ4_NL
            && matches!(name, "token_embd.weight" | "per_layer_token_embd.weight") =>
        {
            return Some(LoadType::Iq4Nl);
        }
        _ => return None,
    }))
}

/// Whether candle's CUDA code multiplies by a matrix of this type: the
/// float types (as plain tensors), and the quantized types its
/// `quantized/cuda.rs` has a `mul_mat` kernel for, which leaves out Q8_1 and
/// Q8K.
pub(crate) fn cuda_matrix_type(dtype: GgmlDType) -> bool {
    !matches!(dtype, GgmlDType::Q8_1 | GgmlDType::Q8K)
}

/// Whether experts of this type run on a GPU: candle's `moe_gemm_gguf`, which
/// takes what our kernels don't, reads these only.
pub(crate) fn gpu_expert_type(dtype: GgmlDType) -> bool {
    matches!(
        dtype,
        GgmlDType::Q8_0
            | GgmlDType::Q2K
            | GgmlDType::Q3K
            | GgmlDType::Q4K
            | GgmlDType::Q5K
            | GgmlDType::Q6K
    )
}

/// candle's name for the type of `info`, if it has one. IQ4_NL is handled
/// apart, and only for the embeddings and the n-gram table.
fn candle_type(info: &TensorInfo) -> Result<GgmlDType> {
    match load_type(&info.name, info.ty) {
        Some(LoadType::Candle(d)) => Ok(d),
        _ => bail!(
            "tensor {:?} is {}: this engine cannot run that type here (IQ4_NL is \
             supported for token_embd.weight and per_layer_token_embd.weight only)",
            info.name,
            info.ty
        ),
    }
}

/// Why the loader refuses a model that has the tensor `name`, if it does:
/// things this engine would silently get wrong. `embeds` is
/// [`aie_gguf::embeds`].
pub(crate) fn refused_tensor(cfg: &Config, embeds: bool, name: &str) -> Option<String> {
    let why = if name.ends_with("ffn_exp_probs_b.bias") {
        "the router's bias (flint's `ffn_exp_probs_b.bias`) isn't supported"
    } else if name.starts_with("rope_factors_") {
        "LongRoPE isn't supported"
    // (qwen4exp has a bias of its own, `ssm_dt.bias`, and a merged
    // `attn_qkv_gate`: only those are let through)
    } else if (name.ends_with(".bias") || name.contains("attn_qkv") || name.contains("ffn_gate_up"))
        && !(cfg.arch == Arch::Qwen4Exp && qwen4_reads_fused(name))
    {
        "biases and fused weights aren't supported"
    // llama.cpp multiplies the n-gram embeddings by it
    } else if cfg.arch == Arch::Qwen4Exp && name == "per_layer_token_embd.scale" {
        "a scaled n-gram table isn't supported"
    // llama.cpp applies these to the pooled embedding
    } else if embeds && matches!(name, "dense_2.weight" | "dense_3.weight") {
        "dense layers after pooling aren't supported"
    } else {
        return None;
    };
    Some(format!("tensor {name:?}: {why}"))
}

/// Tensor name -> index of the file that has it.
pub(crate) fn tensor_index(shards: &[Shard]) -> std::result::Result<HashMap<&str, usize>, String> {
    let mut index = HashMap::new();
    for (i, shard) in shards.iter().enumerate() {
        // aie-gguf checks names within one file; the same tensor in two
        // files would silently load from whichever came last.
        for t in &shard.gguf.tensors {
            if let Some(j) = index.insert(t.name.as_str(), i) {
                return Err(format!(
                    "tensor {:?} is in both {} and {}",
                    t.name,
                    shards[j].path.display(),
                    shard.path.display()
                ));
            }
        }
    }
    Ok(index)
}

/// The layer in `blk.<n>.…` (0 for any other name).
fn layer_of(name: &str) -> usize {
    name.strip_prefix("blk.")
        .and_then(|r| r.split('.').next())
        .and_then(|l| l.parse().ok())
        .unwrap_or(0)
}

/// The bytes of one expert and of a whole stack `(experts, rows, cols)` of
/// `dtype`. A row must be whole blocks (else expert `e` is no byte range),
/// and nothing may overflow: the read path must not be able to panic.
fn stack_sizes(
    dtype: candle_core::quantized::GgmlDType,
    [n_expert, rows, cols]: [usize; 3],
) -> std::result::Result<(usize, usize), String> {
    let block = dtype.block_size();
    if block == 0 || cols % block != 0 {
        return Err(format!(
            "{cols} columns is not a multiple of the {dtype:?} block size ({block})"
        ));
    }
    let expert = rows
        .checked_mul(cols / block)
        .and_then(|b| b.checked_mul(dtype.type_size()))
        .ok_or("the size of an expert overflows")?;
    let stack = n_expert
        .checked_mul(expert)
        .ok_or("the size of the stack overflows")?;
    Ok((expert, stack))
}

impl<'a> Loader<'a> {
    fn open(shards: &'a [Shard], placement: &'a Placement, devices: &'a Devices) -> Result<Self> {
        let index = tensor_index(shards).map_err(Error::msg)?;
        let mut files = Vec::with_capacity(shards.len());
        for shard in shards {
            let file = File::open(&shard.path)
                .map_err(|e| Error::msg(format!("{}: {e}", shard.path.display())))?;
            files.push(Arc::new(file));
        }
        Ok(Loader {
            files,
            shards,
            index,
            placement,
            devices,
            alloc: Allocated::default(),
            disk: None,
        })
    }

    fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    fn info(&self, name: &str) -> Option<&'a TensorInfo> {
        let i = *self.index.get(name)?;
        self.shards[i].gguf.tensor(name)
    }

    /// The file that has `name`, and its entry in that file's table.
    fn entry(&self, name: &str) -> Result<(usize, &'a TensorInfo)> {
        let Some(&i) = self.index.get(name) else {
            bail!("the file has no tensor {name:?}");
        };
        let shards = self.shards;
        let Some(info) = shards[i].gguf.tensor(name) else {
            bail!("{}: no tensor {name:?}", shards[i].path.display());
        };
        Ok((i, info))
    }

    /// Where the bytes of `info`, a tensor of file `i`, are: offset and size,
    /// checked against the length of the file as it is now.
    fn byte_range(&self, i: usize, info: &TensorInfo) -> Result<(u64, u64)> {
        let path = self.shards[i].path.display();
        let name = &info.name;
        let offset = self.shards[i].gguf.file_offset(info);
        let end = offset.checked_add(info.size).ok_or_else(|| {
            Error::msg(format!("{path}: tensor {name:?} is too large to address"))
        })?;
        let file_len = self.files[i]
            .metadata()
            .map_err(|e| Error::msg(format!("{path}: {e}")))?
            .len();
        if end > file_len {
            bail!(
                "{path}: tensor {name:?} ends at byte {end}, past the end of the file ({file_len} bytes)"
            );
        }
        Ok((offset, info.size))
    }

    /// The bytes of `info`, a tensor of file `i`, as stored.
    fn read_bytes(&self, i: usize, info: &TensorInfo) -> Result<Vec<u8>> {
        let (offset, size) = self.byte_range(i, info)?;
        let mut bytes = vec![0u8; size as usize];
        std::os::unix::fs::FileExt::read_exact_at(&*self.files[i], &mut bytes, offset).map_err(
            |e| {
                Error::msg(format!(
                    "{}: {}: {e}",
                    self.shards[i].path.display(),
                    info.name
                ))
            },
        )?;
        Ok(bytes)
    }

    /// The tensor as stored (quantized or not), on `place`. Counts nothing:
    /// the caller knows what it keeps of it. A type candle lacks is refused.
    fn read_at(&mut self, name: &str, place: Place) -> Result<QTensor> {
        let (i, info) = self.entry(name)?;
        let dtype = candle_type(info)?;
        let device = self.devices.get(place)?;
        let bytes = self.read_bytes(i, info)?;
        qtensor_from_ggml(dtype, &bytes, dims_of(info), &device)
    }

    /// The embedding matrix `name` on `place`, as stored, except that IQ4_NL
    /// (which candle lacks, and which only rows are ever read from here) is
    /// decoded to F16 now. Counts nothing.
    fn embeddings(&mut self, name: &str, place: Place) -> Result<QTensor> {
        let (i, info) = self.entry(name)?;
        if !matches!(load_type(name, info.ty), Some(LoadType::Iq4Nl)) {
            return self.read_at(name, place);
        }
        let device = self.devices.get(place)?;
        let f16 = {
            let bytes = self.read_bytes(i, info)?;
            // block by block, so that the f32 values are never all in memory
            let mut f16 = Vec::with_capacity(bytes.len() / IQ4_NL_BYTES * IQ4_NL_VALUES * 2);
            let mut block = Vec::with_capacity(IQ4_NL_VALUES);
            for b in bytes.as_chunks::<IQ4_NL_BYTES>().0 {
                block.clear();
                dequantize_iq4_nl(b, &mut block)?;
                for &v in &block {
                    f16.extend(half::f16::from_f32(v).to_le_bytes());
                }
            }
            f16
        };
        qtensor_from_ggml(GgmlDType::F16, &f16, dims_of(info), &device)
    }

    /// An experts stack `(experts, rows, cols)` that stays in its file: where
    /// its bytes are, counted as disk. Nothing is read.
    fn experts_on_disk(&mut self, name: &str, dims: [usize; 3]) -> Result<StackSource> {
        let (stack, stack_bytes) = self.stack_source(name, dims)?;
        let layer = layer_of(name);
        self.alloc.add_disk(layer, stack_bytes as u64, dims[0]);
        Ok(self.streaming(stack, name))
    }

    /// An experts stack with only the experts in `cold` left in the file and
    /// the ones in `gpu` kept for a GPU (see [`experts_gpu`](Self::experts_gpu)):
    /// the others are read now, into memory on the CPU. Counts each expert
    /// where it lives, except the GPU ones (the sum with those is the
    /// stack's size). Returns the stack's source, for reading the cold ones
    /// later, and the resident experts' matrices (`None` for a cold or GPU
    /// expert).
    fn experts_split(
        &mut self,
        name: &str,
        dims: [usize; 3],
        cold: &BTreeSet<usize>,
        gpu: &BTreeMap<usize, Place>,
    ) -> Result<(StackSource, Vec<Option<ChunkedMat>>)> {
        let [n_expert, ..] = dims;
        if let Some(e) = cold.iter().find(|e| **e >= n_expert) {
            bail!("{name:?} has {n_expert} experts, but expert {e} is placed on disk");
        }
        let (stack, stack_bytes) = self.stack_source(name, dims)?;
        let per_expert = stack.expert_bytes();
        let layer = layer_of(name);
        let resident = (0..n_expert)
            .map(|e| {
                if cold.contains(&e) || gpu.contains_key(&e) {
                    return Ok(None);
                }
                // a plain read (the stack's source is the file itself), kept
                stack.read_expert(e).map(Some).map_err(Error::msg)
            })
            .collect::<Result<Vec<_>>>()?;
        debug_assert_eq!(per_expert * n_expert as u64, stack_bytes as u64);
        let n_cold = cold.len() as u64;
        let n_gpu = gpu.len() as u64;
        self.alloc
            .add_weights(Place::Cpu, per_expert * (n_expert as u64 - n_cold - n_gpu));
        self.alloc.add_cold(layer, per_expert, cold.len());
        Ok((self.streaming(stack, name), resident))
    }

    /// The experts in `gpu` of the stack `name`, copied into one compact
    /// stack `(slots, rows, cols)` per device, in expert order: `(ids, stack)`
    /// for each place. Counts their bytes on that place.
    fn experts_gpu(
        &mut self,
        name: &str,
        dims: [usize; 3],
        gpu: &BTreeMap<usize, Place>,
    ) -> Result<BTreeMap<Place, (Vec<usize>, QTensor)>> {
        let [n_expert, rows, cols] = dims;
        if let Some(e) = gpu.keys().find(|e| **e >= n_expert) {
            bail!("{name:?} has {n_expert} experts, but expert {e} is placed on a GPU");
        }
        let (stack, _) = self.stack_source(name, dims)?;
        let mut by_place: BTreeMap<Place, Vec<usize>> = BTreeMap::new();
        for (&e, &p) in gpu {
            by_place.entry(p).or_default().push(e);
        }
        let mut out = BTreeMap::new();
        for (place, ids) in by_place {
            let device = self.devices.get(place)?;
            // the fused kernel reads these block types only
            if device.is_cuda() && !gpu_expert_type(stack.dtype) {
                bail!(
                    "{name:?} is {:?}: experts on a GPU need Q8_0 or a K-quant",
                    stack.dtype
                );
            }
            let mut bytes = Vec::with_capacity(ids.len() * stack.expert_bytes() as usize);
            for &e in &ids {
                bytes.extend(stack.read_expert_bytes(e).map_err(Error::msg)?);
            }
            let q = qtensor_from_ggml(stack.dtype, &bytes, vec![ids.len(), rows, cols], &device)?;
            self.alloc
                .add_weights(place, q.storage_size_in_bytes() as u64);
            out.insert(place, (ids, q));
        }
        Ok(out)
    }

    /// Where the experts of the stack `name` are in its file, checked
    /// against the file's table and length. Nothing is read or counted. The
    /// source reads the file plainly; see [`streaming`](Self::streaming).
    fn stack_source(&mut self, name: &str, dims: [usize; 3]) -> Result<(StackSource, usize)> {
        let (i, info) = self.entry(name)?;
        let path = self.shards[i].path.display();
        if dims_of(info) != dims {
            bail!("tensor {name:?} is {:?}, expected {dims:?}", dims_of(info));
        }
        let dtype = candle_type(info)?;
        let [n_expert, rows, cols] = dims;
        let (_, stack_bytes) =
            stack_sizes(dtype, dims).map_err(|e| Error::msg(format!("{path}: {name:?}: {e}")))?;
        let (offset, _) = self.byte_range(i, info)?;
        let source = StackSource {
            source: self.files[i].clone(),
            label: format!("{path}: {name}"),
            offset,
            dtype,
            n_expert,
            rows,
            cols,
        };
        Ok((source, stack_bytes))
    }

    /// `stack` with reads for streaming: on the reader threads, with the
    /// page cache advised away, when the model has such options.
    fn streaming(&self, mut stack: StackSource, name: &str) -> StackSource {
        let file = self.index.get(name).map(|i| self.files[*i].clone());
        if let (Some(d), Some(file)) = (&self.disk, file) {
            stack.source = Arc::new(Threaded {
                inner: Arc::new(AdvisedFile {
                    file,
                    drop_cache: d.drop_page_cache,
                }),
                pool: d.pool.clone(),
            });
        }
        stack
    }

    /// Like [`read_at`](Self::read_at), on the tensor's own place, and
    /// checked to have the shape `dims` (as candle lists them: rows first).
    fn checked(&mut self, name: &str, dims: &[usize]) -> Result<(QTensor, Place)> {
        let place = self.placement.of(name);
        let t = self.read_at(name, place)?;
        if t.shape().dims() != dims {
            bail!(
                "tensor {name:?} is {:?}, expected {dims:?}",
                t.shape().dims()
            );
        }
        Ok((t, place))
    }

    /// The query, key and value matrices of layer `il`: stacked into one when
    /// the three have the same type and place, and the switch allows it.
    /// `v_may_lack`: without an `attn_v` the values are the keys' projection.
    fn qkv(
        &mut self,
        il: usize,
        q_dim: usize,
        kv_dim: usize,
        n_embd: usize,
        v_may_lack: bool,
    ) -> Result<Qkv> {
        let names = ["attn_q", "attn_k", "attn_v"].map(|s| format!("blk.{il}.{s}.weight"));
        let place = self.placement.of(&names[0]);
        if v_may_lack && !self.has(&names[2]) {
            return Ok(Qkv::Split {
                wq: self.matmul(&names[0], q_dim, n_embd)?,
                wk: Some(self.matmul(&names[1], kv_dim, n_embd)?),
                wv: None,
            });
        }
        let same_place = names.iter().all(|n| self.placement.of(n) == place);
        let same_type = names
            .iter()
            .all(|n| self.info(n).map(|i| i.ty) == self.info(&names[0]).map(|i| i.ty));
        if !(fused_qkv_enabled() && same_place && same_type) {
            return Ok(Qkv::Split {
                wq: self.matmul(&names[0], q_dim, n_embd)?,
                wk: Some(self.matmul(&names[1], kv_dim, n_embd)?),
                wv: Some(self.matmul(&names[2], kv_dim, n_embd)?),
            });
        }
        // rows of a quantized matrix are whole blocks, so stacking the
        // matrices is stacking their bytes
        let mut bytes = Vec::new();
        let mut dtype = None;
        for (n, rows) in names.iter().zip([q_dim, kv_dim, kv_dim]) {
            let t = self.checked_on(n, &[rows, n_embd], Place::Cpu)?;
            dtype = Some(t.dtype());
            bytes.extend_from_slice(&t.data()?);
        }
        let device = self.devices.get(place)?;
        let dtype = dtype.expect("three matrices");
        let all = qtensor_from_ggml(dtype, &bytes, vec![q_dim + 2 * kv_dim, n_embd], &device)?;
        self.alloc
            .add_weights(place, all.storage_size_in_bytes() as u64);
        Ok(Qkv::Fused {
            w: QMatMul::from_arc(Arc::new(all))?,
            q_dim,
            kv_dim,
        })
    }

    /// Like [`checked`](Self::checked), read on `place`.
    fn checked_on(&mut self, name: &str, dims: &[usize], place: Place) -> Result<QTensor> {
        let t = self.read_at(name, place)?;
        if t.shape().dims() != dims {
            bail!(
                "tensor {name:?} is {:?}, expected {dims:?}",
                t.shape().dims()
            );
        }
        Ok(t)
    }

    /// A weight matrix, checked to be `(rows, cols)` = (outputs, inputs).
    fn matmul(&mut self, name: &str, rows: usize, cols: usize) -> Result<QMatMul> {
        let (t, place) = self.checked(name, &[rows, cols])?;
        self.alloc
            .add_weights(place, t.storage_size_in_bytes() as u64);
        QMatMul::from_arc(Arc::new(t))
    }

    /// One stacked experts tensor `(experts, rows, cols)` as stored, on its
    /// own place and counted there.
    fn experts(&mut self, name: &str, dims: [usize; 3]) -> Result<(QTensor, Place)> {
        let (t, place) = self.checked(name, &dims)?;
        self.alloc
            .add_weights(place, t.storage_size_in_bytes() as u64);
        Ok((t, place))
    }

    /// A float tensor (norm weights, the router) as f32.
    fn f32(&mut self, name: &str, dims: &[usize]) -> Result<Tensor> {
        let (t, place) = self.checked(name, dims)?;
        self.f32_of(t, place)
    }

    fn f32_of(&mut self, t: QTensor, place: Place) -> Result<Tensor> {
        let f = t
            .dequantize(&self.devices.get(place)?)?
            .to_dtype(DType::F32)?;
        self.alloc.add_weights(place, 4 * f.elem_count() as u64);
        Ok(f)
    }

    /// A float tensor with `n` elements in all, whatever its shape (the file
    /// may store a per-stream gamma as `(streams, n_embd)` or flat: llama.cpp
    /// reshapes it), as a flat f32 tensor of `n` values in file order.
    fn f32_flat(&mut self, name: &str, n: usize) -> Result<Tensor> {
        let place = self.placement.of(name);
        let t = self.read_at(name, place)?;
        if t.shape().elem_count() != n {
            bail!(
                "tensor {name:?} is {:?}, expected {n} values",
                t.shape().dims()
            );
        }
        self.f32_of(t, place)?.flatten_all()
    }

    /// A lookup table `(n_rows, width)` that stays in its file: where its
    /// bytes are, counted in [`Allocated::table_disk`]. Nothing is read, and
    /// the place the placement gives the tensor does not matter: it is never
    /// on a device.
    fn table_on_disk(&mut self, name: &str, min_rows: u64) -> Result<PleTable> {
        let (i, info) = self.entry(name)?;
        let path = self.shards[i].path.display();
        let &[n_rows, width] = &dims_of(info)[..] else {
            bail!(
                "{path}: tensor {name:?} is {:?}, not a table",
                dims_of(info)
            );
        };
        if (n_rows as u64) < min_rows {
            bail!("{path}: tensor {name:?} has {n_rows} rows, its heads address {min_rows}");
        }
        let dtype = match load_type(name, info.ty) {
            Some(LoadType::Iq4Nl) => RowType::Iq4Nl,
            _ => RowType::Candle(candle_type(info)?),
        };
        let (offset, bytes) = self.byte_range(i, info)?;
        let label = format!("{path}: {name}");
        let file = self.files[i].clone();
        self.alloc.add_table_disk(bytes);
        Ok(PleTable {
            file,
            label,
            offset,
            dtype,
            n_rows,
            width,
        })
    }

    /// The `Vec<f32>` of `rope_freqs.weight`: host memory, whatever the
    /// placement says about the tensor.
    fn host_f32(&mut self, name: &str, dims: &[usize]) -> Result<Vec<f32>> {
        let t = self.read_at(name, Place::Cpu)?;
        if t.shape().dims() != dims {
            bail!(
                "tensor {name:?} is {:?}, expected {dims:?}",
                t.shape().dims()
            );
        }
        let v = self.f32_of(t, Place::Cpu)?.to_vec1::<f32>()?;
        Ok(v)
    }
}

/// What layer `il` of a model with this config keeps between steps, as the
/// blocks [`load_layer`] makes for it declare ([`Block::state`]), without
/// loading anything, in the order of the layer's blocks. [`accounting::predict`]
/// counts from this (the one source of truth: there is no other special case
/// for a kind of layer), and the loader checks (in debug builds, and a test)
/// that the real blocks say the same.
///
/// - Most models: attention keeps keys and values, the feed-forward nothing.
/// - `qwen4exp`: a PLE layer's PLE block (recurrent), then the token mixer:
///   DeltaNet (recurrent) or sparse attention (keys and values, plus the
///   indexer's raw keys as an aux row of `indexer.head_dim` values a token).
pub(crate) fn declared_state(c: &Config, il: usize) -> Vec<StateNeed> {
    let Some(q) = c.qwen4.as_ref() else {
        // Gemma 4 E-series: a layer that shares another's keys and values
        // keeps nothing of its own
        if c.kv_source_of(il).is_some() {
            return Vec::new();
        }
        return vec![StateNeed::Kv {
            n_kv_head: c.n_head_kv_of(il),
            head_dim: c.head_dim_of(il),
            aux_width: 0,
        }];
    };
    let mut needs = Vec::new();
    if let (true, Some(p)) = (q.is_ple(il), q.ple.as_ref()) {
        needs.push(StateNeed::Recurrent {
            buffers: Ple::state_buffers(p, q.hc_streams * c.n_embd),
        });
    }
    needs.push(if q.recurrent[il] {
        StateNeed::Recurrent {
            buffers: DeltaNet::state_buffers(&q.ssm),
        }
    } else {
        StateNeed::Kv {
            n_kv_head: c.n_head_kv,
            head_dim: c.head_dim,
            aux_width: qsa::aux_width(q.indexer.head_dim, q.compress_ratios[il]),
        }
    });
    needs
}

/// The needs the blocks of `layer` declare, in order, without the `None`s.
fn layer_needs(layer: &Layer) -> Vec<StateNeed> {
    layer
        .sublayers
        .iter()
        .map(|s| s.block.state())
        .filter(|n| *n != StateNeed::None)
        .collect()
}

/// The recurrent state buffers of all the blocks of `layer`.
fn state_buffers(layer: &Layer) -> Vec<StateBuf> {
    layer
        .sublayers
        .iter()
        .flat_map(|s| match s.block.state() {
            StateNeed::Recurrent { buffers } => buffers,
            _ => Vec::new(),
        })
        .collect()
}

/// One sequence's part of a batch step: its cache, the tokens to add to it,
/// and what the caller wants of the last of them.
pub struct SeqWork<'a> {
    pub kv: &'a mut SeqKv,
    pub tokens: &'a [u32],
    pub want: Want,
}

/// What a step returns for a sequence, read after its last token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Want {
    /// Nothing: a piece of a prompt.
    Nothing,
    /// The logits of the next token.
    Logits,
    /// The hidden state after the final norm (what an embedding is); the
    /// output matrix isn't used.
    Hidden,
}

/// A loaded model: the weights, read-only and shared by every session.
///
/// Layers may run on different places. The hidden state travels with the
/// computation: it starts where the embeddings are, moves to each layer's
/// home when the next layer is somewhere else, and ends where the output
/// head is. Logits are always handed back on the host.
pub struct Weights {
    pub cfg: Config,
    /// Every place the model uses, with its device.
    devices: BTreeMap<Place, Device>,
    /// Where each layer runs (index = layer).
    homes: Vec<Place>,
    embd_place: Place,
    out_place: Place,
    tok_embd: Arc<QTensor>,
    /// `None` for `qwen4exp`, whose head mixer ([`hyper_head`](Self::hyper_head))
    /// does the job.
    output_norm: Option<Tensor>,
    /// The final hyper-connection mixer (`qwen4exp`).
    hyper_head: Option<Box<HyperHead>>,
    /// The output projection; the embedding matrix again when the file has
    /// no `output.weight` (tied embeddings).
    output: QMatMul,
    /// Llama 3's per-frequency divisors, if the file has them.
    rope_freqs: Option<Vec<f32>>,
    /// Gemma 4 E-series: the per-layer embedding table
    /// `(n_vocab, n_embd_per_layer * n_layer)`, kept on the host and read a
    /// token's row at a time, as [`embed`](Self::embed) reads the tokens'.
    per_layer_table: Option<Arc<QTensor>>,
    /// `per_layer_model_proj.weight`: the trunk's start embeddings projected
    /// to all the layers' per-layer slices at once.
    per_layer_proj: Option<QMatMul>,
    /// `per_layer_proj_norm.weight`, for the projection's last multiply.
    per_layer_norm_w: Option<Tensor>,
    layers: Vec<Layer>,
    /// How a sublayer's output joins the hidden state.
    residual: Residual,
    alloc: Allocated,
    /// How many times a tensor crossed from one place to another.
    transfers: AtomicUsize,
    /// Test hook: the seed of [`Weights::nudged_input`]; 0 is off.
    input_nudge: AtomicU64,
    /// The hot-expert cache of the experts on disk.
    expert_cache: Arc<DiskCache>,
    /// Which experts the router picked, for the cache and the profile.
    usage: Option<Arc<Usage>>,
    /// The owned GPU decode path (on unless `AIE_OWNED_DECODE=0`).
    #[cfg(feature = "cuda")]
    owned: owned::Owned,
}

/// What loading one layer needs besides the files: the model's settings and
/// the shared state of the experts.
struct LayerEnv<'a> {
    c: &'a Config,
    placement: &'a Placement,
    devices: &'a Devices,
    moe: MoeMode,
    usage: &'a Option<Arc<Usage>>,
    expert_cache: &'a Arc<DiskCache>,
    /// `qwen4exp`'s n-gram table, shared by its PLE layers.
    ple_table: &'a Option<Arc<PleTable>>,
    /// Add a [`StateProbe`] to every layer (tests of recurrent state).
    probe: bool,
}

/// The choices that depend on the model's architecture, in one place. The
/// loader asks this once per layer; nothing else (the forward pass least of
/// all) looks at `Config::arch`. Sizes, expert counts and the sliding
/// pattern are not choices: they come from the file's metadata.
struct LayerPlan {
    /// Per-head norms on the queries and keys.
    qk_norms: bool,
    /// Gemma normalizes each sublayer's output again before adding it back.
    post_norms: bool,
    /// Muse-Glimmer gates the attention output with a sigmoid projection
    /// before `o_proj`.
    attn_gate: bool,
    /// Gemma 4 normalizes the values too, without weights.
    value_norm: bool,
    /// Gemma 4: `attn_v` may be absent, and a `layer_output_scale` the file
    /// has multiplies the hidden state after the layer.
    gemma4: bool,
    /// Gemma 4 E-series: every layer carries a per-layer embedding block,
    /// and the trailing layers read an earlier layer's keys and values.
    per_layer_embd: bool,
    /// Gemma 3 scales the queries, the others the scores.
    scale_queries: bool,
    /// The feed-forward block is routed experts, run where the placement
    /// puts the layer's experts.
    moe_ffn: bool,
    /// Flint: the first this many layers are plain dense; the rest route.
    dense_lead: usize,
    /// Flint: the routed layers add an ungated shared expert, summed with
    /// the routed output in the one sublayer.
    shared_expert: bool,
    /// Flint: per-head attention-sink logits on the softmax denominator.
    sinks: bool,
}

impl LayerPlan {
    fn of(c: &Config) -> LayerPlan {
        LayerPlan {
            qk_norms: matches!(
                c.arch,
                Arch::Qwen3
                    | Arch::Qwen3Moe
                    | Arch::Gemma3
                    | Arch::Gemma4
                    | Arch::MuseGlimmer
                    | Arch::Flint
            ),
            post_norms: matches!(c.arch, Arch::Gemma3 | Arch::Gemma4 | Arch::MuseGlimmer),
            attn_gate: c.arch == Arch::MuseGlimmer,
            value_norm: c.arch == Arch::Gemma4,
            gemma4: c.arch == Arch::Gemma4,
            per_layer_embd: c.arch == Arch::Gemma4 && c.n_embd_per_layer > 0,
            scale_queries: c.arch == Arch::Gemma3,
            moe_ffn: matches!(c.arch, Arch::Qwen3Moe | Arch::Flint),
            dense_lead: c.dense_lead,
            shared_expert: c.arch == Arch::Flint,
            sinks: c.arch == Arch::Flint,
        }
    }
}

/// Layer `il` as its list of sublayers: attention, then the feed-forward
/// block.
fn load_layer(l: &mut Loader, env: &LayerEnv, il: usize) -> Result<Layer> {
    let c = env.c;
    if c.arch == Arch::Qwen4Exp {
        return load_qwen4_layer(l, env, il);
    }
    let plan = LayerPlan::of(c);
    let name = |s: &str| format!("blk.{il}.{s}");
    let (n_kv, head_dim) = (c.n_head_kv_of(il), c.head_dim_of(il));
    let q_dim = c.n_head * head_dim;
    let kv_dim = n_kv * head_dim;
    let norm = |l: &mut Loader, what: &str| -> Result<RmsNorm> {
        Ok(RmsNorm {
            weight: l.f32(&name(what), &[c.n_embd])?,
        })
    };

    // a layer that shares another's keys and values computes queries only
    let kv_source = c.kv_source_of(il);
    let attention = Attention {
        qkv: match kv_source {
            Some(_) => Qkv::Split {
                wq: l.matmul(&name("attn_q.weight"), q_dim, c.n_embd)?,
                wk: None,
                wv: None,
            },
            None => l.qkv(il, q_dim, kv_dim, c.n_embd, plan.gemma4)?,
        },
        wo: l.matmul(&name("attn_output.weight"), c.n_embd, q_dim)?,
        gate: if plan.attn_gate {
            Some(l.matmul(&name("attn_gate.weight"), c.n_embd, q_dim)?)
        } else {
            None
        },
        q_norm: if plan.qk_norms {
            Some(l.f32(&name("attn_q_norm.weight"), &[head_dim])?)
        } else {
            None
        },
        k_norm: if plan.qk_norms && kv_source.is_none() {
            Some(l.f32(&name("attn_k_norm.weight"), &[head_dim])?)
        } else {
            None
        },
        value_norm: plan.value_norm,
        n_head: c.n_head,
        n_kv_head: n_kv,
        head_dim,
        rms_eps: c.rms_eps,
        window: if c.is_sliding(il) {
            c.sliding_window
        } else {
            None
        },
        rope: c.has_rope(il),
        interleaved: c.rope_interleaved,
        scale_queries: plan.scale_queries,
        attn_scale: c.attn_scale,
        sinks: if plan.sinks {
            Some(l.f32(&name("attn_sinks.weight"), &[c.n_head])?)
        } else {
            None
        },
        kv_source,
    };
    // Flint routes past its leading dense layers; the routed layers sum a
    // shared expert onto the routed output in this one sublayer (two
    // sublayers would add the residual twice)
    let routed = plan.moe_ffn && il >= plan.dense_lead;
    // Gemma 4 routes a layer when its file carries a router; that layer sums a
    // shared dense MLP and the routed experts in this one sublayer, each with
    // its own norms, so the block carries the feed-forward norm itself
    let gemma4_moe = plan.gemma4 && c.n_expert > 0 && l.has(&name("ffn_gate_inp.weight"));
    let (ffn, ffn_place): (Box<dyn Block>, Place) = if gemma4_moe {
        (
            Box::new(gemma4_moe_block(l, env, il)?),
            env.placement.home(il),
        )
    } else if routed && plan.shared_expert {
        let ff = c.n_ff_shexp;
        let block = MoePlusShared {
            routed: moe_block(l, env, il)?,
            routed_place: env.placement.experts_place(il),
            shared: DenseFfn {
                gate: l.matmul(&name("ffn_gate_shexp.weight"), ff, c.n_embd)?,
                up: l.matmul(&name("ffn_up_shexp.weight"), ff, c.n_embd)?,
                down: l.matmul(&name("ffn_down_shexp.weight"), c.n_embd, ff)?,
                act: c.act,
            },
        };
        (Box::new(block), env.placement.home(il))
    } else if routed {
        (moe_block(l, env, il)?, env.placement.experts_place(il))
    } else {
        // the width is whatever the gate matrix says
        let gate_info = l
            .info(&name("ffn_gate.weight"))
            .ok_or_else(|| Error::msg(format!("no tensor {:?}", name("ffn_gate.weight"))))?;
        let ff = *gate_info.dims.get(1).unwrap_or(&0) as usize;
        let block = DenseFfn {
            gate: l.matmul(&name("ffn_gate.weight"), ff, c.n_embd)?,
            up: l.matmul(&name("ffn_up.weight"), ff, c.n_embd)?,
            down: l.matmul(&name("ffn_down.weight"), c.n_embd, ff)?,
            act: c.act,
        };
        (Box::new(block), env.placement.home(il))
    };
    let attn_pre = norm(l, "attn_norm.weight")?;
    // the composite block carries the shared MLP's own norm
    let ffn_pre = if gemma4_moe {
        None
    } else {
        Some(norm(l, "ffn_norm.weight")?)
    };
    let (attn_post, ffn_post) = if plan.post_norms {
        (
            Some(norm(l, "post_attention_norm.weight")?),
            Some(norm(l, "post_ffw_norm.weight")?),
        )
    } else {
        (None, None)
    };
    let home = env.placement.home(il);
    let mut sublayers = vec![
        Sublayer {
            pre_norm: Some(attn_pre),
            block: Box::new(attention),
            post_norm: attn_post,
            hyper: None,
            place: home,
        },
        Sublayer {
            pre_norm: ffn_pre,
            block: ffn,
            post_norm: ffn_post,
            hyper: None,
            place: ffn_place,
        },
    ];
    // Gemma 4 E-series: the per-layer embedding joins after the feed-forward
    // one, before the layer's output scale
    if plan.per_layer_embd {
        sublayers.push(Sublayer {
            pre_norm: None,
            block: Box::new(per_layer_embd::load(
                l.matmul(&name("inp_gate.weight"), c.n_embd_per_layer, c.n_embd)?,
                l.matmul(&name("proj.weight"), c.n_embd, c.n_embd_per_layer)?,
                l.f32(&name("post_norm.weight"), &[c.n_embd])?,
                c.act,
            )),
            post_norm: None,
            hyper: None,
            place: home,
        });
    }
    if env.probe {
        sublayers.push(Sublayer {
            pre_norm: None,
            block: Box::new(StateProbe),
            post_norm: None,
            hyper: None,
            place: home,
        });
    }
    let scale = name("layer_output_scale.weight");
    let out_scale = if plan.gemma4 && l.has(&scale) {
        Some(l.f32(&scale, &[1])?)
    } else {
        None
    };
    Ok(Layer {
        sublayers,
        out_scale,
    })
}

/// Layer `il` of a `qwen4exp` model: an optional PLE step, the token mixer
/// (DeltaNet or sparse attention, by the file's per-layer pattern) and the
/// experts, each with its hyper-connection. Every shape is the one the
/// metadata implies, checked against the file.
fn load_qwen4_layer(l: &mut Loader, env: &LayerEnv, il: usize) -> Result<Layer> {
    let c = env.c;
    let Some(q) = c.qwen4.as_ref() else {
        bail!("a qwen4exp model without its configuration");
    };
    let name = |s: &str| format!("blk.{il}.{s}");
    let n = c.n_embd;
    let wide = q.hc_streams * n;
    let (q_dim, kv_dim) = (c.n_head * c.head_dim, c.n_head_kv * c.head_dim);
    let home = env.placement.home(il);

    let hyper = |l: &mut Loader, side: &str| -> Result<HyperMix> {
        Ok(HyperMix {
            norm: l.f32_flat(&name(&format!("hc_{side}_norm.weight")), wide)?,
            down_inject: l.matmul(
                &name(&format!("hc_{side}_down_inject.weight")),
                q.hc_low_rank + q.hc_streams,
                wide,
            )?,
            up: l.matmul(&name(&format!("hc_{side}_up.weight")), wide, q.hc_low_rank)?,
            streams: q.hc_streams,
            low_rank: q.hc_low_rank,
        })
    };

    let mut sublayers = Vec::new();
    if q.is_ple(il) {
        let (Some(p), Some(table)) = (&q.ple, env.ple_table) else {
            bail!("layer {il} is a PLE layer but the model has no PLE table");
        };
        // refused here, not by the first step that runs the block
        if p.n_heads() * p.head_dim != n {
            bail!(
                "ple: {} heads of {} do not make the {n}-wide embedding the projections read",
                p.n_heads(),
                p.head_dim
            );
        }
        let ple = Ple {
            table: table.clone(),
            key: l.matmul(&name("ple_key.weight"), wide, n)?,
            value: l.matmul(&name("ple_value.weight"), n, n)?,
            conv1d: l.f32_flat(&name("ple_conv1d.weight"), wide * p.conv_kernel)?,
            norm_conv: l.f32_flat(&name("ple_norm_conv.weight"), wide)?,
            norm_key: l.f32_flat(&name("ple_norm_key.weight"), wide)?,
            norm_query: l.f32_flat(&name("ple_norm_query.weight"), wide)?,
            params: p.clone(),
        };
        sublayers.push(Sublayer {
            pre_norm: None,
            block: Box::new(ple),
            post_norm: None,
            hyper: None,
            place: home,
        });
    }

    let mixer: Box<dyn Block> = if q.recurrent[il] {
        let s = q.ssm;
        let (key_dim, value_dim) = (s.key_dim(), s.inner_size);
        Box::new(DeltaNet {
            qkv_gate: l.matmul(
                &name("attn_qkv_gate.weight"),
                2 * key_dim + 2 * value_dim,
                n,
            )?,
            conv1d: l.f32(&name("ssm_conv1d.weight"), &[s.conv_dim(), s.conv_kernel])?,
            beta_alpha: l.matmul(&name("ssm_beta_alpha.weight"), 2 * s.n_v_heads, n)?,
            a: l.f32(&name("ssm_a"), &[s.n_v_heads])?,
            dt_bias: l.f32(&name("ssm_dt.bias"), &[s.n_v_heads])?,
            norm: l.f32(&name("ssm_norm.weight"), &[s.state_size])?,
            out: l.matmul(&name("ssm_out.weight"), n, value_dim)?,
            n_k_heads: s.n_k_heads,
            n_v_heads: s.n_v_heads,
            head_dim: s.state_size,
            conv_kernel: s.conv_kernel,
            rms_eps: c.rms_eps,
        })
    } else {
        let ix = q.indexer;
        Box::new(Qsa {
            wq: l.matmul(&name("attn_q.weight"), 2 * q_dim, n)?,
            wk: l.matmul(&name("attn_k.weight"), kv_dim, n)?,
            wv: l.matmul(&name("attn_v.weight"), kv_dim, n)?,
            wo: l.matmul(&name("attn_output.weight"), n, q_dim)?,
            q_norm: l.f32(&name("attn_q_norm.weight"), &[c.head_dim])?,
            k_norm: l.f32(&name("attn_k_norm.weight"), &[c.head_dim])?,
            indexer: Indexer {
                q_proj: l.matmul(&name("indexer.q_proj.weight"), ix.n_head * ix.head_dim, n)?,
                k_proj: l.matmul(&name("indexer.k_proj.weight"), ix.head_dim, n)?,
                q_norm: l.f32(&name("indexer.q_norm.weight"), &[ix.head_dim])?,
                k_norm: l.f32(&name("indexer.k_norm.weight"), &[ix.head_dim])?,
                n_head: ix.n_head,
                head_dim: ix.head_dim,
                top_k: ix.top_k,
            },
            n_head: c.n_head,
            n_kv_head: c.n_head_kv,
            head_dim: c.head_dim,
            compress_ratio: q.compress_ratios[il],
            rope_dim: q.rope_dim,
            rope_sections: q.rope_sections,
            rope_base: c.rope_base,
            rope_scale: c.rope_scale,
            rms_eps: c.rms_eps,
            record: Default::default(),
        })
    };
    sublayers.push(Sublayer {
        pre_norm: None,
        block: mixer,
        post_norm: None,
        hyper: Some(hyper(l, "attn")?),
        place: home,
    });

    let ff = q.n_ff_shexp;
    let moe = MoeShared {
        routed: moe_block(l, env, il)?,
        routed_place: env.placement.experts_place(il),
        shared_gate: l.matmul(&name("ffn_gate_shexp.weight"), ff, n)?,
        shared_up: l.matmul(&name("ffn_up_shexp.weight"), ff, n)?,
        shared_down: l.matmul(&name("ffn_down_shexp.weight"), n, ff)?,
        shared_gate_inp: l.f32_flat(&name("ffn_gate_inp_shexp.weight"), n)?,
        act: c.act,
    };
    sublayers.push(Sublayer {
        pre_norm: None,
        block: Box::new(moe),
        post_norm: None,
        hyper: Some(hyper(l, "ffn")?),
        // The sublayer stays on the layer's home with the shared expert and
        // the hyper-connection (the planner keeps those on the home); only
        // the routed experts may be in RAM, and `MoeShared` moves the rows
        // there and back (`routed_place`).
        place: home,
    });
    Ok(Layer {
        sublayers,
        out_scale: None,
    })
}

/// The tensors the qwen4exp loader reads that the generic guard would
/// refuse (a `.bias`, a merged `attn_qkv*`): `ssm_dt.bias` and
/// `attn_qkv_gate.weight` of the trunk layers and the MTP blocks.
fn qwen4_reads_fused(name: &str) -> bool {
    let base = name
        .strip_prefix("blk.")
        .and_then(|r| r.split_once('.'))
        .map(|(_, b)| b);
    matches!(base, Some("ssm_dt.bias" | "attn_qkv_gate.weight"))
}

/// The routed-experts feed-forward block of layer `il`, laid out as the
/// placement says (fused kernel on a GPU, resident, on disk, or split).
fn moe_block(l: &mut Loader, env: &LayerEnv, il: usize) -> Result<Box<dyn Block>> {
    let LayerEnv {
        c,
        placement,
        devices,
        moe,
        usage,
        expert_cache,
        ..
    } = env;
    let moe = *moe;
    let expert_cache = *expert_cache;
    let name = |s: &str| format!("blk.{il}.{s}");
    let wrap = |m: Moe| -> Box<dyn Block> { Box::new(MoeFfn { moe: m, act: c.act }) };
    let fused = |m: FusedMoe| -> Box<dyn Block> { Box::new(FusedMoeFfn { moe: m }) };
    Ok({
        let ff = c.n_ff_exp;
        let router = l.f32(&name("ffn_gate_inp.weight"), &[c.n_expert, c.n_embd])?;
        let (gate_dims, down_dims) = ([c.n_expert, ff, c.n_embd], [c.n_expert, c.n_embd, ff]);
        if devices.get(placement.experts_place(il))?.is_cuda() {
            // The fused kernel reads the stacks as they are. All of
            // them stay in memory, so loading counted them once.
            // The kernel routes on the GPU and tells the host
            // nothing, so this layer's usage is unknown, not zero.
            if let Some(u) = &usage {
                u.mark_uncounted(il);
            }
            let (gate_experts, _) = l.experts(&name("ffn_gate_exps.weight"), gate_dims)?;
            let (up_experts, _) = l.experts(&name("ffn_up_exps.weight"), gate_dims)?;
            let (down_experts, _) = l.experts(&name("ffn_down_exps.weight"), down_dims)?;
            fused(FusedMoe {
                gate: Linear::new(router, None),
                gate_experts: Arc::new(gate_experts),
                up_experts: Arc::new(up_experts),
                down_experts: Arc::new(down_experts),
                // Qwen 3 MoE: SiLU, and the chosen experts' weights
                // are divided by their sum (llama.cpp's
                // `expert_weights_norm`)
                act: candle_nn::Activation::Silu,
                norm_topk_prob: true,
                num_experts_per_tok: c.n_expert_used,
                // the kernel's prefill path takes F16 (a V100 has no
                // BF16); it rounds its input to this itself
                dtype: DType::F16,
            })
        } else if placement.cold_experts_of(il).is_some() || placement.gpu_experts_of(il).is_some()
        {
            // Some experts resident, some in the file (phase 4c),
            // some on GPUs (phase 4e).
            if moe != MoeMode::OneJob {
                bail!("experts on disk or on a GPU need the one-job MoE mode");
            }
            let none = BTreeSet::new();
            let cold = placement.cold_experts_of(il).unwrap_or(&none);
            let none = BTreeMap::new();
            let on_gpu = placement.gpu_experts_of(il).unwrap_or(&none);
            l.alloc
                .add_weights(Place::Cpu, 4 * router.elem_count() as u64);
            let (gate, g) =
                l.experts_split(&name("ffn_gate_exps.weight"), gate_dims, cold, on_gpu)?;
            let (up, u) = l.experts_split(&name("ffn_up_exps.weight"), gate_dims, cold, on_gpu)?;
            let (down, d) =
                l.experts_split(&name("ffn_down_exps.weight"), down_dims, cold, on_gpu)?;
            let resident = g
                .into_iter()
                .zip(u)
                .zip(d)
                .map(|((g, u), d)| Some((g?, u?, d?)))
                .collect();
            let mut gpu_g = l.experts_gpu(&name("ffn_gate_exps.weight"), gate_dims, on_gpu)?;
            let mut gpu_u = l.experts_gpu(&name("ffn_up_exps.weight"), gate_dims, on_gpu)?;
            let mut gpu_d = l.experts_gpu(&name("ffn_down_exps.weight"), down_dims, on_gpu)?;
            let mut stacks = Vec::new();
            for (place, (ids, g)) in std::mem::take(&mut gpu_g) {
                let (Some((_, u)), Some((_, d))) = (gpu_u.remove(&place), gpu_d.remove(&place))
                else {
                    bail!("layer {il}: the GPU experts' stacks differ");
                };
                stacks.push(GpuStack::new(
                    devices.get(place)?,
                    c.n_expert,
                    &ids,
                    [g, u, d],
                )?);
            }
            wrap(counted(
                Moe::new_split(
                    router,
                    [gate, up, down],
                    resident,
                    c.n_expert_used,
                    il,
                    expert_cache.clone(),
                )?
                .with_gpu(stacks),
                il,
                usage,
            ))
        } else if placement.is_disk(&name("ffn_gate_exps.weight")) {
            if moe != MoeMode::OneJob {
                bail!("experts on disk need the one-job MoE mode");
            }
            // the router's host copy (see `Moe`)
            l.alloc
                .add_weights(Place::Cpu, 4 * router.elem_count() as u64);
            let gate = l.experts_on_disk(&name("ffn_gate_exps.weight"), gate_dims)?;
            let up = l.experts_on_disk(&name("ffn_up_exps.weight"), gate_dims)?;
            let down = l.experts_on_disk(&name("ffn_down_exps.weight"), down_dims)?;
            wrap(counted(
                Moe::new_streamed(
                    router,
                    gate,
                    up,
                    down,
                    c.n_expert_used,
                    il,
                    expert_cache.clone(),
                )?,
                il,
                usage,
            ))
        } else {
            // the router's host copy (see `Moe`)
            l.alloc
                .add_weights(Place::Cpu, 4 * router.elem_count() as u64);
            // The chunks hold their own copy of the weights (candle
            // builds typed blocks from raw bytes), so chunk each
            // stacked tensor straight away and drop it before reading
            // the next one. Holding a stack next to its chunks would
            // double the memory of the experts.
            let mut experts = |what: &str, dims: [usize; 3]| {
                let (stack, place) = l.experts(&name(what), dims)?;
                split_experts(stack, moe, &devices.get(place)?)
            };
            let gate = experts("ffn_gate_exps.weight", gate_dims)?;
            let up = experts("ffn_up_exps.weight", gate_dims)?;
            let down = experts("ffn_down_exps.weight", down_dims)?;
            wrap(counted(
                Moe::new(router, gate, up, down, c.n_expert_used)?,
                il,
                usage,
            ))
        }
    })
}

/// The mixture-of-experts feed-forward block of a Gemma 4 layer whose file
/// carries a router: the shared dense MLP and the routed experts, summed in
/// this one sublayer (two sublayers would add the residual twice). The experts
/// stay resident; the router reads the layer's attention output, normalized
/// and scaled by `ffn_gate_inp.scale` (see [`Moe::with_router_input`]).
fn gemma4_moe_block(l: &mut Loader, env: &LayerEnv, il: usize) -> Result<Gemma4Moe> {
    let LayerEnv {
        c,
        devices,
        moe,
        usage,
        ..
    } = env;
    let moe = *moe;
    let name = |s: &str| format!("blk.{il}.{s}");
    let norm = |l: &mut Loader, what: &str| -> Result<RmsNorm> {
        Ok(RmsNorm {
            weight: l.f32(&name(what), &[c.n_embd])?,
        })
    };
    // the router and the scale of its input
    let router = l.f32(&name("ffn_gate_inp.weight"), &[c.n_expert, c.n_embd])?;
    let router_scale = l.f32(&name("ffn_gate_inp.scale"), &[c.n_embd])?;
    // the router's host copy (see `Moe`)
    l.alloc
        .add_weights(Place::Cpu, 4 * router.elem_count() as u64);
    let ff = c.n_ff_exp;
    let (gate_dims, down_dims) = ([c.n_expert, ff, c.n_embd], [c.n_expert, c.n_embd, ff]);
    let (gate, up, down) = {
        let mut experts = |what: &str, dims: [usize; 3]| {
            let (stack, place) = l.experts(&name(what), dims)?;
            split_experts(stack, moe, &devices.get(place)?)
        };
        (
            experts("ffn_gate_exps.weight", gate_dims)?,
            experts("ffn_up_exps.weight", gate_dims)?,
            experts("ffn_down_exps.weight", down_dims)?,
        )
    };
    let moe = counted(
        Moe::new(router, gate, up, down, c.n_expert_used)?
            .with_router_input(router_scale, c.rms_eps),
        il,
        usage,
    );
    // the shared dense MLP, whose width the gate matrix states (as in a dense
    // Gemma 4 layer)
    let gate_info = l
        .info(&name("ffn_gate.weight"))
        .ok_or_else(|| Error::msg(format!("no tensor {:?}", name("ffn_gate.weight"))))?;
    let shared_ff = *gate_info.dims.get(1).unwrap_or(&0) as usize;
    let shared = DenseFfn {
        gate: l.matmul(&name("ffn_gate.weight"), shared_ff, c.n_embd)?,
        up: l.matmul(&name("ffn_up.weight"), shared_ff, c.n_embd)?,
        down: l.matmul(&name("ffn_down.weight"), c.n_embd, shared_ff)?,
        act: c.act,
    };
    Ok(Gemma4Moe {
        norm_ffn: norm(l, "ffn_norm.weight")?,
        shared,
        post_norm_1: norm(l, "post_ffw_norm_1.weight")?,
        pre_norm_2: norm(l, "pre_ffw_norm_2.weight")?,
        moe,
        post_norm_2: norm(l, "post_ffw_norm_2.weight")?,
    })
}

/// The device gate, one for the whole process. The owned path captures CUDA
/// graphs, and a capture can record, or be invalidated by, GPU work another
/// thread queues meanwhile (on the same stream, or on a stream that
/// synchronizes with it), from this model or another one in the process.
/// So every forward pass on the candle path, and every pool made, holds
/// this shared, and an owned step holds it exclusive: nothing else of ours
/// runs on a GPU while one is captured or replayed. Lock order: this gate,
/// then the owned state's mutex.
pub(crate) static GATE: RwLock<()> = RwLock::new(());

/// How many owned steps wait for [`GATE`]. The lock isn't fair: a thread that
/// gives it up and asks again at once mostly gets it before one that was
/// waiting. Long work that shares the gate (encoding a picture) looks here
/// and lets waiting steps go first, see [`let_steps_go`].
static STEPS_WAITING: AtomicUsize = AtomicUsize::new(0);
/// How many pieces of long work have let steps go and want the gate back.
/// New steps wait for them, or steps that follow each other closely would
/// keep them out for as long as replies are written.
static SHARERS_DUE: AtomicUsize = AtomicUsize::new(0);
/// How often a waiting thread looks at the counts above.
const GATE_POLL: Duration = Duration::from_micros(50);

/// Take [`GATE`] for an owned step.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn gate_for_step() -> RwLockWriteGuard<'static, ()> {
    STEPS_WAITING.fetch_add(1, SeqCst);
    while SHARERS_DUE.load(SeqCst) > 0 {
        std::thread::sleep(GATE_POLL);
    }
    let gate = GATE.write().unwrap_or_else(|e| e.into_inner());
    STEPS_WAITING.fetch_sub(1, SeqCst);
    gate
}

/// Does an owned step wait for [`GATE`]?
pub(crate) fn step_waits() -> bool {
    STEPS_WAITING.load(SeqCst) > 0
}

/// Give up a shared hold on [`GATE`] so that waiting steps can run, for at
/// most about `limit` and the step that is running then, and take it again.
pub(crate) fn let_steps_go(
    gate: RwLockReadGuard<'static, ()>,
    limit: Duration,
) -> RwLockReadGuard<'static, ()> {
    drop(gate);
    let start = Instant::now();
    // the count falls once a step has the gate; taking it back then waits for
    // the end of that step
    while step_waits() && start.elapsed() < limit {
        std::thread::sleep(GATE_POLL);
    }
    SHARERS_DUE.fetch_add(1, SeqCst);
    let gate = GATE.read().unwrap_or_else(|e| e.into_inner());
    SHARERS_DUE.fetch_sub(1, SeqCst);
    gate
}

#[cfg(test)]
mod gate_tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    /// Two threads that take steps back to back neither keep the long work
    /// out nor are kept out by it.
    #[test]
    fn steps_and_long_work_take_turns() {
        let stop = AtomicBool::new(false);
        let steps = [AtomicUsize::new(0), AtomicUsize::new(0)];
        let limit = Duration::from_millis(5);
        let took = std::thread::scope(|s| {
            for count in &steps {
                let stop = &stop;
                s.spawn(move || {
                    while !stop.load(SeqCst) {
                        let _gate = gate_for_step();
                        std::thread::sleep(Duration::from_millis(1));
                        count.fetch_add(1, SeqCst);
                    }
                });
            }
            let mut gate = GATE.read().unwrap();
            let start = Instant::now();
            for _ in 0..50 {
                std::thread::sleep(Duration::from_millis(1));
                gate = let_steps_go(gate, limit);
            }
            let took = start.elapsed();
            stop.store(true, SeqCst);
            drop(gate);
            took
        });
        // about 0.4 s
        assert!(took < Duration::from_secs(10), "{took:?}");
        let total: usize = steps.iter().map(|c| c.load(SeqCst)).sum();
        assert!(total >= 10, "{total} steps");
    }
}

impl Weights {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        shards: &[Shard],
        cfg: Config,
        placement: &Placement,
        devices: &Devices,
        moe: MoeMode,
        disk: DiskOptions,
        usage_opts: UsageOptions<'_>,
        state_probe: bool,
    ) -> Result<Weights> {
        let usage = (matches!(cfg.arch, Arch::Qwen3Moe | Arch::Flint | Arch::Gemma4)
            && cfg.n_expert > 0)
            .then(|| {
                let u = Usage::new(cfg.n_layer, cfg.n_expert, usage_opts.halflife);
                if let Some(seed) = usage_opts.seed {
                    u.seed(seed);
                }
                Arc::new(u)
            });
        let expert_cache = Arc::new(match &usage {
            Some(u) => DiskCache::with_usage(disk.ram_cache_bytes, u.clone()),
            None => DiskCache::new(disk.ram_cache_bytes),
        });
        // the config says nothing of `embeds`: the first file's keys do
        let embeds = shards.first().is_some_and(|s| aie_gguf::embeds(&s.gguf));
        for t in shards.iter().flat_map(|s| &s.gguf.tensors) {
            if let Some(why) = refused_tensor(&cfg, embeds, &t.name) {
                bail!("{why}");
            }
        }
        let c = &cfg;
        placement
            .check_with_mtp(
                shards
                    .iter()
                    .flat_map(|s| s.gguf.tensors.iter().map(|t| t.name.as_str())),
                c.n_layer,
                c.qwen4.as_ref().map_or(0, |q| q.n_mtp_layers),
            )
            .map_err(Error::msg)?;
        let homes: Vec<Place> = (0..c.n_layer).map(|il| placement.home(il)).collect();
        let embd_place = placement.of("token_embd.weight");
        // `embed` reads rows of the matrix on the host (a GPU copy would be
        // fetched whole, every token), so the embeddings stay in RAM.
        if devices.get(embd_place)?.is_cuda() {
            bail!(
                "token_embd.weight is placed on {embd_place}: the embeddings must be in RAM \
                 (a few rows are read per token)"
            );
        }
        // qwen4exp has no output norm: its head mixer is the first output tensor
        let out_name = if c.arch == Arch::Qwen4Exp {
            "output_hc_norm.weight"
        } else {
            "output_norm.weight"
        };
        let out_place = placement.of(out_name);
        // `of`, not the map: an output head the placement does not list is on
        // the default place, which may not be where the norm is
        if shards
            .iter()
            .any(|s| s.gguf.tensor("output.weight").is_some())
            && placement.of("output.weight") != out_place
        {
            bail!(
                "output.weight is placed on {} but {out_name} on {out_place}",
                placement.of("output.weight")
            );
        }
        if c.arch == Arch::Qwen4Exp {
            for n in ["output_hc_down.weight", "output_hc_up.weight"] {
                if shards.iter().any(|s| s.gguf.tensor(n).is_some()) && placement.of(n) != out_place
                {
                    bail!(
                        "{n} is placed on {} but the head on {out_place}",
                        placement.of(n)
                    );
                }
            }
        }
        let mut places: BTreeMap<Place, Device> = BTreeMap::new();
        for p in homes.iter().chain([&embd_place, &out_place, &Place::Cpu]) {
            places.insert(*p, devices.get(*p)?);
        }

        let mut l = Loader::open(shards, placement, devices)?;
        if !placement.on_disk.is_empty() || placement.cold_experts.values().any(|s| !s.is_empty()) {
            l.disk = Some(DiskReads {
                pool: ReaderPool::new(disk.reader_threads),
                drop_page_cache: disk.drop_page_cache,
            });
        }
        let tok_embd = l.embeddings("token_embd.weight", embd_place)?;
        l.alloc
            .add_weights(embd_place, tok_embd.storage_size_in_bytes() as u64);
        let tok_embd = Arc::new(tok_embd);
        let (n_vocab, width) = tok_embd.shape().dims2()?;
        if width != c.n_embd {
            bail!("token_embd.weight is {width} wide, the model {}", c.n_embd);
        }
        let (output_norm, hyper_head) = match &c.qwen4 {
            None => (Some(l.f32("output_norm.weight", &[c.n_embd])?), None),
            Some(q) => {
                let wide = q.hc_streams * c.n_embd;
                let head = HyperHead {
                    norm: l.f32_flat("output_hc_norm.weight", wide)?,
                    down: l.matmul("output_hc_down.weight", q.hc_low_rank, wide)?,
                    up: l.matmul("output_hc_up.weight", wide, q.hc_low_rank)?,
                };
                (None, Some(Box::new(head)))
            }
        };
        let output = if l.has("output.weight") {
            l.matmul("output.weight", n_vocab, c.n_embd)?
        } else {
            // tied: the embedding matrix again, read a second time when the
            // output head is on another place than the embeddings
            let matrix = if out_place == embd_place {
                tok_embd.clone()
            } else {
                Arc::new(l.embeddings("token_embd.weight", out_place)?)
            };
            let copy_bytes = matrix.storage_size_in_bytes() as u64;
            let output = QMatMul::from_arc(matrix)?;
            match &output {
                // candle turns a float matrix (IQ4_NL is F16 by now) into a
                // tensor of its own to multiply by it
                QMatMul::Tensor(t) | QMatMul::TensorF16(t) => l.alloc.add_weights(
                    out_place,
                    (t.elem_count() * t.dtype().size_in_bytes()) as u64,
                ),
                QMatMul::QTensor(_) if out_place != embd_place => {
                    l.alloc.add_weights(out_place, copy_bytes)
                }
                QMatMul::QTensor(_) => {}
            }
            output
        };
        // Gemma 4's file has the one for its full layers' proportional RoPE,
        // and can't do without it
        let needs_freqs = c.arch == Arch::Gemma4 && (0..c.n_layer).any(|il| !c.is_sliding(il));
        let has_freqs = c.arch == Arch::Llama && l.has("rope_freqs.weight");
        let rope_freqs = if needs_freqs || has_freqs {
            Some(l.host_f32("rope_freqs.weight", &[c.head_dim / 2])?)
        } else {
            None
        };

        // the n-gram table: in the file, never loaded (see `blocks::ple`)
        let ple_table = match c.qwen4.as_ref().and_then(|q| q.ple.as_ref()) {
            Some(p) => {
                let t = l.table_on_disk(
                    "per_layer_token_embd.weight",
                    p.min_rows().map_err(Error::msg)?,
                )?;
                if t.width != p.head_dim {
                    bail!(
                        "per_layer_token_embd.weight is {} wide, the file says {}",
                        t.width,
                        p.head_dim
                    );
                }
                Some(Arc::new(t))
            }
            None => None,
        };
        // Gemma 4 E-series: the per-layer embedding table and its projection.
        // The table stays on the host, read a token's row at a time (as the
        // tokens' embeddings are), and the projection runs there too: the
        // vendor forces this whole step into the host buffer.
        let (per_layer_table, per_layer_proj, per_layer_norm_w) =
            if c.arch == Arch::Gemma4 && c.n_embd_per_layer > 0 {
                let table = l.embeddings("per_layer_token_embd.weight", Place::Cpu)?;
                let (rows, width) = table.shape().dims2()?;
                if width != c.n_embd_per_layer * c.n_layer || rows != n_vocab {
                    bail!(
                        "per_layer_token_embd.weight is {rows} by {width}, the model \
                         {n_vocab} by {}",
                        c.n_embd_per_layer * c.n_layer
                    );
                }
                l.alloc
                    .add_weights(Place::Cpu, table.storage_size_in_bytes() as u64);
                let proj = l.matmul(
                    "per_layer_model_proj.weight",
                    c.n_embd_per_layer * c.n_layer,
                    c.n_embd,
                )?;
                let norm_w = l.f32("per_layer_proj_norm.weight", &[c.n_embd_per_layer])?;
                (Some(Arc::new(table)), Some(proj), Some(norm_w))
            } else {
                (None, None, None)
            };
        let env = LayerEnv {
            c,
            placement,
            devices,
            moe,
            usage: &usage,
            expert_cache: &expert_cache,
            ple_table: &ple_table,
            probe: state_probe,
        };
        let mut layers = Vec::with_capacity(c.n_layer);
        for il in 0..c.n_layer {
            layers.push(load_layer(&mut l, &env, il)?);
        }
        // the KV pool's shape of each layer: refuse blocks that need another
        for (il, layer) in layers.iter().enumerate() {
            for sub in &layer.sublayers {
                if let StateNeed::Kv {
                    n_kv_head,
                    head_dim,
                    ..
                } = sub.block.state()
                    && (n_kv_head, head_dim) != (c.n_head_kv_of(il), c.head_dim_of(il))
                {
                    bail!(
                        "layer {il}: the {} block needs a cache of {n_kv_head} heads of \
                         {head_dim}, the pool has {} of {}",
                        sub.block.kind(),
                        c.n_head_kv_of(il),
                        c.head_dim_of(il)
                    );
                }
            }
        }
        let residual = match &c.qwen4 {
            Some(q) => Residual::Hyper {
                streams: q.hc_streams,
            },
            None => Residual::Plain,
        };
        let mut alloc = l.alloc;
        let needs: Vec<Vec<StateNeed>> = layers.iter().map(layer_needs).collect();
        debug_assert!(
            state_probe
                || needs
                    .iter()
                    .enumerate()
                    .all(|(il, n)| *n == declared_state(c, il)),
            "the blocks declare other state than `declared_state` says"
        );
        accounting::add_state(&mut alloc, placement, &needs);
        accounting::add_sliding(&mut alloc, c, placement, &needs);
        Ok(Weights {
            cfg,
            devices: places,
            homes,
            embd_place,
            out_place,
            tok_embd,
            output_norm,
            hyper_head,
            output,
            rope_freqs,
            per_layer_table,
            per_layer_proj,
            per_layer_norm_w,
            layers,
            residual,
            alloc,
            transfers: AtomicUsize::new(0),
            expert_cache,
            usage,
            input_nudge: AtomicU64::new(0),
            #[cfg(feature = "cuda")]
            owned: owned::Owned::new(),
        })
    }

    /// The layers, for the test hooks.
    pub(crate) fn layers(&self) -> &[Layer] {
        &self.layers
    }

    /// Test hook: see [`Model::set_input_nudge`](crate::Model::set_input_nudge).
    pub(crate) fn set_input_nudge(&self, seed: u64) {
        self.input_nudge.store(seed, Ordering::Relaxed);
    }

    /// `x`, the input of the `kind` block of layer `il` for the rows from
    /// position `start`, as it is, or for a test with every element moved by
    /// one ulp (see [`nudge`](crate::nudge)).
    pub(crate) fn nudged_input(
        &self,
        x: Tensor,
        il: usize,
        kind: &str,
        start: usize,
    ) -> Result<Tensor> {
        match self.input_nudge.load(Ordering::Relaxed) {
            0 => Ok(x),
            seed => nudge::one_ulp(&x, nudge::key(seed, il, kind, start)),
        }
    }

    /// The kind of each block of each layer (see [`Block::kind`]).
    pub fn layer_kinds(&self) -> Vec<Vec<&'static str>> {
        self.layers
            .iter()
            .map(|l| l.sublayers.iter().map(|s| s.block.kind()).collect())
            .collect()
    }

    /// What the owned decode path would launch for one token (see
    /// [`owned_steps`](crate::owned_steps)).
    pub(crate) fn owned_decode_launches(&self) -> std::result::Result<Vec<String>, String> {
        let steps = owned_steps::steps(&self.layers)?;
        Ok(owned_steps::program(&steps, self.cfg.n_layer)
            .iter()
            .flat_map(|p| {
                p.op.launches()
                    .iter()
                    .map(move |k| format!("{}.{} {k}", p.layer, p.sub))
            })
            .collect())
    }

    /// The place each layer's sublayers run on.
    pub fn sublayer_places(&self) -> Vec<Vec<Place>> {
        self.layers
            .iter()
            .map(|l| l.sublayers.iter().map(|s| s.place).collect())
            .collect()
    }

    /// The experts' usage counts so far (`None` without routed experts).
    pub fn routing_usage(&self) -> Option<crate::RoutingUsage> {
        let u = self.usage.as_ref()?;
        Some(crate::RoutingUsage {
            counts: u.snapshot(),
            steps: u.steps(),
            halflife: u.halflife(),
        })
    }

    /// What the hot-expert cache has done so far.
    pub fn expert_cache_stats(&self) -> CacheStats {
        self.expert_cache.stats()
    }

    /// Whether any layer keeps recurrent state per sequence.
    pub fn has_recurrent_state(&self) -> bool {
        !self.alloc.recurrent_per_seq.is_empty()
    }

    /// What the model holds, per place, counted while loading.
    pub fn allocated(&self) -> &Allocated {
        &self.alloc
    }

    /// How many times a tensor (the hidden state, or the logits) has moved
    /// from one place to another since loading. Moves between layers on the
    /// same place cost nothing and are not counted.
    pub fn transfers(&self) -> usize {
        self.transfers.load(Ordering::Relaxed)
    }

    pub(crate) fn device(&self, place: Place) -> &Device {
        // every place of the model was put in the table when loading
        &self.devices[&place]
    }

    /// The GPU of the first layer (in layer order) that runs on one: its
    /// number and device.
    pub(crate) fn first_gpu(&self) -> Option<(usize, &Device)> {
        self.homes.iter().find_map(|&p| match p {
            Place::Cuda(n) => Some((n, self.device(p))),
            Place::Cpu => None,
        })
    }

    /// `t`, which is on `from`, on `to`. A no-op when they are the same place.
    pub(crate) fn move_to(&self, t: Tensor, from: Place, to: Place) -> Result<Tensor> {
        if from == to {
            return Ok(t);
        }
        self.transfers.fetch_add(1, Ordering::Relaxed);
        // GPU to GPU goes through host memory. candle 0.11's direct copy
        // (`transfer_to_device`, a device-to-device copy queued on the
        // destination GPU's stream) gave wrong hidden states on two V100s
        // without peer access: a model split across both GPUs matched the CPU
        // on 0 of 16 tokens, while each GPU alone matched 16 of 16. The
        // hidden state is one row per token, so the detour is cheap.
        if matches!((from, to), (Place::Cuda(_), Place::Cuda(_))) {
            return t.to_device(&Device::Cpu)?.to_device(self.device(to));
        }
        t.to_device(self.device(to))
    }

    /// The rows of the output matrix (the logits it makes).
    #[cfg(feature = "cuda")]
    fn output_rows(&self) -> usize {
        match &self.output {
            QMatMul::QTensor(q) => q.shape().dims().first().copied().unwrap_or(0),
            QMatMul::Tensor(t) | QMatMul::TensorF16(t) => t.dims().first().copied().unwrap_or(0),
        }
    }

    /// How many tokens the vocabulary of the weights has.
    pub fn n_vocab(&self) -> usize {
        self.tok_embd.shape().dims()[0]
    }

    /// A pool of `n_blocks` blocks of KV cache, with each layer's part on
    /// the layer's own device, and recurrent state for up to `state_seqs`
    /// sequences. All of it is allocated now.
    pub fn new_pool(&self, n_blocks: usize, state_seqs: usize) -> Result<BlockPool> {
        self.new_pool_with(n_blocks, n_blocks, state_seqs)
    }

    /// [`new_pool`](Self::new_pool) with `sliding_blocks` blocks for the
    /// layers with a sliding window (see [`crate::kv::sliding_pool_blocks`]).
    pub(crate) fn new_pool_with(
        &self,
        n_blocks: usize,
        sliding_blocks: usize,
        state_seqs: usize,
    ) -> Result<BlockPool> {
        let _gate = GATE.read().unwrap_or_else(|e| e.into_inner());
        let devices: Vec<&Device> = self.homes.iter().map(|p| self.device(*p)).collect();
        // only the layers with a block that declares a KV need get storage
        let kv_layers: Vec<Option<(&Device, usize, usize)>> = self
            .layers
            .iter()
            .zip(&devices)
            .map(|(layer, d)| {
                layer_needs(layer).iter().find_map(|n| match *n {
                    StateNeed::Kv {
                        n_kv_head,
                        head_dim,
                        ..
                    } => Some((*d, n_kv_head, head_dim)),
                    _ => None,
                })
            })
            .collect();
        let c = &self.cfg;
        let sliding: Vec<bool> = (0..self.layers.len()).map(|il| c.is_sliding(il)).collect();
        let slide = c
            .sliding_window
            .filter(|_| sliding.contains(&true))
            .map(|window| Slide {
                window,
                n_blocks: sliding_blocks,
                layers: &sliding,
            });
        let pool = BlockPool::with_layer_shapes(n_blocks, BLOCK_SIZE, &kv_layers, slide)?;
        let layout = StateLayout {
            buffers: self.layers.iter().map(state_buffers).collect(),
            devices: devices.iter().map(|d| (*d).clone()).collect(),
        };
        // a sparse-attention layer also caches one indexer key per position,
        // and the pooled key of each complete block
        let aux: Vec<usize> = self
            .layers
            .iter()
            .map(|l| l.find::<Qsa>().map_or(0, |q| q.indexer.head_dim))
            .collect();
        let ratios: Vec<usize> = self
            .layers
            .iter()
            .map(|l| l.find::<Qsa>().map_or(0, |q| q.compress_ratio))
            .collect();
        pool.with_aux(&aux)?
            .with_pooled(&ratios)?
            .with_state(layout, state_seqs)
    }

    /// Test hook: the QSA block of `layer`'s sublayer `sub`.
    pub(crate) fn qsa_block(&self, layer: usize, sub: usize) -> Result<&Qsa> {
        let block = self
            .layers
            .get(layer)
            .and_then(|l| l.sublayers.get(sub))
            .map(|s| s.block.as_any());
        match block.and_then(|b| b.downcast_ref::<Qsa>()) {
            Some(q) => Ok(q),
            None => bail!("layer {layer} sublayer {sub} is not a qsa block"),
        }
    }

    /// Embeddings of `tokens`, `(n, n_embd)` f32, on the embeddings' place.
    /// Only the rows needed are decoded from the (possibly quantized) matrix.
    fn embed(&self, tokens: &[u32]) -> Result<Tensor> {
        let (n_vocab, n_embd) = self.tok_embd.shape().dims2()?;
        let dtype = self.tok_embd.dtype();
        let row_bytes = n_embd / dtype.block_size() * dtype.type_size();
        let data = self.tok_embd.data()?;
        let mut rows = Vec::with_capacity(tokens.len() * row_bytes);
        for &t in tokens {
            let t = t as usize;
            if t >= n_vocab {
                bail!("token {t} is outside the vocabulary of {n_vocab}");
            }
            rows.extend_from_slice(&data[t * row_bytes..(t + 1) * row_bytes]);
        }
        let device = self.device(self.embd_place);
        qtensor_from_ggml(dtype, &rows, vec![tokens.len(), n_embd], device)?
            .dequantize(device)?
            .to_dtype(DType::F32)
    }

    /// The hidden state the trunk starts from: [`embed`](Self::embed) of
    /// `tokens`, normalized and scaled as the model says.
    fn embedded(&self, tokens: &[u32]) -> Result<Tensor> {
        let c = &self.cfg;
        let mut h = self.embed(tokens)?;
        // Muse-Glimmer: a weightless RMS norm of the raw embedding
        if c.embed_norm {
            let ones = Tensor::ones(c.n_embd, h.dtype(), h.device())?;
            h = ops::rms_norm(&h, &ones, c.rms_eps)?;
        }
        if let Some(s) = c.embed_scale {
            h = (h * f64::from(s))?;
        }
        Ok(h)
    }

    /// The Gemma 4 E-series table's rows for `ids`, `(rows, n_pl * n_layer)`
    /// f32 on the host: each token's row is one contiguous run, read as
    /// [`embed`](Self::embed) reads the tokens'.
    fn per_layer_rows(&self, ids: &[u32]) -> Result<Tensor> {
        let table = self
            .per_layer_table
            .as_ref()
            .expect("loaded with the model");
        let (n_vocab, width) = table.shape().dims2()?;
        let dtype = table.dtype();
        let row_bytes = width / dtype.block_size() * dtype.type_size();
        let data = table.data()?;
        let mut rows = Vec::with_capacity(ids.len() * row_bytes);
        for &t in ids {
            let t = t as usize;
            if t >= n_vocab {
                bail!("token {t} is outside the vocabulary of {n_vocab}");
            }
            rows.extend_from_slice(&data[t * row_bytes..(t + 1) * row_bytes]);
        }
        qtensor_from_ggml(dtype, &rows, vec![ids.len(), width], &Device::Cpu)?
            .dequantize(&Device::Cpu)?
            .to_dtype(DType::F32)
    }

    /// Gemma 4 E-series, `project_per_layer_inputs` (`gemma4.cpp`): the
    /// per-layer slices every layer's block multiplies its gate with,
    /// `(rows, n_layer, n_pl)` f32 on the host. The table's rows for `ids`
    /// are scaled by `sqrt(n_pl)/sqrt(2)` and added to the projection of the
    /// (substituted) trunk-start embeddings `h`, whose RMS runs at the
    /// folded epsilon `rms_eps * n_embd` and is multiplied by the projection
    /// norm at `1/sqrt(2)` — the vendor's four folded constants, in order.
    fn project_per_layer(&self, ids: &[u32], h: &Tensor, from: Place) -> Result<Tensor> {
        let c = &self.cfg;
        let (n_pl, rows) = (c.n_embd_per_layer, h.dim(0)?);
        let scale = (n_pl as f32).sqrt() / 2.0f32.sqrt();
        let sel = self.per_layer_rows(ids)?;
        let sel = (sel * f64::from(scale))?.reshape((rows, c.n_layer, n_pl))?;
        let h = self.move_to(h.clone(), from, Place::Cpu)?;
        let proj = self.per_layer_proj.as_ref().expect("loaded with the model");
        let mut proj = ops::matvec(proj, &h, false)?.reshape((rows, c.n_layer, n_pl))?;
        let ones = Tensor::ones(n_pl, DType::F32, &Device::Cpu)?;
        proj = ops::rms_norm(&proj, &ones, c.rms_eps * c.n_embd as f32)?;
        let w = self
            .per_layer_norm_w
            .as_ref()
            .expect("loaded with the model");
        // the projection norm at the scale the vendor folds into it
        let w = w * f64::from(1.0f32 / 2.0f32.sqrt());
        let proj = proj.broadcast_mul(&w?)?;
        sel + proj
    }

    /// The rotation tables and masks for the batch described by `spans`, on
    /// the device of `place`.
    fn tables(
        &self,
        place: Place,
        spans: &[Span],
        work: &[SeqWork],
        pool: &BlockPool,
    ) -> Result<Tables> {
        let c = &self.cfg;
        let device = self.device(place);
        let freqs = self.rope_freqs.as_deref();
        // one position per row of the batch
        let positions: Vec<usize> = spans.iter().flat_map(|s| s.start..s.start + s.n).collect();
        let rope_full = ops::rope_tables_at(
            &positions,
            c.head_dim,
            c.rope_base,
            c.rope_scale,
            freqs,
            device,
        )?;
        let swa = c.sliding_window.is_some();
        let rope_swa = if swa {
            // (`rope_freqs` is for the full layers only)
            Some(ops::rope_tables_at(
                &positions,
                c.head_dim_swa,
                c.rope_base_swa,
                c.rope_scale_swa,
                None,
                device,
            )?)
        } else {
            None
        };
        // two or more sequences adding one token each are attended together;
        // on a GPU with our attention kernel (llama.cpp's flash attention,
        // for the shapes it takes), a single one is too
        let decoding: Vec<usize> = (0..spans.len()).filter(|&i| spans[i].n == 1).collect();
        // (every shape `decode_attention` takes, head size 256 included: else a
        // batch would use the kernel where the sequence alone does not)
        let takes = |(n_kv, head_dim)| {
            aie_kernels::decode_attention_takes(device, c.n_head, n_kv, head_dim)
        };
        let min_batch = if c.kv_shapes().into_iter().any(takes) {
            1
        } else {
            2
        };
        // (QSA attends on its own path: these tables are not what it reads)
        if min_batch != 1
            && c.arch != Arch::Qwen4Exp
            && !decoding.is_empty()
            && device.is_cuda()
            && aie_kernels::enabled()
        {
            aie_kernels::probe::refused("decode_attention (this model or GPU)")?;
        }
        let decode = if decoding.len() >= min_batch {
            Some(self.decode_tables(device, spans, work, pool, &decoding)?)
        } else {
            None
        };
        let mut seqs = Vec::with_capacity(spans.len());
        for (i, (span, w)) in spans.iter().zip(work).enumerate() {
            // (QSA makes its own masks: these, `(rows, keys)` on the device,
            // would only take memory)
            if c.arch == Arch::Qwen4Exp || (decode.is_some() && spans[i].n == 1) {
                seqs.push(SeqTables {
                    mask_full: None,
                    mask_swa: None,
                    blocks: None,
                    blocks_swa: None,
                });
                continue;
            }
            // sliding layers read from the block where the window of the
            // first new token starts
            let (mask_swa, blocks_swa) = match pool.window() {
                Some(window) => {
                    let from = window_start(span.start + 1, window);
                    let end = span.start + span.n;
                    (
                        ops::mask(span.start - from, span.n, Some(window), device)?,
                        Some(pool.sliding_runs(w.kv, from, end)),
                    )
                }
                None => (None, None),
            };
            seqs.push(SeqTables {
                mask_full: ops::mask(span.start, span.n, None, device)?,
                mask_swa,
                blocks: Some(pool.runs(w.kv, span.start + span.n)),
                blocks_swa,
            });
        }
        Ok(Tables {
            rope_full,
            rope_swa,
            seqs,
            decode,
        })
    }

    /// The tables of the decoding sequences `which` (indices of `spans`).
    fn decode_tables(
        &self,
        device: &Device,
        spans: &[Span],
        work: &[SeqWork],
        pool: &BlockPool,
        which: &[usize],
    ) -> Result<DecodeTables> {
        let c = &self.cfg;
        // by length, then cut where the length more than doubles
        let mut sorted = which.to_vec();
        sorted.sort_by_key(|&i| spans[i].start);
        let mut cuts: Vec<Vec<usize>> = Vec::new();
        for i in sorted {
            match cuts.last_mut() {
                Some(g) if spans[i].start < 2 * spans[g[0]].start.max(1) => g.push(i),
                _ => cuts.push(vec![i]),
            }
        }
        let total: usize = spans.iter().map(|s| s.n).sum();
        let mut groups = Vec::with_capacity(cuts.len());
        for g in &cuts {
            let kvs: Vec<&SeqKv> = g.iter().map(|&i| &*work[i].kv).collect();
            let lens: Vec<usize> = g.iter().map(|&i| spans[i].start + 1).collect();
            let max_len = lens.iter().copied().max().unwrap_or(0);
            let mut shapes: Vec<(bool, usize, usize)> = (0..c.n_layer)
                // shared layers write nothing: their source's shape covers them
                .filter(|&il| c.kv_source_of(il).is_none())
                .map(|il| (c.is_sliding(il), c.n_head_kv_of(il), c.head_dim_of(il)))
                .collect();
            shapes.sort_unstable();
            shapes.dedup();
            let write = shapes
                .into_iter()
                .map(|(sliding, n_kv, head_dim)| {
                    let rows = pool.row_index_in(sliding, &kvs, n_kv, head_dim, device)?;
                    Ok(((sliding, n_kv, head_dim), rows))
                })
                .collect::<Result<_>>()?;
            let with_len: Vec<(&SeqKv, usize)> =
                kvs.iter().copied().zip(lens.iter().copied()).collect();
            let gather = pool.gather_index(&with_len, max_len, device)?;
            let mask_full = ops::decode_mask(&lens, max_len, None, device)?;
            let to_tensor = |lens: &[usize]| {
                let lens_t: Vec<u32> = lens.iter().map(|&l| l as u32).collect();
                Tensor::from_vec(lens_t, lens.len(), device)
            };
            let swa = match pool.window() {
                Some(window) => {
                    let ranges: Vec<(&SeqKv, usize, usize)> = with_len
                        .iter()
                        .map(|&(kv, len)| (kv, window_start(len, window), len))
                        .collect();
                    let lens: Vec<usize> = ranges.iter().map(|&(_, f, t)| t - f).collect();
                    let max_len = lens.iter().copied().max().unwrap_or(0);
                    Some(DecodeKeys {
                        gather: pool.sliding_gather_index(&ranges, max_len, device)?,
                        lens: to_tensor(&lens)?,
                        max_len,
                        mask: ops::decode_mask(&lens, max_len, Some(window), device)?,
                    })
                }
                None => None,
            };
            let r: Vec<u32> = g.iter().map(|&i| spans[i].row as u32).collect();
            let identity = r.len() == total && r.iter().enumerate().all(|(k, &x)| x as usize == k);
            let rows = if identity {
                None
            } else {
                Some(Tensor::from_slice(&r, r.len(), device)?)
            };
            groups.push(DecodeGroup {
                spans: g.clone(),
                rows,
                write,
                full: DecodeKeys {
                    gather,
                    lens: to_tensor(&lens)?,
                    max_len,
                    mask: mask_full,
                },
                swa,
            });
        }
        let order: Vec<usize> = cuts.concat();
        // the outputs come as: the other spans' rows, then the decoding ones
        // in the order of `order`
        let mut at = vec![0u32; total];
        let mut next = 0u32;
        for (i, s) in spans.iter().enumerate() {
            if !which.contains(&i) {
                for slot in &mut at[s.row..s.row + s.n] {
                    *slot = next;
                    next += 1;
                }
            }
        }
        for &i in &order {
            at[spans[i].row] = next;
            next += 1;
        }
        let unpermute = if at.iter().enumerate().all(|(r, &a)| a as usize == r) {
            None
        } else {
            Some(Tensor::from_slice(&at, total, device)?)
        };
        Ok(DecodeTables {
            groups,
            spans: order,
            unpermute,
        })
    }

    /// Run `tokens` through the model at the positions after what `seq`
    /// already holds, adding their keys and values to its blocks in `pool`
    /// (which must come from [`new_pool`](Self::new_pool)). Returns the
    /// logits after the last token when `want_logits`.
    ///
    /// Fails, with `seq` unchanged in length, if the pool has no room.
    pub fn forward(
        &self,
        pool: &mut BlockPool,
        seq: &mut SeqKv,
        tokens: &[u32],
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let want = if want_logits {
            Want::Logits
        } else {
            Want::Nothing
        };
        let mut work = [SeqWork {
            kv: seq,
            tokens,
            want,
        }];
        let mut out = self.forward_batch(pool, &mut work, usize::MAX)?;
        Ok(out.pop().flatten())
    }

    /// One step for several sequences at once. Each entry of `work` adds its
    /// `tokens` to its own sequence (a prompt chunk, or one new token, in any
    /// mix). The tokens of all of them travel through the model as the rows
    /// of one matrix, so each weight matrix is read once for the whole batch;
    /// only attention, which depends on the sequence's own cache, runs per
    /// sequence.
    ///
    /// The result has one entry per sequence: what it asked for of its last
    /// token ([`Want`]), `None` for nothing. No sequence may end up longer than
    /// `max_len`, and every one needs at least one token. If anything
    /// fails before the work starts (an empty list of tokens, too long, no
    /// room in the pool) no sequence has changed in length. If the step
    /// fails after it started, every sequence is rolled back (see
    /// `roll_back_failed_step`): to its old length for a model with KV caches
    /// only, to its snapshot or length 0 for one with recurrent state.
    pub fn forward_batch(
        &self,
        pool: &mut BlockPool,
        work: &mut [SeqWork],
        max_len: usize,
    ) -> Result<Vec<Option<Vec<f32>>>> {
        // refuse before taking anything from the pool
        self.residual.check()?;
        let mut spans = Vec::with_capacity(work.len());
        let mut row = 0;
        for w in work.iter() {
            let (start, n) = (w.kv.len(), w.tokens.len());
            if n == 0 {
                bail!("a sequence of the batch has no tokens");
            }
            if start + n > max_len {
                bail!("the context is full ({} of {max_len})", start + n);
            }
            spans.push(Span { start, row, n });
            row += n;
        }
        if spans.is_empty() {
            return Ok(Vec::new());
        }
        if pool.has_state() {
            let new = work.iter().filter(|w| !w.kv.has_state()).count();
            if new > pool.free_state_slots() {
                bail!(
                    "no room for the recurrent state of {new} more sequences ({} free)",
                    pool.free_state_slots()
                );
            }
        }
        // all the room is taken before any work is done; if one sequence
        // does not fit, the others give back what they took
        for (i, span) in spans.iter().enumerate() {
            if let Err(e) = pool.reserve(work[i].kv, span.start + span.n) {
                for w in &mut work[..i] {
                    let len = w.kv.len();
                    pool.truncate(w.kv, len);
                }
                return Err(e.into());
            }
        }
        // the positions below depend on the images the new tokens start
        for (w, span) in work.iter_mut().zip(&spans) {
            w.kv.images.advance(span.start + span.n);
        }
        // from here a step can fail with the sequences half changed (their
        // lengths, the pool's blocks, the recurrent state some layers have
        // already stored): put them back, see `roll_back_failed_step`
        let mut result = self.run_step(pool, work, &spans, row);
        if std::mem::take(&mut pool.fail_after_step) && result.is_ok() {
            result = Err(Error::msg(
                "DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"injected\")",
            ));
        }
        if result.is_err() {
            Self::roll_back_failed_step(pool, work, &spans);
        } else {
            for w in work.iter_mut() {
                pool.give_back(w.kv);
            }
        }
        result
    }

    /// Undo a step that failed after it started. The sequences are usable
    /// again, and give the same results as fresh ones fed the same tokens.
    ///
    /// A model with only KV caches goes back to each sequence's length
    /// before the step: positions past it are rewritten by the next step. A
    /// model with recurrent state cannot: its layers store the state of the
    /// new tokens as they go, and there is no copy of the old (a copy per
    /// step would cost the whole state of every sequence). Its sequences go
    /// back to their snapshot, or are emptied (length 0, state dropped), and
    /// the caller feeds the tokens after that again.
    fn roll_back_failed_step(pool: &mut BlockPool, work: &mut [SeqWork], spans: &[Span]) {
        for (w, span) in work.iter_mut().zip(spans) {
            pool.roll_back_dirty(w.kv, span.start);
        }
    }

    /// See `Model::use_gpus_here`.
    pub(crate) fn use_gpus_here(&self) -> Result<()> {
        // not while another thread records a graph on the same stream
        let _gate = GATE.read().unwrap_or_else(|e| e.into_inner());
        let mut places: BTreeSet<Place> = self.homes.iter().copied().collect();
        places.insert(self.out_place);
        for p in places {
            self.device(p).synchronize()?;
        }
        Ok(())
    }

    /// See `Model::free_for_retry`.
    pub(crate) fn free_for_retry(&self) -> Result<()> {
        #[cfg(feature = "cuda")]
        self.owned.drop_graphs();
        let _gate = GATE.read().unwrap_or_else(|e| e.into_inner());
        let mut places: BTreeSet<Place> = self.homes.iter().copied().collect();
        places.insert(self.out_place);
        for p in places {
            self.device(p).synchronize()?;
        }
        Ok(())
    }

    /// The part of [`forward_batch`](Self::forward_batch) after the room is
    /// reserved: `row` is the number of rows of the batch.
    fn run_step(
        &self,
        pool: &mut BlockPool,
        work: &mut [SeqWork],
        spans: &[Span],
        row: usize,
    ) -> Result<Vec<Option<Vec<f32>>>> {
        for w in work.iter_mut() {
            pool.ensure_state(w.kv)?;
        }
        #[cfg(feature = "cuda")]
        {
            let mut out = self.owned_steps(pool, work)?;
            // (most steps: all of the batch, or none of it)
            if out.iter().all(Option::is_some) {
                return Ok(out.into_iter().flatten().collect());
            }
            if out.iter().any(Option::is_some) {
                // the others, as a batch of their own
                let mut rest = Vec::new();
                let mut rest_spans = Vec::new();
                let mut rest_rows = 0;
                for ((w, span), done) in work.iter_mut().zip(spans).zip(&out) {
                    if done.is_none() {
                        rest.push(SeqWork {
                            kv: &mut *w.kv,
                            tokens: w.tokens,
                            want: w.want,
                        });
                        rest_spans.push(Span {
                            row: rest_rows,
                            ..*span
                        });
                        rest_rows += span.n;
                    }
                }
                let logits = self.run_candle_step(pool, &mut rest, &rest_spans, rest_rows)?;
                for (slot, l) in out.iter_mut().filter(|o| o.is_none()).zip(logits) {
                    *slot = Some(l);
                }
                return Ok(out.into_iter().flatten().collect());
            }
        }
        self.run_candle_step(pool, work, spans, row)
    }

    /// Run the sequences of `work` that add one token on the owned decode
    /// path, when it is on, one after the other: `Some(logits)` for each that
    /// ran, `None` for those left to the candle path (among them every one
    /// that wants its hidden state: these kernels only give logits).
    ///
    /// In a batch only for `qwen4exp`. Its candle path attends each sequence
    /// by itself anyway, to all of its keys and with host round trips in every
    /// layer, which on a long context takes many times an owned step. Other
    /// models' batches have a batched decode attention there.
    #[cfg(feature = "cuda")]
    fn owned_steps(
        &self,
        pool: &BlockPool,
        work: &mut [SeqWork],
    ) -> Result<Vec<Option<Option<Vec<f32>>>>> {
        let apart = work.len() == 1 || self.cfg.arch == Arch::Qwen4Exp;
        work.iter_mut()
            .map(|w| match w.tokens {
                [token] if apart && w.want != Want::Hidden => {
                    let logits = w.want == Want::Logits;
                    self.owned.try_step(self, pool, w.kv, *token, logits)
                }
                _ => Ok(None),
            })
            .collect()
    }

    /// [`run_step`](Self::run_step) on candle's path, as one batch.
    fn run_candle_step(
        &self,
        pool: &mut BlockPool,
        work: &mut [SeqWork],
        spans: &[Span],
        row: usize,
    ) -> Result<Vec<Option<Vec<f32>>>> {
        let c = &self.cfg;
        // the candle path: shared with other forward passes, never with an
        // owned step (which captures on the same stream)
        let _gate = GATE.read().unwrap_or_else(|e| e.into_inner());
        let mut timing = StepTiming::new();
        let tokens: Vec<u32> = work.iter().flat_map(|w| w.tokens.iter().copied()).collect();
        let mut h = self.embedded(&tokens)?;
        // the per-layer table lookups: a spliced row takes its embeddings and
        // token 0's slice of the table (llama.cpp's mixed-batch rule), while
        // the projection below reads the substituted embeddings
        let mut ple_ids = self.per_layer_table.is_some().then(|| tokens.clone());
        // an image's rows take its embeddings (PLE still reads their token
        // ids, the placeholder's, as transformers and llama.cpp do)
        for (w, span) in work.iter().zip(spans) {
            let rows = h.narrow(0, span.row, span.n)?;
            if let Some(rows) = w.kv.images.splice(span.start, &rows)? {
                let mut parts = Vec::new();
                if span.row > 0 {
                    parts.push(h.narrow(0, 0, span.row)?);
                }
                parts.push(rows);
                let end = span.row + span.n;
                if end < row {
                    parts.push(h.narrow(0, end, row - end)?);
                }
                h = Tensor::cat(&parts, 0)?;
                if let Some(ids) = &mut ple_ids {
                    for id in &mut ids[span.row..span.row + span.n] {
                        *id = 0;
                    }
                }
            }
        }
        // Gemma 4 E-series: the per-layer slices, projected before the trunk
        // (the vendor forces this into the host buffer)
        let per_layer = match (&self.per_layer_table, &ple_ids) {
            (Some(_), Some(ids)) => Some(self.project_per_layer(ids, &h, self.embd_place)?),
            _ => None,
        };
        h = self.residual.start(h)?;
        crate::testhooks::capture(&h, row, None)?;
        // where `h` is now
        let mut at = self.embd_place;

        // Rotation tables and masks, shared by the layers of one place. A
        // tensor can only be used on its own device, so each place gets a set.
        let mut tables: BTreeMap<Place, Tables> = BTreeMap::new();
        for p in &self.homes {
            if !tables.contains_key(p) {
                tables.insert(*p, self.tables(*p, spans, work, pool)?);
            }
        }

        let decode = spans.iter().all(|s| s.n == 1);
        for (il, layer) in self.layers.iter().enumerate() {
            let home = self.homes[il];
            h = self.move_to(h, at, home)?;
            at = home;
            let mut cx = StepCx {
                weights: self,
                il,
                home,
                pool: &mut *pool,
                work: &mut *work,
                spans,
                decode,
                tables: &tables[&home],
                per_layer: per_layer.as_ref(),
                timing: &mut timing,
            };
            for sub in &layer.sublayers {
                h = self.residual.apply(h, sub, &mut cx)?;
            }
            if let Some(s) = &layer.out_scale {
                h = h.broadcast_mul(s)?;
            }
            crate::testhooks::capture(&h, row, Some(il))?;
        }

        // the lengths, and the recurrent state, are now at the end of the
        // new tokens
        for (w, span) in work.iter_mut().zip(spans) {
            pool.finish_step(w.kv, span.start + span.n);
        }

        // the last row of every sequence that wants something of it
        let wanting: Vec<(usize, u32)> = spans
            .iter()
            .zip(work.iter())
            .enumerate()
            .filter(|(_, (_, w))| w.want != Want::Nothing)
            .map(|(i, (s, _))| (i, (s.row + s.n - 1) as u32))
            .collect();
        let mut out: Vec<Option<Vec<f32>>> = vec![None; work.len()];
        if wanting.is_empty() {
            timing.report(spans.len(), row);
            return Ok(out);
        }
        let h = self.move_to(h, at, self.out_place)?;
        let device = self.device(self.out_place);
        let last_rows: Vec<u32> = wanting.iter().map(|&(_, r)| r).collect();
        let index = Tensor::from_slice(&last_rows, last_rows.len(), device)?;
        let rows = h.index_select(&index, 0)?;
        let kernels = ops::on_kernels(decode, &rows);
        let last = self.head_norm(&rows, kernels)?;
        // which rows of `last` each kind takes, and whose they are
        let of = |want: Want| -> (Vec<u32>, Vec<usize>) {
            wanting
                .iter()
                .enumerate()
                .filter(|&(_, &(i, _))| work[i].want == want)
                .map(|(row, &(i, _))| (row as u32, i))
                .unzip()
        };
        for want in [Want::Hidden, Want::Logits] {
            let (at_rows, whose) = of(want);
            if whose.is_empty() {
                continue;
            }
            let mut y = if whose.len() == wanting.len() {
                last.clone()
            } else {
                let index = Tensor::from_slice(&at_rows, at_rows.len(), device)?;
                last.index_select(&index, 0)?
            };
            if want == Want::Logits {
                y = ops::matvec(&self.output, &y, kernels)?;
                // Muse-Glimmer scales the logits before the softcap
                if let Some(s) = c.logit_scale {
                    y = (y * f64::from(s))?;
                }
            }
            y = y.to_dtype(DType::F32)?;
            if want == Want::Logits
                && let Some(cap) = c.logit_softcap
            {
                y = ((y / f64::from(cap))?.tanh()? * f64::from(cap))?;
            }
            let y = self.move_to(y, self.out_place, Place::Cpu)?;
            for (i, values) in whose.into_iter().zip(y.to_vec2::<f32>()?) {
                out[i] = Some(values);
            }
        }
        timing.lap(Phase::Logits, self.device(Place::Cpu));
        timing.report(spans.len(), row);
        Ok(out)
    }
}

impl Weights {
    /// Test hook: run `layer`'s sublayer `sub` block alone on `x`, the rows
    /// `(tokens.len(), n_embd)` of its (already normalized) input, as
    /// `forward_batch` would for one sequence: the same tables, spans and
    /// `StepCx`, with positions starting at `seq.len()`. No norm, no residual,
    /// no logits. The sequence grows by `tokens.len()` (and keeps its KV and
    /// recurrent state) on success. `x` and the result are on the CPU.
    pub(crate) fn run_block(
        &self,
        pool: &mut BlockPool,
        seq: &mut SeqKv,
        layer: usize,
        sub: usize,
        x: &Tensor,
        tokens: &[u32],
    ) -> Result<Tensor> {
        let Some(l) = self.layers.get(layer) else {
            bail!("no layer {layer}");
        };
        let Some(sublayer) = l.sublayers.get(sub) else {
            bail!("layer {layer} has no sublayer {sub}");
        };
        let n = tokens.len();
        if n == 0 {
            bail!("no tokens");
        }
        if x.dims().len() != 2 || x.dim(0)? != n {
            bail!(
                "x must have one row per token ({n}), has shape {:?}",
                x.dims()
            );
        }
        let start = seq.len();
        pool.reserve(seq, start + n)?;
        seq.images.advance(start + n);
        pool.ensure_state(seq)?;
        let _gate = GATE.read().unwrap_or_else(|e| e.into_inner());
        let home = self.homes[layer];
        let mut work = [SeqWork {
            kv: seq,
            tokens,
            want: Want::Nothing,
        }];
        let spans = [Span { start, row: 0, n }];
        let tables = self.tables(home, &spans, &work, pool)?;
        let mut timing = StepTiming::new();
        // the per-layer slices a PLE block reads, projected from `tokens`
        let per_layer = if self.per_layer_table.is_some() {
            let h = self.embedded(tokens)?;
            Some(self.project_per_layer(tokens, &h, self.embd_place)?)
        } else {
            None
        };
        let mut cx = StepCx {
            weights: self,
            il: layer,
            home,
            pool: &mut *pool,
            work: &mut work,
            spans: &spans,
            decode: n == 1,
            tables: &tables,
            per_layer: per_layer.as_ref(),
            timing: &mut timing,
        };
        let x = self.move_to(x.to_dtype(DType::F32)?, Place::Cpu, sublayer.place)?;
        let y = sublayer.block.forward(&x, &mut cx)?;
        let y = self
            .move_to(y, sublayer.place, Place::Cpu)?
            .to_dtype(DType::F32)?;
        pool.finish_step(&mut *work[0].kv, start + n);
        Ok(y)
    }

    /// What comes before the output matrix: the output norm, or for
    /// `qwen4exp` the head's hyper-connection mix of the streams
    /// (`(rows, streams * n_embd)` in, `(rows, n_embd)` out).
    fn head_norm(&self, rows: &Tensor, kernels: bool) -> Result<Tensor> {
        match (&self.output_norm, &self.hyper_head, &self.residual) {
            (Some(n), _, _) => ops::rms_norm(rows, n, self.cfg.rms_eps),
            (None, Some(head), Residual::Hyper { streams }) => {
                head.mix(rows, *streams, self.cfg.rms_eps, kernels)
            }
            _ => bail!("this model has neither an output norm nor a head mixer"),
        }
    }

    /// Test hook: the head mixer on `h`, `(rows, streams * n_embd)`, on the CPU.
    pub(crate) fn run_head(&self, h: &Tensor) -> Result<Tensor> {
        let h = self.move_to(h.clone(), Place::Cpu, self.out_place)?;
        let y = self.head_norm(&h, false)?;
        self.move_to(y, self.out_place, Place::Cpu)
    }

    /// Test hook: `sub`'s hyper-connection of `layer` on the streams `h`,
    /// `(rows, streams * n_embd)`: `(mixed, inject_w)` on the CPU.
    pub(crate) fn run_hyper_pre(
        &self,
        layer: usize,
        sub: usize,
        h: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let hc = self.hyper_of(layer, sub)?;
        let home = self.homes[layer];
        let h = self.move_to(h.clone(), Place::Cpu, home)?;
        let (m, w) = match hc.pre(&h, self.cfg.rms_eps, false)? {
            (m, Inject::Weights(w)) => (m, w),
            (_, Inject::Raw(_)) => bail!("run_hyper_pre: not a decode step"),
        };
        Ok((
            self.move_to(m, home, Place::Cpu)?,
            self.move_to(w, home, Place::Cpu)?,
        ))
    }

    /// Test hook: the residual after `sub` of `layer` added its output `y`
    /// (`(rows, n_embd)`) with `inject_w` to the streams `h`; on the CPU.
    pub(crate) fn run_hyper_inject(
        &self,
        layer: usize,
        sub: usize,
        h: &Tensor,
        y: &Tensor,
        inject_w: &Tensor,
    ) -> Result<Tensor> {
        let hc = self.hyper_of(layer, sub)?;
        let home = self.homes[layer];
        let m = |t: &Tensor| self.move_to(t.clone(), Place::Cpu, home);
        let out = hc.inject(&m(h)?, &m(y)?, &Inject::Weights(m(inject_w)?))?;
        self.move_to(out, home, Place::Cpu)
    }

    fn hyper_of(&self, layer: usize, sub: usize) -> Result<&HyperMix> {
        match self
            .layers
            .get(layer)
            .and_then(|l| l.sublayers.get(sub))
            .and_then(|s| s.hyper.as_ref())
        {
            Some(hc) => Ok(hc),
            None => bail!("sublayer {sub} of layer {layer} has no hyper-connection"),
        }
    }

    /// Test hook: the norm that comes before `layer`'s sublayer `sub`'s block
    /// (none for a hyper-connection layer: then `h` is returned as it is).
    pub(crate) fn sublayer_pre_norm(&self, layer: usize, sub: usize, h: &Tensor) -> Result<Tensor> {
        let Some(s) = self.layers.get(layer).and_then(|l| l.sublayers.get(sub)) else {
            bail!("no sublayer {sub} in layer {layer}");
        };
        match &s.pre_norm {
            Some(n) => n.forward(h, self.cfg.rms_eps),
            None => Ok(h.clone()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aie_gguf::{GgmlType, write::Writer};

    #[test]
    fn the_same_tensor_in_two_files_is_refused() {
        let dir = std::env::temp_dir().join(format!("aie-dup-tensor-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model = Writer::new()
            .str("general.architecture", "qwen3")
            .tensor("a.weight", GgmlType::F32, &[2])
            .tensor("b.weight", GgmlType::F32, &[2]);
        let parts = model.write_split(&dir.join("m"), 2).unwrap();
        // a second file with `a.weight` again, in the place of the second
        Writer::new()
            .u32("split.no", 1)
            .u32("split.count", 2)
            .tensor("a.weight", GgmlType::F32, &[2])
            .write_file(&parts[1])
            .unwrap();
        let shards = aie_gguf::open_shards(&parts[0], true).unwrap();
        let placement = Placement::single(Place::Cpu);
        let e = Loader::open(&shards, &placement, &Devices::new())
            .err()
            .unwrap();
        assert!(e.to_string().contains("\"a.weight\" is in both"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stacks_on_disk_refuse_rows_that_are_not_whole_blocks() {
        use candle_core::quantized::GgmlDType;
        // Q8_0 blocks hold 32 values
        let e = stack_sizes(GgmlDType::Q8_0, [2, 4, 48]).unwrap_err();
        assert!(e.contains("not a multiple"), "{e}");
        assert_eq!(
            stack_sizes(GgmlDType::Q8_0, [2, 4, 64]),
            Ok((4 * 2 * 34, 2 * 4 * 2 * 34))
        );
        let e = stack_sizes(GgmlDType::F32, [usize::MAX, 2, 4]).unwrap_err();
        assert!(e.contains("overflow"), "{e}");
    }
}
