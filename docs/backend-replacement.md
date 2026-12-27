# Replacing llama.cpp

**Status:** adopted as decision D7 (2026-12-13), after the first local
deployment on llama.cpp. Phase 0 is done; the rest is not built yet. It
supersedes the "llama.cpp via FFI" part of D3 and the
timing in D5. The boundary from D4 stays exactly as it is: **own the loader and
the memory manager; borrow the compute kernels.** Only the kernel library
changes.

## Why

- **Unsafe code we can't review.** `crates/llama` holds about 130 `unsafe`
  sites: bindgen bindings, a ggml buffer type implemented in Rust, callbacks
  that llama.cpp calls into, and a C++ shim. The owner is a junior Rust
  developer and can't reliably review that code. Everything else in the
  workspace is `#![forbid(unsafe_code)]` except `aie-sys`.
- **The build.** Vendored llama.cpp, carried patches (`patches/`), bindgen and
  a ~10 minute cmake build. Every upgrade means regenerating bindings against
  an internal header (`ggml-backend-impl.h`) and rerunning the placement
  regression test. Renovate PR #1 is ignored for this reason.
- **Placement leaks (D4).** Every leak we found was in llama.cpp's loader,
  scheduler or cache, never in its kernels: weights relocated unasked, a log
  that misreports placement, experts placed only a whole tensor at a time, the
  disk tier left to the page cache. Owning the loader removes the whole class.
- **What we need next isn't in the C API.** Real per-model batching (#19),
  per-expert placement, and a disk tier we choose are all memory-manager work,
  and we'd be doing it through FFI.

## Requirements

| # | Requirement | Notes |
|---|---|---|
| R1 | **No new `unsafe` in our code** | The new backend crate is `#![forbid(unsafe_code)]`. Unsafe inside well-used dependencies is acceptable, ranked by how much there is and who maintains it |
| R2 | GGUF, including split files | We already parse GGUF ourselves (`aie-gguf`, split files in PR #34) |
| R3 | Qwen3 dense and Qwen3 MoE first | The MVP families |
| R4 | CUDA and CPU | 2× V100 (sm_70, no bf16) is the test GPU box; CPU-only must work |
| R5 | Per-tensor / per-expert placement across GPUs, RAM and disk | The product's core (D2, D6) |
| R6 | Real batching per model | #19 waits on this |
| R7 | Prompt (prefix) caching for sticky sessions | #18, #43 |
| R8 | Chat templates, tool and thinking parsing in Rust | Already backend-independent: minijinja + PR #40 |
| R9 | Tokenizer in Rust, built from GGUF metadata | Today llama.cpp tokenizes |

## Candidates

Checked on 2026-12-12 against crates.io and the published crate sources.
Unsafe counts are `unsafe {`, `unsafe fn` and `unsafe impl` occurrences in the
published crate; they're a rough size of what we'd be trusting, not a quality
grade.

| Candidate | What it is | Fits R3–R7 | Placement granularity | Unsafe we'd write | Unsafe we'd trust |
|---|---|---|---|---|---|
| **candle** 0.11.1 (Hugging Face, Oct 2026) | Tensor library with GGUF quantized matmul on CPU and CUDA, MoE kernels, reference Qwen3 / Qwen3-MoE models | Kernels yes; batching and prefix cache are ours to write | **Per tensor**: every tensor carries its own `Device` | **None**: GGUF reading, `QTensor::from_data`, device moves and ops are safe APIs | candle-core ≈680, candle-nn ≈40, cudarc (CUDA bindings, mostly generated) when `cuda` is on |
| **mistral.rs** 0.8.1 (Apr 2026 on crates.io) | Full engine on a candle fork: GGUF, Qwen3 MoE, PagedAttention, continuous batching, prefix caching, tool calling, Rust SDK | All of them | **Per layer** (`DeviceMapSetting`: N layers per device, rest on host). No expert-level offload | None if used as a library | ≈260 in mistralrs-core + quant, plus its candle |
| **xInfer** (MIT) | Pure-Rust engine, CUDA and Metal; GGUF, Qwen3 MoE, continuous batching, prefix cache | All but CPU | A **fraction** of each layer's experts on GPU, CUDA only | None if used as a library | Unmeasured; young project |
| **burn** 0.22 / CubeCL | General deep-learning framework, own kernel compiler | GGUF k-quant inference is not first-class; Burn-LM is alpha | Per tensor | None | Large |
| llama-cpp-2 and other llama.cpp bindings | Safer wrappers over the same C++ | Same as today | Same as today | Less than today | All of llama.cpp |
| vLLM / SGLang (D5) | Python servers | Yes, but not V100 (recent vLLM) | GB budget or layer groups | n/a | n/a, Python process |

Notes on the ones that lose:

- **mistral.rs** is the most complete engine, but it owns the loader and the
  scheduler, which is the half we need to own (D4). Its placement is whole
  layers per device, coarser than today's llama.cpp overrides, so adopting it
  would be a step back on R5. Its crates.io releases also lag its repository
  and it pins its own candle line. It is the best **reference** for code we
  write: scheduler, paged KV bookkeeping, GGUF tokenizer and split-file
  handling, all MIT.
- **xInfer** has no CPU backend (fails R4) and placement is a single fraction.
  Worth watching, and a second reference for continuous batching on candle-style
  tensors.
- **burn** would mean writing the quantized kernels ourselves, which D1 rules
  out.
- **Safer llama.cpp bindings** shrink our unsafe but keep everything else
  that's wrong: the C++ build, the leaks, the C API's limits.

## Recommendation

**Use candle as the kernel library and write our own thin engine on top of it,
in a new `aie-candle` backend crate with `#![forbid(unsafe_code)]`.**

What we borrow from candle (nothing to review in our code):

- Quantized matmul for GGUF types on CPU (AVX/NEON, with repacking) and CUDA
  (MMQ/MMVQ kernels), including on sm_70: bf16 kernels are compiled out below
  sm_80, so the V100s run f16.
- MoE expert matmul over GGUF weights (`indexed_moe_forward`,
  `candle_nn::moe::moe_gemm_gguf`).
- Attention, including variable-length batched attention
  (`candle_nn::attention::flash_attn_varlen_*`), RMSNorm, RoPE, softmax,
  sampling helpers.
- A Hugging Face tokenizer built from GGUF metadata
  (`candle::quantized::tokenizer::TokenizerFromGguf`), on the `tokenizers`
  crate with `fancy-regex` and no C regex library (candle-core already turns
  off `onig`).
- The Qwen3 and Qwen3-MoE model code in candle-transformers
  (`quantized_qwen3.rs`, `quantized_qwen3_moe.rs`, ≈500 lines each) as the
  starting point for ours.

What we write (all safe Rust):

- **Model code per family** (Qwen3 dense, Qwen3 MoE), adapted from
  candle-transformers so that each tensor is loaded onto the device the plan
  gives it, activations move between devices where the plan crosses one, and
  the forward pass takes a batch of sequences. This is the D4 caveat
  ("per-model architecture code") coming due; for two families it's a few
  hundred lines each.
- **The loader:** `aie-gguf` already knows every tensor's file, offset and
  type, split files included. Read each tensor with
  `std::os::unix::fs::FileExt::read_exact_at` (safe) and build it with
  `QTensor::from_data(bytes, device, dtype)`.
- **KV cache and scheduler:** block-allocated KV per sequence (paged in the
  bookkeeping sense, on ordinary candle tensors), a continuous-batching loop,
  and a prefix cache keyed by token blocks. That last piece is what sticky
  sessions (#18, #43) reuse.
- **Placement verification by construction:** we allocated every tensor, so
  the report walks our own tensors and reads their devices. The address-check
  verifier, the scheduler callback and the "llama.cpp's log lies" caveats go
  away.

### How each placement tier maps

| Tier (D2) | Today on llama.cpp | On candle |
|---|---|---|
| GPU n | ggml device buffer types via overrides | Tensor loaded on `Device::Cuda(n)` |
| RAM we own | Rust ggml buffer type: pinned, mlocked, NUMA-bound | Tensor on `Device::Cpu`. NUMA by pinning threads with rustix's safe `sched_setaffinity` before loading, so first touch puts the weights on the node (no `set_mempolicy` for candle). Swap is held off by the cgroup (`memory.swap.max = 0`), which is already the guarantee in [placement-guarantees.md](reference/placement-guarantees.md). Pinned (page-locked) host memory is dropped: D6 measured it at 3% on prompt processing and nothing on decode |
| Disk | mmap'd model file, contents chosen by the kernel | **Expert streaming we control**: cold experts stay in the file, and the experts a batch selects are read with `read_exact_at` (positioned reads, not mmap) into a bounded hot-expert cache in RAM (or on a GPU). This is the "real NVMe expert streaming" D2 called the first thing llama.cpp can't express |

Per-expert placement (R5) falls out of the loader: experts are slices of the
`ffn_*_exps` tensors, so the loader can split them into hot and cold sets and
route each selected expert to wherever it lives. D6 still holds: users choose
sizes per tier, the engine chooses which experts.

### CubeCL as a kernel source

CubeCL (Burn's GPU language: kernels written in Rust, compiled to CUDA, ROCm,
Metal, Vulkan, WebGPU or CPU) was checked on 2026-12-12 as a way to write our
own kernels without `unsafe`. Its kernels now live in the CubeK crates
(`cubek-matmul`, `cubek-attention`, `cubek-quant`, ...), currently at
0.4.0-pre.3 on cubecl 0.12.0-pre.3; the last stable line is cubecl 0.11.4.

| Need | CubeCL / CubeK today |
|---|---|
| Dense f16/f32 matmul | Mature: tensor-core (`mma`), multi-stage and TMA variants, autotuned; Burn reports it on par with cuBLAS. V100 tensor cores are registered (`arch >= 70`) |
| GGUF quantized matmul (Q4_K, Q6_K, ...) | **Missing.** `cubek-quant` has Burn's own formats (symmetric per-block q2/q4/q8, fp4/fp8, two-level scales), not ggml's k-quants. We'd port llama.cpp's MMQ/MMVQ kernels ourselves, which is the hardest and most speed-critical kernel work there is |
| Attention | Present, including a paged (page-table) path, in the pre-release only |
| MoE | Grouped and routed ("expert slab") matmul, pre-release only, unquantized |
| CPU | `cubecl-cpu` exists; no evidence it competes with ggml or candle on quantized CPU matmul |
| Unsafe for us | **None needed** to write and launch our own kernels: `cubecl_std::tensor::TensorHandle::into_arg` and `launch` are safe, and kernels run bounds-checked by default. The raw argument constructors (`TensorArg::from_raw_parts`) are `unsafe` and avoidable |

**Mixing CubeCL kernels with candle on the same GPU doesn't work cleanly.**
Both sit on cudarc 0.19 and CUDA's primary context, so their device pointers
are valid in each other's process, but CubeCL has no public way to wrap memory
it didn't allocate (only host memory, through the safe `import_host_memory`),
and attaching it to another stream is an `unsafe fn` (`GpuStorage::on_stream`).
So passing a candle tensor to a CubeCL kernel means either a copy through the
host on every call, or `unsafe` pointer glue that we'd own. Two memory pools on
one GPU would also blur the memory accounting the planner relies on.

**Conclusion.** Not a replacement for candle in phases 0–5: the quantized GGUF
kernels it lacks are exactly what we need most, and its LLM kernels are
pre-release. Don't mix the two inside one forward pass. Revisit it as an
all-in-one alternative (Burn + CubeK for everything) once CubeK has GGUF-style
quantized matmul in a stable release, or if candle's GPU side turns out to need
many custom kernels, since writing those for candle means `unsafe` cudarc
launches and in CubeCL it doesn't.

### Libraries outside the AI ecosystem

Checked on 2026-12-12: general-purpose Rust math and GPU crates that could
fill candle's gaps or replace parts of it. "Unsafe for us" is what our own code
would need to use it.

| Crate | Maturity | What it gives us | Unsafe for us | Gap it closes |
|---|---|---|---|---|
| **pulp** 0.22 | Mature; the SIMD layer under faer, ~21M recent downloads | Safe runtime CPU-feature dispatch, and safe access to AVX2/AVX-512/NEON intrinsics, including the integer dot products (`_mm256_maddubs_epi16`) that k-quant kernels are built on | None | **CPU MoE speed and quant coverage**: our own quantized dot products for exactly the types we need |
| Safe `core::arch` intrinsics (Rust 1.87+) | Stable | Most intrinsics are safe to call inside a `#[target_feature]` function; only pointer loads/stores and the call into the function stay `unsafe` | A few lines per kernel, unless pulp does the dispatch | Same as pulp; pulp is the safer way in |
| `std::simd` | **Nightly only** | Portable SIMD | None | Not usable on stable |
| multiversion / wide | Mature | Function multiversioning; portable SIMD types | None / none | Alternatives to pulp |
| **gemm** 0.19 | Mature; candle's CPU f32/f16 matmul already uses it | Fast dense GEMM on CPU | None | Prefill on CPU after dequantizing a tile; nothing for decode, which is memory-bound and needs fused quantized dot products |
| faer 0.24 | Mature, linear-algebra focused | Dense GEMM and decompositions | None | Nothing gemm doesn't already cover for us |
| matrixmultiply 0.3 / ndarray 0.17 | Very mature | f32/f64 GEMM, n-d arrays | None | Slower than gemm for our shapes; no f16, no quantized types |
| BLAS bindings (openblas-src, cblas-sys) | Mature, but C libraries over FFI | Vendor GEMM | Some, and a C build | Nothing gemm lacks; adds FFI, so no |
| **cudarc** cuBLAS / cuBLASLt | Mature | Tensor-core f16 GEMM on V100 | **`gemm` is an `unsafe fn`** | Already used inside candle's CUDA matmul, so we get it there without writing `unsafe` |
| **wgpu** 31 | Very mature (Firefox, Bevy); compute shaders on Vulkan, Metal, DX12 | GPU kernels in WGSL with a safe Rust API; subgroups and f16 supported | None: WGSL is validated and bounds-checked | Could write our own GPU kernels safely, but tensor cores are reachable only through an experimental 8×8 f32 cooperative-matrix feature, so no tensor cores on V100. Can't share memory with CUDA |
| vulkano 0.35 | Maintained, last release Aug 2025 | Typed Vulkan | **`dispatch` is `unsafe`** | Worse than wgpu for us |
| rust-gpu (spirv-std 0.11) | Community project, active, pinned nightly toolchain | Write shaders in Rust, compile to SPIR-V, run through wgpu | Kernel code is mostly safe | Nicer language than WGSL for the same wgpu path; the nightly pin is a cost |
| Rust-CUDA (cust, cuda_std) | Rebooted on GitHub, crates.io releases from 2022 | Write CUDA kernels in Rust | Kernels use raw pointers: lots | Doesn't fit the unsafe rule |

**What this changes in the plan:**

- **CPU MoE speed has a safe fallback inside the plan.** candle's CPU custom
  ops (`CustomOp1::cpu_fwd` and friends) are safe traits that hand us plain
  slices. If phase 1 shows candle's CPU quantized matmul is too slow, we write
  our own Q4_K/Q6_K/Q8_0 dot products with pulp, ported from ggml's
  well-documented CPU code, and plug them in as custom ops. No `unsafe`, no
  new engine.
- **Quant coverage on CPU** closes the same way: dequantization for an extra
  type (IQ4_XS, for example) is plain scalar Rust first, then pulp for speed.
  On the GPU, the cheap version is "dequantize to f16, then cuBLAS through
  candle", which is fine for prompt processing and wasteful for decode.
- **V100 attention is not closed by anything outside the AI ecosystem.**
  candle's unfused attention runs on cuBLAS and works on sm_70; it costs memory
  and speed at long contexts. A fused kernel would have to be written: CUDA
  through candle means `unsafe` launch code, wgpu or CubeCL can't share memory
  with candle's CUDA tensors, and flash-attention crates need sm_80.
- **An all-wgpu GPU backend** is the only fully safe GPU path, and it would
  also cover AMD and Apple. It gives up tensor cores on V100 and means writing
  every quantized kernel ourselves (llama.cpp's Vulkan shaders, MIT, are the
  reference to port). It's a candidate for a later, second GPU backend, not a
  replacement for candle's CUDA path.

### Multi-GPU and tensor parallelism

Splitting a model across GPUs by layer, or by expert, needs no collective
communication: activations move with `Tensor::to_device`, which is safe. That
covers the placements the product offers today.

Tensor parallelism (each matrix split across GPUs, results summed with an
all-reduce) is not built into candle. Its multi-GPU example wraps cudarc's
NCCL bindings in a custom op, with a handful of `unsafe` lines (an uninitialised
GPU allocation and `Send`/`Sync` impls). mistral.rs and xInfer do the same
inside their own crates. Upstream status (checked 2026-12-12 against candle's git refs): `main` has
no tensor-parallel layers, only a `nccl` feature flag that passes through to
cudarc (#3155). The one proposal, issue #3828 with PR #3829 (an outside
contributor, 227 lines, dense `Tensor` weights only, no NCCL, no `unsafe`),
was closed by its author as "too broad for now" and never reviewed. The "MLP
seam" it built on (#3809) was merged into the contributor's fork, not into
candle. Quantized multi-GPU (#1813) is still an open request. So nothing
upstream to wait for: if we want it, we build it. If we want it later, it goes in one small crate of its
own, written against cudarc's safe NCCL API where possible, with every
remaining `unsafe` line documented. It is not part of phases 0–5: on 2× V100
over PCIe the interconnect limits what it gains, and llama.cpp's own `tensor`
split mode is experimental and doesn't combine with its auto-fit.

## Migration phases

Each phase leaves the app working and shippable. llama.cpp stays the default
until phase 5. (Changed for 0.2.0: candle is now the default for the chat
models it supports, and llama.cpp runs the rest.)

**Phase 0: a real backend seam.** *Done.* The worker used to call
`aie_llama` directly. Now:
- `aie-backend` holds the seam: a `Model` trait (tokenize, render a token)
  and a `Session` trait (context size, clear the cache, generate), plus the
  engine-neutral types (`Sampling`, `Stop`, `Generation`, `Utf8Stream`).
  `aie-llama` implements both by delegation, with no new `unsafe`; the
  worker's serving path (tokenize, generate, streaming) goes through the
  traits only. Loading, placement and the placement check stay
  engine-specific until a second engine shows what they have in common.
- `aie-tokenizer` rebuilds the tokenizer from the GGUF's own metadata on the
  `tokenizers` crate, following llama.cpp's rules for special tokens and
  rendering. It has two tokenizer kinds, byte-level BPE and SentencePiece,
  and BPE pre-tokenizers for Qwen 2/2.5/3, SmolLM and GPT-2. Anything else
  is refused with a reason. It is built against three families at once so
  nothing in it is shaped around one model: Qwen 3 (BPE), SmolLM2 (BPE,
  another pre-tokenizer, Llama architecture) and Gemma 3 (SentencePiece).
  It passes all of llama.cpp's own tokenizer cases for Qwen 2, GPT-2 and
  Llama 2, and matches llama.cpp token for token on a corpus and for every
  token of the vocabulary (with and without special tokens) on SmolLM2-135M
  and Gemma 3 270M, and on tiny zero-weight Qwen 3 and Llama 2 models that
  CI builds from llama.cpp's test vocabularies. The llama.cpp backend keeps
  tokenizing with llama.cpp; the candle backend will use `aie-tokenizer`.

**Phase 1: correctness and speed spike (go/no-go).** Under `spikes/candle/`,
run Qwen3 dense and Qwen3-30B-A3B through candle on CPU and on one V100,
single sequence. Gates:
- Greedy output matches llama.cpp for the first 64 tokens on a fixed prompt
  set; logits agree within a stated tolerance.
- Decode and prompt speed against llama.cpp on the same quant, on CPU and
  GPU. **The CPU MoE number decides it**: hybrid GPU+RAM placement means
  experts run on the CPU, which is where ggml is strongest. If candle is far
  behind, stop and reassess (see risks).

*Status (2026-12-13): CPU gate passed after fixes, with a known remaining gap
(about 0.75 times llama.cpp decode)*
([spikes/candle/README.md](../spikes/candle/README.md)). Qwen 3, SmolLM2 and
Gemma 3 (all Q8_0) and the real Qwen3-30B-A3B (Q4_K_M) match llama.cpp up to
near-ties, on CPU and GPU, once a candle bug is fixed (its quantized Gemma 3
uses SiLU where Gemma uses GELU) and the qwen3moe dtype F16 fix is in. candle
has no CPU MoE (its fused MoE is CUDA-only), so the spike adds a simple one
that runs all selected experts of a layer as two pool jobs. On an AVX-512 VNNI
machine candle's CPU MoE decodes at about 1.1 to 1.3 times llama.cpp. On a
Ryzen 7 5800X (AVX2 only) with the real 30B at Q4_K_M, the fixes moved decode
from about 0.45 to about 0.75 times llama.cpp, prefill from 0.15 to 0.6 to 1.0
times, and warm-up from 26 s to 12 s. The new MoE path is as accurate as the
old one against an F64 reference. On one V100-class GPU the 30B decodes at
about 0.45 times llama.cpp. llama.cpp stays the default until phase 5.

Carried into phase 2b as tracked work:
1. Idle-worker and caller-thread barrier waits: the calling thread sits out of
   jobs, so use fewer, larger jobs and fuse QKV.
2. Cache the thread count instead of calling `num_cpus` on every call (a
   candidate upstream candle issue).
3. Route Q4_K matmuls through the repacked tile kernels, or quantize the
   activations once per token.
4. Faster AVX2 kernels later, if still needed.

**Phase 2: `aie-candle` backend, one sequence.** Dense and MoE, per-tensor
placement across GPUs and RAM, split GGUF through `aie-gguf`, verification by
construction, memory accounting from our own allocations plus CUDA's free
memory. Selectable per model (`backend = "candle"` in the saved placement),
llama.cpp still the default. The planner's `aie_plan::llama` compile step gets
a sibling that emits a candle placement map; the intent and plan formats don't
change.

*Status.* Phase 2 is split into steps:
- **2b-1 (done): choose the backend per model.** `"backend": "candle"` in an
  intent runs that model on `aie-candle`; absent means llama.cpp. CPU only,
  one GGUF file, everything placed in RAM (anything else is refused with a
  reason). NUMA by affinity only (4g), and the memory table has one Host row
  (weights plus an f32 KV cache) instead of llama.cpp's measured one. The
  daemon sets `RAYON_NUM_THREADS` and `CANDLE_NUM_THREADS` when it starts a
  candle worker, because candle reads them once per process.
- **2b-2 (in review): MoE speed**, see below.
- **2c-1 (done): placement plumbing and split files, CPU only.** The engine
  reads split GGUF files (`NAME-00001-of-0000N.gguf`, through
  `aie_gguf::open_shards`) and takes a per-tensor `Placement` (`Place` =
  CPU or CUDA device n; a home place per layer). `aie_plan::candle::compile`
  turns a plan into that map and refuses disk ("can't serve from disk until
  phase 4") and layers split across devices. Our own model code moves the
  hidden state between layers on different places, with rotation tables,
  masks and KV caches per place; a test stand-in (`Devices::all_cpu`) runs
  all of it on the CPU in CI. Memory accounting counts what the loader
  allocates per place, and a dry run predicts the same numbers. The worker
  still refuses GPU places ("no GPU support yet (phase 2c-2)"). Upstream
  `candle-transformers` models take one file and one device, so split files
  or mixed placement always use our own code.
- **2c-2: CUDA.** Create CUDA devices (`Devices::get` already calls
  `Device::new_cuda`), build with the `cuda` feature, let the worker accept
  GPU places and report CUDA's free memory, and check every op in
  `ops.rs` (RoPE tables and masks are built on the host and uploaded, so
  they are fine; the rest are candle ops with CUDA kernels).
- **2c-3 (code done, GPU run unverified): hybrid MoE.** A layer homed on a
  GPU may keep its router and its three expert stacks in RAM (llama.cpp's
  `-ot exps=CPU`): attention, norms, dense parts and KV stay on the GPU, the
  experts run on the CPU through the one-job MoE. Per layer the normalized
  hidden state is copied to the CPU and the result copied back (2 transfers
  per hybrid layer per forward pass, counted by `Weights::transfers`).
  `compile` requires a layer's router and experts on one tier, and that tier
  to be RAM when it differs from the home (experts on another GPU are
  refused); an intent that only places `routed_experts` in RAM is enough, the
  worker moves the router along. Memory rows count experts in Host, the rest
  on the GPU. CI covers it with the `Devices::all_cpu` stand-in (bit-identical
  logits); `scripts/vm-candle-cuda.sh hybrid` and `bench --device cuda:N
  --experts cpu` are the real-GPU check and the speed comparison with
  llama.cpp.

**Phase 2b-2: faster CPU MoE (done in `aie-candle`).** The expert weights are
cut into row chunks, and a layer step runs as two thread-pool jobs (gate/up,
then down) instead of three matrix products per expert, which took candle's
CPU decode on Qwen3-30B-A3B Q4_K_M from about 0.45x to 0.75x llama.cpp and
prefill from about 0.15x to 0.6-1.0x in the spike. Routing is unchanged.
Candle's pool size comes from `CANDLE_NUM_THREADS` / `RAYON_NUM_THREADS`,
which the daemon must set. Still carried on the CPU: the calling thread sits
out jobs and idle workers spin, the activation is quantized per work item
(instead of once per token, or with Q4_K repacked tiles), and the AVX2
kernels are slower than ggml's. Fused QKV is deferred.

**Phase 3: batching and the prefix cache.** Block KV cache, continuous
batching in the worker, the prefix cache under sticky sessions. Lifts the
one-request-per-worker limit; this is what closes #19.

*Status.* Phase 3 is split into steps:

- **3a: block KV cache, rollback for every architecture, own model code as
  the default.** *Done.* The KV cache is a pool of 16-token blocks
  (`crates/candle/src/kv.rs`); a sequence owns a list of block ids, the same
  in every layer. A session has a pool of its own, sized for its context.
  Rolling back to any length works for every architecture (whole blocks past
  the kept start go back to the pool). `qwen3` and `llama` now default to
  our own model code; upstream stays selectable with
  `LoadOptions::model_code` as an escape hatch. The gate for keeping this
  default: speed on the VM within about 10% of upstream, still to be measured.
  The cache is still f32, and attention gathers a sequence's blocks into one
  contiguous tensor per layer and step (a copy; a block-aware kernel would
  avoid it).
- **3b: batched forward** (several sequences in one forward pass, per-row
  positions: `rope_tables_at` is in place for it). *Done.*
- **3c: the scheduler** (continuous batching over one shared pool). *Done.*
  `aie_backend::Engine` / `Request` (submit with callbacks; `Session` stays for
  llama.cpp) and `aie_candle::Model::batcher` (`crates/candle/src/batch.rs`,
  module docs describe the loop). One thread: FIFO queue, admission only when
  the request's worst-case blocks are free (or in evictable retained caches),
  no preemption; each step has one token per decoding request plus a prompt
  chunk of the oldest prefilling one. One retained cache per `cache_key`
  (prefix reuse, oldest evicted first). A failing or panicking step fails every
  request and kills the engine. Per-request prefill/decode times are the wall
  time of the shared steps. Own model code only.
- **3d: worker and daemon** (one worker serving several requests). *Done.*
  The worker has two ways to serve (`Serving` in `crates/worker/src/lib.rs`):
  the queue (one context, requests in turn: llama.cpp, and candle with
  `max_batch` 0 or upstream model code) and the batcher (candle's own model
  code with `max_batch >= 1`). Both stream through `RequestStream`. A hang-up
  sets the request's cancel flag. `StatusReply` carries `max_batch`,
  `active_requests`, `queued_requests` and the KV block counts; the daemon
  treats a copy as having `max_batch` places (`Worker::capacity`), fills one
  copy's places before starting another, and `ps` shows `active`, `max_batch`
  and `queued`. Config: `max_batch` (default 4 since the VM benchmark; 1
  serves one request at a time) and `kv_tokens` (default `n_ctx * max_batch`). The
  memory accounting counts the pool, not `n_ctx`. `anonymous_cache = false`
  sends `no_retain`, so such requests leave nothing in the batcher's cache.
  If the batcher dies (a failing step, or a panic in a kernel that poisons
  candle's global thread pool) the worker answers with an error and exits;
  the daemon starts a new one with the next request. VM benchmark
  (`scripts/vm-candle-batch.sh`, Qwen3-30B-A3B Q4_K_M, total tok/s at
  1/2/4/8 requests): GPU 69.5/76.6/90.1/93.9, CPU 10.0/12.1/14.5/16.6, so
  the default `max_batch` is 4.

**Phase 4: the disk tier and expert placement.** Hot-expert cache, streamed
cold experts, per-expert placement in the planner and the UI, NUMA binding.
One PR per step, ordered "make it work, then make it good": 4a-4g are
correctness and completeness (slow I/O is fine), 4h is speed.

*Starting point.* llama.cpp: `Tier::Disk` is the mmap'd file, the kernel
decides (`BufDest::Cpu`, residency by `mincore`); the planner shares a
subsystem between tiers a whole layer's tensor at a time; `expert_cache_bytes`
is a GPU budget for llama.cpp's own expert cache; `host_node` binds the host
side to a NUMA node (`crates/worker/src/numa.rs` through the `aie-sys`
wrappers). candle today: `compile` refuses `Tier::Disk` (`CompileError::Disk`),
the worker warns that `host_node` is ignored, and the loader reads each tensor
whole. Experts are stacked tensors `ffn_{gate,up,down}_exps`
`(n_expert, rows, cols)`: expert `e` is one contiguous byte range of each stack
(`Anatomy::bytes_per_expert`). On the CPU, `moe.rs` holds
`Experts::Chunked(Vec<Expert>)`, one entry per expert, so mixed residency fits.
On CUDA, `Ffn::FusedMoe` (`FusedMoeGGUF`) takes the whole stack as one tensor,
so per-expert residency does not fit. Hybrid (GPU attention, RAM experts) runs
the same CPU `Moe`.

*Design.* Disk means the bytes stay in the GGUF. A cold expert is fetched with
`FileExt::read_exact_at` into a `Vec<u8>` and chunked as today: no `mmap`, no
`unsafe`. A `Disk` share of `routed_experts` means "this many experts have no
RAM of their own"; the engine, not the user, picks which (D6). For candle,
a new Intent field `expert_ram_cache_bytes` (serde default 0) is the RAM budget
of the hot cache serving them; `expert_cache_bytes` stays llama's GPU budget
and candle ignores it.

*Positioned reads, not mmap (decided for now).* Candle's quantized tensors copy
bytes out of the source, so mmap gives no zero-copy. Every mmap API (memmap2,
mmap-rs, rustix `mm`) needs `unsafe` because another process can truncate the
file; the "safe" wrappers (fmmap, mmap-guard, safe-mmap) only hide that
assumption. So reads stay `read_exact_at`. The double caching (page cache plus
hot cache) is fixed in 4b with `posix_fadvise(DONTNEED)` via rustix. 4a and 4b's
VM runs add a plain-read vs mmap comparison (llama.cpp's mmap'd disk tier is the
mmap reference). Revisit as one small `FileMap` in `aie-sys` once our own
kernels read `&[u8]` directly; the owner decides then.

**4a: streamed cold experts, whole layers, CPU path.**
- Goal: experts on disk run, with the same logits as in RAM, and no cache
  (every selected expert is read every step). Any model larger than RAM runs.
- Code: `aie-plan/candle.rs`: `compile` accepts `Tier::Disk` for `ffn_*_exps`
  only (everything else on disk stays refused, with the reason; the router
  stays in RAM). `aie-candle`: `Loader` keeps an `Arc<File>` per shard and each
  stack's offset; `moe.rs` gets `Experts::Streamed`, which reads the selected
  experts in a pool job, then runs the two compute jobs. Hybrid GPU/disk comes
  free (same `Moe`); `FusedMoe` on a GPU refuses disk with a reason.
  `accounting.rs`: a `disk` row and scratch for one layer's selected experts.
  `candle_backend.rs`: drop the disk refusal.
- CI: tiny `qwen3moe` GGUF (`tests/common`): bit-identical logits, experts in
  RAM vs disk, via `Session`, the batcher and `Devices::all_cpu` hybrid;
  `compile` tests; a `Source` wrapper over `read_exact_at` counts bytes read
  (only selected experts), plus the short-read error path.
- VM: Qwen3-30B-A3B with cgroup `memory.max` 10 GiB, experts on disk; the first
  number (expected far below llama.cpp, which has a page cache).

**4b: the hot-expert cache.**
- Goal: recently used experts stay in a bounded RAM cache.
- Disk reads run on a dedicated reader thread (std thread plus channels), so
  candle's pool threads wait for results instead of making syscalls. After
  each streamed read, `posix_fadvise(DONTNEED)` on that byte range (rustix,
  safe, errors ignored).
- Code: `crates/candle/src/cache.rs`: `ExpertCache` keyed by (layer, expert),
  LRU, `Arc<Expert>` entries (an eviction cannot free what a running job
  holds), single-flight reads. Counters: hits, misses, bytes, read time.
  `expert_ram_cache_bytes` is its budget; `accounting.rs` counts it in the Host row
  so the daemon's fit check sees it; the worker's status carries the counters.
- CI: eviction order, budget never exceeded (tiny budgets), single-flight under
  threads, `fadvise` best-effort and switchable, reader-thread failure gives
  an error not a hang, budget 0 = 4a, logits unchanged for any budget, counters over the
  worker socket test.
- VM: hit rate and tok/s against budget (0, 4, 8, 17 GiB), with and without
  `fadvise`, and plain reads vs the mmap'd llama.cpp disk tier.

**4c: per-expert placement in the planner.**
- Goal: "experts: 60% RAM, rest disk" splits experts inside a layer, not
  whole layers.
- Code: `Plan` gets `expert_tiers: BTreeMap<u32, Vec<Tier>>` (`serde(default)`,
  so saved plans load); `planner.rs` splits a layer's `RoutedExperts` share by
  `bytes_per_expert` when shares do not fit whole layers; `candle::Map` carries
  it; `fit.rs` counts bytes from it; `compile` refuses per-expert GPU shares
  (until 4e). `aie-candle` `Placement` takes per-layer residency and `Experts`
  becomes per-expert `Resident | Cold`. The first rule picks the lowest
  indices (deterministic, so tests are exact); 4d replaces it.
- CI: planner property tests (shares add up, counts within one expert of the
  request, old plans unchanged), `compile` round trip, tiny model with half the
  experts resident: same logits, bytes read only for cold ones, predicted
  accounting equals allocated (the existing test).

**4d: which experts are hot.**
- Goal: keep the experts the model really uses, not the first N.
- Code: per-expert decaying usage counts in `Moe` (count halves every N
  steps, so old habits fade); a profile file in the daemon's state
  directory keyed by model hash, written on unload and periodically; at load
  the expert choice reads it (`aie_plan::candle::Hints`); with none, 4c's rule.
  The cache admits an expert only if its decayed count beats the coldest entry (a long
  prefill touching everything must not flush it).
- CI: profile round trip; a tiny model with a biased router ends with its hot
  experts resident and reads fewer bytes on the second run; scan-resistance
  test on the cache.
- VM: hit rate on a mixed prompt set (chat, code) vs the 4c rule.

**4e: per-expert GPU placement.**
- Goal: the hot experts of a layer live on a GPU, the rest on CPU or disk.
- Design: at load, build a compact stack of the hot experts (4d's hot set) on
  the GPU, `(slots, rows, cols)`; a lookup tensor maps expert id to slot (or
  "not here"). Per step the GPU runs the routed tokens whose experts have a
  slot, the CPU runs the others, and the partial outputs are added. Experts may
  be split across both GPUs, one stack per device. The stack is built once at
  load, never rewritten.
- Expected to need no `unsafe` and no candle patch. A spike confirms it first
  (stack build from `QTensor` slices, id remap before `FusedMoeGGUF`, partial
  sum); if it fails, report to the owner before going further.
- Code: `Plan.expert_tiers` carries GPU tiers; `compile` stops refusing them;
  `moe.rs` gets the split path; `accounting.rs` counts the GPU stacks.
- CI: tiny model on `Devices::all_cpu` standing in for GPUs: same logits for
  any hot set; the lookup remap; two-device split. VM: V100s.

**4f: API and UI.**
- Goal: the user sees and edits all of it on candle models.
- Code: daemon plan view (`api/aie.rs`): per-expert tier counts, cache budget,
  live cache stats; `expert_ram_cache_bytes` is its own field, shown only for candle. `ui/`: `edit.svelte.ts` and `pending.ts` already carry
  `subsystems` and `expert_cache_bytes`; add `expert_ram_cache_bytes`, enable the Disk slider and cache size
  for candle, add a per-layer strip of resident/cold experts to `ModelCard`,
  show bytes streamed and hit rate beside `RamBar` (our cache is owned memory,
  not fuzzy page cache). Update `reference/placement-guarantees.md`: the candle
  disk tier is reads we make; the page cache under them is still the kernel's.
- CI: daemon API tests with a fake status, `pending.test.ts`, a `demo.ts`
  candle MoE fixture.

**4g: NUMA binding for candle.**
- Goal: `host_node` (and the automatic choice) works: threads and memory of the
  host side on one node.
- Route: pin with rustix's safe `sched_setaffinity` (in `aie-sys`; the affinity
  call there already uses rustix, and any remaining raw libc affinity call is
  replaced, removing existing `unsafe`). Pin before loading and rely on first
  touch for memory placement, so no `set_mempolicy` for candle (the llama path
  keeps its own until Phase 5). Call `numa::choose` and the pinning in `prepare`
  before loading; pool threads inherit the affinity if it is set before the
  pool starts, else a `start_handler` pins them.
- CI: the fake-sysfs tests; a worker test that the candle path reports
  `numa::Applied` and the "ignores host_node" warning is gone. The VM has one
  node, so these are correctness tests only; real measurement needs a
  two-socket machine.

**4h: speed (each item kept only if it wins on the VM).**
- Overlap I/O with compute: reader threads fetch the experts the next prompt
  chunk will need, or the previous step's experts for the next layer; a wrong
  guess costs one wasted read, never correctness.
- Fewer, bigger reads: one read per expert when the three matrices are
  adjacent, file order, a whole layer's stack in one sequential read during
  prefill. No O_DIRECT (needs aligned buffers).

*Acceptance (VM, Qwen3-30B-A3B Q4_K_M; candle vs llama.cpp under the same
cgroup `memory.max`; Qwen3-0.6B for smoke runs only).* Baseline in 4a:
llama.cpp with experts on the disk tier at 10 GiB and at 24 GiB, decode and
prefill tok/s, warm and cold (`drop_caches`). Targets: cache at least the
model's size: decode within 5% of candle with experts in RAM; 8-10 GiB cache:
decode at least 0.8x llama.cpp at the same RAM, hit rate above 80% on a chat
prompt set after warm-up; first token with everything cold within 1.2x of
llama.cpp; GPU attention + disk experts (V100, 8 GiB cache) at least 0.8x
llama.cpp `-ot exps=CPU` on the mapped file. Logits equal the all-RAM run at
every step (in CI on tiny models).

*Open questions for the owner.* (1) A daemon-owned profile file per model:
acceptable new state? (2) The tiny test models take their vocab from
`vendor/llama.cpp/models`; Phase 5 needs a replacement fixture. Decided: mmap
deferred (see above), per-expert GPU placement in scope (4e), NUMA via rustix
pinning and first touch, separate `expert_ram_cache_bytes`.

**Phase 5: candle by default, then remove llama.cpp.** After a release on
candle by default with llama.cpp as the fallback, delete `crates/llama`,
`vendor/`, `patches/`, the C++ fit shim, bindgen and cmake. Then prune
`aie-sys` wrappers that only served llama.cpp (`AnonMap::from_raw`, the
buffer-type `mmap`/`mlock` paths, `mincore` residency if the disk tier no
longer maps the file).

## What stays

| Part | Fate |
|---|---|
| `aie-gguf` (incl. split files), `aie-anatomy` | Kept; the anatomy parser becomes the loader's index |
| `aie-plan` planner, intents, saved placements | Kept; only the compile target is new |
| Daemon, store, router, lifecycle, gRPC worker protocol, UI | Kept unchanged |
| Chat templates (minijinja), tool and thinking parsing (PR #40), sampling defaults (#15) | Kept; already backend-independent |
| Sticky sessions (#18, #43) | Routing kept; the cache they reuse moves from llama.cpp's KV to ours |
| Memory estimator | Kept, and becomes authoritative: the llama.cpp dry run (`common_fit_measure`) is replaced by our own arithmetic checked against what we actually allocate |
| Auto-placement (`common_fit_params`) | Replaced by our planner's own fit |
| `aie-sys` | Kept, smaller |

## Risks

- **CPU speed.** candle's CPU quantized matmul has historically trailed ggml.
  Phase 1 measures it before anything depends on it. Fallbacks, in order:
  contribute to candle's CPU kernels (candle has no written policy on
  AI-assisted contributions and has merged PRs co-authored with Claude, e.g.
  #3400, #3944, #4039, unlike llama.cpp's rules in D3); write our own
  quantized dot products with pulp and plug them in as safe candle custom ops
  (see "Libraries outside the AI ecosystem"); keep llama.cpp only for
  CPU-heavy placements until one of those catches up.
- **Quant coverage.** candle reads F32, F16, BF16, Q4_0/1, Q5_0/1, Q8_0/1 and
  Q2_K–Q8_K. It does not read the IQ* types or MXFP4, which some popular
  uploads use. The store should say so when a model is pulled, not fail at
  load. Extra types can be added on the CPU as our own dequantizers (scalar,
  then pulp); on the GPU as dequantize-then-cuBLAS until a real kernel exists.
- **V100.** bf16 kernels are compiled out below sm_80, so models run in f16;
  flash-attention crates need sm_80 and aren't usable, so attention is
  unfused (cuBLAS matmuls plus softmax), which costs memory and speed at long
  contexts. Nothing outside the AI ecosystem fixes this; a fused kernel is
  our own work. Phase 1 measures it on the V100s.
- **Architecture code is ours now.** Each new family is model code we write
  and test (D4's caveat). Mitigated by adapting candle-transformers and
  mistral.rs code, which already cover most families, but it's real work per
  family and the reason v2 ("any HF model") still needs a second backend.
- **candle is pre-1.0.** API churn between minor versions; pin it and upgrade
  deliberately, as with llama.cpp today but without the bindings.
- **Unsafe moves, it doesn't vanish.** candle-core and cudarc contain unsafe
  code; we trust them instead of writing our own. That's the trade this plan
  makes on purpose: they are widely used and maintained by others, and our
  code stays reviewable.
- **Batching is real work.** The scheduler and paged KV are the largest new
  code. mistral.rs's scheduler is the model to follow.

## Sources

- candle 0.11.1 crate source (crates.io, 2026-10-31): `candle-core/src/quantized/`,
  `candle-nn/src/{moe.rs,attention/}`, `candle-transformers/src/models/quantized_qwen3*.rs`,
  `candle-kernels/build.rs`
- mistral.rs 0.8.1 crate source (crates.io, 2026-04-02): `src/device_map.rs`,
  `src/gguf/`; project README: <https://github.com/EricLBuehler/mistral.rs>
- xInfer README: <https://github.com/guoqingbao/xinfer>
- Burn-LM announcement: <https://burn.dev/blog/burn-lm-announcement>
- CubeK 0.4.0-pre.3 and cubecl 0.12.0-pre.3 crate sources (crates.io, 2026-11-30); Burn 0.22 release notes: <https://newreleases.io/project/github/tracel-ai/burn/release/v0.22.0>
- pulp 0.22.3, vulkano 0.35.2, wgpu-types 31.0.1, cudarc 0.19.10 crate sources
  (crates.io); crates.io metadata for gemm, faer, matrixmultiply, ndarray,
  spirv-std, cust
- tokenizers 0.23.2 crate manifest (default features `onig`, `esaxx_fast`)
