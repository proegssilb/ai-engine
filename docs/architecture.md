# Architecture breakdown

How the MVP is put together. It follows the decisions in
[decisions.md](decisions.md): a Rust control plane (D3) over llama.cpp (D5),
with users placing by size and tier (D6). Features it serves are in
[features.md](features.md). Decisions taken on 2026-11-15 are listed at the end.

## Shape

```
            CLI ──┐                   ┌── Web UI (placement view)
                  ▼                   ▼
 ┌─────────────────────── daemon (supervisor) ───────────────────────┐
 │  API server ── request router ──────────────┐                     │
 │       │                                     │                     │
 │  model store   hardware inventory   lifecycle manager             │
 │       │               │                     │                     │
 │  anatomy parser ─► memory estimator ─► placement planner          │
 │                                             │ plan                │
 └─────────────────────────────────────────────┼─────────────────────┘
                                               │ IPC (spawn, plan, requests, reports)
                         ┌─────────────────────┴─────────────────────┐
                         ▼                                           ▼
                  worker: model A                             worker: model B
                  llama.cpp backend                           llama.cpp backend
                  placement verifier                          placement verifier
```

One daemon, one worker process per loaded model. A crash in llama.cpp or in our
buffer-type code takes down one model, not the control plane (D3).

## Components

### Daemon (supervisor)

| Component | Job | Notes |
|---|---|---|
| **API server** | OpenAI-compatible HTTP API, the UI's API, serves the web UI | Streaming responses |
| **Request router** | Sends requests to the right worker, loads the model first if needed, queues | MVP: one request at a time per worker; a placement can ask for several copies of a model, and requests go to an idle one (#17). Temporary; the worker protocol must allow several in flight |
| **Lifecycle manager** | Starts, stops and restarts workers; keep-alive; frees memory for a new model | Placement changes mean a reload |
| **Model store** | Downloads, lists, removes models; one store directory per disk. Sources: Hugging Face shorthand, OCI registries, local files | Content-addressed blobs, as in OCI. Where a file sits *is* its disk tier |
| **Hardware inventory** | GPUs (memory, PCIe link), RAM per NUMA node, disks; refreshed live for the UI | NVML or ggml device API; sysfs for NUMA |
| **Anatomy parser** | Reads GGUF metadata and tensor names; groups tensors into subsystems with sizes; per architecture family | Tensor names already map to subsystems (D2) |
| **Memory estimator** | Weights per subsystem + KV cache + scratch (compute buffers, op-offload scratch on GPU 0) + expert cache | Cross-check with llama.cpp's own dry run if available |
| **Placement planner** | Turns intent (sizes per tier) into a concrete plan. Auto-place on llama.cpp is its own fit (`common_fit_params`; candle's is `aie_plan::auto`), whose output (tensor split + overrides) is already a plan in our format | The fit is in llama.cpp's C++ `common` library, not the C API: call the `llama-fit-params` tool or a few-line C wrapper |
| **State store** | Settings and saved placements as files users can edit; model index (and later metrics) in SQLite | Behind one storage interface, so SQLite can be swapped for e.g. PostgreSQL |

### Worker (one per loaded model)

| Component | Job |
|---|---|
| **Backend** | Implements the `Backend` trait over llama.cpp through FFI (whisper.cpp later) |
| **Rust RAM buffer** | The buffer type from the spike: pinned, mlocked, NUMA-bound host memory |
| **Placement verifier** | After loading, records where every weight really is (from the spike's `verify.rs`) and reports it with the plan's differences |
| **Metrics reporter** | Throughput, memory per device, disk-tier residency, cache hit rate |

## The placement pipeline

```
 user intent                 concrete plan                     backend settings
 ───────────                 ─────────────                     ────────────────
 "experts: 10% GPU 1,        layers 0-4 experts → CUDA1        tensor_buft_overrides
  80% RAM, 10% disk"   ──►   layers 5-42 experts → pinned ──►  (regex → buffer type),
 "attention: GPU 0"          layers 43-47 experts → mmap        n_gpu_layers, tensor_split,
                             attention → CUDA0                  moe_cache_size, no_host,
                             expert cache: 0                    op_offload, use_mmap
                             budget check: fits ✓
```

1. **Intent** is what the UI edits: per subsystem, a size or share per tier
   (D6).
2. **The planner** turns shares into whole layers (or an expert-cache size), adds
   KV cache and scratch, and checks the fit on every device. It returns either
   a plan or the reason it doesn't fit.
3. **The backend compiles** the plan to its own settings. It makes one
   deliberate choice, "allow CPU repacking or not", which sets `extra_bufts` and
   `no_host` together: repacking only happens with both on, and it copies the
   affected weights out of the placement the rule asked for (D4). Otherwise
   `no_host` stays at its default; with mmap on it changes nothing.
4. **The worker loads, verifies and reports.** The UI shows the verified
   placement, not the plan. A mismatch is a bug, and the same check runs as a
   regression test when llama.cpp is upgraded.

## The `Backend` trait (sketch)

The serving half of this exists as `aie-backend` (phase 0 of
[backend-replacement.md](backend-replacement.md)): a `Model` trait
(tokenize, render a token) and a `Session` trait (context size, clear,
generate), which the worker serves through. The placement half below is
still a sketch: loading, compiling a plan and checking it are llama.cpp code
in the worker until a second engine needs them.

```rust
trait Backend {
    /// What this backend can place, and how finely (whole layers, cache size, ...).
    fn capabilities(&self) -> Capabilities;
    /// Plan → backend settings; errors if the plan asks for something unsupported.
    fn compile(&self, plan: &Plan) -> Result<BackendConfig>;
    fn load(&mut self, model: &ModelFile, cfg: &BackendConfig) -> Result<Loaded>;
    fn verify(&self, loaded: &Loaded) -> PlacementReport;
    fn generate(&self, loaded: &Loaded, req: Request) -> Stream<Token>;
    fn metrics(&self, loaded: &Loaded) -> Metrics;
}
```

The UI greys out what `capabilities()` says the backend can't do (D3).

## Request path

`client → API server → router → worker (IPC) → backend → tokens streamed back the same way`

## Starting a model

`router sees a request for an unloaded model → lifecycle manager picks the
saved or auto plan → memory estimator checks it fits (unloading idle models if
needed) → worker spawned with the plan → load → verify → report → requests flow`

## What comes from the spike

- **Rust RAM buffer** (`spikes/placement/src/pinned.rs`), bindings via bindgen,
  the llama.cpp build via the `cmake` crate.
- **Placement verifier** (`spikes/placement/src/verify.rs`), with the fixes Fable's
  review found: count only selected experts in copy volume, don't double-count
  expert-cache tensors, attribute copied tensors to their original weight.
- **The list of llama.cpp settings that must be set deliberately** (D4).

## Decisions

Decided (2026-11-15):
- **IPC between daemon and workers: gRPC (tonic) over a Unix socket.** Runtime
  overhead is negligible next to token times (microseconds against 7–70 ms per
  token), and nothing large crosses the connection. It brings streaming,
  cancellation and many requests in flight, which lifting the MVP's
  one-request limit needs.

- **Web UI: a TypeScript single-page app**, built to static files and embedded in
  the binary. The placement editor's drag-and-drop needs rich client-side
  interaction.

- **State: files for what users edit, SQLite for what the daemon indexes.**
  Settings and saved placements are readable files users can edit and version;
  SQLite holds the model index and, later, metrics history. SQLite must be
  swappable for a server database (e.g. PostgreSQL): all database access goes
  through one storage interface, queries stay in portable SQL, and the tests
  run against both.

- **Memory estimation: both, cross-checked.** Our own arithmetic answers the UI
  instantly while users drag; llama.cpp's dry run (`no_alloc`) is the
  authoritative check before applying; the verified numbers after loading
  correct our arithmetic. A disagreement is a bug. (llama.cpp's per-device
  breakdown is in an internal header, `llama-ext.h`, or in the logs, so read it
  with the same suspicion as the placement log.)

- **One worker process per model** (D3). Loading spawns, unloading exits, so
  memory comes back cleanly and a crash takes down one model. Each process pays
  for a CUDA context on every GPU it uses (280 MiB measured on a V100), which the
  memory estimator and the checks include.

Consequence to live with, not a choice: **llama.cpp stays pinned.** The Rust
buffer depends on an internal header (`ggml-backend-impl.h`), so every upgrade
means regenerating bindings and running the placement regression test.

## As built (2026-11-15)

Where the first implementation refined the design above:

- **The daemon never initialises CUDA.** Anything that needs the devices runs
  in a worker: llama.cpp's fit (auto-place), and planning a saved intent
  (which needs the GPU count and free memory). A worker therefore takes one of
  three placements: `Auto` (llama.cpp's fit, resolved into a plan), `Intent`
  (planned, fit-checked and compiled in the worker; refused with the reason if
  it doesn't fit), or `Planned` (already compiled). Every load is then verified
  weight by weight against its plan, and the worker's `Status` carries both.
- **The fit shim is the only C++** (`crates/llama/shim/fit.cpp`), linked into
  the worker, as decided in D3's exception.
- **Saved placements are files** (`AIE_HOME/placements/<model>.json`, the
  intent as JSON). The model index is the store's manifests for now; SQLite
  arrives with the first thing that needs queries (metrics history).
- **Worker sockets live in `$XDG_RUNTIME_DIR/ai-engine` or `/tmp/aie-<uid>`**,
  not under `AIE_HOME`: Unix socket paths max out at about 108 bytes.
- **llama.cpp links statically, in dependency order**, through
  `rustc-link-lib` (link arguments don't reach dependent crates). The CUDA
  runtime and cuBLAS stay dynamic, as does cuRAND, which candle uses. Its CUDA
  bindings also name NVRTC to the linker, but the binary doesn't need it.
- **Machine view without CUDA in the daemon:** a short-lived `ai-engine probe`
  subprocess reports devices as JSON (cached a few seconds).
- **Memory: estimate, then dry run.** The worker checks an intent with our
  estimate first (instant, also what the UI shows), then runs llama.cpp's dry
  run (`common_fit_measure`, `no_alloc`) with the exact load parameters and
  refuses the plan if a device would overflow. The measured per-device
  breakdown is in the worker's status. llama.cpp's fit and dry run swap the
  global logger, so the shim's two calls are serialised per process.
- **Which engine** (`backend` in the intent; absent is automatic) is decided
  once per load by the worker, the only process with CUDA, in
  `crates/worker/src/engine.rs`, for the load and the dry run alike. A chat
  model goes to candle when its headers say candle computes all of it
  (`aie_candle::support`) and either the saved placement fits or
  `aie_plan::auto::candle_layout` finds one; llama.cpp is asked nothing about
  such a model. Otherwise llama.cpp loads it, and the status says why. The
  layout shrinks candle's KV pool (4, 2, 1 contexts) before moving any of the
  model off a GPU, unless the user set `max_batch` or `kv_tokens`. Choosing
  counts the whole prediction, estimates included (`choose_layout`,
  `choose_pool` in `candle_backend.rs`); each GPU is asked once, and its
  context released, so an unused GPU keeps none of the worker's memory.
- **Embedding models** (a pooling type in the GGUF header) always load on
  candle: the daemon, which reads the header and caches the answer, sets the
  placement's backend if it asks for llama.cpp. The worker then serves `Embed` (one raw vector per
  input, streamed in order) instead of `Generate`; the daemon normalizes.
- **A model is a GGUF file or a bundle** (a safetensors folder: `config.json`,
  tokenizer and weights), installed by pulling its repo or with `add DIR`.
  The manifest says which (`format`, and `architecture` for a bundle), and the
  daemon and worker dispatch on that, never on the name. The bundle
  architectures are `whisper`, `parakeet_tdt` and `gradium_phonon_tts`.
- **Speech to text** runs in the same one-worker-per-model process, without
  llama.cpp: the daemon decodes the upload (`aie-audio`, safe Rust, bounded
  threads and memory, before a model is loaded) and streams 16 kHz samples to
  the worker's `Transcribe`, which answers segment by segment (`aie-speech`,
  on candle). The daemon, the messages and the worker see one interface,
  `SpeechToText`: 16 kHz samples in, segments out. Whisper and Parakeet
  implement it, and only the `Listener` table names them by `model_type`. A
  bundle is placed whole, in RAM or on one GPU; its memory rows come from the
  speech crate's own figures.
- **Text to speech** is the same kind of worker, behind one interface,
  `TextToSpeech`: text in, mono samples out. Phonon and Orpheus implement it, and
  only the `Talker` table names them by `model_type`; the table also lists a model's
  voices from its files and caps its CPU threads. `Speak` streams 32-bit float
  samples as the model makes them, then one `done` with the token and frame
  counts. One request computes at a time. The daemon takes the samples as they
  come (so a slow client holds neither the model nor the connection to the
  worker), keeps at most 32 such requests, and encodes them (`aie-audio`) as
  the client reads. It sends no headers before the first audio, and breaks the
  connection if something fails after. Voices are listed from the files'
  headers, without loading.
- **The shim has two functions:** the fit and the dry run, both from
  llama.cpp's `common` library.

How each placement promise in the UI is held and checked (weights, RAM tier, disk tier, host socket): [reference/placement-guarantees.md](reference/placement-guarantees.md).

## Memory usage

Totals are measured from outside the worker, not added up from what it thinks
it allocated (`crates/daemon/src/usage.rs`).

- GPU: NVML's used memory for the worker's pid, per GPU. NVML's GPUs are
  matched to CUDA's by PCI bus id, since their order differs.
- RAM: `RssAnon + RssShmem + HugetlbPages` of `/proc/<pid>/status`. Mapped
  files (`RssFile`) are reported apart.
- The worker's own rows only split a total into weights, context and compute,
  in that order and never past the total; the rest is `other`. Parts the
  engine can only guess at (candle's scratch) stay in `other` and are named
  in `in_other`.
- Where nothing can be measured, the figure is the rows' sum (plus a CUDA
  context per GPU) and is marked `estimated`.

### Refusing what won't fit

A load is refused only on its firm need: weights, KV cache and live state,
and the CUDA context where the free figure doesn't already lack it. What may
never be needed (`soft` in each memory row) only warns, so a model that runs
today isn't refused for a figure it never reaches:

- on a GPU: candle's scratch estimate, the vision scratch and the owned decode
  path's graphs;
- in RAM: the hot-expert cache (a budget that fills with use), the buffers
  that read experts from disk (an upper bound, and passing), snapshots of
  recurrent state, and the vision tower;
- an embedding model's whole context: its pool is sized to each request.

An unbatched chat model's pool, made at its first request, counts as firm, as
does a speech model's working memory. Unknown free memory never refuses.

- A candle worker checks the dry run's rows before it allocates anything,
  against what the driver says is free (with its context already open) and
  `MemAvailable`.
- The placement check (`/api/aie/placement/check` and `apply`) uses NVML's
  free figures, adds a CUDA context per model and GPU (listed in each
  device's `runtime`), and counts what unloading frees as the loaded copies
  are measured to hold. It answers `problems` and `warnings`.
- llama.cpp loads are checked by the estimate and its dry run, as above.
- Loads run one at a time, so each sees what the one before took. Memory
  taken only later (scratch, the expert cache, a KV pool made at the first
  request) still looks free to the next load.
- The daemon reads the GPUs' PCI bus ids, which takes a probe with a context
  on every GPU, under the load lock, never beside a load.

## When a step or a worker fails

The candle batch engine survives a step that runs out of GPU memory: the
requests of the step feed their tokens again, one request a step for a while
(`crates/candle/src/batch.rs`, "Running out of GPU memory"). Any other failed
step, or running out again and again, fails every request and ends the worker,
and the next request starts a new one. A stream that loses its worker ends with
an error in the API's own shape. The daemon reports a worker that exited by
itself on its stderr, and keeps the last 3 logs of each worker
(`logs/<model>.log.1` to `.3`).

## The owned GPU decode path

Unless `AIE_OWNED_DECODE=0`, the engine runs the decode step of a Qwen 3 MoE model on one GPU
(batch of one sequence, every layer and expert resident) as a fixed list of
launches into buffers allocated once, recorded into a CUDA graph and replayed
per token (`crates/candle/src/owned.rs`, launches in `aie_kernels::owned`).
Candle's path for the same token is about 1,540 launches that each allocate
an output, six host uploads and no graph; the owned path is about 1,110
launches (23 per layer, 3 for the head), two uploads, one replay and one
read-back of the logits. Everything else (prefill, batches, other models,
anything the gate refuses) takes the candle path unchanged, and the KV pool
and sequence bookkeeping are shared, so a sequence may switch between the
two mid-way. Qwen 4 (`qwen4exp`) also runs here, and in a batch each of its
sequences that adds one token takes an owned step in turn, so several replies
share the speed of one. It logs once to stderr whether it is on and, if not, why.

Per token the host dequantizes the embedding row (as before), computes the
rotation row, and uploads `[embedding | cos | sin]` and `[slot, len, rows]`
into fixed device slots. Nothing a kernel takes by value changes from token
to token: the attention kernels' grid, strides and `max_len` belong to the
256-key bucket (a graph per bucket, captured lazily after one eager step has
loaded every module), and the length, the pool rows and the new token's slot
are read from device memory.

What it reuses and what is new:

- **candle's PTX, reused through our `Kernel` trait, not copied**:
  `rmsnorm_f32`, `rope_f32`, `quantize_q8_1`, `mul_mat_vec_{q8_0,q4_K,q5_K,q6_K}_q8_1_cuda1`
  (the quantized matvec candle's own `QMatMul` runs through FFI; the PTX
  version is the same CUDA code, so the numbers may differ at rounding level).
- **cudarc, safe API**: `CudaSlice::alloc_zeros`, `memcpy_htod`,
  `CudaStream::begin_capture` / `end_capture` / `CudaGraph::launch`.
- **our earlier kernels, as they were**: top-k softmax routing, the `moe_ffn`
  quantize / gate-up / down launches, the decode attention (gather, kv_max,
  llama.cpp's `flash_attn_tile`, combine).
- **new, in `crates/kernels/cuda/owned_decode.cu`**: residual add, the router's
  f32 matrix-vector product (replaces a cuBLAS call), and one kernel that
  rounds q to f16 and appends the new f16 k and v to the pool at a slot read
  from the device.
- **duplicated work the spike does not remove**: the attention gather copies the
  whole cache into padded buffers in every layer, and the q/k norms and
  rotations are separate launches. The step is launch-bound no more, but it
  is not yet a lean decode kernel set.

Graphs hold GPU memory outside candle's memory pool, so at most 8 are kept (about 30 MiB each on Qwen4)
(`AIE_OWNED_MAX_GRAPHS`), the least recently used going first.
`AIE_GPU_MEM_LOG=<seconds>` logs the driver's free and total memory, the
graph count and what the batcher holds; free memory falling with the graph
count points at them.

## Presets

As built (`crates/daemon/src/presets.rs`). A preset is a JSON file in
`$AIE_HOME/presets/`, and `active-preset` names the one to activate again at
start. The daemon keeps the version it activated, so editing the file changes
nothing until the next activation.

- Every request gets its worker through `Daemon::lease`, which also decides
  whether to switch preset. During a switch it takes a running copy with enough
  context, or waits.
- A switch runs on its own task, so a client leaving doesn't stop it halfway,
  one at a time and never beside a placement apply, holding the loading lock.
- It first resolves every model, dry-runs what has to load with what leaves
  counted as free, and checks the explicit placements together. A refusal
  changes nothing.
- Then loads that were queued decide again (a generation number), and it loads
  what fits as checked, drains and stops what leaves, moves the models whose
  placement changes one at a time, and loads the rest, automatic ones last.
  A copy being drained takes no new request.
- The active preset's models are held: keep-alive and making room leave them.
- A failed load is reported and the switch goes on; there is no rollback.

## Unsafe code

`unsafe` is allowed in three crates only:

- **`aie-sys`** wraps the raw Linux calls the workspace needs (`statvfs`, `kill`, `getuid`, `getrlimit`, `sched_setaffinity`, `mbind`, `mincore`, `mmap`, `mlock`, and the like) behind safe functions. Mappings are an owned `AnonMap` that unmaps on drop; the only `unsafe fn` is `AnonMap::from_raw`, for taking back a mapping handed to llama.cpp. It denies `unsafe_op_in_unsafe_fn` and `clippy::undocumented_unsafe_blocks`.
- **`aie-llama`** is the llama.cpp boundary: the bindgen bindings, the C++ shim, and the ggml buffer type implemented in Rust.

- **`aie-kernels`** holds our own fused CUDA kernels for the candle backend (CUDA C in `crates/kernels/cuda/`, compiled to PTX with the `cuda` feature). Its `unsafe` is confined to one generic launch helper (`launch.rs`: the uninitialised output allocation and the launch, run only after every buffer is checked against the kernel's stated extents) plus one short `unsafe impl` per kernel (`cuda.rs`) stating why its CUDA code stays inside those extents. Each public function is safe, checks the limits its kernel relies on, and has a reference version in plain candle ops that the tests compare against (`AIE_CANDLE_KERNELS=0` uses the reference everywhere). Chosen over upstreaming to candle (2026-12-15) to close the GPU gap with llama.cpp without waiting on upstream. The owned decode path adds output variants of the launch helper that write into caller-owned buffers (`Arg::Into*`, no allocation), one partially written f16 pool argument (`Arg::InOutF16`, for the KV pool a tensor owns), and `unsafe impl Send for Graph`; CUDA graph capture itself is cudarc's safe API.

Every `unsafe` block states in a `// SAFETY:` comment why it is sound: which invariant holds and what guarantees it. "Calls a C function" is not a reason. (`aie-llama` is being brought up to this standard; `aie-sys` already meets it.)

Every other crate has `#![forbid(unsafe_code)]`. A new need for a raw OS call goes into `aie-sys` as a safe wrapper rather than an `unsafe` block elsewhere.
