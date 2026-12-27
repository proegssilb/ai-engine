# Changelog

All notable changes to ai-engine. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). Until 1.0, a minor version may
break the API or the config file. 1.0 is reserved for ollama parity (the v1
stage of [docs/vision.md](docs/vision.md)).

## [Unreleased]

### Added

- Text to speech: Gradium Phonon (English) behind OpenAI's
  `/v1/audio/speech` (`mp3`, `opus`, `flac`, `wav`, `pcm`, streamed, or as
  `sse` events) and `GET /v1/audio/voices`. `pull
  hf.co/gradium/phonon-31m-en --voices hf.co/gradium/phonon-voices` installs
  it. `/api/show` lists the `speech` capability and `voices`. In RAM, or
  whole on one GPU. No `speed`, `instructions`, `aac` or custom voices. One
  request's audio is at most 15 minutes, and at most 32 are answered at
  once. See the README.
- `THIRD-PARTY-NOTICES.md`, shipped in release tarballs.
- A candle model that can't fit is refused before anything is allocated, with
  the device, the MiB needed and free and what to change (HTTP 507). Estimated
  memory that may never be needed (scratch, the expert cache, disk read
  buffers, state snapshots, pictures, an embedding model's pool) only warns
  (#163).
- The placement check counts a CUDA context per GPU (`runtime` per device),
  frees what loaded copies measurably hold, uses NVML's free memory, and
  returns `warnings` (#163).
- When a model is ready, the daemon logs the most memory it may use per
  device, what it holds so far, and any warnings. A load refused for lack of
  memory is logged with its reason.
- The estimate of a CUDA context is 300 MiB, down from 400 (280 measured on a
  V100).
- Speech to text: Whisper models from their safetensors repos, behind
  OpenAI's `/v1/audio/transcriptions` and `/v1/audio/translations` (`json`,
  `text`, `srt`, `vtt`, `verbose_json` with word and segment times,
  `stream`). `pull hf.co/openai/whisper-large-v3-turbo` installs one, and
  `add DIR` takes a model folder already on disk. They run in RAM, or whole
  on one GPU. No speaker labels, `include`, `keywords` or `server_vad`.
  `/api/show` lists the `audio` capability. See the README.
- The web UI has "Verify files" on each installed model: progress, a report of
  what is missing, damaged or extra with sizes, and a button to re-download
  when there is something to download.
- Embeddings (#54): Ollama `/api/embed` and `/api/embeddings`, and OpenAI
  `/v1/embeddings` (`float` or `base64`, `dimensions`), for causal embedding
  models with last-token pooling, such as Qwen3-Embedding, on the candle
  backend. `/api/show` lists the `embedding` capability. Text only:
  BERT-family models, EmbeddingGemma, rerankers, and image and audio
  embeddings are not supported. See the README.
- `ai-engine verify MODEL` (`POST /api/aie/verify`, needs an API key like
  other changes) checks an installed model: its files' sizes and hashes, and
  for a Hugging Face model the files of the commit it was pulled at, the
  vision file included. It only reports; `--repair` downloads missing and
  damaged files from that commit. `--quick` skips the hashes. See the README.
- Image input (#62) for models with a vision file, on the candle backend:
  Ollama `images`, OpenAI `image_url` data URLs and Anthropic `image` blocks
  (also in `tool_result`s). `pull` fetches the repo's `mmproj` file (or the
  registry's projector layer), again for a model pulled before; `add` takes
  `--vision`. `/api/show` lists the `vision` capability.
  `max_image_tokens` (`AIE_MAX_IMAGE_TOKENS`) caps an image's size, 0 turns
  images off. Inference requests may now be 64 MiB (was 32). See the README.

### Changed

- **A chat model now runs on the candle backend by default wherever candle
  supports it**, on llama.cpp otherwise. This also moves placements saved by
  0.1.0, which name no engine. The worker decides before each load: candle
  takes a model whose files it computes in full (a tensor it would leave out,
  or a type a GPU can't take, means llama.cpp), then a saved placement if it
  can run it in the free memory, or else a layout of its own. llama.cpp keeps
  its automatic fit for the rest, and saved placements that set
  `expert_cache_bytes`. `ps`, `ai-engine ps` and `place`, the placement API
  and the web UI say which engine runs a model and why.
  **To pin llama.cpp**, save a placement with `"backend": "llama"` (the web
  UI's placement editor has an Engine selector). `"backend": "candle"` pins
  candle, and now logs a warning where the model wouldn't get it by itself.
  **It is slower than llama.cpp for some models.** On a V100, candle reads
  prompts at 0.3 to 0.4 times llama.cpp's speed for small dense models
  (Llama 3.2 3B, Qwen3-0.6B) and writes at 0.64 to 0.68; for Qwen 4 35B it
  reads at about half and writes at 0.88, and Qwen3-30B-A3B is within 6% on
  both. On a CPU it reads at 0.18 to 0.44 and writes at 0.74 to 0.87. Pin
  llama.cpp where that matters.
- **candle's KV pool shrinks before a model leaves a GPU.** It holds 4, then
  2, then 1 context (`n_ctx`), before the model is split over more GPUs or
  moved to RAM. `max_batch` doesn't change: requests share the pool and wait
  for room, and each reserves its prompt plus `max_tokens` (the whole context
  when `max_tokens` isn't set), so with a pool of one context such requests
  run one at a time. Setting `max_batch` or `kv_tokens` (config or
  environment) fixes the pool: it is never shrunk.
- **What "fits" means when candle chooses:** everything it predicts, scratch
  memory and decode graphs included. A layout of its own also leaves 512 MiB
  free on each GPU and in RAM. A saved placement takes the biggest pool where
  all of it fits, and at the smallest is accepted as a load would accept it
  (only weights and KV cache must fit). A model with a vision file is given
  room for pictures by a smaller pool or more GPUs; where keeping them would
  move it further off the GPUs, it loads without pictures and says so.
- The owned GPU decode path is on by default; `AIE_OWNED_DECODE=0` turns it
  off.
- Qwen 4 on the candle backend announces all the n-gram rows of a prompt step
  to the kernel before it reads the first, so the disk fetches them together.
  It used to wait for each one, which nearly halved the reading speed of
  a prompt whose text it hadn't seen.
- `/api/ps` `size` is now all the memory a model copy holds, GPU and RAM;
  `size - size_vram` is its RAM share. It used to be the size of the weights,
  which is now `size_weights`. `size_vram` is the GPU memory of the worker
  process as nvidia-smi counts it (context and scratch included), not only
  the weights on GPUs. Without NVML, or when NVML doesn't list the process
  (as inside some containers), it is estimated, and `usage.source` says so.
  `ai-engine ps` shows SIZE, GPU and RAM, with `~` on estimates.
- `/api/ps` and `/api/aie/machine` models have a `usage` object: GPU and RAM
  per part. The machine view's GPUs have `used`, `used_by_models`,
  `used_by_others` and `source`, with NVML's totals; `ram` has
  `used_by_models`. In the RAM history, a model's `ours` is now all of its
  process's own memory, with a new `other` part.
- On a machine with several CPU sockets, a candle model with nothing on a GPU
  now runs on the socket with the most free memory instead of the one next to
  GPU 0. So does any model whose GPU's socket the kernel doesn't know, which
  used to go to socket 0. A model with no layers but other parts on a GPU runs
  next to that GPU, not always GPU 0.
- Penalties are applied on the candle backend instead of being refused. This
  includes ollama's `repeat_penalty` 1.1, which used to be accepted and have
  no effect, and penalties in a model's registry params or GGUF keys, which
  used to be ignored.
- The CUDA release builds need the CUDA 12 cuRAND library too, beside the
  runtime and cuBLAS: candle uses it. Building them also takes NVRTC.

### Fixed

- On a machine with several CPU sockets, the candle backend ran a thread per
  CPU of the whole machine on the one socket it is pinned to. Without
  `threads` set it now runs one per CPU of that socket.
- An embedding model with dense layers, which the candle backend refuses, is
  now refused before a worker is started for it. Each request for it used to
  unload idle models.
- The automatic choice of CPU socket skips sockets the process may not use
  (`taskset`, a cpuset). Choosing one made the load fail.
- The candle backend no longer opens a CUDA context on GPUs a model doesn't
  use (280 MiB each on a V100). A model in RAM takes no GPU memory.
- A reply almost stopped (one token per 1024 prompt tokens, under one a second
  with Qwen 4) while another request's prompt was read on the candle backend.
  The prompt is now read in pieces of at most 512 tokens while another request
  is replying, with steps for the replies alone in between, for a third of the
  time. On a V100 the reply then runs at 21 tokens/s, and a 25,000-token prompt
  takes 59 seconds instead of 36. `reply_share` and `shared_chunk_tokens` in a
  model's `model_defaults` change that split. With no reply going on, prompts
  are read as fast as before.
- Two or more Qwen 4 replies at once left the owned decode path
  (`AIE_OWNED_DECODE=1`) for one that is many times slower on a long
  conversation: 5 tokens/s each at 88,000 tokens on a V100, now 29.
- Running out of GPU memory in a step of the candle batch engine failed every
  request and ended the worker process. The engine now frees what it can and
  goes on: the requests of that step process their prompt and generated text
  again (one request a step, in smaller chunks, for a while), with no token
  lost or repeated. It gives up after 16 such steps with no new token, or
  when a prompt can't get past the same place in the smallest steps. A failed copy of recurrent state (qwen4exp) is only logged.
- A reply cut off by its worker stopping could end without an error on the
  OpenAI and Ollama routes, and a lost connection's error could be sent
  twice. Every cut-off stream now ends with exactly one error.
- A request that arrived just as a worker was exiting failed. It now goes to
  a fresh worker.
- A worker's log was emptied when its model was loaded again, so what a
  crashed worker said was lost: the last 3 logs are now kept
  (`<model>.log.1` to `.3`). The daemon reports a worker that exits by itself
  (its exit status and why, if its log says), and the worker's `fatal:` line says
  why and when.
- Qwen 4 reread the whole conversation (minutes, for a long one) after a
  reply was cancelled and the chat went on with another message. It now
  goes back to a point shortly before the end of the earlier prompt. The
  saved copies of its recurrent state (up to four per conversation) are in
  host memory, no longer on the GPU, and the memory report counts them
  there.
- The owned decode path keeps at most 8 CUDA graphs (was up to 128; about 30 MiB each on Qwen4), so the
  GPU memory they hold stops growing sooner. `AIE_OWNED_MAX_GRAPHS` changes
  the number.
- Security: special token names in a chat (`<|im_end|>`, `<tool_call>`,
  `<think>` and the like) in messages, tool results, tool calls or tool
  definitions were read as the tokens themselves, so a file or web page
  passed to the model could end its turn and start a forged one, such as a
  system turn. They're now plain text; only the chat template's own are
  tokens. This doesn't stop a model from being talked into a tool call:
  its output is still parsed as text, so a model that repeats a file's
  `<tool_call>` block in its answer still makes that call. Raw prompts
  (Ollama `raw: true`, `/v1/completions`) still read special tokens: their
  sender writes the template.
- A chat message's role must now be `system`, `developer`, `user`,
  `assistant`, `tool` or `function`; others are refused.
- Qwen 4 on the candle backend ran out of GPU memory on prompts of about
  28,000 tokens or more: each step of prefill held scores over the whole
  context. Past the length where the indexer starts dropping blocks, prefill
  now reads only the keys each query picked, and the memory estimate counts
  a bounded amount for it.

### Added

- Thinking budgets (#132): the candle backend closes a reply's reasoning at a
  cap, set by Anthropic's `thinking.budget_tokens`, vLLM's
  `thinking_token_budget` on the OpenAI chat API, or `model_defaults`.
  `budget_tokens` now has to be at least 1024 and, without interleaved
  thinking, under `max_tokens`, as Anthropic requires.
- Sampling penalties (#131): `presence_penalty`, `frequency_penalty` and
  `repetition_penalty` on the OpenAI API, and `repeat_penalty`,
  `presence_penalty`, `frequency_penalty` and `repeat_last_n` in ollama's
  `options`. Special and end-of-generation tokens are never penalised. The
  llama.cpp backend refuses a request's penalties.
- `model_defaults` in config.toml: sampling defaults per model, penalties
  included.
- `AIE_GPU_MEM_LOG=<seconds>` makes a candle worker log its GPUs' memory
  (free and total, CUDA graphs, KV blocks, retained sequences and snapshots)
  when it changes.
- `strict` tools are enforced under `tool_choice` `auto` too (Anthropic's and
  OpenAI's): a call the model starts is held to the tool-call syntax, and a
  strict tool's arguments to its schema. A strict tool whose schema can't be
  enforced is refused. So is a tool whose name, parameter names or `enum`
  values hold a closing tag of the model's call syntax; an output that can
  still go no further ends as cut off (`length`).
- JSON Schema `pattern`, `format`, `minLength`, `maxLength`, `minimum`,
  `maximum`, `exclusiveMinimum`, `exclusiveMaximum` and integer `multipleOf`
  are enforced, in structured output and tool arguments (#66). Nullable and
  other union parameters work with Qwen 4's XML call syntax.
- Anthropic's Messages API (#65): `POST /v1/messages`, streamed or not, with
  tools, thinking, stop sequences and `output_config` (`effort`, and
  `json_schema` `format`, #66), and `POST /v1/messages/count_tokens`. API
  keys can be sent as `x-api-key`. The README lists the differences from the
  spec.
- OpenAI's `stream_options.include_usage`; `disable_parallel_tool_use` and
  `parallel_tool_calls: false` are enforced; silent OpenAI and ollama streams
  are kept alive.
- A `tool_choice` that demands a call (Anthropic's `any` and `tool`, OpenAI's
  `required` and named function) is now enforced, on the candle backend; where
  it can't be, the request is refused.
- Request fields that would change the answer and aren't supported (images,
  `logit_bias`, `logprobs`, ...) are now refused rather than
  ignored.
- The OpenAI and ollama routes take bodies up to 32 MB, not 2 MB.
- A tool call cut off by `max_tokens` no longer appears as text.
- Structured output no longer starts with whitespace, and has at most one
  newline and its indent between tokens.
- Structured output on the candle backend (#63, #64): Ollama's `format`
  (`"json"` or a JSON Schema) on `/api/generate` and `/api/chat`, and
  OpenAI's `response_format` (`json_object`, `json_schema`) on
  `/v1/chat/completions`. Tokens that would break the JSON are masked;
  reasoning is left free, and so is a tool call. The schema is not added to
  the prompt. Supported: types, properties, required, additionalProperties,
  items, minItems, maxItems, enum and const of plain values, anyOf, and
  `$ref` within the schema (more keywords above). Anything else that would
  limit the output (`oneOf`, `not`, ...) is refused with a 400, as is
  structured output on the llama.cpp backend.
- `prefill_chunk_tokens` (config file, or `AIE_PREFILL_CHUNK_TOKENS`): prompt
  tokens the candle backend prefills in one model step, 64 to 8192, default
  1024 (was 512). On a V100 with Qwen 4, 1024 prefills 5-15% faster than 512
  for about 0.2 GB more GPU memory. Longer steps need more GPU memory. Qwen 4 prefill no longer
  holds unused attention masks on the GPU, and its dense attention takes at
  most 512 queries at a time, so a longer step does not multiply its memory
  by the context length.
- Placement API and UI for candle: `loaded.expert_tiers` (experts per tier for
  each layer), `loaded.routing_profile`, `stats.expert_cache.rejected`, and
  `intended_expert_tiers` for a saved placement. The UI edits the RAM
  hot-expert cache size (and no longer resets `expert_ram_cache_bytes` when
  saving an intent), shows a per-layer GPU/RAM/disk strip of experts and the
  cache's hit rate and bytes streamed beside the RAM bar.
- Choose the engine per model: `"backend": "candle"` in a saved intent runs
  the model on the pure-Rust candle backend instead of llama.cpp (the
  default). It runs from one GGUF file, on the CPU or, built with the `cuda`
  feature, on NVIDIA GPUs (tested on a V100); `AIE_OWNED_DECODE=1` opts a
  Qwen 3 MoE model on one GPU into a faster decode path (CUDA graphs).
  Placements it cannot do are refused with the reason.
  See [docs/backend-replacement.md](docs/backend-replacement.md).
- Candle's hot-expert cache for experts streamed from disk has its own
  budget, `expert_ram_cache_bytes` in the intent (default 0, so saved intents
  load unchanged); `expert_cache_bytes` stays llama.cpp's GPU budget and candle
  ignores it. Disk reads run on dedicated reader threads, and each range read
  is followed by a best-effort `posix_fadvise(DONTNEED)` so the page cache does
  not hold a second copy of the cache.
- Continuous batching for the candle backend: `max_batch` (config file or
  `AIE_MAX_BATCH`, default 4) requests run together in one engine, sharing a
  KV pool of `kv_tokens` (`AIE_KV_TOKENS`, default `n_ctx * max_batch`).
  `ps` and `/api/aie/stats` show `active` and `max_batch` next to `queued`;
  a worker's status reports its batch and KV block use.
  `scripts/vm-candle-batch.sh` measures the throughput. Closes #19.
  `max_batch` is at most 256. The default KV pool is 4x `n_ctx`, so set
  `max_batch = 1` to keep a candle model's memory as before. Candle models
  that run on the engine's own model code go through the batcher, so prompt
  caching follows the batcher's per-key retained sequences;
  `AIE_MAX_BATCH=0` keeps the old one-request-at-a-time queue (models on
  upstream's code always use it).

### Changed

- candle: sampling no longer sorts the whole vocabulary for every token when
  top-k, top-p or min-p is set. The tokens drawn are the same as before.

## [0.1.0] - 2026-12-13

The first release: the MVP of
[the roadmap](https://github.com/proegssilb/ai-engine/blob/main/docs/vision.md). It runs as a
home lab's inference engine on two 32 GB GPUs, serving Qwen 4 35B-A3B on
the llama.cpp backend.

### Install

- Release builds for each x86-64 level (v2, v3 = AVX2, v4 = AVX-512), plain
  and CUDA 12.4 (sm 70 to 89), with `SHA256SUMS`. The CUDA builds need an
  NVIDIA driver plus the CUDA 12 runtime and cuBLAS libraries on the machine.
- `install.sh` picks the build for the CPU and GPU, checks the checksum,
  upgrades in place, and with `--service` installs the systemd unit.
- One binary: daemon, worker and CLI, with the web UI built in.

### Models

- Pull from Hugging Face (`hf.co/org/repo:quant`) and from OCI registries:
  verified, resumable, split GGUFs included, one store per disk (`--store`).
- `ai-engine add` adds a GGUF already on disk (#5).
- Each model's own sampling defaults apply when a request leaves them out (#15).
- `show` reports the file's quant label and the template's capabilities (#16).

### Serving

- ollama-compatible API under `/api` and OpenAI-compatible API under `/v1`,
  with streaming; several models at once; keep-alive.
- Chat through the model's own Jinja template, rendered in Rust: tool calls,
  reasoning and `think`, effort levels including `xhigh` (#11).
- Several copies of a model, optionally one per GPU (#17), with requests
  queued in arrival order and the queue shown in `ps` (refs #19).
- Sticky sessions: a session id routes to the same copy and reuses its prompt
  cache, which is shared only within one session (#18). `anonymous_cache`
  controls the cache for requests without one.
- Context overflow answers 400 `context_length_exceeded`.
- Optional API keys: once one is set, the endpoints that change what the
  server holds, and `keep_alive` load or unload, require it.
- Optional separate management address for the web UI and model management
  (`management_listen`).

### Placement

- Model anatomy, automatic placement, and placement intents per tier
  (GPU, RAM, SSD), checked by our estimate and then llama.cpp's dry run before
  loading; every load verified weight by weight.
- Check or apply placement for several models at once
  (`/api/aie/placement/check`, `/apply`). The dry run counts the memory a
  model's loaded copies would free.
- Automatic placement records what it measured, not the predicted plan (#14).
- Memory estimates count KV cache only in layers with attention, leave out
  multi-token-prediction layers, and include Qwen 4's indexer key cache.
- Qwen 4's tensors are named: recurrent and indexer tensors count as attention,
  and the new "layer wiring" group covers hyper-connection, per-layer embedding
  and MTP tensors.

### Monitoring and UI

- Web UI at `/ui/`: machine view (per-device memory, host RAM over the last
  minute, per NUMA node) and a placement editor with per-device weights, KV,
  scratch and disk-tier residency.
- Per-model request, token and speed stats (`/api/aie/stats`) and per-device
  memory (`/api/aie/machine`).

### Known limitations

- Inference runs on llama.cpp (vendored, through FFI). It will be replaced by
  a pure-Rust backend in a later release.
- No request batching yet (#19): each model copy serves one request at a time.
- Not yet supported: embeddings, `/api/create`, image input, structured output,
  the Anthropic Messages API, KV cache placement, Prometheus metrics.
- The CUDA builds carry native code for sm 70 to 89 only. Newer GPUs (Hopper,
  Blackwell) fall back to JIT-compiling the sm 89 PTX, which is slow on first
  load and can't use their newer instructions; build from source with a newer
  toolkit for those.

[Unreleased]: https://github.com/proegssilb/ai-engine/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/proegssilb/ai-engine/releases/tag/v0.1.0
