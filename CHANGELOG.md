# Changelog

All notable changes to ai-engine. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). Until 1.0, a minor version may
break the API or the config file. 1.0 is reserved for ollama parity (the v1
stage of [docs/vision.md](docs/vision.md)).

## [Unreleased]

### Added

- Muse-Glimmer 30B (text) on the candle engine: sliding-window layers with an
  attention output gate, post-norms of their own epsilon, and RoPE on the
  sliding layers only, as llama.cpp's graph runs it. Verified token for token
  against llama.cpp on tiny random models; the real sizes are not tried yet.
- Flint (text) on the candle engine: a Qwen 2-MoE trunk with QK norms,
  attention sinks, leading dense layers, and per-layer sliding-window and rope
  patterns. Same verification as above.
- Gemma 4 26B-A4B (mixture of experts) and E2B, E4B (per-layer embeddings,
  shared KV) on the candle engine; they ran on llama.cpp before. Shared layers
  read the KV of an earlier layer of the same sliding type and keep none of
  their own, so the KV cache and the memory accounting count them once.

### Changed

- Whether a model takes audio in chats is its `mmproj` file's projector's
  business, never its architecture's: any supported architecture but Qwen 4
  (M-RoPE positions are unverified there) takes recordings when its `mmproj`
  holds a `gemma4ua` audio projector and its tokenizer the audio placeholder
  tokens. An audio `mmproj` discoverable beside any supported model now gets an
  attempted load; one that doesn't fit degrades to text only with a warning
  instead of being ignored.

## [0.3.0] - 2026-12-29

This release adds Gemma 4 12B on the candle engine, with recordings in chats;
speech to text with Parakeet; text to speech with Orpheus; and presets, named
sets of models that are loaded together. Q8_0 embedding models run about three
times as fast on CPUs that have AVX2 but no VNNI.

### Upgrading from 0.2.0

- Saved placements, `config.toml` and installed models keep working, and the
  CUDA builds need no new libraries.
- Gemma 4 12B and 31B move from llama.cpp to candle, saved placements
  included, where candle can run them as placed. That brings audio (12B) and
  batching, but replies are written more slowly: on a V100, 12B Q4_K_M wrote
  46 tokens/s after a short prompt and about 30 after 4,000 tokens, llama.cpp
  67 and 62. On candle these are refused with a 400: thinking budgets,
  `tool_choice` `required` or a named function, and a JSON schema together
  with thinking or tools. To keep the model on llama.cpp, save its placement
  with `"backend": "llama"`.
- Going back to 0.2.0: it doesn't start with `preset_drain_timeout` or
  `preset_min_uptime` in `config.toml`, and can't read a model installed with
  a codec (Orpheus). Remove those first.

### Added

- Gemma 4's dense models (12B, 31B) on the candle engine, with thinking and
  tool calls. 12B was run on a V100: 46 tokens/s after a short prompt,
  about 30 after 4,000 to 16,000 tokens. With 4 contexts of 8,192 tokens it
  takes at most 10.9 GiB of GPU memory, and contexts up to 131,072 fit in
  32 GB. Known limits:
  - 31B has not been tried;
  - E2B, E4B and 26B-A4B still run on llama.cpp;
  - no images;
  - thinking budgets, `tool_choice` `required` or a named function, and a JSON
    schema with thinking or tools are refused, and `strict` tools are accepted
    but not enforced;
  - the faster decode path (CUDA graphs) doesn't cover it.
- Audio in chats for Gemma 4 12B (with its `mmproj` file): OpenAI
  `input_audio` (wav, mp3) and an `audio` list in ollama's `/api/chat`, up to
  30 s each. `/api/show` lists `audio`; OpenAI usage counts `audio_tokens`.
  It answers spoken questions and transcribes English well. Known limits:
  - a recording that comes after a lot of text isn't heard, and the model says
    that none was sent. With one clip, Q4_K_M missed it from about 1,300
    tokens of chat and Q8_0 from about 2,500; llama.cpp misses it at similar
    lengths. For long spoken chats, transcribe the speech first and send the
    text;
  - translating speech mostly fails, and with thinking off it doesn't hear
    sounds that aren't speech;
  - recordings go in `user` messages, at most 16 per request, and not through
    the Anthropic API or `/api/generate`.

  See the README.
- Text to speech with Orpheus 3B: a GGUF of it plus the SNAC 24 kHz codec,
  installed with `ai-engine pull MODEL --codec REPO` (`codec` in `/api/pull`)
  or `ai-engine add FILE.gguf --codec DIR`. It has 8 English voices and
  emotion tags, runs in RAM or on one GPU, and speaks one request at a time. It
  needs a GPU to keep up with playback: on a V100 a second of audio takes 0.75
  to 0.8 s, on a Ryzen 5800X CPU about 12 s. See the README.
- Presets: named sets of models, each with a placement. `ai-engine preset use`
  (or the web UI) makes the machine hold exactly that set and keeps it loaded;
  a preset saved with `on_request` is also switched to when a request asks for
  a model it has. Models in both presets keep running, and replies under way
  finish (up to `preset_drain_timeout`). While a preset is active, a request
  for more context than it gives is refused, as are placement changes that
  conflict with it. See the README.
- Speech to text with NVIDIA Parakeet TDT (`parakeet_tdt` safetensors
  bundles, such as `hf.co/nvidia/parakeet-tdt-0.6b-v3`: 25 European
  languages, CC-BY-4.0), on the same audio routes as Whisper, with segment and
  word times. It can't translate, takes no prompt or temperature above 0, and
  doesn't say which language it heard, so `verbose_json` then has
  `"language": "unknown"`. It is best in English; in French it can garble or
  drop speech, so prefer Whisper there. See the README.

### Changed

- Embedding with Q8_0 models on CPUs with AVX2 but no VNNI (such as AMD Zen 2
  and Zen 3) takes about a third of the time. candle has no fast matrix product
  for those CPUs, so there is now one of our own, in safe Rust, with the same
  results bit for bit (#151). Chat models use it too for what they keep in RAM
  as Q8_0, except routed experts. `AIE_CANDLE_Q8=candle` turns it off.
- `ai-engine place` shows for a speech model that isn't loaded what it may
  take on each device, working memory and CUDA context included.
- A pull that brings new weights for a loaded model unloads it once it is idle,
  so that its next request uses them. It used to keep the old ones until its
  keep-alive ran out.
- `GET /v1/audio/voices` without `model` marks each model's default voice with
  `"default": true`, and has `default_voice` only if every listed model has
  the same one (so none when no text-to-speech model is installed).

### Fixed

- Models with sliding-window layers (Gemma 3) on candle kept the keys
  and values of the whole context in those layers, which took much more GPU
  memory than needed, and read all of them for every token. They now keep the
  window (and, for the next turn of a chat, the window near the end of the
  prompt). A request that changes something further back than that reads its
  whole prompt again. The memory for reading a long prompt is limited too.
- The server or a worker could be killed (by SIGPIPE) when the other end of a
  connection closed just as it wrote to it, for example while a model was being
  unloaded.
- Stopping a candle batcher didn't free its GPU memory while the process went
  on. The server wasn't affected: it ends a model's process to unload it.
- `pull` refused a tag with "matches several files" when the repo also has a
  draft model for speculative decoding (`mtp-*.gguf`) of the same quantization,
  as `hf.co/unsloth/gemma-4-12b-it-GGUF:Q8_0` does. Those files are left out
  now, as `mmproj` ones are.

## [0.2.0] - 2026-12-27

This release adds a second backend, candle, written in Rust beside llama.cpp,
and makes it the default for the chat models it supports. It batches requests,
streams experts from disk, and takes images. The server also gains the
Anthropic Messages API, structured output, embeddings, speech to text and text
to speech, and reports the memory each model really holds.

### Upgrading from 0.1.0

- Saved placements, `config.toml` and installed models keep working. Chat
  models of architecture `qwen3`, `qwen3moe`, `qwen4exp`, `llama` and `gemma3`
  move to candle, saved placements included, where candle can run them as
  placed. Some get slower, small dense models and CPU-only runs most; the
  first entry under Changed has the figures. To keep one on llama.cpp, save
  its placement with `"backend": "llama"`. Embedding and speech models always
  use candle.
- candle keeps room for up to 4 contexts (`n_ctx`), llama.cpp for one, so a
  model that moves can hold more GPU memory. `max_batch = 1` in `config.toml`
  keeps it to one.
- `/api/ps` `size` is now all the memory a model holds, not the size of its
  weights (now `size_weights`).
- A candle model that can't fit is refused with HTTP 507.
- Some things that 0.1.0 accepted and silently ignored now get a 400. On a
  model running on llama.cpp:
  - structured output (ollama `format`, OpenAI `response_format` other than
    `text`);
  - `tool_choice` `required` or a named function;
  - nonzero penalties in a request (ollama's `repeat_penalty` 1.1 alone is
    still ignored);
  - `thinking_token_budget`;
  - ollama `images`.
- On either backend these are refused too: `logit_bias`, `logprobs`,
  `top_logprobs`, `functions`, a `function_call` object, `audio`,
  `modalities` other than text, `web_search_options`, `suffix`, `echo`,
  `best_of` over 1 and tools that aren't functions on the OpenAI API; ollama
  `suffix`, `template`, `context`, `logprobs` and `top_logprobs`; a penalty
  value out of range; a `tool_choice` of an unknown form; a `strict` tool
  whose schema can't be enforced (where the template's tool-call syntax is
  known); and a message role other than `system`, `developer`, `user`,
  `assistant`, `tool` or `function`. Fields left at their default (0, false,
  empty) are still accepted.
- The CUDA builds need one more library at run time, cuRAND
  (`libcurand.so.10`), beside the CUDA 12 runtime and cuBLAS.

### Added

- A second backend, candle, the default for the chat models it supports (see
  Changed). It runs `qwen3`, `qwen3moe`,
  `qwen4exp` (Qwen 4), `llama` and `gemma3` GGUFs, split files included, on
  the CPU or, built with the `cuda` feature, on NVIDIA GPUs (tested on a
  V100). A model in RAM takes no GPU memory, and on a machine with several CPU
  sockets one with nothing on a GPU runs on the socket with the most free
  memory. Placements it cannot do are refused with the reason. See
  [docs/backend-replacement.md](docs/backend-replacement.md).
- Disk tier and per-expert placement on candle: a layer's routed experts can
  be split between GPU, RAM and disk. Disk experts are read on dedicated
  reader threads, through a hot-expert cache in RAM with its own budget,
  `expert_ram_cache_bytes` in the intent (default 0, so saved intents load
  unchanged; `expert_cache_bytes` stays llama.cpp's GPU budget and candle
  ignores it). Each range read is followed by a best-effort
  `posix_fadvise(DONTNEED)` so the page cache does not hold a second copy;
  `candle_drop_page_cache` (`AIE_CANDLE_DROP_PAGE_CACHE`, on by default)
  turns that off. The daemon records which experts each model's router picks
  and keeps the most used in RAM when only some fit; `routing_profiles`
  (`AIE_ROUTING_PROFILES`, on by default) turns that off.
- Placement API and UI for candle: `loaded.expert_tiers` (experts per tier for
  each layer), `loaded.routing_profile`, `stats.expert_cache.rejected`, and
  `intended_expert_tiers` for a saved placement. The UI edits the RAM
  hot-expert cache size, and shows a per-layer GPU/RAM/disk strip of experts
  and the cache's hit rate and bytes streamed beside the RAM bar.
- Continuous batching on candle: `max_batch` (config file or `AIE_MAX_BATCH`,
  default 4, at most 256) requests run together in one engine, sharing a KV
  pool of `kv_tokens` (`AIE_KV_TOKENS`, default `n_ctx * max_batch`, or less
  where needed to fit). Set `max_batch = 1` to keep memory for one request. `ps` and `/api/aie/stats` show `active` and `max_batch` next to
  `queued`; a worker's status reports its batch and KV block use.
  `AIE_MAX_BATCH=0` keeps a one-request-at-a-time queue (models on upstream
  candle's model code always use it). `scripts/vm-candle-batch.sh` measures
  the throughput (#19).
- While a reply is being written, candle reads another request's prompt in
  pieces of at most 512 tokens, with steps for the replies alone in between,
  for a third of the time. On a V100 with Qwen 4 the reply then runs at 21
  tokens/s, and a 25,000-token prompt takes 59 seconds instead of 36.
  `reply_share` and `shared_chunk_tokens` in a model's `model_defaults` change
  that split. With no reply going on, prompts are read at full speed.
- A candle step that runs out of GPU memory doesn't fail its requests or end
  the worker: the engine frees what it can and the requests of that step
  process their prompt and generated text again (one request a step, in
  smaller chunks, for a while), with no token lost or repeated. It gives up
  after 16 such steps with no new token, or when a prompt can't get past the
  same place in the smallest steps.
- After a cancelled reply, candle goes back to a point shortly before the end
  of the earlier prompt for Qwen 4 instead of reading the whole conversation
  again. The saved copies of its recurrent state (up to four per conversation)
  are in host memory, and the memory report counts them there.
- `prefill_chunk_tokens` (config file, or `AIE_PREFILL_CHUNK_TOKENS`): prompt
  tokens the candle backend prefills in one model step, 64 to 8192, default
  1024. On a V100 with Qwen 4, 1024 prefills 5-15% faster than 512 for about
  0.2 GB more GPU memory. Longer steps need more GPU memory.
- A faster decode path (CUDA graphs) for Qwen 4 and Qwen 3 MoE on one GPU;
  `AIE_OWNED_DECODE=0` turns it off. It keeps at most 8 graphs (about
  30 MiB each on Qwen 4); `AIE_OWNED_MAX_GRAPHS` changes the number.
- `AIE_GPU_MEM_LOG=<seconds>` makes a candle worker log its GPUs' memory
  (free and total, CUDA graphs, KV blocks, retained sequences and snapshots)
  when it changes.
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
- When a model is ready, the daemon logs the most memory it may use per
  device, what it holds so far, and any warnings. A load refused for lack of
  memory is logged with its reason.
- Speech to text: Whisper models from their safetensors repos, behind
  OpenAI's `/v1/audio/transcriptions` and `/v1/audio/translations` (`json`,
  `text`, `srt`, `vtt`, `verbose_json` with word and segment times,
  `stream`). `pull hf.co/openai/whisper-large-v3-turbo` installs one, and
  `add DIR` takes a model folder already on disk. They run in RAM, or whole
  on one GPU. No speaker labels, `include`, `keywords` or `server_vad`.
  `/api/show` lists the `audio` capability. See the README.
- Embeddings (#54): Ollama `/api/embed` and `/api/embeddings`, and OpenAI
  `/v1/embeddings` (`float` or `base64`, `dimensions`), for causal embedding
  models with last-token pooling, such as Qwen3-Embedding, on the candle
  backend. `/api/show` lists the `embedding` capability. Text only:
  BERT-family models, EmbeddingGemma, rerankers, and image and audio
  embeddings are not supported. See the README.
- Image input (#62) for models with a vision file, on the candle backend:
  Ollama `images`, OpenAI `image_url` data URLs and Anthropic `image` blocks
  (also in `tool_result`s). `pull` fetches the repo's `mmproj` file (or the
  registry's projector layer), again for a model pulled before; `add` takes
  `--vision`. `/api/show` lists the `vision` capability.
  `max_image_tokens` (`AIE_MAX_IMAGE_TOKENS`) caps an image's size, 0 turns
  images off. See the README.
- `ai-engine verify MODEL` (`POST /api/aie/verify`, needs an API key like
  other changes) checks an installed model: its files' sizes and hashes, and
  for a Hugging Face model the files of the commit it was pulled at, the
  vision file included. It only reports; `--repair` downloads missing and
  damaged files from that commit. `--quick` skips the hashes. See the README.
- The web UI has "Verify files" on each installed model: progress, a report of
  what is missing, damaged or extra with sizes, and a button to re-download
  when there is something to download.
- Anthropic's Messages API (#65): `POST /v1/messages`, streamed or not, with
  tools, thinking, stop sequences and `output_config` (`effort`, and
  `json_schema` `format`, #66), and `POST /v1/messages/count_tokens`. API
  keys can be sent as `x-api-key`. The README lists the differences from the
  spec.
- Structured output on the candle backend (#63, #64): Ollama's `format`
  (`"json"` or a JSON Schema) on `/api/generate` and `/api/chat`, and
  OpenAI's `response_format` (`json_object`, `json_schema`) on
  `/v1/chat/completions`. Tokens that would break the JSON are masked;
  reasoning is left free, and so is a tool call. The schema is not added to
  the prompt. Output doesn't start with whitespace, and has at most one
  newline and its indent between tokens. Supported: types, properties,
  required, additionalProperties, items, minItems, maxItems, enum and const of
  plain values, anyOf, `$ref` within the schema, and the keywords in the next
  entry. Anything else that would limit the output (`oneOf`, `not`, ...) is
  refused with a 400.
- JSON Schema `pattern`, `format`, `minLength`, `maxLength`, `minimum`,
  `maximum`, `exclusiveMinimum`, `exclusiveMaximum` and integer `multipleOf`
  are enforced, in structured output and tool arguments (#66). Nullable and
  other union parameters work with Qwen 4's XML call syntax.
- A `tool_choice` that demands a call (Anthropic's `any` and `tool`, OpenAI's
  `required` and named function) is enforced, on the candle backend; where it
  can't be, the request is refused.
- `strict` tools are enforced under `tool_choice` `auto` too (Anthropic's and
  OpenAI's), on the candle backend: a call the model starts is held to the
  tool-call syntax, and a strict tool's arguments to its schema. A strict tool
  whose schema can't be enforced is refused. So is a tool whose name,
  parameter names or `enum` values hold a closing tag of the model's call
  syntax; an output that can still go no further ends as cut off (`length`).
- Thinking budgets (#132): the candle backend closes a reply's reasoning at a
  cap, set by Anthropic's `thinking.budget_tokens`, vLLM's
  `thinking_token_budget` on the OpenAI chat API, or `model_defaults`.
  `budget_tokens` has to be at least 1024 and, without interleaved thinking,
  under `max_tokens`, as Anthropic requires.
- Sampling penalties (#131): `presence_penalty`, `frequency_penalty` and
  `repetition_penalty` on the OpenAI API, and `repeat_penalty`,
  `presence_penalty`, `frequency_penalty` and `repeat_last_n` in ollama's
  `options`. The candle backend applies them, including ollama's
  `repeat_penalty` 1.1 and penalties in a model's registry params or GGUF
  keys. Special and end-of-generation tokens are never penalised. The
  llama.cpp backend refuses a request's nonzero penalties (except a
  `repeat_penalty` of 1.1 alone, which it ignores) and ignores a model's own
  with a warning.
- `model_defaults` in config.toml: sampling defaults per model, penalties
  included.
- OpenAI's `stream_options.include_usage`; `disable_parallel_tool_use` and
  `parallel_tool_calls: false` are enforced; silent OpenAI and ollama streams
  are kept alive.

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
  candle, and logs a warning where the model wouldn't get it by itself.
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
- Request fields that would change the answer and aren't supported
  (`logit_bias`, `logprobs`, ...) are refused rather than ignored.
- The OpenAI and ollama routes take request bodies up to 64 MiB, not 2 MiB.
- A tool call cut off by `max_tokens` no longer appears as text.
- On a machine with several CPU sockets, a model whose GPU's socket the kernel
  doesn't know goes to the socket with the most free memory, not socket 0. A
  model with no layers but other parts on a GPU runs next to that GPU, not
  always GPU 0.
- `install.sh` checks that a CUDA build's shared libraries are all present
  before installing it. If any are missing it stops and leaves the old install
  as it was.

### Fixed

- On a machine with several CPU sockets, the candle backend ran a thread per
  CPU of the whole machine on the one socket it is pinned to. Without
  `threads` set it now runs one per CPU of that socket.
- An embedding model with dense layers, which the candle backend refuses, is
  now refused before a worker is started for it. Each request for it used to
  unload idle models.
- The automatic choice of CPU socket skips sockets the process may not use
  (`taskset`, a cpuset). Choosing one made the load fail.
- A reply cut off by its worker stopping could end without an error on the
  OpenAI and Ollama routes, and a lost connection's error could be sent
  twice. Every cut-off stream now ends with exactly one error.
- A request that arrived just as a worker was exiting failed. It now goes to
  a fresh worker.
- A worker's log was emptied when its model was loaded again, so what a
  crashed worker said was lost: the last 3 logs are now kept
  (`<model>.log.1` to `.3`). The daemon reports a worker that exits by itself
  (its exit status and why, if its log says), and the worker's `fatal:` line
  says why and when.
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
- A chat message's role must be `system`, `developer`, `user`, `assistant`,
  `tool` or `function`; others are refused.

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

[Unreleased]: https://github.com/proegssilb/ai-engine/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/proegssilb/ai-engine/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/proegssilb/ai-engine/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/proegssilb/ai-engine/releases/tag/v0.1.0
