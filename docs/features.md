# Feature breakdown

What the product does, grouped by what a user is trying to get done, and
staged by release. See [vision.md](vision.md) for why, and
[architecture.md](architecture.md) for how the pieces fit.

**Stages:**
- **MVP:** proves demand. It must be as easy to start as ollama and show off
  placement, which nothing else has. Runs on llama.cpp (D5), for Qwen3 dense and
  MoE. No speech model.
- **v1:** ollama parity, so people can switch without losing anything.
- **v2:** any Hugging Face model, more backends.

Draft: stages marked **?** are open questions, not decisions.

## 1. Install and first run

| Feature | Stage |
|---|---|
| Single binary (daemon + CLI), installs with one command | MVP |
| Runs as a systemd service; also runs in the foreground for trying it out | MVP |
| Detects GPUs, RAM, NUMA nodes and disks on startup, no config needed | MVP |
| Works on older NVIDIA cards (Volta / V100 and up) | MVP |
| Config file for defaults (where models live, ports, budgets) | MVP |
| Docker image | v1 |
| AMD / Apple / Intel GPUs (whatever llama.cpp supports) | v1 **?** |

## 2. Getting models

| Feature | Stage |
|---|---|
| Pull from Hugging Face by shorthand (`pull hf.co/Qwen/Qwen3-30B-A3B-GGUF:Q4_K_M`); the tag picks the quantization, split files handled | MVP |
| Pull from community registries in a known format: OCI distribution spec, content-addressed blobs and a manifest with typed layers (GGUF, template, parameters). Any OCI registry can host models; we run no server and keep no catalog | MVP |
| Use a GGUF already on disk | MVP |
| List and remove models; show size and family | MVP |
| Choose which disk a model is stored on (this is the disk tier) | MVP |
| Modelfile equivalent: base model + defaults (prompt template, context, sampling) | v1 |
| Credentials for private OCI registries (the MVP pulls from public ones) | v1 |
| Push models to an OCI registry | v1 |
| Search Hugging Face, ranked by what fits this machine | v1 **?** |
| Import from ollama's model store | v1 **?** |
| Safetensors model folders ("bundles") for the families the engine runs itself, Whisper, Parakeet and Phonon so far: `pull` of such a repo, or `add DIR` | v1 |
| Other non-GGUF models (safetensors) via another backend | v2 |

## 3. Serving

| Feature | Stage |
|---|---|
| OpenAI-compatible API: chat, completions, streaming | MVP |
| Several models loaded at once, each with its own placement | MVP |
| Presets: named sets of models with placements, switched by hand or, if a preset allows it, by a request for one of its models | v1 |
| Load on first request, unload after idle (keep-alive) | MVP |
| One request at a time per model copy; others queue in arrival order, and a request whose client hangs up while waiting is dropped without running. `ps` and `/api/aie/stats` show how many are waiting (`queued`). An MVP-only shortcut until batching (#19): nothing else may depend on it | MVP |
| Several requests at once per model | v1 |
| Several copies of a model, each its own worker, optionally one per GPU (`copies` in the placement). Requests go to an idle copy; extra copies load on demand when they fit, at most 16, all with the same placement. GPU numbers are the daemon's own, i.e. counted inside its `CUDA_VISIBLE_DEVICES` if set (#17) | MVP |
| Prompt cache reuse: a request that continues the previous one on its copy decodes only the new tokens (`usage.prompt_tokens_details.cached_tokens`). A client session (`prompt_cache_key` or an `X-Session-Id` header) sticks to one copy, best effort: a request reuses the cache only if the previous request on that copy came from the same session, so the cached count never shows how much of a prompt matched another client's, unless both send the same session id (it acts as a shared secret). Requests without a session share one cache: they reuse each other's, never a session's, and a session never reuses theirs; `anonymous_cache = false` turns that sharing off (#18) | MVP |
| Speech to text: Whisper and Parakeet TDT bundles on candle, OpenAI `/v1/audio/transcriptions` and `/v1/audio/translations` (text, subtitle and timestamped formats, streaming), in RAM or whole on one GPU. Parakeet has no translation, prompt or sampling. No speaker labels, voice-activity chunking or realtime | v1 |
| ollama-compatible API, so existing ollama clients work unchanged | MVP |
| Embeddings: Ollama `/api/embed` and `/api/embeddings`, OpenAI `/v1/embeddings`, on the candle backend. Text only, causal models with last-token pooling (Qwen3-Embedding style); no BERT-family models, EmbeddingGemma, rerankers, or image and audio embeddings (#54) | v1 |
| Listens on localhost by default; the listen address is an ordinary setting. Optional second address for the web UI and model management (`management_listen`, `AIE_MANAGEMENT_HOST`): set, the main address serves only inference and model listing (for a gateway), and the management address serves everything; unset, everything is on one address. Optional API keys (`api_keys`, `AIE_API_KEY`): once one is set, the endpoints that pull, add or delete models or change placements or presets need `Authorization: Bearer <key>` (the CLI sends `AIE_API_KEY`), and without one ollama's `keep_alive` can't unload or pin models. Access control for inference belongs in a gateway in front (as with vLLM, TGI and ollama deployments) | MVP |
| API keys for inference too, several users with their own keys | later, if users ask |
| Text-to-speech: Gradium Phonon and Orpheus 3B (English) on candle, OpenAI `/v1/audio/speech` (streamed `mp3`, `opus`, `flac`, `wav`, `pcm`, or `sse`) and `/v1/audio/voices`. No speed or style control (Orpheus takes emotion tags in the text), no voice cloning (the mockup showed Kokoro) | v1 |
| Image input for models with a vision file (`mmproj`), candle backend: Ollama, OpenAI and Anthropic forms, images sent in the request (nothing is fetched) (#62) | v1 |
| Audio input in chats for models whose `mmproj` file holds an audio projector (projector-driven, not architecture-bound), candle backend: OpenAI `input_audio` and an `audio` list in ollama's chat, up to 30 s each | v1 |

## 4. Placement (the differentiator)

| Feature | Stage |
|---|---|
| Model anatomy: each model broken into subsystems (attention, routed experts, shared experts, embeddings, output head, KV cache) with sizes | MVP |
| Machine view: GPUs, RAM per socket, disks, sized as in the mockup | MVP |
| Auto-place: whatever llama.cpp's own fit (`--fit`) decides for the memory that's free right now, shown and verified like any other plan | MVP |
| Edit placement by size or share per tier ("4 GiB of experts on GPU 1, 80% in RAM, rest on disk"), per D6 | MVP |
| Fit check before applying: weights, KV cache, scratch space; refuses plans that don't fit and says why | MVP |
| Apply a placement (reloads the model) | MVP |
| Verified placement: after loading, show where the weights actually are, flag anything that differs from the plan | MVP |
| Show effects users can't set: which GPU holds the expert cache, GPU 0's offload scratch space, how much may be on disk right now | MVP |
| RAM bar that shows what placement costs: our models, free, other processes, and the OS disk cache as deliberately fuzzy segments (min to max over the last minute), per NUMA node | MVP |
| Save placements per model and reuse them | MVP |
| KV cache placement (which GPU, how big) | v1 |
| Predicted speed for a plan before applying it | v1 **?** |
| Placement without reloading (moving a live model) | later, needs own engine |
| Per-expert placement by measured use | later, needs own engine |
| Automatic performance-aware placement per subsystem: the engine chooses where each subsystem goes (across all loaded models) to maximise speed, and adjusts as the workload changes | later, needs own engine |

## 5. Seeing what's happening

| Feature | Stage |
|---|---|
| Per model: tokens/s (prompt and generation), requests, memory per device | MVP |
| Per device: memory used by which model and subsystem | MVP |
| Memory use measured from outside the worker (NVML, `/proc`), per model copy and device; estimates are marked | MVP |
| How much of the disk tier is actually in RAM right now | MVP |
| Expert cache hit rate | v1 |
| Prometheus metrics | v1 |
| OpenTelemetry export (metrics and request tracing) | v2 |

## 6. Interfaces

| Feature | Stage |
|---|---|
| CLI: `pull`, `list`, `rm`, `ps`, `place`, `preset`, and a bare-bones `run` (one streamed reply to a prompt, or a line-by-line chat that keeps its history) | MVP |
| Web UI: the placement view from the mockup, plus model list and status | MVP |
| Interactive chat polish in the CLI (`run`): line editing and history, slash commands, system prompts, sampling options | v1 |
| Chat in the web UI, for trying a model | v1 **?** |

## Decisions

Decided (2026-11-15):
- No speech model in the MVP.
- One request at a time per model, in the MVP only.
- From ollama parity, the MVP gets the ollama-compatible API. The Modelfile stays
  in v1.
  Short names come from registries, not a catalog we maintain: Hugging Face
  shorthand, plus OCI registries anyone can host.

- Localhost by default, and optional API keys only for the endpoints that
  change models or placements (chosen 2026-12-12: open until a key is set).
  Production engines offer at most one shared key and are deployed behind
  gateways.

Nothing open in this document; architecture questions are in
[architecture.md](architecture.md).
