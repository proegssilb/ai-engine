# ai-engine

The most boringly named inference engine.

A placement-aware inference control plane: ollama-like ergonomics, but with
explicit, editable control over how each part of a model is spread across GPUs,
RAM, and SSD. For running serious model workloads on your own hardware.

![Placement UI mockup](docs/mockup.png)

## Start here

- **[docs/vision.md](docs/vision.md)** — the problem, the product, and the
  roadmap (MVP → ollama parity → any Hugging Face model).
- **[docs/decisions.md](docs/decisions.md)** — why it's a control plane over
  existing engines rather than a new engine, the boundary we'd own, and why the
  MVP ships on llama.cpp.
- **[docs/features.md](docs/features.md)** — feature breakdown by stage.
- **[docs/architecture.md](docs/architecture.md)** — components, the placement
  pipeline, and the decisions behind them.
- **[spikes/placement/](spikes/placement/README.md)** — a working proof that a
  Rust control plane can place each part of a model on a specific device or in
  managed RAM through llama.cpp's C API, verified on 2× V100 by checking where
  every weight actually is.

## Quick start

Install a release build (picks the build for your CPU, and the CUDA build if
`nvidia-smi` is present; checks the SHA256 sum):

```bash
curl -fsSL https://raw.githubusercontent.com/proegssilb/ai-engine/main/install.sh | bash
# or: ./install.sh --service    # system-wide, plus a systemd service (user ai-engine, data in /var/lib/ai-engine)
```

`--system` installs to `/usr/local/bin` instead of `~/.local/bin`, `--version`,
`--cpu-only` and `--level v2|v3|v4` override the choices, and rerunning
upgrades.

A CUDA build needs these on the machine at run time: the NVIDIA driver, the
CUDA 12 runtime (`libcudart.so.12`), cuBLAS and cuBLASLt (`libcublas.so.12`,
`libcublasLt.so.12`) and cuRAND (`libcurand.so.10`). `install.sh` checks for
them with `ldd` and leaves an existing install alone if any are missing;
`--cpu-only` installs the build that needs none of them.

For a private repo or a mirror, set `AIE_RELEASE_BASE` (and
`AIE_CURL_AUTH="Authorization: Bearer ..."`).

Releases come from `tools/release.sh`, one binary per x86-64 level (v2, v3 =
AVX2, v4 = AVX-512) and optionally CUDA (sm 70-89; CUDA 12.4 can't build newer).
Dev builds are tuned to the build machine; `AIE_CPU_TARGET=x86-64-v3` (or v2,
v4) makes a portable one.

Or build from source:

Linux, Rust 1.100+, cmake, clang (for bindgen), protoc. CUDA 12.x for NVIDIA
GPUs (12.x still builds for Volta / V100; CUDA 13 doesn't). A build with the
`cuda` feature needs `nvcc`, the CUDA runtime, cuBLAS (with cuBLASLt), cuRAND,
NVRTC and NVML development files, and `libcuda.so` from the driver or the
toolkit's stubs. Candle's kernel build asks `nvidia-smi` for the GPU's compute
capability unless `CUDA_COMPUTE_CAP` is set (70 for a V100).

```bash
git submodule update --init
cargo build --release -p ai-engine                  # CPU only, tuned to this machine (AIE_CPU_TARGET=x86-64-v3 for a portable one)
cargo build --release -p ai-engine --features cuda  # NVIDIA; CUDA_ARCHITECTURES=70 by default

target/release/ai-engine serve &                    # API on 127.0.0.1:11435, data in ~/.ai-engine
target/release/ai-engine pull hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M
target/release/ai-engine pull registry.example.com/team/model:q4   # or any OCI registry
target/release/ai-engine add ~/models/Model-Q4_K_M.gguf --name mymodel   # a GGUF already on disk, as local/mymodel:latest
target/release/ai-engine add ~/models/whisper-tiny --name whisper   # a safetensors model folder (a speech model)
curl -s localhost:11435/api/chat -d '{"model":"hf.co/Qwen/Qwen3-8B-GGUF","messages":[{"role":"user","content":"Hi"}]}'
target/release/ai-engine run hf.co/Qwen/Qwen3-8B-GGUF "Hi"   # one reply; without a prompt, a chat (Ctrl-D or /bye to leave)
target/release/ai-engine place hf.co/Qwen/Qwen3-8B-GGUF   # where every weight really is
```

The API is ollama-compatible under `/api` and OpenAI-compatible under `/v1`,
so existing clients work by pointing them at port 11435. Placement:
`GET/PUT /api/aie/placement`, or `ai-engine place MODEL --set intent.json`
(see [crates/plan](crates/plan/src/lib.rs) for the intent format). To change
several models at once, `POST /api/aie/placement/check` with
`{"edits": [{"model": ..., "intent": ... or null for automatic}]}` says what each
would put where and whether they fit together, without changing anything;
`POST /api/aie/placement/apply` with the same body applies them all, or none
if they don't fit.

### Presets

A preset is a named set of models, each with a placement. Activating one makes
the machine hold that set: its models are loaded, everything else is unloaded,
and neither keep-alive nor making room for another model unloads them.

```sh
ai-engine preset save chat                        # from the loaded models, as they are placed now
ai-engine preset save code --file code.json --on-request
ai-engine preset use code                         # prints what was kept, loaded, unloaded and failed
ai-engine preset list                             # * marks the active one
ai-engine preset off                              # deactivate; the models stay loaded
ai-engine preset rm chat                          # not the active one
```

`code.json` holds the models, and may hold `"on_request": true`. A model takes
a placement `intent` (as `place --set` does) or an `n_ctx`; without an intent
it gets its saved placement, else an automatic one (always automatic with
`"automatic": true`):

```json
{"models": [
  {"model": "hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M", "n_ctx": 8192},
  {"model": "local/whisper:latest"}
]}
```

The active preset is activated again when the daemon starts. A request that
asks for more context than the active preset gives a model is answered 400. A
placement edit with reload is refused (409) for a model whose placement or
context the preset sets. Editing the active preset takes effect when it is
activated again. A request for a model no preset switches for loads it beside
the preset's models, with ordinary keep-alive.

**Switching on request.** With `on_request`, a request for a model that isn't
loaded and isn't in the active preset switches to a preset that has it (of
several, the one sharing the most models with what is active and loaded, then
the first by name). A preset that gives the model less context than the request
names is passed over; where the switch is refused (a model of the preset is
missing, or it doesn't fit), the model loads by itself, as with no preset. The
request is answered as soon as its model is up. A
preset stays up for `preset_min_uptime` (default `30s`) before a request can
switch away from it, so two clients taking turns don't make the machine do
nothing but load.

**What stays up during a switch.** A model in both presets with the same
placement and context keeps its process and goes on serving. New models
that fit beside the old ones load before anything stops. Models that are
leaving finish their replies, then stop. A model whose placement changes keeps
serving until its new copy is up, if both fit; otherwise it is stopped first,
and there is a gap until it has loaded. Models that move are moved one at a
time. Requests for a model that isn't up wait for it.

**Limits.** Nothing changes if a preset's model is missing or the explicit
placements don't fit together (507). But there is no rollback if a load fails
after the switch has begun: the others load, the preset is active, and the
failure is reported. A reply still running after `preset_drain_timeout`
(default `10m`) is cut off. Automatic placements load last, into what is left,
so they are not part of the joint fit check.

The API is `GET /api/aie/presets`, `PUT /api/aie/presets` (`{"name": ...,
"on_request": false, "models": [...]}`, or `"from_loaded": true` in place of
`models`), `DELETE /api/aie/presets` (`{"name": ...}`) and
`POST /api/aie/presets/activate` (`{"name": ...}`, or `null` to deactivate).

### Which engine runs a model

A chat model runs on the **candle** backend (pure Rust; CPU, or NVIDIA GPUs
when built with the `cuda` feature, tested on a V100) wherever candle supports
it, and on **llama.cpp** otherwise. The choice is made before each load:

- candle supports GGUF models, split files included, of architecture `qwen3`,
  `qwen3moe`, `qwen4exp`, `llama`, `gemma3`, `gemma4`, `muse-glimmer` and
  `flint`, when it computes everything their files describe. A tensor it would
  leave out, or a type a GPU can't take, means llama.cpp. Of Gemma 4 that is
  the dense 12B and 31B, the 26B-A4B (mixture of experts) and E2B, E4B
  (per-layer embeddings, shared KV), text, and [audio](#audio-input) for the
  models whose `mmproj` file carries an audio projector (12B run on a V100,
  the rest not tried yet), but no images; Qwen 4 takes images, not audio. With
  thinking on, or with tools, a JSON schema is refused.
- With a saved placement, candle runs it if it can in the free memory, and
  the placement doesn't set `expert_cache_bytes` (a llama.cpp cache).
- With none saved, candle lays the model out itself: GPUs first, then RAM.
  Without an NVIDIA GPU, everything is in RAM. A layout must hold everything
  candle predicts, scratch memory included, with 512 MiB to spare on each
  device. If none does, llama.cpp's own fit is used.

`ai-engine ps`, `ai-engine place MODEL` and the web UI say which engine runs a
model, and why. A load that fails after the choice is an error; the other
engine isn't tried.

**The KV pool.** candle allocates its KV cache at load, for 4 contexts
(`n_ctx`) by default, one per request of a batch. To keep a model on its GPU
it shrinks that to 2 or 1 context before splitting the model over more GPUs or
moving part of it to RAM. Requests then share the pool and wait for room: each
reserves its prompt plus `max_tokens`, or a whole context when `max_tokens`
isn't set, so with a pool of one context such requests run one at a time. Set
`max_batch` or `kv_tokens` to fix the pool; it is then used as it is.

Layers with a sliding window (Gemma 3, Gemma 4, Muse-Glimmer and Flint) take less of it: they keep the
last 1,024 tokens, and the same again from near the end of the prompt so that
the next turn can reuse it. That is at most about 2,100 positions for each
conversation, plus one prompt piece (1,024 by default), whatever the context;
there is room for `max_batch` of them, or for as many as `kv_tokens` holds
whole contexts if that is more. A later request that changes something further
back reads its whole prompt again. Gemma 4 12B (Q4_K_M) on a V100 with the
default 4 contexts, in GPU memory, weights included:

| `n_ctx` | 4,096 | 8,192 | 32,768 | 131,072 |
|---|---|---|---|---|
| After loading | 10.1 GiB | 10.3 GiB | 11.8 GiB | 17.8 GiB |
| Most seen under load | 10.6 GiB | 10.9 GiB | 12.6 GiB | 19.2 GiB |

The KV cache is reserved when the model loads. What grows with a chat is the
memory for reading its prompt: about 0.5 GiB at first, then 7 to 10 MiB for
every 1,000 tokens.

A model with a vision file is given room for pictures by the same means. Where
keeping them would move more of the model off the GPUs, it loads without them,
and says so.

**Pinning an engine.** Save a placement with `"backend": "llama"` or
`"backend": "candle"` (without one, the engine is chosen as above). The web
UI's placement editor has an Engine selector. On one GPU, a Qwen 3 MoE or
Qwen 4 model on candle uses a faster decode path (CUDA graphs);
`AIE_OWNED_DECODE=0` turns it off.

```sh
cat > intent.json <<'EOF'
{"n_ctx": 4096, "backend": "llama",
 "layers": [{"tier": "Ram", "amount": "Rest"}],
 "subsystems": {}, "embeddings": null, "output": null,
 "expert_cache_bytes": 0, "allow_repack": false}
EOF
target/release/ai-engine place hf.co/Qwen/Qwen3-8B-GGUF --set intent.json
```

Settings go in `~/.ai-engine/config.toml` (`listen`, `management_listen`, `stores` (one per disk),
`keep_alive`, `preset_drain_timeout`, `preset_min_uptime`, `n_ctx`, `n_batch`, `threads`, `load_timeout`, `anonymous_cache`, `max_batch`,
`kv_tokens`, `prefill_chunk_tokens`, `candle_drop_page_cache`, `routing_profiles`,
`max_image_tokens`, `api_keys`, `model_defaults`) or `AIE_HOME` / `AIE_HOST` / `AIE_MANAGEMENT_HOST` / `AIE_API_KEY` /
`AIE_MAX_BATCH` / `AIE_KV_TOKENS` / `AIE_MAX_IMAGE_TOKENS` /
`AIE_CANDLE_DROP_PAGE_CACHE` / `AIE_ROUTING_PROFILES`.

| Setting | Default | Meaning |
| --- | --- | --- |
| `max_batch` | `4` | Requests a model on the candle backend runs at once (continuous batching); more wait their turn. `1` is one at a time. llama.cpp always runs one at a time and ignores it. |
| `kv_tokens` | `0` | Token positions of KV cache the candle backend shares between those requests; `0` means `n_ctx * max_batch`, or less where needed to fit ([above](#which-engine-runs-a-model)); setting it or `max_batch` fixes the pool. Memory for all of them is allocated when the model loads, and the placement check counts it. |
| `prefill_chunk_tokens` | `1024` | Prompt tokens the candle backend prefills in one model step, 64 to 8192 (`AIE_PREFILL_CHUNK_TOKENS`). Longer steps are fuller and can prefill faster, but need more GPU memory (which the placement's headroom must cover). While another request's reply is being written, the model's `shared_chunk_tokens` applies instead ([below](#replies-while-a-prompt-is-read)). llama.cpp ignores it (see `n_batch`). |
| `candle_drop_page_cache` | `true` | Whether the candle backend asks the kernel to drop the page cache under the experts it reads from disk, so they aren't held twice (`AIE_CANDLE_DROP_PAGE_CACHE`, 0 or 1). Turning it off can help under a memory cap. |
| `routing_profiles` | `true` | Whether the daemon records which experts each candle model's router picks and keeps the most used in RAM when only some fit (`AIE_ROUTING_PROFILES`, 0 or 1). Off, the lowest-numbered experts come first. |
| `max_image_tokens` | `4096` | The most tokens one image may take ([image input](#image-input); `AIE_MAX_IMAGE_TOKENS`). Bigger images are scaled down (a token is 32x32 pixels with Qwen), so a lower cap means shorter prompts, faster replies and less detail. `0` turns image input off. |

### Model defaults and penalties

A model can be given its own sampling defaults, by the name a request would
use. A Hugging Face name without a tag covers every quantization of that repo,
and an entry with the tag wins over it. Nothing is set by default.

```toml
[model_defaults."hf.co/Qwen/Qwen3-8B-GGUF"]
presence_penalty = 1.5
temperature = 0.7
```

The names are ollama's options: `temperature`, `top_k`, `top_p`, `min_p`,
`seed`, `stop`, `repeat_penalty`, `repeat_last_n`, `presence_penalty` and
`frequency_penalty`, and also `thinking_token_budget`
([below](#thinking-budgets)), `reply_share` and `shared_chunk_tokens`
([below](#replies-while-a-prompt-is-read)). An unknown name or a value out of range stops the daemon
from starting. A request's own field wins (an explicit 0 or 1.0 too), then
`model_defaults`, then the model's registry params, then its GGUF
`general.sampling.*` keys, then llama.cpp's defaults. `model_defaults` applies
to all three APIs and shows in `/api/show`'s `parameters`.

Penalties are taken off the logits before top-k, top-p, min-p and
temperature, and under greedy decoding too. A token in scope has its logit
divided by the repetition penalty (multiplied, if it is 0 or less), then
reduced by the presence penalty plus the frequency penalty times how often it
occurs. Which tokens are in scope follows from where a value was set:

| Set by | Presence and frequency count | Repetition counts |
| --- | --- | --- |
| OpenAI fields `presence_penalty`, `frequency_penalty` (-2 to 2), `repetition_penalty` (vLLM's, above 0) | the reply so far, thinking and tool calls included | the prompt and the reply |
| `model_defaults` | the same | the same |
| ollama `options`, registry params, GGUF keys | the last `repeat_last_n` tokens of prompt and reply | the same |

`repeat_last_n` is the request's, else the model's, else 64; 0 turns those
penalties off and a negative number counts everything. Set in a request it
applies to every penalty, and set in `model_defaults` to that table's too.
Presence and frequency have one scope: if they are set in different places,
the request's wins over `model_defaults`, and that over the model's.

The tokens that end a reply and the model's special tokens (`<|im_end|>`,
`<think>`, `</think>`, `<tool_call>`, `</tool_call>` and the like) are never
penalised, so a penalty can't keep a reply from ending, thinking from closing
or a second tool call from starting. vLLM does penalise them. In structured
output and tool calls the penalties come first, and only tokens the grammar
allows can be chosen.

Penalties need the candle backend. On llama.cpp a request that asks for one
is refused (apart from a `repeat_penalty` of 1.1 alone, which many clients
send unasked: it is ignored), and a model's own are ignored with a warning in
the log.

### Thinking budgets

A budget caps how many tokens a reply's `<think>...</think>` block may take.
At the budget the model is made to write a short closing sentence (Qwen's own:
"Considering the limited time by the user, I have to give the solution based on
the thinking directly now.") and `</think>`, laid out as the template does, and then goes on to its answer or
tool call as usual. A model that closes the block
sooner is left alone, and 0 closes it at once.

| Set by | Value |
| --- | --- |
| OpenAI chat `thinking_token_budget` (vLLM's) | a whole number, 0 or more |
| Anthropic `thinking.budget_tokens` | at least 1024 and under `max_tokens` (which it may pass with an `anthropic-beta: interleaved-thinking...` header) |
| `model_defaults`' `thinking_token_budget` | a whole number, 0 or more |

A request's own value wins over `model_defaults`, which covers chats on all
three APIs; ollama has no field of its own. Raw prompts (`/v1/completions`,
ollama `raw: true`) are never capped, and `/v1/completions` refuses the field.

The count is of the tokens between the tags, whether the template or the model
opened the block. The closing sentence (left out if nothing was thought), the
tag and the answer don't count against it. They do count towards
`max_tokens`, so a budget just under it ends a little sooner to leave room for
them. Stop strings aren't looked for in the closing sentence. A
character split over tokens is finished first, so the block can run up to 3
tokens over. It has no effect with thinking switched off.

Budgets need the candle backend and a chat template that uses
`<think>...</think>`. Without them, a request with `thinking_token_budget` is
refused, while `budget_tokens` (which clients such as Claude Code always send)
and `model_defaults` are ignored with one warning in the log.

### Replies while a prompt is read

When a model on the candle backend writes one request's reply and reads
another's prompt, the two share its time. Two settings of a model's
`model_defaults` say how:

| Setting | Default | Meaning |
| --- | --- | --- |
| `reply_share` | a third | The part of the time, 0 to 0.9, that the replies get to themselves. More makes them faster and the prompt slower. With 0 a reply gets one token per piece of the prompt. |
| `shared_chunk_tokens` | `512` | The most prompt tokens read in one piece, 64 to 8192 (and never more than `prefill_chunk_tokens`). The replies pause for that long; smaller pieces read the prompt more slowly. |

```toml
[model_defaults."hf.co/unsloth/Qwen4-35B-A3B-GGUF"]
reply_share = 0.5
```

Qwen4-35B-A3B on a V100, an 88,000-token chat replying while a new
25,000-token prompt is read:

| `reply_share` | `shared_chunk_tokens` | Reply | Longest pause | Time to read the prompt |
| --- | --- | --- | --- | --- |
| a third | 512 | 21 tokens/s | 0.9 s | 59 s |
| a third | 256 | 21 tokens/s | 0.5 s | 70 s |
| 0.5 | 512 | 30 tokens/s | 0.9 s | 79 s |
| 0.5 | 256 | 30 tokens/s | 0.5 s | 93 s |

A prompt with no reply beside it is read at full speed (36 s here), and so is
a reply with no prompt. They apply when the model loads; requests can't change
them. `max_batch` must be above 1 for two requests to run together at all.

### Image input

A model with a vision file (an `mmproj` GGUF, as for Qwen 4) takes images,
on the candle backend only ([which is the default](#which-engine-runs-a-model)
where it supports the model), and `max_batch` must be 1 or more.

- **Getting the vision file.** `pull` fetches it with the model when the
  Hugging Face repo has one (F16, else BF16, else F32) or the registry
  manifest has a projector layer; pulling a model you already have fetches
  just that file, and a loaded copy takes it at its next load (an idle one
  is unloaded). A file that can't be verified (no SHA-256) is left out, with
  a warning. `add` takes `--vision FILE`, or a single `mmproj*.gguf` beside
  the model; a model served by path uses the one beside it too.
- **Sending images.** PNG, JPEG, WebP or GIF (first frame), in the request
  itself: Ollama `images` (base64, on a message or on `/api/generate`),
  OpenAI `image_url` parts with a `data:image/...;base64,` URL (`detail` is
  accepted and ignored), Anthropic `image` blocks with a `base64` source, in
  user messages and `tool_result`s. The server fetches nothing: `http(s)`
  URLs and Anthropic `url` and `file` sources are refused. `/v1/completions`
  and Ollama `raw` prompts take none.
- **Limits.** 64 images per request (every turn sends the earlier ones
  again), 20 MiB each, 64 MiB for the whole request. Each image counts in the
  prompt's tokens, in `/v1/messages/count_tokens` too.
- **Memory.** The vision weights stay in host memory, and encoding an image
  takes some GPU memory for a moment. Where either doesn't fit, or the file
  doesn't load, the model serves text only and says why, in its warnings and
  in the answer to a request with an image. Encoded images are kept in RAM
  (256 MiB), so a long chat doesn't encode them at every turn.
- `/api/show` lists the `vision` capability for a model that takes images.
  A vision file that fails to load is only known once the model is loaded.

### Audio input

Models take recordings in chats on the candle backend when their `mmproj` file
(the same file, fetched and added the same way, as for
[images](#image-input)) holds an audio projector this engine implements
(`gemma4ua`), their tokenizer holds the audio placeholder tokens, and
`max_batch` is 1 or more. Whether a model takes audio is its `mmproj` file's
projector's business, never its architecture's: any supported architecture
works but Qwen 4 (M-RoPE positions are unverified there).

- **Sending audio.** In `user` messages only. OpenAI
  `/v1/chat/completions`: `input_audio` parts, `data` in base64 and `format`
  `wav` or `mp3`; they stay where they are among the text. Ollama `/api/chat`:
  `audio`, a list of base64 files beside `images` (our addition; ollama has no
  such field), in any format a [transcription](#speech-to-text) takes; they go
  after the text, as the model card advises. Anthropic's API has no audio, and
  `/api/generate` takes none.
- **Limits.** 30 s per recording, 16 per request (every turn sends the earlier
  ones again), 64 MiB for the whole request. A recording is 25 tokens a
  second of the prompt (`usage.prompt_tokens_details.audio_tokens`).
- **What to expect.** With the real model on a V100: spoken questions answered,
  tools called from speech, English transcribed with 0 to 7% of the words wrong
  (Whisper turbo: 0 to 5% on the same clips). Speech translation mostly fails,
  and with thinking off it says it can't hear sounds that aren't speech;
  llama.cpp gives the same kind of replies. The first token took 0.2 s for a
  5 s clip and 1 s for 28 s.
- **A recording after a lot of text isn't heard.** The model then answers that
  no recording was sent, with no error. In a chat, Gemma 4 12B Q4_K_M heard a
  spoken question after about 700 tokens and missed it from about 1,300; Q8_0
  heard it after about 1,900 and missed it from about 2,500. That is one clip
  and one kind of text, so the lengths will vary. llama.cpp misses it at
  similar lengths. Over the OpenAI API, a recording placed before the text of
  its message was heard with up to 6,800 tokens in the prompt. For long spoken
  chats, [transcribe](#speech-to-text) the speech and send the text.
- Anything else (another kind of model, llama.cpp, no `mmproj` file) is a 400
  that says why. `/api/show` lists the `audio` capability for a model that
  takes it; a transcription model has `audio` without `completion`.

### Embeddings

An embedding model is one whose GGUF names a pooling type. It runs on the
candle backend whatever its placement says about one (with none saved,
everything in RAM), and it only embeds: chat and completion requests for it
are refused, as are embedding requests for any other model.

```sh
ai-engine pull hf.co/Qwen/Qwen3-Embedding-0.6B-GGUF:Q8_0
curl http://127.0.0.1:11435/v1/embeddings -d '{
  "model": "hf.co/Qwen/Qwen3-Embedding-0.6B-GGUF:Q8_0",
  "input": ["The capital of France is Paris.", "Ferns have no seeds."]
}'
```

- **Endpoints.** OpenAI `/v1/embeddings` (`input` as text, texts or token
  ids, up to 2048 items; `encoding_format` `float` or `base64`, which
  OpenAI's Python SDK asks for by itself; `dimensions`), Ollama `/api/embed`
  (`input`, `truncate`, `dimensions`, `options.num_ctx`, `keep_alive`) and
  the older `/api/embeddings` (one `prompt`). No `input` to `/api/embed`, or
  no `prompt` to `/api/embeddings`, just loads the model.
- **Vectors** are normalized to length 1. `dimensions` keeps the first that
  many values and normalizes again, which is only meaningful for a model
  trained for it (Matryoshka, as Qwen3-Embedding is).
- **Instructions.** The text is embedded as sent: a model that wants an
  instruction before a query (Qwen3-Embedding does) needs it in the input.
- **Long inputs.** The context is the model's `n_ctx` as for any model
  (4096 by default). `/api/embed` cuts a longer input to fit unless
  `truncate` is `false`; `/v1/embeddings` and `/api/embeddings` refuse it.
  Unlike Ollama, whose `/v1` route cuts it, `/v1/embeddings` follows OpenAI
  and answers `context_length_exceeded`.
- **Refused fields.** Those of other servers that would change the vector
  (`normalize: false`, `add_special_tokens: false`,
  `truncate_prompt_tokens`, `input_type`, `prompt_name`, `messages`, ...).
- **Not supported:** image and audio embeddings (text only); BERT-family
  models (nomic-embed, BGE, MiniLM, mxbai), EmbeddingGemma and rerankers.
  What works is a causal model with last-token pooling, as Qwen3-Embedding,
  of an architecture the candle engine runs (qwen3, llama, gemma3, ...).
  Others are refused before loading.

### Speech to text

Whisper and [Parakeet](#parakeet) models, from their ordinary Hugging Face
safetensors repos, behind OpenAI's two audio routes:

```sh
ai-engine pull hf.co/openai/whisper-large-v3-turbo
curl http://127.0.0.1:11435/v1/audio/transcriptions \
  -F model=hf.co/openai/whisper-large-v3-turbo \
  -F file=@meeting.mp3 \
  -F response_format=verbose_json \
  -F 'timestamp_granularities[]=word' -F 'timestamp_granularities[]=segment'
```

A safetensors model folder already on disk (`config.json`, `tokenizer.json`,
`model.safetensors` or its index and shards) is added with
`ai-engine add DIR --name NAME`, as `local/NAME`. Such a folder is called a
bundle. Three `model_type`s are taken: `whisper`, `parakeet_tdt`, and
`gradium_phonon_tts` ([text to speech](#text-to-speech)). A GGUF with an audio
codec is a speech model too ([Orpheus](#orpheus)). A repo's bundle has one tag,
`latest`; `verify`, `rm` and `ls` work as for other models.

**Speed and memory.** The model runs in RAM unless its placement puts it on a
GPU (builds with the `cuda` feature). Measured for transcription without word
times, model loading excluded:

| Model | Hardware | 11 s of speech | 210 s of speech |
|---|---|---|---|
| whisper-large-v3-turbo | V100 | 0.3 s | 3.2 s |
| whisper-large-v3-turbo | Ryzen 5800X, CPU | 20 s (*) | 115 s |
| whisper-small | Ryzen 5800X, CPU | 2.5 s | 66 s |
| parakeet-tdt-0.6b-v3 (**) | V100 | 0.04 s | 0.9 s |
| parakeet-tdt-0.6b-v3 (**) | Ryzen 5800X, CPU | 1.1 s | 27 s (loading included) |

(*) Measured when a short clip was still encoded twice; about half is expected
now. Turbo takes about 2.5 GB of GPU memory. On the CPU expect a long wait for long
recordings, and consider a smaller model or a GPU. Through the server, with
the model loaded on the V100, the 11 s clip comes back in 0.22 s with turbo
and 0.15 s with whisper-small.

(**) Through the server. Parakeet takes 1.6 GB of GPU memory, 2.0 GB at its
peak, or 2.7 GB of RAM.

A model is placed whole: `ai-engine place MODEL --set intent.json` or the web
UI, all of it in RAM or all of it on one GPU. Splits, the disk tier and the llama.cpp
backend are refused. `keep_alive` and unloading work as for other models. One
request at a time is computed per model copy; others wait their turn, and a
request whose client hangs up is stopped.

**Requests** are `multipart/form-data` with `file` and `model`. This is what
Whisper takes; [Parakeet](#parakeet) takes less.

- Audio: WAV, MP3, M4A/MP4 (AAC), Ogg (Vorbis or Opus), FLAC and WebM/MKV
  (Opus or Vorbis); up to 128 MiB (OpenAI: 25 MB) and 2 hours.
- `response_format`: `json` (default), `text`, `srt`, `vtt`, `verbose_json`.
- `timestamp_granularities[]`: `segment`, `word` (with `verbose_json`).
- `stream=true` (with `json` or `text`): server-sent events, a
  `transcript.text.delta` per segment, then `transcript.text.done`. An error
  after the stream began arrives as an `{"error": ...}` event.
- `language` (a code such as `de` or `pt-BR`, or an English name; detected
  when absent), or `languages[]` with one entry. `prompt`. `temperature`, 0 to
  1: at 0 (default) decoding is greedy, and retried warmer for stretches that
  come out badly (repetitive or improbable), as openai-whisper does. A value
  above 0 is used alone and its result kept.
- A stretch that comes out badly at every temperature is **left out** of the
  transcript (openai-whisper keeps the last try). The server's log names its
  times, and a `verbose_json` response lists them in `dropped`
  (`[{"start", "end"}]`, in seconds; absent when nothing was left out). A
  stretch of near silence (every half second of it below -70 dBFS) is not
  given to the model.
- `chunking_strategy=auto` is accepted and changes nothing.
- `/v1/audio/translations` (speech in any language to English text) takes
  `file`, `model`, `prompt`, `response_format`, `temperature` and `language`
  (the language spoken). It needs a model trained to translate, which
  large-v3-turbo is not: it answers in the language spoken, and its files
  don't say so, so the server can't refuse.

**Not supported.** These are refused with a 400 that names the field, as is any
field not listed above:

- `response_format=diarized_json`, `known_speaker_names[]`,
  `known_speaker_references[]` (no speaker labels)
- `include[]` (so no log probabilities, apart from `avg_logprob` in
  `verbose_json`)
- `keywords[]`
- `chunking_strategy` other than `auto` (no `server_vad`)
- `to_language` (translation is into English only)
- on translations: `stream=true`, `timestamp_granularities[]`,
  `chunking_strategy`, `languages[]`
- more than one entry in `languages[]`, and script subtags (`zh-Hant`)

Also different from OpenAI: `json` answers and stream events carry no `usage`
(`verbose_json` has the audio's duration), the stream has no `[DONE]` line,
and `text` answers end without a newline. There is no realtime API. A speech-to-text model only transcribes:
chat, completion, messages, embedding and speech requests for one are
refused, as is audio for any other model. `/api/show` lists the `audio`
capability.

#### Parakeet

NVIDIA's [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)
is licensed CC-BY-4.0, so credit NVIDIA if you pass on the model. It knows 25
European languages: Bulgarian, Croatian, Czech, Danish, Dutch, English,
Estonian, Finnish, French, German, Greek, Hungarian, Italian, Latvian,
Lithuanian, Maltese, Polish, Portuguese, Romanian, Russian, Slovak, Slovenian,
Spanish, Swedish and Ukrainian.

```sh
ai-engine pull hf.co/nvidia/parakeet-tdt-0.6b-v3
curl http://127.0.0.1:11435/v1/audio/transcriptions \
  -F model=hf.co/nvidia/parakeet-tdt-0.6b-v3 \
  -F file=@meeting.mp3
```

The repo also holds a GGUF and a `.nemo` file. A pull without a tag takes the
safetensors bundle and neither of those.

The routes, audio formats, response formats, segment and word times,
streaming and placement are as for Whisper. On a GPU the encoder runs in F16
and the small decoder in F32. These differ:

- There is no translation: `/v1/audio/translations` is refused.
- `prompt` is refused, as the model takes no text before the audio.
- `temperature` above 0 is refused, as decoding is always greedy. 0 is fine.
- The model finds the language itself and can't be told. `language` may name
  one of the 25, and is then only reported back. Any other is refused.
- The model doesn't say which language it heard. So `verbose_json` has
  `"language": "unknown"` unless the request named one.
- The model has no estimate that there is no speech. `no_speech_prob` is
  always 0.0, because OpenAI's schema requires a number.
- Nothing is retried or left out as Whisper does, so there is no `dropped`.
- Audio up to 2 minutes is heard in one piece. Longer audio is heard in
  windows of 100 s, with 10 s of context on each side. The decoder carries on
  from window to window, so no word is cut at an edge.

Each refusal is a 400 that names the field (`model` for translations).

**Which to choose.** In our tests Parakeet was fast and accurate in English: a
2.3% word error rate on 500 s of an audiobook. It is less dependable in other
languages. Of four French recordings it garbled one (56% of the words wrong,
Whisper turbo 12%) and left 8 s of speech out of another, with nothing in the
response to say so. NVIDIA's model gave the same text in transformers. Two
German recordings came out well. Use Whisper turbo where a language other than
English matters.

### Text to speech

Two models, behind OpenAI's speech route: Phonon, small enough for a CPU, and
[Orpheus](#orpheus). Gradium Phonon, a 31M model for **English only**. The model and its
voices are two repos:

```sh
ai-engine pull hf.co/gradium/phonon-31m-en --voices hf.co/gradium/phonon-voices
curl http://127.0.0.1:11435/v1/audio/speech \
  -H 'content-type: application/json' \
  -d '{"model": "hf.co/gradium/phonon-31m-en", "input": "Hello there."}' \
  -o hello.mp3
```

Without `--voices` the model has its `default` voice alone; a later pull with
it adds the others. A model folder on disk is added with `ai-engine add DIR`,
voices in its `voices/` folder. The model is placed and unloaded as a
speech-to-text model is: in RAM unless placed whole on one GPU. One request
at a time is spoken per model copy; a slow reader doesn't delay the next one,
and a client that hangs up stops its request.

**Speed and memory.** Measured with the real model on a Ryzen 5800X CPU:
speech starts after about 40 ms with the default voice (about 90 ms the first
time another voice is used), 46 s of audio takes 6.3 s to make with 4
threads, and the model takes about 260 MB of RAM. Whisper large-v3-turbo,
transcribing a 441-word text read by it, got 0 to 0.2% of the words wrong. A
text-to-speech model gets at most 4 threads by default, as more were slower
there; the `threads` setting overrides that.

**Request** (JSON, up to 1 MiB):

- `model`, and `input`: 1 to 4096 characters. Numbers, prices, dates, e-mail
  addresses and the like are read out; emoji are skipped.
- `voice`: a voice's name, ignoring case and accents. Phonon's `default` or
  Orpheus's `tara` if omitted.
- `response_format`: `mp3` (default, as OpenAI; 64 kb/s), `opus` (Ogg,
  32 kb/s), `flac`, `wav`, `pcm`. All are mono at 24 kHz, the last two
  16-bit; a streamed WAV header says the largest length it can, not the true
  one.
- `stream_format`: `audio` (default), or `sse`: `speech.audio.delta` events
  with base64 pieces of the encoded audio, then `speech.audio.done` with
  `usage` (`input_tokens` of text, `output_tokens` of audio: Phonon's 80 ms
  frames, or Orpheus's audio tokens, seven for about 85 ms).
- `speed`: 1 only. `stream`: `true` or `false`, either way the audio streams.

**Response.** The audio is sent in chunks as it is made. A failure before the
first of it is an ordinary error; after that the server drops the connection
before the body's end, so that cut-off audio isn't taken for the whole
(HTTP/1.1; an HTTP/1.0 client can't tell). With `sse`, the stream ends with
an `{"error": ...}` event and no `speech.audio.done`. Each group of sentences
has a length limit by its number of tokens; if the model hasn't ended the
group by then, its audio is cut off there (or has run on), the server's log
says so, and the response succeeds.

**Voices.** `GET /v1/audio/voices?model=NAME` gives
`{"voices": [{"id", "name"}], "default_voice": "default"}`; without `model`,
the voices of every installed text-to-speech model, each with its `model`,
and `"default": true` on each model's default voice. The top-level
`default_voice` is then there only if every listed model has the same one.
`/api/show` lists the `speech` capability and `voices`. Neither loads the
model. Orpheus's default voice is `tara`.

**Not supported.** These are refused with a 400 that names the field:

- `response_format=aac`
- `speed` other than 1
- `instructions` (other than empty)
- custom voices (`voice: {"id": ...}`), and OpenAI's voice names (`alloy`, ...)
- any field not listed above, such as `language`, `seed` or `sample_rate`

Also not supported: languages other than English, and cloning a voice from a
recording.

**Limits.** More than 32 speech requests at once get a 503. A request whose
audio could pass 15 minutes, by the length limits of its groups of sentences,
is refused with a 400 before any is made: 4096 characters of prose are well
within it, the same of digits or symbols, which are read out as words, may
not be. So the audio a request holds in the server until its client takes it
is at most 86 MB, and 2.8 GB over 32 requests. A response whose client takes
nothing for 60 s is given up: its place and its audio are freed, and the
response breaks off if it is read again.

#### Orpheus

Orpheus 3B is a Llama model (GGUF) that writes audio tokens. The SNAC codec,
from a second repo, turns them into sound:

```sh
ai-engine pull hf.co/lex-au/Orpheus-3b-FT-Q8_0.gguf --codec hf.co/hubertsiuzdak/snac_24khz
curl http://127.0.0.1:11435/v1/audio/speech \
  -H 'content-type: application/json' \
  -d '{"model": "hf.co/lex-au/Orpheus-3b-FT-Q8_0.gguf", "input": "Well <sigh> here we are.", "voice": "leo"}' \
  -o hello.mp3
```

- If the model is already installed, only the codec is downloaded. For local
  files: `ai-engine add FILE.gguf --codec DIR`, with the codec's `config.json`
  and `model.safetensors` or `pytorch_model.bin` in `DIR`. The `/api/pull`
  field is `codec`.
- The model is recognised by its tokens, not its name. With a codec it speaks
  and no longer chats. Without one it is an ordinary text model. `verify`,
  `rm` and a new `pull` take care of the codec's files too.
- Voices: `tara` (default), `leah`, `jess`, `leo`, `dan`, `mia`, `zac`, `zoe`.
  These are the English model's.
- Emotion tags can be written in the text: `<laugh>`, `<chuckle>`, `<sigh>`,
  `<cough>`, `<sniffle>`, `<groan>`, `<yawn>`, `<gasp>`.
- Long text is spoken in groups of whole sentences of up to 240 characters,
  a digit counting as five and a spoken symbol as eight. Each group is
  generated on its own.
- It runs in one place: RAM or one GPU. It cannot be split. A placement saved
  while it was a text model is refused if it splits the model; its context
  size is ignored. On a GPU the token embeddings stay in RAM. `ai-engine ps`
  shows both parts.

**Speed, memory and accuracy**, with the 8-bit GGUF above:

- On a V100 the first audio comes after 0.26 s (2.8 s for the first request,
  which loads the model), and a second of audio takes 0.75 to 0.8 s to
  compute. One request is spoken at a time per copy and the others wait: two
  at once took 1.27 s for each second, so both listeners heard gaps.
- On a Ryzen 5800X CPU it is 12 times slower than real time. Use a GPU there,
  or Phonon.
- On the GPU it may take up to 4.5 GiB, and 0.5 GiB of RAM besides; in RAM
  alone, up to 5.1 GiB. `ai-engine place MODEL` shows this before a load.
  Idle it holds less, as not all of the KV cache has been touched.
- Whisper heard short texts without errors, and 1500 characters with 2 to 4%
  of the words wrong. Digits such as "0142" are sometimes said unclearly.
- The emotion tags are taken, but whether each one sounds was not checked.
- There is no seed option.

**Licence.** The Orpheus page says Apache-2.0. Its base is Llama 3.2 3B
Instruct, so Meta's Llama 3.2 Community License also binds whoever uses or
passes on the model: its acceptable-use policy, and "Built with Llama" and a
copy of the licence when offering or distributing it. ai-engine ships no
weights. The original repo is gated: you accept its terms on Hugging Face. The
SNAC codec is MIT.

### Verifying a model

```sh
ai-engine verify hf.co/OWNER/REPO:TAG            # report only
ai-engine verify --repair hf.co/OWNER/REPO:TAG   # download what is wrong
```

`verify` compares an installed Hugging Face model with its repo **at the
commit it was pulled at** (the manifest records it): every weight part, and
the repo's vision file. Each installed file is checked for presence, size
and SHA-256. It reports what is missing, damaged, or extra.

- It only reports, unless `--repair` is given. Repair downloads missing and
  damaged files from that same commit, checks their hashes, and updates the
  manifest and the model's folder. Extra files are never removed.
- If the commit is no longer on the Hub, it says so, checks only what is
  installed, and downloads nothing.
- `local/` and registry models have only their installed files checked, and
  nothing is downloaded for them. `--repair` does restore their missing or
  wrong links in the model's folder.
- Weight parts enter the manifest only all together. If one fails to
  download, parts downloaded for a new set are removed again, and the report
  says so.
- Hashing reads every byte: for 24 GB, about 15 s from a fast NVMe disk on a
  CPU with SHA extensions, about a minute from a SATA SSD, and several from a
  hard disk. `--quick` checks sizes only, which misses changed content.
- Pulls, adds and removals wait or are refused while it runs. A loaded copy
  keeps the files it has until it is unloaded (an idle one is, after a repair).

The API is `POST /api/aie/verify` with `{"model": ..., "repair": false,
"quick": false}`; progress streams as for `/api/pull`, and the last line has
the reports (`"stream": false` for just that).

In the web UI, "Verify files" on a model's card does the same: it reports
first, and offers a re-download button when there is something to download.

### Memory usage

`ai-engine ps` shows what each loaded model copy holds: SIZE (in all), GPU
and RAM. GPU memory is what NVML reports for the worker process (the number
`nvidia-smi` shows). RAM is the process's own memory (`RssAnon`, `RssShmem`
and huge pages); mapped model files are listed apart
(`usage.host.mapped_files`), since the system can drop them. A `~` means an
estimate, made from what the engine says it allocated, because NVML isn't
available or doesn't list the process (as inside some containers).

In `/api/ps`, `size` is GPU plus RAM, `size_vram` the GPU part and
`size_weights` the size of the weights in the files.

A load that can't fit is refused before anything is allocated (HTTP 507),
with the device, the MiB needed for weights and KV cache, the MiB free and
what to change. Only memory that will certainly be needed refuses; where the
memory that may never be needed (scratch, caches) might not fit, the model loads
with a warning, which the daemon also logs. When a model is ready, the daemon
logs the most it may hold on each device and what it holds so far.

### A separate management address

By default everything, the web UI included, is on one address (`listen`).
Set `management_listen` (or `AIE_MANAGEMENT_HOST`) to a second address to
split them, for example to give a gateway the inference port and firewall
the management port separately:

| Route | `listen` (split) | `management_listen` |
|---|---|---|
| `/`, `GET /api/version`, `GET /api/tags`, `GET /api/ps`, `POST /api/show` | yes | yes |
| `POST /api/chat`, `POST /api/generate` | yes | yes |
| `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions` | yes | yes |
| `POST /v1/messages`, `POST /v1/messages/count_tokens` | yes | yes |
| `POST /api/embed`, `POST /api/embeddings`, `POST /v1/embeddings` | yes | yes |
| `POST /v1/audio/transcriptions`, `POST /v1/audio/translations` | yes | yes |
| `POST /v1/audio/speech`, `GET /v1/audio/voices` | yes | yes |
| `POST /api/pull`, `DELETE /api/delete` | no | yes |
| everything under `/api/aie/` (add, verify, placement, presets, machine, stats) | no | yes |
| the web UI, `/ui/` | no | yes |

The management address serves every route, because the web UI loads and
unloads models through `/api/chat` and lists them with `/api/tags` and
`/api/ps`. The CLI sends `pull`, `add`, `verify`, `rm`, `place` and `preset` to
`--management-host` / `AIE_MANAGEMENT_HOST` when that is set, and
everything else to `--host` / `AIE_HOST`, so the same two variables work
for `serve` and for the client commands. On the inference address the
management routes answer 404, with a message pointing to the management
address.

API keys apply the same way on both addresses. Without a key set, an
inference client can still load, pin or unload models with ollama's
`keep_alive` (an empty chat with `keep_alive: 0` unloads), so a split
deployment should set one: then `keep_alive` needs the key on either
address, and the gateway's clients can only run models. The two addresses
must not overlap (the same address, or the same port with either one
`0.0.0.0` / `::`), and the daemon won't start if either can't be bound.

### Anthropic Messages API

`POST /v1/messages` and `/v1/messages/count_tokens` serve Anthropic's API, so
its SDKs and Claude Code can use a local model: set `ANTHROPIC_BASE_URL` to
the server's address (no `/v1`), any `ANTHROPIC_API_KEY`, and the model's
name. It covers `system`, text, `tool_use` and `tool_result` blocks, custom
tools, `tool_choice`, `stop_sequences`, streaming, `thinking`,
`output_config.effort`, and `output_config.format` (`json_schema`, candle
backend only). `GET /v1/models` answers in Anthropic's shape to a request with
an `anthropic-version` header.

### Claude Code

Claude Code asks for `claude-*` models unless its own variables name another;
this server answers 404 to any model it doesn't have. Set them to a local
model's name:

```sh
export ANTHROPIC_BASE_URL=http://127.0.0.1:11435
export ANTHROPIC_API_KEY=local
export ANTHROPIC_MODEL=hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0
export ANTHROPIC_DEFAULT_OPUS_MODEL=$ANTHROPIC_MODEL
export ANTHROPIC_DEFAULT_SONNET_MODEL=$ANTHROPIC_MODEL
export ANTHROPIC_DEFAULT_HAIKU_MODEL=$ANTHROPIC_MODEL  # background tasks too
export ANTHROPIC_DEFAULT_FABLE_MODEL=$ANTHROPIC_MODEL
# the context the server gives it (n_ctx); Claude Code assumes 1M otherwise
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=131072
# drops a line that changes with every request at the start of the system
# prompt, which defeats the prompt cache
export CLAUDE_CODE_ATTRIBUTION_HEADER=0
```

(`ANTHROPIC_SMALL_FAST_MODEL` is deprecated in favour of the Haiku variable.)
The server's default context, 4096 tokens, is far too small for a coding
agent: set `n_ctx = 131072` or so in config.toml.

### Differences from the API specs

These apply to the Anthropic, OpenAI (`/v1/chat/completions`,
`/v1/completions`) and ollama (`/api/chat`, `/api/generate`) APIs.

Refused with a 400, because following them would change the answer and nothing
here does:

- Documents and video; images by URL or file id; images or
  [audio](#audio-input) for a model or an API that can't take them.
- Server tools (`web_search`, ...), OpenAI `web_search_options` and custom
  tools, `mcp_servers`, `container`, OpenAI `functions` (use `tools`).
- A `strict` tool whose schema can't be enforced, and a structured-output
  schema with a keyword that isn't supported (see below).
- `logit_bias`, `logprobs`, `suffix`, `echo`, `n` and `best_of` over 1; ollama
  `template` and `context`. Defaults (0, false, empty) are accepted.
- Penalties on the llama.cpp backend (see [above](#model-defaults-and-penalties)).
- Prefilling the answer.

Accepted and ignored: `store`, `metadata` (but `metadata.user_id` names the
session), `user`, `service_tier`, `verbosity`, `speed`, `inference_geo`,
`cache_control` (caching is automatic), `context_management` (nothing is
cleared or compacted), the `anthropic-version` and `anthropic-beta` headers,
`thinking.display` (the whole thinking is returned), `output_config.effort`
without `thinking`, a tool's `eager_input_streaming`, `input_examples` and
`defer_loading`, ollama's `truncate` and `shift` (an over-long prompt is an
error), and fields this server doesn't know.

Different:

- Penalties never touch end-of-generation or special tokens, and ollama's
  `repeat_penalty` (1.1 included) is applied on the candle backend
  ([how they count](#model-defaults-and-penalties)). The Anthropic API has no
  penalty fields; only a model's defaults apply to it.
- `tool_choice` `any` and `tool` (OpenAI's `required` and named function) are
  enforced: after any reasoning the model can only write a tool call, in its
  template's own syntax, with arguments held to the tool's schema as far as it
  is supported; a tool not marked `strict` falls back to free arguments past
  that. This needs the candle backend and a
  template with Qwen or Hermes style `<tool_call>` blocks; otherwise the
  request is refused with a 400.
- Under `auto`, where some tool is `strict`, a call the model starts must be a
  well-formed call of one of the offered tools: a `strict` one's arguments are
  held to its schema, another's stay free, and the text around calls is free.
  On the llama.cpp backend, or with a template whose call syntax isn't known,
  `strict` is accepted and not enforced under `auto`.
- With Qwen 4's XML call syntax nothing can be escaped: a constrained call
  cannot write `</parameter>` or `</tool_call>` in an argument, so text asking
  for them is lost. A `strict` parameter may be a string, a string or null, or
  anything that isn't a string, but not a mix of strings and other types.
- Without a forced call, a tool's input arrives in one piece, when the call is
  complete. A call cut off by `max_tokens`, a full context or a stop string is
  dropped.
- `disable_parallel_tool_use` and `parallel_tool_calls: false` end the answer
  after its first call.
- `budget_tokens` caps the thinking on the candle backend
  ([how](#thinking-budgets)); on llama.cpp it is not a cap. It also picks an
  effort level for templates that take one: under 4096 is `low`, under 16384
  `medium`, else `high`; `output_config.effort` wins. Without `thinking`,
  `/v1/messages` doesn't think; `between_tools` is the same as that.
- A thinking block's `signature` is a fixed placeholder.
- A stream's `message_start` counts the whole prompt in `input_tokens`;
  `message_delta` splits off what came from the cache.
- A system message after the first turn reaches the model as the user's; one
  with no text is skipped.
- A `tool_reference` in a tool result (Claude Code's tool search) reaches the
  model as a line naming the tool.
- The prompt cache is per session: the `X-Session-Id` header, else
  `metadata.user_id` or `prompt_cache_key`.
- A silent stream is kept open: `ping` events on `/v1/messages`, `: keep-alive`
  comments on the OpenAI API, and on ollama's, lines with an empty `content` (or
  `response`).

### JSON Schema

Enforced, in structured output and in tool arguments: `type`, `properties`,
`required`, `additionalProperties`, `items`, `minItems` and `maxItems` (up to
1000), `enum` and `const` of plain values, `anyOf`, `allOf` of one schema,
`$ref` within the schema (recursive too), and:

- `pattern`, matched anywhere in the string unless anchored, as JSON Schema
  has it. ECMA syntax: classes, `\d` `\w` `\s`, groups, alternation,
  quantifiers, `^` and `$`. Lookarounds, backreferences, `\b` and `\p{...}`
  are refused.
- `format`: `date-time`, `date`, `time`, `duration`, `email`, `hostname`,
  `uri`, `ipv4`, `ipv6`, `uuid`. Other values are accepted and ignored, as the
  hosted APIs do. Narrower than the RFCs in places: no leap seconds, up to 9
  fraction digits, email addresses with an unquoted local part and a dot in
  the domain, absolute URIs.
- `minLength`, `maxLength` (up to 1,000,000), counted in characters.
- `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`: exact for
  integers. A bounded `number` is written without an exponent and, with a
  fraction, in no more than 15 significant digits, so that reading it as a
  double doesn't move it past a bound.
- `multipleOf`, a positive integer on an `integer`.

A string with any of `pattern`, `format` or a length is written without `\u`
escapes (other characters are written as they are). A request whose patterns
and lengths would take too large an automaton is refused. Every other keyword
that would limit the output (`oneOf`, `not`, `patternProperties`,
`uniqueItems`, ...) is refused.

### API keys

With no key set, every endpoint is open, as in ollama; the server listens on
localhost by default. Once at least one key is set (`api_keys = ["..."]` in
config.toml, and/or `AIE_API_KEY`), the endpoints that change what the
server holds need `Authorization: Bearer <key>` (or `x-api-key: <key>`) and answer 401 without it:
`POST /api/pull`, `DELETE /api/delete`, `POST /api/aie/add`,
`POST /api/aie/verify`,
`PUT /api/aie/placement`, `POST /api/aie/placement/apply`,
`PUT` and `DELETE /api/aie/presets` and `POST /api/aie/presets/activate`. Reading and
inference stay open, but without a key ollama's `keep_alive` is ignored and
an explicit load or unload (an empty chat or embedding request with
`keep_alive`) is refused, so
nobody can unload or pin models. The CLI sends `AIE_API_KEY` if it is set
in its environment. The web UI asks for the key the first time it needs
it and keeps it in the browser. Anything listening beyond localhost should
set a key; access control for inference belongs in a gateway in front.

Requests without a session id (`prompt_cache_key`, an `X-Session-Id`
header, or `metadata.user_id` on `/v1/messages`) share one prompt cache per model copy, so on a shared server one
client's `cached_tokens` can show how much of its prompt matched another's.
A real deployment should have its gateway require a session id, set
`anonymous_cache = false`, or both.

## Status

The serving path works end to end on CPU and GPU, and has been run with real
models on V100s with both backends. Against the MVP list in [features.md](docs/features.md):

| Area | Done | Not yet |
|---|---|---|
| Install | one binary (daemon, worker, CLI); config file; CUDA build; systemd unit (`contrib/systemd`); portable CPU builds (x86-64 v2/v3/v4, `AIE_CPU_TARGET`); `tools/release.sh` and `install.sh` (see below for what is verified) | v4 build compiled but not run (no AVX-512 here) |
| Models | pull by Hugging Face shorthand and from OCI registries (verified, resumable, split models); local GGUF files; Whisper, Parakeet and Phonon safetensors folders (pulled or added); an audio codec beside an Orpheus GGUF; list, verify and repair, remove; several stores, one per disk, chosen at pull (`--store`) | registry credentials (v1) |
| Serving | ollama and OpenAI APIs with streaming; several models at once; presets; keep-alive; one request at a time per model copy on llama.cpp, continuous batching on candle, with optional copies per model (#17); image input for models with a vision file, candle backend (#62); text embeddings, candle backend (#54); speech to text with Whisper and Parakeet; English text to speech with Phonon and Orpheus; audio input in chats for models whose `mmproj` file holds an audio projector, candle backend (#135) | image input on llama.cpp; image input for Gemma 4; realtime audio; video |
| Placement | anatomy; auto-place (candle's layout, or llama.cpp's fit); intents by share per tier; fit check by our estimate, then llama.cpp's dry run before loading; apply on reload; every load verified weight by weight; web UI with machine view and placement editor (`/ui/`) | KV cache placement (v1) |
| Monitoring | per model: requests, tokens, prompt and generation speed, disk-tier residency (`/api/aie/stats`, UI); per device: used and free memory, and what each model holds as measured by NVML and the kernel (`/api/ps`, `ai-engine ps`, `/api/aie/machine`; see "Memory usage"); the machine view's RAM bar shows the last minute of host memory (ours, free, other, disk cache; blurred by how much each border moved), per NUMA node on multi-socket machines (verified on a one-node machine only); placement panel shows per-device weights/KV/scratch, expert cache split and disk-tier residency | Prometheus (v1) |

Release tooling: tagging `vX.Y.Z` (matching the workspace version in
`Cargo.toml` and a `CHANGELOG.md` section) runs `.github/workflows/release.yml`,
which builds every CPU level, plain and CUDA, on Ubuntu 22.04 (glibc 2.35),
smoke-tests the CPU binaries, and publishes them with `SHA256SUMS` and the
changelog section as release notes. Pull requests that change the release
tooling run the same builds without publishing. `install.sh` is
shellcheck-clean and tested against a local mirror (detection, checksum,
upgrade in place). The published v3 CUDA build of 0.2.0 runs on a V100. Not
verified: the `--service` path on a real systemd host, and running the v4 build.
CI (`.github/workflows/ci.yml`: fmt, clippy, tests, UI check and build) runs
on every push to main and every PR. The tests that need a real model skip
themselves there, so CI doesn't exercise inference.

## Layout

```
crates/
  gguf/        GGUF header reader (cross-checked against llama.cpp's)
  anatomy/     model -> subsystems with sizes
  audio/       decode uploaded recordings; encode spoken audio
  speech/      Whisper, Parakeet, Phonon and Orpheus on candle
  plan/        intent -> plan -> fit check -> llama.cpp settings
  store/       model store: Hugging Face pulls into content-addressed blobs, safetensors bundles
  llama/       llama.cpp backend: static build, placement, verification, generation
  proto/       daemon <-> worker gRPC protocol
  worker/      one process per loaded model
  daemon/      lifecycle, ollama/OpenAI/placement APIs
  cli/         the ai-engine binary
docs/          vision, decisions, features, architecture
fixtures/      header-only GGUFs of real models, for tests
spikes/        throwaway experiments that answer one question each
tools/         dep-age.py (how old each locked dependency is), release.sh (release tarballs)
install.sh     one-command installer
THIRD-PARTY-NOTICES.md  licences of the ported and bundled code
vendor/        pinned dependencies as submodules (llama.cpp)
```

Tests that need a real model use Qwen3-0.6B (`cargo run -p aie-store --example
pull -- ~/aie-store hf.co/Qwen/Qwen3-0.6B-GGUF`) and skip without it.
