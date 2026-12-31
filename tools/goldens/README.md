# Golden outputs for the Qwen4 port

Dev-only tooling. It builds tiny random models, runs them through Hugging Face
transformers (the reference implementation), and saves per-layer outputs. The
results are committed under `fixtures/goldens/`, so CI and the Rust tests need
no Python. Run `regenerate.sh` only when the models or the set of captured
tensors change.

Nothing here is C++: the goldens come from transformers, not from a new
llama.cpp tool. llama.cpp is used only for its converter
(`vendor/llama.cpp/convert_hf_to_gguf.py`), to make the GGUFs.

## Models built at test time, checked against the vendored llama.cpp

The transformers-first route above needs Hugging Face transformers and torch
(pinned in `requirements.txt`, installed by `regenerate.sh` into a venv). That
Python stack is not available in this workspace's environment, so the
architectures added since — Gemma 4's 26B-A4B and E2B/E4B, Muse-Glimmer,
Flint, and the audio seam — use no committed goldens at all. Their tests build
tiny random models at test time and check them against the engine this
repository vendors:

* **Fixtures are written at test time** with the `aie-gguf` writer
  (`aie_gguf::write::Writer`). `crates/candle/tests/common/mod.rs` has a
  `Kind` per architecture and `tiny_with`, which builds a small random model
  around a vocabulary from `vendor/llama.cpp/models/`; `gemma4_moe.rs`,
  `gemma4_e.rs`, `audio_seam.rs`, `flint.rs`, `muse_glimmer.rs` and
  `support.rs` rewrite or extend the committed `tiny-gemma4.gguf` /
  `tiny-qwen3.gguf` the same way — adding expert tensors, per-layer embedding
  blocks, an `mm.a.input_projection.weight`, sinks, metadata keys. Nothing new
  is committed, and CI stays Python-free.
* **The oracle is the vendored llama.cpp** (the Dec 3 pin under `vendor/`),
  through `common/mod.rs`'s `LlamaCpp` (greedy generation, token for token)
  and `common/llama_logits.rs` (step-by-step logits through the raw bindings,
  with settings that vary llama.cpp's own summation order as a noise
  baseline). The greedy-agreement tests are `tiny_parity.rs`,
  `muse_glimmer.rs`, `flint.rs`, `gemma4_moe.rs`
  (`logits_match_llama_cpp`, `every_layer_matches_llama_cpp`) and
  `gemma4_e.rs`. Where a fused prefill-attention kernel exists (CUDA builds),
  `flint.rs` also runs its parity with `AIE_CANDLE_PREFILL_ATTN=candle`, by
  re-executing the test binary as a child because the env is read once per
  process. Real-size models go through the same oracle via `real_models.rs`
  when `AIE_CANDLE_TEST_MODELS` points at them.
* **What this guarantees**: our graph computes what llama.cpp's graph
  computes — the same tensors read the same way, the same text out on tiny
  models — not what transformers computes. For the committed Qwen
  architectures candle also matches transformers' own outputs to 1e-4..1e-3
  (`qwen4_e2e.rs`, `goldens.rs`), but for the new architectures agreement
  with transformers was never directly observable here; the converter-side
  conventions (Muse's norm shift and rope unpermute, Flint's sink rename) are
  mirrored from llama.cpp's loader instead.

The committed goldens remain the reference for what they cover: `goldens.rs`
still pins `tiny-qwen3` and `tiny-qwen4`, and `gemma4.rs`'s
`a_recording_matches_transformers` compares the audio embedder against the
transformers-produced `tiny-gemma4-audio.goldens.safetensors`, captured while
that Python stack was still available.

## Files

| File | What it does |
|---|---|
| `requirements.txt` | pinned Python packages (transformers 5.27.1, torch 2.16.0, ...) |
| `make_tiny.py` | builds `tiny-qwen3` and `tiny-qwen4` as HF checkpoints, seeded, plus a toy 512-token byte-level BPE tokenizer |
| `convert_tiny.py` | runs the vendored converter (f32) with one patch: it declares the BPE pre-tokenizer `qwen2`, since the converter identifies it by a hash of a probe text that a toy vocabulary can't match |
| `dump_goldens.py` | runs transformers on fixed token ids and writes the goldens |
| `dump_image_goldens.py` | runs the tiny Qwen4 text model with two pictures in the prompt and writes their goldens |
| `gemma4_goldens.py` | the tiny `gemma4_unified`: GGUF and goldens for text (`tiny-gemma4.*`), and GGUF, `mmproj` and goldens for audio (`tiny-gemma4-audio*`) |
| `regenerate.sh` | all of the above, into `fixtures/goldens/` (default venv `~/.cache/aie-goldens-venv`, override with `GOLDENS_VENV`) |

Output, all under `fixtures/goldens/`: `tiny-qwen3.gguf` (572 KB),
`tiny-qwen4.gguf` (601 KB), `tiny-qwen3.goldens.safetensors` (227 KB),
`tiny-qwen4.goldens.safetensors` (772 KB). The GGUFs are byte-for-byte
reproducible; the safetensors hold the same numbers every run, but the header's
metadata order may vary.

## The models

`tiny-qwen3`: Qwen 3, 2 layers, hidden 64, 4 query heads, 2 KV heads, head dim
16. An architecture our engine runs today.

`tiny-qwen4`: `Qwen4MoeForConditionalGeneration` (model_type `qwen4_moe`) text
model, converted to the `qwen4exp` architecture. Hidden 32, 4 layers: 3
DeltaNet and 1 full attention (`full_attention_interval` 4), 4 query heads and
2 KV heads of dim 16 (a quarter rotated, M-RoPE sections [2,1,1]), DeltaNet
with 2 key and 4 value heads of dim 8 (conv kernel 4), hyper-connections with 4
streams and low rank 8, 8 experts with top 2 plus a shared expert (ff 16),
PLE at layer 1 (0-based; HF `ple_layer_ids=[2]`) with 3-grams, 4 heads per
n-gram order and a dilated conv of kernel 4, and the QSA indexer with 4 heads
of dim 16, compress ratio 4 and budget 8 tokens.

Choices and workarounds:

* The 44-token prefill is far above the indexer budget of 8, so sparse
  selection is really exercised (the last query keeps 2 of 11 groups).
* **No MTP layer.** transformers ignores `mtp.*`, so there are no goldens for
  it, and the converter is run with `--no-mtp`. The production GGUF has one.
* A tiny **vision tower** (1 block) is in the HF checkpoint, because the
  config class builds a full-size one otherwise. The text-only conversion
  drops it; it is not in the GGUF.
* **`output_gate_type="sigmoid"`.** llama.cpp's `qwen4exp` graph gates the
  DeltaNet output norm with a sigmoid, always, and the converter has no key for
  it. transformers defaults to `hidden_act` (silu) when the config leaves it
  unset. With the default the two disagree by ~1 in the logits; with sigmoid
  they agree. Check the real checkpoint's config sets it.
* The indexer score is a sum of ReLUs, so rows can hold several exact zeros;
  if the selection's cut-off falls inside them, torch and ggml keep different
  groups. `dump_goldens.py` fails if the gap at any cut-off is under 1e-3
  (smallest in the committed file: 1.7e-2). If you change the models and it
  fails, change `SEED` or the indexer head count in `make_tiny.py`.
* The converter's own requirements pin transformers 4.57.6, which has no
  `qwen4_moe`; it works with 5.27.1. Python 3.13.

## What is in a golden file

Everything is float32 unless noted, batch dimension dropped, first dimension
the token axis (`T` = 44 for `prefill.`, 1 for each `decode.<step>.`, steps
0-3; decode steps run on the model's own cache, one token each). `H` is the
hidden size, `W` = hc_count * H (the four residual streams, stream-major).

Both models:

| Name | Shape | Meaning |
|---|---|---|
| `input_ids.prefill`, `input_ids.decode` | int64 [44], [4] | the token ids (an end-of-text id sits at position 20 so PLE's n-gram hash has a boundary) |
| `prefill.logits`, `decode.<s>.logits` | [T, vocab] | final logits at every position |
| `prefill.embed.out`, ... | [T, H] | embedding lookup |
| `<p>layer.<i>.in`, `<p>layer.<i>.out` | tiny-qwen3 [T, H]; tiny-qwen4 [T, W] | decoder layer input and output (for Qwen4 the full multi-stream residual) |
| `<p>layer.<i>.mixer.out` | [T, H] | token mixer output: attention, or DeltaNet / QSA attention for Qwen4 |
| `config.*` | int64 | the HF config facts the GGUF must agree with (layer indices 0-based) |

`<p>` is `prefill.` or `decode.<s>.`.

tiny-qwen3 only: `<p>layer.<i>.mlp.out` [T, H] and `<p>final.norm` [T, H]
(after the last RMSNorm, before `lm_head`).

tiny-qwen4 only:

| Name | Shape | Meaning |
|---|---|---|
| `<p>layer.<i>.attn_hc.in` | [T, W] | residual streams entering the attention-side hyper-connection (layer input plus PLE, at the PLE layer) |
| `<p>layer.<i>.attn_hc.pre` | [T, H] | the hyper-connection's mixed input: what the mixer reads |
| `<p>layer.<i>.attn_hc.inject_w` | [T, 4] | the 4 injection weights, `2*sigmoid(...)`, that scale the mixer output onto each stream |
| `<p>layer.<i>.mlp_hc.in`, `.pre`, `.inject_w` | same | the same for the MoE side |
| `<p>layer.<i>.moe.out` | [T, H] | MoE block output: routed experts plus gated shared expert |
| `<p>layer.<i>.moe.experts.out` | [T, H] | routed experts alone |
| `<p>layer.<i>.moe.shared.raw` | [T, H] | shared expert output before its gate |
| `<p>layer.<i>.moe.shared.gate_logit` | [T, 1] | shared expert gate, before the sigmoid |
| `<p>layer.<i>.moe.router_logits` | [T, 8] | router logits |
| `<p>layer.<i>.moe.topk_weights`, `.topk_idx` | [T, 2], int64 | normalised top-k weights and expert ids |
| `<p>layer.<i>.state.recurrent` | [4, 8, 8] | DeltaNet recurrent state after this step (DeltaNet layers) |
| `<p>layer.<i>.state.conv` | [64, 4] | DeltaNet conv state after this step |
| `<p>layer.<i>.indexer.topk` | int64 [T, 11] | token positions the indexer selected for each query: 8 from the budget (2 groups of 4), then 3 for the unfinished group; -1 where there is none (full-attention layers) |
| `<p>layer.<i>.ple.ngram_emb` | [T, H] | the hashed n-gram embedding (PLE layer) |
| `<p>layer.<i>.ple.out` | [T, W] | what PLE adds to the streams (PLE layer) |
| `<p>final.mix` | [T, H] | final head hyper-connection mixer output, input of `lm_head` |

The hook that produces the order inside a layer: PLE contribution is added to
the streams, then `attn_hc` mixes, the mixer runs, its output is injected back
(`out = streams + mixer_out * inject_w`), then `mlp_hc` and the MoE the same
way.

## Image input

`make_tiny_vision.py` makes a tiny vision tower (2 blocks, width 32, patches
of 4 pixels, a 4x4 position grid), which `convert_tiny.py --mmproj` turns into
`tiny-qwen4-mmproj.gguf`, and writes `tiny-qwen4-vision.goldens.safetensors`:
for pictures `0`, `1`, `2`, the pixels (`N.rgb`), the preprocessed patches
(`N.pixel_values`), each block's output (`N.block.I`) and the merged result
(`N.out`). Compared by `crates/candle/tests/vision.rs`.

`dump_vision_goldens.py` writes what transformers' image processor does
(`smart_resize` sizes and resized pictures) into `crates/image/tests/data/`.

## Pictures (`tiny-qwen4-image.goldens.safetensors`, 412 KB)

The same model as `tiny-qwen4`, with a 52-token prompt holding two pictures of
grids 3x5 and 4x2 (rows x columns of tokens), then 6 forced decode steps. The
vision tower is not run: `image.<i>.embeddings` [rows*cols, H] are seeded
noise that replaces the placeholders' embeddings, PLE reads the placeholder
ids, and the M-RoPE ids are the model's own `get_rope_index`. The dump checks
this against the model's image path run uncached.

| Name | Shape | Meaning |
|---|---|---|
| `image.<i>.span` | int64 [3] | first token index, rows, columns |
| `image.<i>.embeddings` | [rows*cols, H] | the picture's embeddings |
| `position_ids` | int64 [3, 52+6] | time, height and width ids of every token |
| `<p>logits`, `<p>layer.<i>.{in, attn_hc.pre, mlp_hc.pre, mixer.out, moe.out, ple.out, indexer.topk}` | as above | `<p>` is `prefill.` or `decode.<s>.`, steps 0-5 |
| `rope.positions`, `rope.cos`, `rope.sin` | int64 [4, 3], [4, 32] | the production rotation sizes (64 values, sections [11,11,10]), since the tiny model turns too few pairs to use the width |

## Checks

transformers' cached prefill-plus-decode logits are compared with an uncached
run of the whole sequence while dumping (they agree to 2e-6), and the Rust
tests check the fixture's shape and the GGUF metadata against the `config.*`
entries. See `crates/candle/tests/goldens.rs`.

## Speech models

The goldens of `crates/speech` are apart from the above. Each script has its
own wrapper, which makes the Python environment it needs.

| Script | Writes |
|---|---|
| `regenerate_whisper.sh` | `fixtures/goldens/whisper/` |
| `regenerate_parakeet.sh` | `fixtures/goldens/parakeet/`: a tiny random `ParakeetForTDT` and transformers' features, layer outputs, tokens, durations and timestamps |
| `regenerate_phonon.sh` | the Phonon goldens |
| `regenerate_orpheus.sh` | `fixtures/goldens/orpheus/`: a tiny random SNAC codec, the samples the `snac` package decodes, and a token stream with the codes the publisher's rule reads |
