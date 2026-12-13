# Spike: candle against llama.cpp (phase 1, CPU half)

Phase 1 of [../../docs/backend-replacement.md](../../docs/backend-replacement.md)
is a go/no-go check before any engine code is written on candle. It asks two
things. Does candle compute the same model as llama.cpp? And is it fast
enough, above all on the CPU, where hybrid placement runs the MoE experts?

**Answer so far (CPU only): go, with three findings to carry into phase 2.**

1. **Correctness: yes, once a candle bug is fixed.** Qwen 3 and SmolLM2 differ
   from llama.cpp only at near-ties. candle's quantized Gemma 3 uses the wrong
   activation (SiLU instead of GELU). With that fixed, it matches too. The
   bug is still on candle's main branch, which makes it an easy first upstream
   fix.
2. **candle has no CPU MoE.** Its quantized Qwen 3 MoE model (`FusedMoeGGUF`,
   `moe_gemm_gguf`) runs only on CUDA. This spike adds a simple CPU version
   (route, then each expert as three quantized matmuls on its tokens). It
   matches llama.cpp token for token on a random-weight MoE.
3. **Speed: decode is on par, prefill is behind.** At Qwen3-30B-A3B's real
   layer shapes (Q8_0), candle decodes at 1.1 to 1.5 times llama.cpp's speed.
   Prompt processing runs at about 0.7 times on a long prompt and about 0.13
   to 0.25 times on short ones. That's expected from the per-expert loop and candle's
   unfused attention, and it's fixable in our own engine (batched expert
   matmuls, then pulp or upstream kernels; see the plan's risks).

The GPU half (one V100) and the real Qwen3-30B-A3B, quantized as people run
it (Q4_K_M), still need the VM; see "Not done here".

## What was run

- **Machine:** cloud container, 4 vCPUs (Xeon @ 2.30 GHz, AVX-512 and AMX),
  15 GB RAM, no GPU.
- **llama.cpp:** the repo's `vendor/llama.cpp` through `aie-llama`, CPU,
  default threads (4).
- **candle:** 0.11.1 from crates.io, CPU, default threads (4). Model code is
  candle-transformers' own `quantized_qwen3`, `quantized_llama` and
  `quantized_gemma3`. There are two copies in this spike: `qwen3_moe_cpu.rs`
  (the CPU MoE) and `gemma3_fixed.rs` (the GELU fix).
- **Models:** Qwen3-0.6B, SmolLM2-135M-Instruct and Gemma 3 270M-it, all Q8_0,
  so both engines run the same weights at the same quantization. Two
  random-weight Qwen 3 MoEs written by `tiny-moe`: a tiny F32 one for
  agreement, and 4 layers at Qwen3-30B-A3B's shapes (2048 wide, 128 experts,
  8 used, expert FFN 768, 32/4 heads of 128) in Q8_0 for speed.
- **Prompts:** three short ones (5 to 27 tokens) and one of about 440 tokens.
  Greedy, 64 tokens (32 for the 30B-shaped model), single sequence, both
  engines warmed up first.

```bash
cd spikes/candle
cargo build --release
./target/release/candle-spike compare qwen3-0.6b-q8_0.gguf smollm2-135m-instruct-q8_0.gguf gemma-3-270m-it-q8_0.gguf
SPIKE_GEMMA_FIX=1 ./target/release/candle-spike compare gemma-3-270m-it-q8_0.gguf
./target/release/candle-spike tiny-moe /tmp/tiny-moe.gguf && ./target/release/candle-spike compare /tmp/tiny-moe.gguf
./target/release/candle-spike tiny-moe /tmp/a3b-4l.gguf a3b 4 && ./target/release/candle-spike compare /tmp/a3b-4l.gguf --tokens 32
```

`tiny-moe` takes a quantization as a fifth argument (`f32`, `q8_0`, `q4_k`,
`q4_k_m`; the last uses Q6_K for attn_v, ffn_down and token_embd), quantized by
candle's own quantizer. `bench-matvec [rows]` times one `QMatMul` at the
expert shapes for Q8_0, Q4_K and Q6_K, and `bench-moe [dtype] [tokens]` times
the CPU MoE layer with a per-step breakdown. `CANDLE_NUM_THREADS=n` sets
candle's thread count (it defaults to physical cores, llama.cpp uses all
logical ones).

`SPIKE_SHOW=1` also prints both engines' text.

## How agreement is judged

Free-running greedy output drifts apart at the first near-tie, so a short
match doesn't tell a rounding difference from a bug. **Teacher-forced**
agreement feeds llama.cpp's own tokens to candle one at a time and checks
whether candle's top token is llama.cpp's next one at every step. Each miss
comes with its gap: candle's top logit minus candle's logit for the token
llama.cpp chose. A miss with a small gap is a near-tie that Q8_0 rounding can
flip. A miss with a wide one (several logits) is a real difference.

## Results

### Agreement

| model | prompt | free-running (of 64) | teacher-forced | widest miss gap |
|---|---|---|---|---|
| Qwen3-0.6B | fact | 5 | 62 | 0.205 |
| Qwen3-0.6B | code | 33 | 63 | 0.074 |
| Qwen3-0.6B | list | 23 | 63 | 0.125 |
| Qwen3-0.6B | long | 64 | 64 | |
| SmolLM2-135M | fact | 17 | 58 | 0.354 |
| SmolLM2-135M | code | 10 | 61 | 0.350 |
| SmolLM2-135M | list | 33 | 63 | 0.026 |
| SmolLM2-135M | long | 64 | 64 | |
| Gemma 3 270M, candle as released | fact | 0 | 20 | **8.58** |
| Gemma 3 270M, candle as released | code | 1 | 54 | **11.62** |
| Gemma 3 270M, candle as released | list | 2 | 41 | **7.89** |
| Gemma 3 270M, candle as released | long | 0 | 56 | **3.48** |
| Gemma 3 270M, GELU fix | fact | 2 | 25 | 0.138 |
| Gemma 3 270M, GELU fix | code | 21 | 63 | 0.418 |
| Gemma 3 270M, GELU fix | list | 5 | 61 | 0.133 |
| Gemma 3 270M, GELU fix | long | 64 | 64 | |
| random Qwen 3 MoE (F32, tiny) | all four | 64 | 64 | |
| random Qwen 3 MoE (Q8_0, 30B-A3B shapes, 4 layers) | all four | 32 | 32 | |

Gemma's "fact" prompt stays at 25 of 64 after the fix, but every miss is a
near-tie (at most 0.14). The model keeps choosing between "\n" and "\n\n"
there. SmolLM2's "list" prompt once showed 0 free-running and a wide miss.
That was a measurement bug, not a model difference: the code that picked the
last position's logits misfired when the vocabulary size divided evenly by
the prompt length. It's fixed, and that row now matches well.

### Speed (tokens per second, 4 vCPUs)

| model | prompt | llama.cpp prompt | candle prompt | llama.cpp decode | candle decode |
|---|---|---|---|---|---|
| Qwen3-0.6B | code (22 tok) | 255 | 323 | 36.2 | 52.0 |
| Qwen3-0.6B | long (445 tok) | 340 | 154 | 30.1 | 36.5 |
| SmolLM2-135M | code (26 tok) | 933 | 294 | 147 | 77.4 |
| SmolLM2-135M | long (445 tok) | 1193 | 289 | 105 | 43.7 |
| Gemma 3 270M (fixed) | code (27 tok) | 757 | 269 | 67.2 | 47.4 |
| Gemma 3 270M (fixed) | long (434 tok) | 1142 | 351 | 57.9 | 33.8 |
| 30B-A3B shapes, 4 layers | fact (5 tok) | 128 | 16.3 | 42.5 | 57.2 |
| 30B-A3B shapes, 4 layers | code (22 tok) | 253 | 41.0 | 44.1 | 66.4 |
| 30B-A3B shapes, 4 layers | list (11 tok) | 197 | 48.7 | 44.9 | 63.7 |
| 30B-A3B shapes, 4 layers | long (445 tok) | 518 | 360 | 40.1 | 43.0 |

How to read it:

- **The MoE decode number, the one the plan said decides it, is a pass.** At
  the real expert shapes, candle with the simple CPU MoE decodes 1.1 to 1.5
  times as fast as llama.cpp. Decode on the CPU is memory-bound matrix-vector
  work, and candle's Q8_0 dot products keep up with ggml's.
- **Prefill is the gap.** It's about 0.7 times on the long prompt and about
  0.13 to 0.25 times on short prompts for the MoE. The CPU MoE runs each expert
  separately, and short prompts pay that overhead without enough tokens per
  expert to hide it. Dense prefill on long prompts runs at 0.25 to 0.45
  times, where candle's unfused attention and its matmul kernels show.
- **Small dense models decode slower in candle** (SmolLM2 0.4 to 0.55 times,
  Gemma 0.6 to 0.7 times). Per-token fixed costs (graph-free op dispatch,
  KV cache concatenation, per-op allocation) weigh more when the matrices are
  small. Decode on long contexts is also slower, because the KV cache is
  concatenated and attention isn't fused. Both are our engine's to fix, not
  the kernels'. Qwen3-0.6B is the exception: candle decodes it 1.2 to 1.5
  times faster than llama.cpp.
- With 4 shared vCPUs, the numbers vary by about ±10% between runs.

## Not done here

- **GPU (V100) and the real Qwen3-30B-A3B at Q4_K_M.** That model doesn't
  fit this container (15 GB RAM, no GPU). The run needs the VM:
  `cargo build --release --features cuda`, then `compare` on the model
  (`--prompts short` skips the long prompt). The engines run one after the
  other (llama.cpp on every prompt, dropped, then candle), so only one copy
  of the model is resident at a time and an 18 GB model fits one 32 GB GPU. On
  CUDA, candle's own fused MoE kernel is used instead of the CPU one. With
  `--features cuda`, llama.cpp also offloads all layers to the GPU, so the run
  compares GPU with GPU.
- **Q4_K speed.** Everything here is Q8_0. Most people run Qwen3-30B-A3B as
  Q4_K_M, and candle's Q4_K CPU dot product hasn't been timed against ggml's.
- **Logit tolerance.** `aie-llama` doesn't expose logits, and adding that
  would mean new FFI, which the project avoids. Teacher-forced gaps stand
  in for it here. A direct comparison comes with our own engine.

## Upstream candidates

- `quantized_gemma3.rs`: SiLU instead of GELU in the MLP. It's a one-line fix
  with a clear test (the table above).
- `candle-nn/src/moe.rs`: no CPU path for `moe_gemm_gguf`. The CPU version
  here is a starting point for one.
