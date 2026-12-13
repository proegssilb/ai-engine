# Spike: candle against llama.cpp (phase 1, CPU half)

Phase 1 of [../../docs/backend-replacement.md](../../docs/backend-replacement.md)
is a go/no-go check before any engine code is written on candle. It asks two
things. Does candle compute the same model as llama.cpp? And is it fast
enough, above all on the CPU, where hybrid placement runs the MoE experts?

**CPU gate: passed after fixes, with known remaining gap (~0.75x decode).**

On the Ryzen 7 5800X (AVX2 only) with the real Qwen3-30B-A3B Q4_K_M, candle
decode went from about 0.45 times llama.cpp to about 0.75 times, prefill from
0.15 times to 0.6 to 1.0 times, and warm-up from 26 s to 12 s. Correctness
passes. The spike moves on to phase 2b and carries the remaining CPU work
with it (list below). llama.cpp stays the default until phase 5.

1. **Correctness: yes, once a candle bug is fixed.** Qwen 3 and SmolLM2 differ
   from llama.cpp only at near-ties. candle's quantized Gemma 3 uses the wrong
   activation (SiLU instead of GELU). With that fixed, it matches too. The
   bug is still on candle's main branch, which makes it an easy first upstream
   fix. The real 30B-A3B also agrees, on CPU and on GPU (tables below).
2. **candle has no CPU MoE.** Its quantized Qwen 3 MoE model (`FusedMoeGGUF`,
   `moe_gemm_gguf`) runs only on CUDA. This spike adds a simple CPU version
   (route, then all selected experts as two pool jobs per layer). It matches
   llama.cpp on a random-weight MoE and is as accurate as the old per-expert
   path on the real 30B (see "Final VM round").
3. **Speed on the Ryzen CPU:** decode about 0.7 to 0.8 times llama.cpp, prompt
   processing about 0.6 to 1.0 times (final round below).
4. **GPU (V100-class): correct, but behind.** Decode on the 30B is about 0.45
   times llama.cpp, prefill about 0.2 times.

### Carried into phase 2b

1. Idle-worker and caller-thread barrier waits: the calling thread sits out
   of jobs, so use fewer, larger jobs and fuse QKV.
2. Cache the thread count instead of calling `num_cpus` on every call (a
   candidate upstream candle issue).
3. Route Q4_K matmuls through the repacked tile kernels, or quantize the
   activations once per token.
4. Faster AVX2 kernels later, if still needed.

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

## VM results (AMD Ryzen 7 5800X)

8 cores, 1 thread per core, AVX2/FMA/F16C only, 53 GB RAM. Real
Qwen3-30B-A3B Q4_K_M, 32 tokens, prompts fact (5 tok), code (22), list (11).
Both engines use 8 threads. Run c (`CANDLE_NUM_THREADS=8`) matched run b
within noise, as expected.

| run | engine | pp fact / code / list (t/s) | tg fact / code / list (t/s) |
|---|---|---|---|
| a, no warm-up | llama.cpp | 31.0 / 53.2 / 40.6 | 13.5 / 14.0 / 14.4 |
| a, no warm-up | candle | 1.3 / 3.1 / 3.4 | 2.8 / 5.2 / 5.7 |
| b, `--warm long` | llama.cpp | 31.7 / 38.8 / 40.8 | 14.1 / 14.0 / 14.3 |
| b, `--warm long` | candle | 5.4 / 5.1 / 9.9 | 5.8 / 6.6 / 7.8 |

Warm-up took 27 s for candle and 4 s for llama.cpp.

Agreement: fact and code 32 of 32. List: 13 free-running, then a near-tie.
Teacher-forced 31 of 32, gap 0.046.

### Why candle is slow on the Ryzen (candidates, not confirmed)

- **Lazy expert repacking.** candle repacks each quantized matrix into its
  CPU kernel layout the first time it is used. That costs about 1 ms per
  matrix, and the 30B has 128 experts times 3 matrices per layer. Run a pays
  this inside the timed run. A long warm-up touches every expert and about
  doubled candle's speed (run a to run b). The repack should move to load
  time, or happen on a background thread.
- **AVX2 kernels behind ggml's (unconfirmed).** candle's AVX2 Q4_K and Q6_K
  dot products may be slower than ggml's. The container repro below did not
  show it: candle forced to AVX2 was not slower than its VNNI run. A profile
  on the Ryzen (needs `perf`, not installed there) would settle it.
- **Memory bandwidth (unconfirmed).** The real 30B touches far more weight
  bytes per token than the 4-layer synthetic model, so a less cache-friendly
  layout would hurt more on the VM than in the container.
- **Per-expert prefill overhead.** The CPU MoE runs experts one at a time.
  With 5 to 22 tokens spread over 128 experts, each expert sees about one
  token, so prefill is a pile of tiny matmuls. That gives 0.1 to 0.25 times.
  Batched expert matmuls would fix it.

### Profile on the Ryzen and the one-job MoE path

Profiling the real Qwen3-30B-A3B Q4_K_M on the 8-core AVX2 Ryzen (`--profile`)
showed candle's CPU decode spending about 45-49% of samples spinning in
`candle_core::utils::BarrierPool` (`_mm_pause`), about 25% in
`core::ptr::copy_nonoverlapping::<u8>`, 7-10% in `repack_x86::pack_q4k`/`pack`
(even after warm-up), and only 15-25% in the quantized kernels
(`matmul_unit_256`, `vec_dot_q6k_q8k`). llama.cpp spends about 80% in `vec_dot`
and about 15% in its barrier.

The hypothesis is that `CpuMoe` called `QMatMul::forward` per selected expert
(3 matmuls x 8 experts x 48 layers per token) and each call woke the 8-thread
pool for tiny work. `CpuMoe` now (default) holds each expert matrix as row
chunks of typed block vectors (built with `GgmlDType::from_data`, no unsafe)
and runs all selected experts of a layer as two `BarrierPool` jobs: gate+up
with SiLU*mul over (expert, row chunk) items, then down. The weighted sum is a
plain `Vec<f32>` loop (no `index_add` per expert). Experts no longer use
`QMatMul`, so lazy repacking does not apply to them (prefill uses candle's
unrepacked matmul on the chunks). `AIE_SPIKE_MOE=old` selects the previous
per-expert `QMatMul` path (chosen at load; only one set of weights is kept).
Limitation: the pool's calling thread cannot run matmuls from inside a job
(nested use would deadlock on the pool's lock), so it sits out and a job uses
N-1 of N threads; on the 4-vCPU container that cost more than the barrier
saved on a 4-layer model.

Copies: attention now uses a preallocated `KvCache` (`slice_set` in place)
instead of `ConcatKvCache`, and decode folds the query heads of each KV head
into the matmul rows instead of `repeat_kv(...).contiguous()` (which copied the
whole cache 8x per layer per token for Qwen3-30B-A3B, 32 heads over 4 KV heads).

VM numbers for 278cbdd (real Qwen3-30B-A3B Q4_K_M, 8 threads): candle decode
10.2-10.7 t/s against llama.cpp 14.0-14.1 (old path 5.8-7.8); prefill 22.8-31.4
against 32-42; warm-up 12.4 s against 25.8 s for the old path. With 9 candle
threads on the 8 vCPUs the spinning pool oversubscribes the machine and decode
collapses to 3.6 t/s, so keep `CANDLE_NUM_THREADS` at the core count. On that
run the list prompt moved from 31 to 30 of 32 teacher-forced (widest miss
gap 0.046 to 0.329) and diverged free-running at token 2; fact and code stayed
32 of 32.

### Final VM round (68026ce)

Ryzen 7 5800X, 8 vCPUs, AVX2, real Qwen3-30B-A3B Q4_K_M, `--tokens 32
--prompts short --warm long`, 8 threads on both engines. Prompts fact / code /
list. t/s.

| run | engine | pp | tg |
|---|---|---|---|
| default | candle | 22.7 / 31.2 / 29.2 | 10.2 / 10.9 / 11.2 |
| default | llama.cpp | 23.2 / 45.9 / 39.4 | 15.0 / 14.5 / 13.4 |
| `AIE_SPIKE_QKV=on` | candle | 21.9 / 30.9 / 29.0 | 10.9 / 11.5 / 11.5 |
| `AIE_SPIKE_QKV=on` | llama.cpp | 32.0 / 54.4 / 39.5 | 14.6 / 14.4 / 14.3 |

Warm-up: candle 12.4 s, llama.cpp 4.0 s. Pool jobs per decode token: 289
by default (96 of our own and 193 `QMatMul`), 193 with QKV fused (144 own and
49 `QMatMul`).

Agreement: code 32 of 32. Fact: free-running 2, then it diverges (token 15920
against 576); teacher-forced 31 of 32, gap 0.297 (0.083 with QKV on). List:
free-running 2 (369 against 25); teacher-forced 30 of 32, gap 0.167 (0.233
with QKV on). Every miss is under the 0.5-logit bar. At 278cbdd fact was 32 of
32. The change in 68026ce, most likely the plain-loop router's different
summation order flipping near-ties, is not a correctness bug, but it is noted.

`moe-check` on the real 30B (all 48 layers, 11 tokens): the new and old MoE
paths differ by 4e-7 to 1.9e-3. Both are the same distance from an F64
dequantized reference (max 1.1e-2 to 7.1e-2, rms about 2.4e-3 to 4.0e-3,
equal to 4 digits). The new MoE path is as accurate as the old one.

Profile of the final build:

- `_mm_pause` is 39.9% of samples. Idle workers spin between jobs (983
  samples), and the main thread waits in `BarrierGuard::drop` during MoE jobs
  (58% of main-thread samples).
- `copy_nonoverlapping` is 19.7%, all of it unaligned SIMD weight loads inside
  `q4k_tile_avx2`, `vec_dot_q4k_q8k` and `vec_dot_q6k_q8k`. These are memory
  reads, not copies.
- `BlockQ8K::from_float` (4.3%) and `round` (1.9%) come mostly from the
  non-repacked `k_quants::matmul<BlockQ4K>`, which quantizes the activations
  on every call.
- 2.1% of main-thread time is `candle_core::utils::get_num_threads`, which
  calls `num_cpus::get_physical` and reads `/proc/cpuinfo` on every call.

Summary: decode 0.45 times to about 0.75 times llama.cpp, prefill 0.15 times
to 0.6 to 1.0 times, warm-up 26 s to 12 s.

### Where the samples go, and what the next round changed

`--profile PREFIX` now also writes `PREFIX-candle-callers.txt` (for each top
leaf function, its 5 most common caller chains) and `PREFIX-candle-main.txt`
(inclusive samples of the non-pool-worker threads, i.e. the serial part).

- **`copy_nonoverlapping::<u8>` is not a copy.** In the 4-layer Q4_K_M repro
  every one of its chains is `_mm256_loadu_si256` inlined into
  `vec_dot_q4k_q8k` / `vec_dot_q6k_q8k` (the weight loads, attributed to the
  memcpy intrinsic). It is memory stalls in the dot kernels, and model code
  cannot remove it. The only real copies on the decode path are small (KV
  append, rope, the per-chunk output vectors).
- **Waits are three things.** The pool's calling thread spins in
  `BarrierGuard::drop` for the whole of every job (it sits out of `run_job`,
  so one of N threads is always idle: 12.5% of samples on 8 threads); idle
  workers spin in `BarrierPool::new::{closure}` between jobs; and Q6_K
  matmuls (attn_v, ffn_down, the output matrix) wait in
  `execute_static`. The two `run_job`s of `run_chunked` are the largest
  callers, about 45% of the spin in the container profile.
- **Dispatches per decode token** (counted: `run_job` plus `QMatMul` calls
  at one row; one pool job each; 4-layer model, so per layer plus one for the
  output matrix): before 6 per layer (q, k, v, o, MoE gate+up, MoE down) = 25
  for 4 layers, 289 for 48. With `AIE_SPIKE_QKV=on` (q, k, v as one job over
  row chunks): 4 per layer = 17, 193 for 48. It is opt-in because on the
  container it was not faster: it uses the plain `vec_dot` kernels, which lost
  to candle's repacked tile kernels (decode 35-39 against 41-51 t/s with the
  tile level forced to AVX2, about equal at AVX-512). Try both on the VM.
- Router: for one token, the 128-way gate matvec, softmax and top-k run as a
  plain loop (no candle matmul, which goes through rayon/gemm threads that
  compete with the spinning pool workers).
- The per-run dispatch count is printed at the end of `compare`.

### List-prompt drift: rounding, not a bug

`candle-spike moe-check <model.gguf> [TOKENS]` runs the same input through
each MoE layer with the old (`QMatMul` per expert matrix) and new (row-chunked)
expert paths and an F64 reference on the dequantized weights with the same
routing. On the 4-layer Q4_K_M model (also with `MISTRALRS_FORCE_AVX2=1`; 1, 5,
11 and 40 tokens) the new and old outputs differ by 2e-7 to 6e-7 (max abs, outputs
of size about 1) except one element in a few layers that differs by 1.9e-4,
and both are 1.4e-2 to 2.1e-2 (max) and 3.3e-3 to 3.9e-3 (rms) from the
reference, identical to 3-4 digits. Both paths quantize the activation to Q8_K
the same way, once per call and row (the new path once per row chunk; same
values), and sum the experts in the same order, so the only differences
are the float summation order of the block dot products and rare flips of one
Q8_K rounding step (that is the 1.9e-4). Neither is more accurate. The
drift on the real model is therefore the same kind of tiny noise amplified by
48 layers on a near-tie; this check uses random weights, so confirm on the
real model on the VM (`moe-check` on it needs about 3x the model size in RAM
for the dequantized reference).

### Reproducing the AVX2 case on an AVX-512 machine

`MISTRALRS_FORCE_AVX2=1` makes candle skip its AVX-512 paths. llama.cpp can't
be switched down without a rebuild, so it still uses AVX-512 here. These runs
compare candle on AVX2 with ggml on AVX-512. Container, 4 vCPUs, 4-layer
30B-A3B shapes at Q4_K_M, random weights, `--tokens 32 --prompts short
--warm long`:

| run | prompt | llama.cpp pp | candle pp | llama.cpp tg | candle tg |
|---|---|---|---|---|---|
| normal (candle AVX-512 VNNI) | fact | 126.1 | 25.1 | 43.9 | 39.6 |
| normal | code | 276.2 | 40.2 | 48.2 | 41.1 |
| normal | list | 216.3 | 57.1 | 55.9 | 42.7 |
| `MISTRALRS_FORCE_AVX2=1` | fact | 155.7 | 84.6 | 47.7 | 52.5 |
| `MISTRALRS_FORCE_AVX2=1` | code | 291.6 | 59.7 | 52.0 | 46.2 |
| `MISTRALRS_FORCE_AVX2=1` | list | 233.6 | 72.4 | 49.1 | 41.5 |

Agreement was 32 of 32 free-running and teacher-forced on every prompt. Warm-up
took 2.9 s (normal) and 3.1 s (AVX2) for candle, 0.49 s and 0.45 s for llama.cpp.

Candle's AVX2 run is not slower than its VNNI run here (noise is about 10%
or more on shared vCPUs), and the container doesn't show the VM's 0.4 to 0.55 times decode. The container has 4 shared
vCPUs and AMX, and its llama.cpp uses AVX-512, so the numbers don't map to
the Ryzen. The repack warm-up cost does show up: candle needs 3 s to warm up
against 0.5 s for llama.cpp. Treat the VM runs as the reference.

## GPU results (one V100-class Tesla PG500-216, sm_70, 32 GB)

llama.cpp and candle both on the GPU (`--features cuda`). Without the F16
fix, candle failed on this GPU with "unexpected dtype, expected: BF16, got:
F32". The qwen3moe dtype F16 fix is now in this branch.

| model | engine | pp fact / code / list / long (t/s) | tg (t/s) |
|---|---|---|---|
| Qwen3-0.6B Q8_0 | llama.cpp | 1001 / 1795 / 1289 / 10523 | about 318 to 322 |
| Qwen3-0.6B Q8_0 | candle | 790 / 2025 / 1303 / 10449 | 185 to 227 |
| Qwen3-30B-A3B Q4_K_M | llama.cpp | 134.7 / 484.5 / 360.1 / 2163.3 | 140.6 to 141.6 |
| Qwen3-30B-A3B Q4_K_M | candle | 32.6 / 72.2 / 46.8 / 416.4 | 56.9 to 64.7 |

Agreement: all 64 or teacher-forced 62 of 64, with gaps of 0.14 or less.

On the small dense model, prefill is on par and decode is 0.6 to 0.7 times.
On the 30B, decode is about 0.45 times and prefill 0.2 to 0.25 times. Causes:
candle's MoE path has no batched expert prefill, and attention is unfused, so
each op launches separately. Both
are fixable in our own engine.

## Not done

- **Logit tolerance.** `aie-llama` doesn't expose logits, and adding that
  would mean new FFI, which the project avoids. Teacher-forced gaps stand
  in for it here. A direct comparison comes with our own engine.
- **Speed after fixing the causes.** The repack at load time, batched expert
  matmuls and our own AVX2 kernels haven't been tried.

## Upstream candidates

- `quantized_gemma3.rs`: SiLU instead of GELU in the MLP. It's a one-line fix
  with a clear test (the table above).
- `candle-nn/src/moe.rs`: no CPU path for `moe_gemm_gguf`. The CPU version
  here is a starting point for one.

## Profiling

On a machine without `perf`, `compare` can sample itself with pprof (optional
cargo feature `profile`; default builds are unchanged):

```sh
cargo build --release --features profile
target/release/candle-spike compare model.gguf --tokens 32 --prompts short --warm long --profile /tmp/prof
```

Only the timed runs are sampled (not warm-up, loading, or the teacher-forced
pass), at about 999 Hz. It writes `<prefix>-candle.svg` and
`<prefix>-llama.svg` (flamegraphs) and `<prefix>-candle-top.txt` and
`<prefix>-llama-top.txt` (top 30 leaf functions by sample count). `--profile`
without the feature exits with an error.

With perf available, `perf record -g target/release/candle-spike compare ...`
followed by `perf script | inferno-collapse-perf | inferno-flamegraph > out.svg`
gives the same view with kernel frames too.
