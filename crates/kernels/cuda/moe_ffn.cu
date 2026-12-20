// The MoE feed-forward for a few tokens (decode, small batches), in four
// launches instead of candle's ten or so:
//
//   1. quantize the tokens' inputs to q8_1, once (candle does it per matmul);
//   2. gate and up together: act[p] = silu(gate_e . x_t) * (up_e . x_t) for
//      each (token t, expert e) pair p, both dot products in one warp;
//   3. quantize act to q8_1;
//   4. down with the weighted sum over each token's experts folded in:
//      out[t] = sum_j w[t,j] * (down_{e_j} . act[t*k + j]), so neither the
//      [pairs, width] product nor candle's separate sum is ever written.
//
// One warp per output row (4 rows per 128-thread block); a block's y is the
// pair (step 2) or the token (step 4). The quantized dot products are
// llama.cpp's (gguf.cuh).
//
// Limits the host checks before launching:
// - every count is > 0 and fits an int; pairs = tokens * k;
// - `width` (the model width) and `ff` (an expert's width) are multiples of
//   the weights' block size (256 for K-quants, 32 for Q8_0), so each row is
//   whole blocks and the q8_1 rows are whole 32-element blocks;
// - each weight buffer holds at least n_exp * rows * (cols / qk) blocks;
// - the q8_1 buffers hold rows * cols / 32 blocks.
// Expert ids are checked here: a pair whose id is >= n_exp contributes 0.

#include "gguf.cuh"

// ---- 1, 3: f32 rows -> q8_1 rows ----------------------------------------
//
// x is [rows, cols] (cols % 32 == 0), y is [rows, cols / 32] blocks. Block
// (256, 1), grid (ceil(cols / 256), rows): a warp covers one q8_1 block.
extern "C" __global__ void aie_quantize_q8_1(
    const float *__restrict__ x,
    block_q8_1 *__restrict__ y,
    const int cols)
{
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t row = blockIdx.y;
    // cols is a multiple of 32, so whole warps leave together here
    if (ix >= cols) {
        return;
    }
    const float xi = x[row * (size_t)cols + ix];
    const float amax = warp_reduce_max(fabsf(xi));
    const float sum = warp_reduce_sum(xi);
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t)roundf(xi / d);
    block_q8_1 *b = y + row * (size_t)(cols / QK8_1) + ix / QK8_1;
    b->qs[ix % QK8_1] = q;
    if (ix % QK8_1 == 0) {
        b->ds = __floats2half2_rn(d, sum);
    }
}

// The dot product of weight row `w` (bpr blocks) with q8_1 row `y`, this
// lane's share of it (sum over the warp for the whole).
template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot>
static __device__ __forceinline__ float row_dot_part(
    const block_q_t *__restrict__ w,
    const block_q8_1 *__restrict__ y,
    const int bpr,
    const int lane)
{
    const int blocks_per_iter = vdr * WARP_SIZE / qi;
    float acc = 0.0f;
    for (int kbx = lane / (qi / vdr); kbx < bpr; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (lane % (qi / vdr));
        acc += vec_dot(&w[kbx], &y[kby], kqs);
    }
    return acc;
}

// ---- 2: gate and up, SiLU, product ---------------------------------------
//
// gate, up: [n_exp, ff, width] blocks; xq: [tokens, width / 32] q8_1;
// ids: [pairs] (pair p is token p / k); act: [pairs, ff] f32.
// Block (32, 4), grid (ceil(ff / 4), pairs).
template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot>
static __device__ __forceinline__ void gate_up(
    const void *__restrict__ gate,
    const void *__restrict__ up,
    const block_q8_1 *__restrict__ xq,
    const uint32_t *__restrict__ ids,
    float *__restrict__ act,
    const int k,
    const int n_exp,
    const int ff,
    const int width)
{
    const int lane = threadIdx.x;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const size_t p = blockIdx.y;
    // row depends only on threadIdx.y: a whole warp leaves or stays
    if (row >= ff) {
        return;
    }
    const uint32_t e = ids[p];
    float *out = act + p * (size_t)ff + row;
    if (e >= (uint32_t)n_exp) {
        if (lane == 0) {
            *out = 0.0f;
        }
        return;
    }
    const int bpr = width / qk;
    const size_t at = ((size_t)e * ff + row) * bpr;
    const block_q_t *g = (const block_q_t *)gate + at;
    const block_q_t *u = (const block_q_t *)up + at;
    const block_q8_1 *y = xq + (p / k) * (size_t)(width / QK8_1);

    float ag = row_dot_part<qk, qi, block_q_t, vdr, vec_dot>(g, y, bpr, lane);
    float au = row_dot_part<qk, qi, block_q_t, vdr, vec_dot>(u, y, bpr, lane);
    ag = warp_reduce_sum(ag);
    au = warp_reduce_sum(au);
    if (lane == 0) {
        *out = ag / (1.0f + expf(-ag)) * au;
    }
}

// ---- 4: down, weighted sum over a token's experts ------------------------
//
// down: [n_exp, width, ff] blocks; actq: [pairs, ff / 32] q8_1;
// ids, weights: [tokens, k]; out: [tokens, width] f32.
// Block (32, 4), grid (ceil(width / 4), tokens).
template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot>
static __device__ __forceinline__ void down_sum(
    const void *__restrict__ down,
    const block_q8_1 *__restrict__ actq,
    const uint32_t *__restrict__ ids,
    const float *__restrict__ weights,
    float *__restrict__ out,
    const int k,
    const int n_exp,
    const int width,
    const int ff)
{
    const int lane = threadIdx.x;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const size_t t = blockIdx.y;
    if (row >= width) {
        return;
    }
    const int bpr = ff / qk;
    float acc = 0.0f;
    for (int j = 0; j < k; j++) {
        const size_t p = t * (size_t)k + j;
        const uint32_t e = ids[p];
        // the same for the whole warp
        if (e >= (uint32_t)n_exp) {
            continue;
        }
        const block_q_t *d = (const block_q_t *)down + ((size_t)e * width + row) * bpr;
        const block_q8_1 *y = actq + p * (size_t)(ff / QK8_1);
        acc += weights[p] * row_dot_part<qk, qi, block_q_t, vdr, vec_dot>(d, y, bpr, lane);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        out[t * (size_t)width + row] = acc;
    }
}

#define AIE_MOE_KERNELS(name, qk, qi, block_q_t, vdr, vec_dot)                                  \
    extern "C" __global__ void aie_moe_gate_up_##name(                                         \
        const void *gate, const void *up, const block_q8_1 *xq, const uint32_t *ids,           \
        float *act, const int k, const int n_exp, const int ff, const int width)               \
    {                                                                                          \
        gate_up<qk, qi, block_q_t, vdr, vec_dot>(gate, up, xq, ids, act, k, n_exp, ff, width); \
    }                                                                                          \
    extern "C" __global__ void aie_moe_down_##name(                                            \
        const void *down, const block_q8_1 *actq, const uint32_t *ids, const float *weights,   \
        float *out, const int k, const int n_exp, const int width, const int ff)               \
    {                                                                                          \
        down_sum<qk, qi, block_q_t, vdr, vec_dot>(down, actq, ids, weights, out, k, n_exp,     \
                                                  width, ff);                                  \
    }

AIE_MOE_KERNELS(q8_0, QK8_0, QI8_0, block_q8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1)
AIE_MOE_KERNELS(q4k, QK_K, QI4_K, block_q4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1)
AIE_MOE_KERNELS(q5k, QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1)
AIE_MOE_KERNELS(q6k, QK_K, QI6_K, block_q6_K, VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1)

// ---- prefill: tiles of up to 8 (token, expert) pairs on one expert -------
//
// For many tokens each weight row is read once per tile of up to TILE pairs
// that picked the same expert (llama.cpp's mul_mat_vec_q with ncols <= 8),
// with TILE accumulators per warp. The host sorts the pairs by expert and
// cuts them into tiles; tile t owns the slots t * TILE .. t * TILE + TILE:
//
//   tile_exp[t]  the tile's expert id
//   slots[s]     the pair p = token * k + j in slot s, or anything >= pairs
//                for an empty slot (the host uses 0xFFFFFFFF)
//
// Both are bounds-checked here, so any contents are safe to read: a slot
// whose pair is >= pairs, or in a tile whose expert is >= n_exp, is empty
// and yields zeros. Outputs are indexed by slot, and every slot is written.
//
//   5. gate_up_tiled: act[s] = silu(gate_e . x_t) * (up_e . x_t), [slots, ff];
//      the slots are then quantized to q8_1 with aie_quantize_q8_1;
//   6. down_tiled: rows[s] = w[p] * (down_e . act[s]), [slots, width];
//   7. sum_pairs: out[t] = sum_j rows[pair_slot[t * k + j]], [tokens, width],
//      skipping entries of pair_slot >= n_slots.
//
// Block (32, 4), grid (ceil(rows / 4), tiles), as for the decode kernels.

#define TILE 8

template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot>
static __device__ __forceinline__ void gate_up_tiled(
    const void *__restrict__ gate,
    const void *__restrict__ up,
    const block_q8_1 *__restrict__ xq,
    const uint32_t *__restrict__ tile_exp,
    const uint32_t *__restrict__ slots,
    float *__restrict__ act,
    const int k,
    const int pairs,
    const int n_exp,
    const int ff,
    const int width)
{
    const int lane = threadIdx.x;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const size_t tile = blockIdx.y;
    // row depends only on threadIdx.y: a whole warp leaves or stays
    if (row >= ff) {
        return;
    }
    const uint32_t e = tile_exp[tile];
    const bool e_ok = e < (uint32_t)n_exp;
    const block_q8_1 *ys[TILE];
    bool ok[TILE];
    bool any = false;
#pragma unroll
    for (int i = 0; i < TILE; i++) {
        const uint32_t p = slots[tile * TILE + i];
        ok[i] = e_ok && p < (uint32_t)pairs;
        ys[i] = xq + (ok[i] ? (size_t)(p / (uint32_t)k) * (size_t)(width / QK8_1) : (size_t)0);
        any = any || ok[i];
    }
    float ag[TILE], au[TILE];
#pragma unroll
    for (int i = 0; i < TILE; i++) {
        ag[i] = 0.0f;
        au[i] = 0.0f;
    }
    if (any) {
        const int bpr = width / qk;
        const size_t at = ((size_t)e * ff + row) * bpr;
        const block_q_t *g = (const block_q_t *)gate + at;
        const block_q_t *u = (const block_q_t *)up + at;
        const int blocks_per_iter = vdr * WARP_SIZE / qi;
        for (int kbx = lane / (qi / vdr); kbx < bpr; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (lane % (qi / vdr));
#pragma unroll
            for (int i = 0; i < TILE; i++) {
                if (ok[i]) {
                    ag[i] += vec_dot(&g[kbx], &ys[i][kby], kqs);
                    au[i] += vec_dot(&u[kbx], &ys[i][kby], kqs);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < TILE; i++) {
        const float a = warp_reduce_sum(ag[i]);
        const float b = warp_reduce_sum(au[i]);
        if (lane == 0) {
            act[(tile * TILE + i) * (size_t)ff + row] = ok[i] ? a / (1.0f + expf(-a)) * b : 0.0f;
        }
    }
}

template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot>
static __device__ __forceinline__ void down_tiled(
    const void *__restrict__ down,
    const block_q8_1 *__restrict__ actq,
    const uint32_t *__restrict__ tile_exp,
    const uint32_t *__restrict__ slots,
    const float *__restrict__ weights,
    float *__restrict__ out,
    const int pairs,
    const int n_exp,
    const int width,
    const int ff)
{
    const int lane = threadIdx.x;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const size_t tile = blockIdx.y;
    if (row >= width) {
        return;
    }
    const uint32_t e = tile_exp[tile];
    const bool e_ok = e < (uint32_t)n_exp;
    bool ok[TILE];
    float wt[TILE];
    bool any = false;
#pragma unroll
    for (int i = 0; i < TILE; i++) {
        const uint32_t p = slots[tile * TILE + i];
        ok[i] = e_ok && p < (uint32_t)pairs;
        wt[i] = ok[i] ? weights[p] : 0.0f;
        any = any || ok[i];
    }
    float acc[TILE];
#pragma unroll
    for (int i = 0; i < TILE; i++) {
        acc[i] = 0.0f;
    }
    if (any) {
        const int bpr = ff / qk;
        const block_q_t *d = (const block_q_t *)down + ((size_t)e * width + row) * bpr;
        const block_q8_1 *y = actq + tile * TILE * (size_t)(ff / QK8_1);
        const int blocks_per_iter = vdr * WARP_SIZE / qi;
        for (int kbx = lane / (qi / vdr); kbx < bpr; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (lane % (qi / vdr));
#pragma unroll
            for (int i = 0; i < TILE; i++) {
                if (ok[i]) {
                    acc[i] += vec_dot(&d[kbx], &y[i * (size_t)(ff / QK8_1) + kby], kqs);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < TILE; i++) {
        const float a = warp_reduce_sum(acc[i]);
        if (lane == 0) {
            out[(tile * TILE + i) * (size_t)width + row] = ok[i] ? wt[i] * a : 0.0f;
        }
    }
}

#define AIE_MOE_TILED_KERNELS(name, qk, qi, block_q_t, vdr, vec_dot)                            \
    extern "C" __global__ void aie_moe_gate_up_tiled_##name(                                   \
        const void *gate, const void *up, const block_q8_1 *xq, const uint32_t *tile_exp,      \
        const uint32_t *slots, float *act, const int k, const int pairs, const int n_exp,      \
        const int ff, const int width)                                                         \
    {                                                                                          \
        gate_up_tiled<qk, qi, block_q_t, vdr, vec_dot>(gate, up, xq, tile_exp, slots, act, k,  \
                                                       pairs, n_exp, ff, width);               \
    }                                                                                          \
    extern "C" __global__ void aie_moe_down_tiled_##name(                                      \
        const void *down, const block_q8_1 *actq, const uint32_t *tile_exp,                    \
        const uint32_t *slots, const float *weights, float *out, const int pairs,              \
        const int n_exp, const int width, const int ff)                                        \
    {                                                                                          \
        down_tiled<qk, qi, block_q_t, vdr, vec_dot>(down, actq, tile_exp, slots, weights, out, \
                                                    pairs, n_exp, width, ff);                  \
    }

AIE_MOE_TILED_KERNELS(q8_0, QK8_0, QI8_0, block_q8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1)
AIE_MOE_TILED_KERNELS(q4k, QK_K, QI4_K, block_q4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1)
AIE_MOE_TILED_KERNELS(q5k, QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1)
AIE_MOE_TILED_KERNELS(q6k, QK_K, QI6_K, block_q6_K, VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1)

// rows: [n_slots, width]; pair_slot: [tokens, k]; out: [tokens, width].
// Block (256, 1), grid (ceil(width / 256), tokens).
extern "C" __global__ void aie_moe_sum_pairs(
    const float *__restrict__ rows,
    const uint32_t *__restrict__ pair_slot,
    float *__restrict__ out,
    const int k,
    const int n_slots,
    const int width)
{
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t t = blockIdx.y;
    if (ix >= width) {
        return;
    }
    float acc = 0.0f;
    for (int j = 0; j < k; j++) {
        const uint32_t s = pair_slot[t * (size_t)k + j];
        if (s < (uint32_t)n_slots) {
            acc += rows[(size_t)s * width + ix];
        }
    }
    out[t * (size_t)width + ix] = acc;
}
