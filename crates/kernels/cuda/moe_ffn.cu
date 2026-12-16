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
