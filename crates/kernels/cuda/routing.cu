// MoE routing in one launch: softmax over the router's logits, the top k
// experts, and their weights (optionally divided by their sum, Qwen 3 MoE's
// `norm_topk_prob`). Replaces candle's softmax, arg_sort, narrow, contiguous,
// gather, sum and div (seven launches per layer).
//
// One warp per token. Lane l holds experts l, l+32, l+64, ... (at most
// MAX_PER_LANE of them, so n_exp <= 256), and k <= 32 (lane j keeps the j-th
// pick). The host side checks both limits before launching.

#include <stdint.h>
#include <math.h>
#include <float.h>

#define MAX_PER_LANE 8
#define FULL_MASK 0xffffffffu

extern "C" __global__ void topk_softmax_f32(
    const float *__restrict__ logits, // [n_tok, n_exp], contiguous
    uint32_t *__restrict__ ids,       // [n_tok, k]
    float *__restrict__ weights,      // [n_tok, k]
    const int n_tok,
    const int n_exp,
    const int k,
    const int normalize)
{
    // 64-bit so a large grid can't wrap and skip rows
    const size_t warp = ((size_t)blockIdx.x * (size_t)blockDim.x + threadIdx.x) / 32u;
    const int lane = (int)(threadIdx.x % 32u);
    // whole warps leave together, so the shuffles below see all 32 lanes
    if (warp >= (size_t)n_tok) {
        return;
    }
    const float *row = logits + (size_t)warp * (size_t)n_exp;

    float v[MAX_PER_LANE];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < MAX_PER_LANE; i++) {
        const int e = lane + 32 * i;
        // clamp to finite (NaN -> -FLT_MAX): the max is then finite, every
        // probability is a number, and the largest is exp(0) = 1, so the
        // sums below are >= 1 and every pick is a real expert
        v[i] = e < n_exp ? fminf(fmaxf(row[e], -FLT_MAX), FLT_MAX) : -INFINITY;
        mx = fmaxf(mx, v[i]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(FULL_MASK, mx, o));
    }

    // probabilities are >= 0; -1 marks "no expert here" and "already picked"
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < MAX_PER_LANE; i++) {
        const int e = lane + 32 * i;
        if (e < n_exp) {
            v[i] = expf(v[i] - mx);
            sum += v[i];
        } else {
            v[i] = -1.0f;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sum += __shfl_xor_sync(FULL_MASK, sum, o);
    }

    uint32_t my_id = 0;
    float my_w = 0.0f;
    for (int j = 0; j < k; j++) {
        // this lane's best, then the warp's: larger value, lower expert on a tie
        float bv = -2.0f;
        int bi = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < MAX_PER_LANE; i++) {
            if (v[i] > bv) {
                bv = v[i];
                bi = lane + 32 * i;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(FULL_MASK, bv, o);
            const int oi = __shfl_xor_sync(FULL_MASK, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == j) {
            my_id = (uint32_t)bi;
            my_w = bv;
        }
        if ((bi & 31) == lane) {
            // bi / 32 < MAX_PER_LANE since bi < n_exp <= 256
#pragma unroll
            for (int i = 0; i < MAX_PER_LANE; i++) {
                if (i == (bi >> 5)) {
                    v[i] = -1.0f;
                }
            }
        }
    }

    float denom = sum;
    if (normalize) {
        float top = lane < k ? my_w : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            top += __shfl_xor_sync(FULL_MASK, top, o);
        }
        denom = top;
    }
    if (lane < k) {
        const size_t at = warp * (size_t)k + (size_t)lane;
        ids[at] = my_id;
        weights[at] = my_w / denom;
    }
}
