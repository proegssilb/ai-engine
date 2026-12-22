// One token of one sequence of the gated delta rule, the state updated in
// place: `gated_delta_net_cuda` of ggml/src/ggml-cuda/gated_delta_net.cu of
// llama.cpp (https://github.com/ggml-org/llama.cpp), commit
// 74e7f44650e264c311e777cd894e24f9847dc050, MIT License,
// Copyright (c) 2023-2026 The ggml authors (text in NOTICE.llama).
//
// Changes: the scalar-decay path only (no KDA, no pending-token replay, no
// state snapshots), for one token and one sequence, so the offsets and loops
// over tokens and sequences are gone; `curr_state` and `state` are the same
// buffer, as in ggml's replay path (each thread reads and writes only its own
// elements); one extern "C" entry point per head size.
//
// Every multiply-add is written as fmaf, or as __fmul_rn where it is not
// fused: see the crate docs, "FMA".
//
// Layouts (ggml's):
//   q, k    [n_k_heads, S_v] f32: already scaled to length 1
//   v       [n_v_heads, S_v] f32
//   g       [n_v_heads] f32: the log of the decay (the kernel takes exp)
//   beta    [n_v_heads] f32: after its sigmoid
//   state   [n_v_heads, S_v (value), S_v (key)] f32: M = S^T of the usual
//           S[key][value]; updated in place
//   dst     [n_v_heads, S_v] f32: M q * scale
// Value head h uses key head h % n_k_heads.
//
// Limits the Rust launch checks (cuda/owned/qwen4.rs): S_v is the entry's;
// n_v_heads a multiple of n_k_heads; block (min(32, S_v), 1 to 4); grid
// (n_v_heads, 1, ceil(S_v / (4 * block.y))). __launch_bounds__ is llama.cpp's.

#include <math.h>
#include <stdint.h>

// common.cuh's warp_reduce_sum over segments of `width` lanes
template <int width>
static __device__ __forceinline__ float aie_segment_sum(float x) {
#pragma unroll
    for (int offset = width / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffu, x, offset, 32);
    }
    return x;
}

template <int S_v>
static __device__ __forceinline__ void aie_gdn_body(
        const float * q, const float * k, const float * v, const float * g,
        const float * beta, float * state, float * dst, const int H,
        const int H_k, const float scale) {
    constexpr int cols_per_warp = 4;
    const uint32_t h_idx = blockIdx.x;

    constexpr int warp_size = 32 < S_v ? 32 : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = h_idx % (uint32_t) H_k;

    if (h_idx >= (uint32_t) H || col >= S_v) {
        return;
    }

    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous
    state += ((int64_t) h_idx * S_v + col) * S_v;
    dst   += (int64_t) h_idx * S_v;

    float s_shard[rows_per_lane];
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = state[i];
    }

    const float * q_t = q + (int64_t) iq1 * S_v;
    const float * k_t = k + (int64_t) iq1 * S_v;
    const float * v_t = v + (int64_t) h_idx * S_v;

    const float beta_val = beta[h_idx];

    // Cache k and q in registers
    float k_reg[rows_per_lane];
    float q_reg[rows_per_lane];
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        k_reg[r] = k_t[i];
        q_reg[r] = q_t[i];
    }

    const float g_val = expf(g[h_idx]);

    // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
    float kv_shard = 0.0f;
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        kv_shard = fmaf(s_shard[r], k_reg[r], kv_shard);
    }
    float kv_col = aie_segment_sum<lanes_per_col>(kv_shard);

    // delta[col] = (v[col] - g * kv[col]) * beta
    float delta_col = __fmul_rn(fmaf(-g_val, kv_col, v_t[col]), beta_val);

    // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
    // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
    float attn_partial = 0.0f;
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        s_shard[r]   = fmaf(g_val, s_shard[r], __fmul_rn(k_reg[r], delta_col));
        attn_partial = fmaf(s_shard[r], q_reg[r], attn_partial);
    }

    float attn_col = aie_segment_sum<lanes_per_col>(attn_partial);

    if (lane_in_col == 0) {
        dst[col] = attn_col * scale;
    }

#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        state[i]    = s_shard[r];
    }
}

#define AIE_GDN(S_V)                                                                              \
    extern "C" __global__ void __launch_bounds__((32 < S_V ? 32 : S_V) * 4, 2) aie_gdn_##S_V(     \
        const float * q, const float * k, const float * v, const float * g, const float * beta,   \
        float * state, float * dst, const int n_v_heads, const int n_k_heads, const float scale) { \
        aie_gdn_body<S_V>(q, k, v, g, beta, state, dst, n_v_heads, n_k_heads, scale);             \
    }

AIE_GDN(16)
AIE_GDN(32)
AIE_GDN(64)
AIE_GDN(128)
