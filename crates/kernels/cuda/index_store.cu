// QSA's indexer cache for one new token: its raw key, rounded to f16, goes to
// the aux row of its pool slot; when it completes a block of `ratio` tokens,
// the block's pooled key (mean of the raw keys, RMS norm times a weight, the
// first n_dims values rotated to the block's first position, rounded to f16)
// goes to the pooled row. Ours; the rotation is that of `rope_neox` in
// ggml/src/ggml-cuda/rope.cu of
// llama.cpp (https://github.com/ggml-org/llama.cpp), commit
// 74e7f44650e264c311e777cd894e24f9847dc050, MIT License,
// Copyright (c) 2023-2026 The ggml authors (text in NOTICE.llama).
//
// step, read from device memory (so a recorded launch can be replayed):
//   [0] the token's pool slot
//   [1] the pooled row of the block it completes; >= pooled_rows for none
//   [2 .. 2 + ratio] the pool slots of the block's tokens
// A slot or row outside its cache writes nothing and reads as zero.
//
// cos_row and sin_row (n_dims / 2 values each) are the rotation of the
// position of that block's first token, made in f64 on the host. Multiply-adds
// are fmaf, or __fmul_rn where not fused: see the crate docs, "FMA".
//
// Limits the Rust launch checks: 0 < d <= 1024; n_dims even, 2..=d; one block
// of d rounded up to 32 threads.

#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#define AIE_INDEX_MAX 1024

extern "C" __global__ void aie_index_store(const float * k,       // [d]
                                           const unsigned * step, // [2 + ratio]
                                           const float * w,       // [d]
                                           half * aux,            // [aux_rows, d]
                                           half * pooled,         // [pooled_rows, d]
                                           const int d, const int ratio, const int n_dims,
                                           const unsigned aux_rows, const unsigned pooled_rows,
                                           const float eps, const float * cos_row,
                                           const float * sin_row) {
    __shared__ float mean[AIE_INDEX_MAX];
    __shared__ float inv_rms;

    const int j = threadIdx.x;
    const unsigned slot = step[0];
    float raw = 0.0f;
    if (j < d) {
        const half kh = __float2half(k[j]);
        raw = __half2float(kh);
        if (slot < aux_rows) {
            aux[(int64_t) slot * d + j] = kh;
        }
    }
    const unsigned row = step[1];
    // the same for every thread
    if (row >= pooled_rows) {
        return;
    }
    if (j < d) {
        float sum = 0.0f;
        for (int r = 0; r < ratio; r++) {
            const unsigned at = step[2 + r];
            // this token's row is being written by this launch: use the value
            if (at == slot) {
                sum += raw;
            } else if (at < aux_rows) {
                sum += __half2float(aux[(int64_t) at * d + j]);
            }
        }
        mean[j] = sum / (float) ratio;
    }
    __syncthreads();
    if (j == 0) {
        float sq = 0.0f;
        for (int i = 0; i < d; i++) {
            sq = fmaf(mean[i], mean[i], sq);
        }
        inv_rms = rsqrtf(sq / (float) d + eps);
    }
    __syncthreads();
    if (j >= d) {
        return;
    }
    float out;
    if (j < n_dims) {
        const int half_dims = n_dims / 2;
        const int i = j < half_dims ? j : j - half_dims;
        const float c = cos_row[i];
        const float s = sin_row[i];
        const float x0 = __fmul_rn(__fmul_rn(mean[i], inv_rms), w[i]);
        const float x1 = __fmul_rn(__fmul_rn(mean[i + half_dims], inv_rms), w[i + half_dims]);
        out = j < half_dims ? __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s))
                            : __fadd_rn(__fmul_rn(x0, s), __fmul_rn(x1, c));
    } else {
        out = __fmul_rn(__fmul_rn(mean[j], inv_rms), w[j]);
    }
    pooled[(int64_t) row * d + j] = __float2half(out);
}
