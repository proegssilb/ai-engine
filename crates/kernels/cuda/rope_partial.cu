// Rotate the first `n_dims` values of each head and copy the rest (QSA turns
// 64 of 256), pairing value j with j + n_dims / 2: `rope_neox` of
// ggml/src/ggml-cuda/rope.cu of
// llama.cpp (https://github.com/ggml-org/llama.cpp), commit
// 74e7f44650e264c311e777cd894e24f9847dc050, MIT License,
// Copyright (c) 2023-2026 The ggml authors (text in NOTICE.llama).
//
// Changes: f32 in and out, contiguous [tokens, heads, head_dim]; no offset,
// YaRN, frequency factors or set_rows fusion; extern "C" entry point. The
// cosines and sines are not computed here: they are read from device memory,
// one row of n_dims / 2 values per token, which the host made in f64 (the one
// rotation table of both decode paths), so a recorded launch can be replayed.
// No fused multiply-add: see the crate docs, "FMA".
//
// Limits the Rust launch checks (cuda/owned/qwen4.rs): head_dim and n_dims
// even, n_dims <= head_dim; block (1, 256); grid (tokens * heads,
// ceil(head_dim / 512)).

#include <math.h>
#include <stdint.h>

extern "C" __global__ void aie_rope_partial_f32(const float *    x,
                                                float *          dst,
                                                const int        head_dim,
                                                const int        heads,
                                                const int        tokens,
                                                const int        n_dims,
                                                const float *    cos_row,   // [tokens, n_dims / 2]
                                                const float *    sin_row) { // [tokens, n_dims / 2]
    const int i0 = 2*(blockDim.y*blockIdx.y + threadIdx.y);

    if (i0 >= head_dim) {
        return;
    }

    const int64_t row = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (row >= (int64_t) heads * tokens) {
        return;
    }
    const int64_t i2 = row / heads;

    const int64_t idst = i0 / 2 + row * head_dim;

    if (i0 >= n_dims) {
        dst[idst + i0 / 2 + 0] = x[idst + i0 / 2 + 0];
        dst[idst + i0 / 2 + 1] = x[idst + i0 / 2 + 1];

        return;
    }

    const float cos_theta = cos_row[i2 * (n_dims / 2) + i0 / 2];
    const float sin_theta = sin_row[i2 * (n_dims / 2) + i0 / 2];

    const float x0 = x[idst + 0];
    const float x1 = x[idst + n_dims/2];

    dst[idst + 0]          = __fsub_rn(__fmul_rn(x0, cos_theta), __fmul_rn(x1, sin_theta));
    dst[idst + n_dims / 2] = __fadd_rn(__fmul_rn(x0, sin_theta), __fmul_rn(x1, cos_theta));
}
