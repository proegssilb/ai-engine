// Rotate the first `n_dims` values of each head and copy the rest (QSA turns
// 64 of 256), pairing value j with j + n_dims / 2: `rope_neox` of
// ggml/src/ggml-cuda/rope.cu of
// llama.cpp (https://github.com/ggml-org/llama.cpp), commit
// 74e7f44650e264c311e777cd894e24f9847dc050, MIT License,
// Copyright (c) 2023-2026 The ggml authors (text in NOTICE.llama).
//
// Changes: f32 in and out, contiguous [tokens, heads, head_dim]; no offset,
// YaRN, frequency factors or set_rows fusion (cos and sin of
// freq_scale * pos * theta_scale^j, as rope_yarn with ext_factor = 0 and
// attn_factor = 1); extern "C" entry point. The positions are read from
// device memory, so a recorded launch can be replayed.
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
                                                const uint32_t * pos,
                                                const float      freq_scale,
                                                const float      theta_scale) {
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

    const float theta_base = pos[i2]*powf(theta_scale, i0/2.0f);
    const float theta      = freq_scale * theta_base;
    const float cos_theta  = cosf(theta);
    const float sin_theta  = sinf(theta);

    const float x0 = x[idst + 0];
    const float x1 = x[idst + n_dims/2];

    dst[idst + 0]          = x0 * cos_theta - x1 * sin_theta;
    dst[idst + n_dims / 2] = x0 * sin_theta + x1 * cos_theta;
}
