// The hyper-connection's two fused steps (qwen4exp), from
// ggml/src/ggml-cuda/dsv4-hc.cu of llama.cpp (https://github.com/ggml-org/llama.cpp), commit
// 74e7f44650e264c311e777cd894e24f9847dc050, MIT License,
// Copyright (c) 2023-2026 The ggml authors (text in NOTICE.llama).
//
// Changes: only the gated variants without a combination matrix are kept
// (what qwen4exp uses); the inputs are contiguous, so their strides are
// computed here (except the row stride of `post`, which is a column slice
// of a wider matrix for more than one token); extern "C" entry points.
//
// No fused multiply-add (__fmul_rn, __fadd_rn): see the crate docs, "FMA".
//
// Limits the Rust launch checks (cuda/owned/qwen4.rs): counts > 0; a 1-D
// grid of 1-D blocks covering every output element.

#include <math.h>
#include <stdint.h>

// dst[t, i] = scale * sum_h x[t, h, i] * sigmoid(weights[t, h, i])
extern "C" __global__ void aie_hc_pre_gated_f32(
        const float * x,       // [n_tokens, hc, n_embd]
        const float * weights, // [n_tokens, hc, n_embd], before the sigmoid
        float * dst,           // [n_tokens, n_embd]
        const int n_embd,
        const int hc,
        const int n_tokens,
        const float scale) {
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = (int64_t) n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const int64_t at = i0 + ih * n_embd + it * hc * n_embd;
        const float xv = x[at];
        const float wv = 1.0f / (1.0f + expf(-weights[at]));
        sum = __fadd_rn(sum, __fmul_rn(xv, wv));
    }

    dst[i0 + it * n_embd] = scale * sum;
}

// dst[t, s, i] = residual[t, s, i] + x[t, i] * gate_scale_out * sigmoid(gate_scale_in * post[t, s])
extern "C" __global__ void aie_hc_post_gated_f32(
        const float * x,        // [n_tokens, n_embd]
        const float * residual, // [n_tokens, hc, n_embd]
        const float * post,     // [n_tokens] rows of hc values, sp1 apart
        float * dst,            // [n_tokens, hc, n_embd]
        const int n_embd,
        const int hc,
        const int n_tokens,
        const int sp1,
        const float gate_scale_in,
        const float gate_scale_out) {
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = (int64_t) n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / ((int64_t) n_embd * hc);

    float p = post[idst + it * sp1];
    p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));

    dst[ir] = __fadd_rn(__fmul_rn(x[i0 + it * n_embd], p), residual[ir]);
}
