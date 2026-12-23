// One new token of a causal depthwise convolution, and the shift of its
// history, in place (DeltaNet: dilation 1; PLE: dilation = the n-gram size).
// Ours: ggml's ssm-conv.cu takes the history already assembled and does not
// update it.
//
//   out[c] = sum_{t < K-1} w[c][t] * hist[t * dilation][c] + w[c][K-1] * x[c]
//            (then silu, when `apply_silu`)
//   hist[r] = hist[r + 1] for r < rows - 1, hist[rows - 1] = x
//
// hist is [rows = (K - 1) * dilation, channels], oldest row first. One thread
// per channel: a thread reads and writes only its own column, so the update
// in place needs no synchronization.
//
// No fused multiply-add (__fmul_rn, __fadd_rn): see the crate docs, "FMA".
//
// Limits the Rust launch checks: K >= 2, dilation >= 1, channels > 0; a 1-D
// grid of 1-D blocks covering every channel.

#include <math.h>
#include <stdint.h>

extern "C" __global__ void aie_conv_step_f32(const float * x,       // [channels]
                                             const float * w,       // [channels, K]
                                             float * hist,          // [rows, channels]
                                             float * out,           // [channels]
                                             const int channels, const int K,
                                             const int dilation, const int apply_silu) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) {
        return;
    }
    const int rows = (K - 1) * dilation;
    const float * wc = w + (int64_t) c * K;
    const float now = x[c];
    float sum = 0.0f;
    for (int t = 0; t < K - 1; t++) {
        sum = __fadd_rn(sum, __fmul_rn(wc[t], hist[(int64_t) t * dilation * channels + c]));
    }
    sum = __fadd_rn(sum, __fmul_rn(wc[K - 1], now));
    out[c] = apply_silu ? sum / (1.0f + expf(-sum)) : sum;

    for (int r = 0; r + 1 < rows; r++) {
        hist[(int64_t) r * channels + c] = hist[(int64_t) (r + 1) * channels + c];
    }
    hist[(int64_t) (rows - 1) * channels + c] = now;
}
