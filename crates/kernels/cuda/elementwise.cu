// The elementwise steps of the owned decode path, one kernel with an op code.
// Ours. `s` is a scalar of the op; `b` and `c` are read only by the ops that
// name them.
//
//   0  silu(a * s)
//   1  sigmoid(a * s)
//   2  silu(a) * b
//   3  a * sigmoid(b)
//   4  a + b * sigmoid(c[0])          (the shared expert's gated add)
//   5  softplus(a + b) * c            (DeltaNet's log-decay)
//   6  a * sigmoid(sign(z) sqrt(max(|z|, 1e-6))), z = c[0] * s, sign(0) = 0
//                                      (PLE's gate)
//
// No fused multiply-add (__fmul_rn, __fadd_rn): see the crate docs, "FMA".
//
// Limits the Rust launch checks: n > 0, op < 7; a 1-D grid of 1-D blocks
// covering n.

#include <math.h>

static __device__ __forceinline__ float aie_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// one division, as candle's silu (x * sigmoid(x) rounds twice)
static __device__ __forceinline__ float aie_silu(float x) {
    return x / (1.0f + expf(-x));
}

extern "C" __global__ void aie_elementwise_f32(const float * a, const float * b, const float * c,
                                               float * out, const int n, const int op,
                                               const float s) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float x = a[i];
    float y = 0.0f;
    switch (op) {
    case 0: y = aie_silu(x * s); break;
    case 1: y = aie_sigmoid(x * s); break;
    case 2: y = __fmul_rn(aie_silu(x), b[i]); break;
    case 3: y = x * aie_sigmoid(b[i]); break;
    case 4: y = __fadd_rn(x, __fmul_rn(b[i], aie_sigmoid(c[0]))); break;
    case 5: {
        const float z = x + b[i];
        // max(z, 0) + log(1 + exp(-|z|)): no overflow for large z
        y = __fmul_rn(fmaxf(z, 0.0f) + log1pf(expf(-fabsf(z))), c[i]);
        break;
    }
    case 6: {
        const float z = c[0] * s;
        const float sign = z > 0.0f ? 1.0f : (z < 0.0f ? -1.0f : 0.0f);
        y = x * aie_sigmoid(sign * sqrtf(fmaxf(fabsf(z), 1e-6f)));
        break;
    }
    }
    out[i] = y;
}
