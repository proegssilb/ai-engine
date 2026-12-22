// Small kernels of the owned decode path (one token of one sequence, the
// whole step recorded as a CUDA graph; see crates/candle/src/owned.rs). The
// rest of that path is candle's own PTX (rms norm, rope, q8_1 quantize,
// quantized matvec) and our other kernels; only what neither has is here.
//
// Nothing here takes a value that changes from step to step by value: the
// varying inputs (the KV slot of the new token) are read from device memory,
// so the launches can be replayed unchanged.

#include <cuda_fp16.h>
#include <stdint.h>

// out[i] = a[i] + b[i], i < n. (The residual connections.)
extern "C" __global__ void aie_owned_add(const float *__restrict__ a, const float *__restrict__ b,
                                         float *__restrict__ out, const int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}

// out[r] = dot(w[r, :], x) for r < rows: the router's f32 matrix times one
// row. One warp per output row; the grid has ceil(rows / 4) blocks of
// (32, 4) threads, and a warp past the last row returns whole.
extern "C" __global__ void aie_owned_matvec_f32(const float *__restrict__ w,
                                                const float *__restrict__ x,
                                                float *__restrict__ out, const int rows,
                                                const int cols) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) {
        return;
    }
    const float *wr = w + (int64_t) row * cols;
    float sum = 0.0f;
    for (int c = threadIdx.x; c < cols; c += 32) {
        sum = fmaf(wr[c], x[c], sum);
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, m, 32);
    }
    if (threadIdx.x == 0) {
        out[row] = sum;
    }
}

// The step between rotation and attention, for one token:
//   q_out[i]  = f16-rounded q[i]                        (i < nq)
//   kpool[slot * nkvd + j] = half(k[j])                 (j < nkvd)
//   vpool[slot * nkvd + j] = half(v[j])
// where `slot` is read from device memory (the pool row of the new token)
// and a slot at or past `slots` writes nothing. The candle path rounds q, k
// and v to f16 and stores k and v in an f16 pool; this does the same
// rounding (round to nearest even, as candle's cast) in one launch.
// Grid: ceil((nq + 2 * nkvd) / 256) blocks of 256 threads.
extern "C" __global__ void aie_owned_qkv_store(const float *__restrict__ q,
                                               const float *__restrict__ k,
                                               const float *__restrict__ v,
                                               const unsigned *__restrict__ slot_ptr,
                                               half *kpool, half *vpool, float *__restrict__ q_out,
                                               const int nq, const int nkvd,
                                               const unsigned slots) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nq) {
        q_out[i] = __half2float(__float2half(q[i]));
        return;
    }
    const int j = i - nq;
    const unsigned slot = *slot_ptr;
    if (j < nkvd) {
        if (slot < slots) {
            kpool[(int64_t) slot * nkvd + j] = __float2half(k[j]);
        }
    } else if (j < 2 * nkvd) {
        if (slot < slots) {
            vpool[(int64_t) slot * nkvd + (j - nkvd)] = __float2half(v[j - nkvd]);
        }
    }
}
