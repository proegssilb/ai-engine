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

// out[n, r] = dot(w[r, :], x[n, :]) for r < rows and each row n of x: the
// router's f32 matrix times the rows of a batch. One warp per output; the grid
// is (ceil(rows / 4), rows of x) blocks of (32, 4) threads, and a warp past
// the last weight row returns whole. A layer of the grid does what a launch
// for its row of x alone does.
extern "C" __global__ void aie_owned_matvec_f32(const float *__restrict__ w,
                                                const float *__restrict__ x,
                                                float *__restrict__ out, const int rows,
                                                const int cols) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) {
        return;
    }
    const float *wr = w + (int64_t) row * cols;
    const float *xr = x + (int64_t) blockIdx.y * cols;
    float sum = 0.0f;
    for (int c = threadIdx.x; c < cols; c += 32) {
        sum = fmaf(wr[c], xr[c], sum);
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, m, 32);
    }
    if (threadIdx.x == 0) {
        out[(int64_t) blockIdx.y * rows + row] = sum;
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
