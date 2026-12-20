// MoE prefill on llama.cpp's MMQ tiles (integer dot products of quantized
// weights against q8_1-quantized activations), for Volta (sm_70/sm_72).
//
// mmq/*.cuh are vendored unchanged from candle-kernels 0.11.1
// (src/mmq_gguf/), MIT OR Apache-2.0, which took them from llama.cpp
// (MIT, Copyright (c) 2023-2024 The ggml authors). What is here is ours: the
// entry points below call llama.cpp's device-side tile code
// (mul_mat_q_process_tile and the load_tiles/vec_dot it selects) for fixed
// choices: plain tiling (no stream-k, no fixup), need_check on, and the MoE
// indexing of llama.cpp's mul_mat_q (ids_dst and expert_bounds), which is
// reimplemented here with every index sanitised: the vendored mul_mat_q is a
// __global__ function and cannot be called from device code, and it trusts
// both arrays. The quantize kernels are llama.cpp's quantize_mmq_q8_1
// (quantize.cu), gathering rows and with no alignment assumption.
//
// Limits the Rust launch checks (cuda.rs, `Mmq*` kernels):
//   - the dp4a tile layout of sm_70/sm_72 (mmq_y = 128, 8 warps); on any
//     other architecture the entry points are empty and the Rust side
//     refuses to launch them (it checks the device's compute capability);
//   - ncols_x % 256 == 0;
//   - grid (ceil(nrows_x / 128), any, n_exp), block (32, 8, 1), dynamic
//     shared memory exactly as mmq_get_nbytes_shared.

#include "mmq/mmq_gguf.cuh"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
#define AIE_MMQ_REAL 1
#endif

// ---- quantize: f32 rows -> block_q8_1_mmq ----------------------------------
//
// Output layout (as in llama.cpp): block (c, r) is the 128 values of columns
// [128 c, 128 c + 128) of row r, at index c * ne1 + r. Rows >= n_rows (up to
// ne1) are all zero: the tile kernel reads up to mmq_x rows past the last.

template <mmq_q8_1_ds_layout ds_layout>
static __device__ __forceinline__ void aie_mmq_quantize_store(
        const float xi_x, const float xi_y, const float xi_z, const float xi_w,
        block_q8_1_mmq * __restrict__ y, const int64_t ib, const int64_t iqs) {

    constexpr int vals_per_scale = 32;
    constexpr int vals_per_sum   = 32;

    float amax = fmaxf(fmaxf(fabsf(xi_x), fabsf(xi_y)), fmaxf(fabsf(xi_z), fabsf(xi_w)));
#pragma unroll
    for (int offset = vals_per_scale/8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
    }

    // an all-zero group quantizes to zeros with scale 0 (llama.cpp divides by 0)
    const float d_inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    char4 q;
    q.x = roundf(xi_x*d_inv);
    q.y = roundf(xi_y*d_inv);
    q.z = roundf(xi_z*d_inv);
    q.w = roundf(xi_w*d_inv);
    const float d = amax > 0.0f ? 1.0f / d_inv : 0.0f;

    // The DS4 sum is d * (sum of the quantized values), as in llama.cpp, not
    // the sum of the floats: the min term of Q4_K / Q5_K then sees the same
    // rounded activations as the scale term, and the two rounding errors
    // cancel (with the float sum, simulations give 1.4x the error on
    // activations that are mostly one sign, as silu(gate) * up is).
    float sum = 0.0f;
    if (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        int sum_q = int(q.x) + int(q.y) + int(q.z) + int(q.w);
#pragma unroll
        for (int offset = vals_per_sum/8; offset > 0; offset >>= 1) {
            sum_q += __shfl_xor_sync(0xFFFFFFFF, sum_q, offset, WARP_SIZE);
        }
        sum = d * float(sum_q);
    }

    char4 * yqs4 = (char4 *) y[ib].qs;
    yqs4[iqs/4] = q;

    if (iqs % 32 != 0) {
        return;
    }

    if (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
        y[ib].ds4[iqs/32] = make_half2(d, sum);
    } else {
        y[ib].d4[iqs/32]  = d;
    }
}

// Where thread (blockIdx.x = row r, blockIdx.y, threadIdx.x) works: columns
// i0 .. i0 + 3 of row r, or nothing (a whole warp at once, ne0 % 128 == 0).
#define AIE_MMQ_QUANT_PREAMBLE(ne0)                                              \
    const int64_t i0 = ((int64_t) blockDim.x * blockIdx.y + threadIdx.x) * 4;    \
    if (i0 >= (ne0)) {                                                           \
        return;                                                                  \
    }                                                                            \
    const int64_t r   = blockIdx.x;                                              \
    const int64_t ib  = (i0 / (4*QK8_1)) * (int64_t) gridDim.x + r;              \
    const int64_t iqs = i0 % (4*QK8_1);

// quantize_x_{ds4,d4}(x, rows_src, y, ne0, k, n_tokens, n_rows):
// row r of y is row rows_src[r] / k of x (n_tokens rows of ne0 floats), for
// r < n_rows and rows_src[r] / k < n_tokens; zeros otherwise.
// grid (ne1, ceil(ne0 / 512)), block (128): ne1 = gridDim.x rows written.
#define AIE_MMQ_QUANTIZE_X(NAME, LAYOUT)                                         \
extern "C" __global__ void NAME(                                                 \
        const float * __restrict__ x, const unsigned * __restrict__ rows_src,    \
        void * __restrict__ vy, const int ne0, const int k, const int n_tokens,  \
        const int n_rows) {                                                      \
    AIE_MMQ_QUANT_PREAMBLE(ne0)                                                  \
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                       \
    if (r < n_rows) {                                                            \
        const unsigned t = rows_src[r] / (unsigned) k;                           \
        if (t < (unsigned) n_tokens) {                                           \
            const float * xr = x + (int64_t) t * ne0 + i0;                       \
            v[0] = xr[0]; v[1] = xr[1]; v[2] = xr[2]; v[3] = xr[3];              \
        }                                                                        \
    }                                                                            \
    aie_mmq_quantize_store<LAYOUT>(v[0], v[1], v[2], v[3],                       \
        (block_q8_1_mmq *) vy, ib, iqs);                                         \
}

// row_scale(gate, up, scale, ne0, n_pairs): scale[p] for the activations
// a = silu(gate[p]) * up[p] of pair p (rows of ne0 floats in [n_pairs, ne0]
// buffers): 1 unless 32 * max|a| > 32768, else the power of two that brings
// it to at most 32768. The DS4 layout keeps the sum of each 32 activations in
// a half (llama.cpp's activations are small enough for that), so a sum over
// 65504 would be inf and spoil every dot product of the row; the quantizer
// multiplies the row by scale[p] and the weighted sum divides it out again
// (exact, a power of two). grid (n_pairs), block (256).
extern "C" __global__ void aie_mmq_row_scale(
        const float * __restrict__ gate, const float * __restrict__ up,
        float * __restrict__ scale, const int ne0, const int n_pairs) {
    __shared__ float warp_max[8];
    const int64_t p = blockIdx.x;
    float amax = 0.0f;
    if (p < n_pairs) {
        for (int i = threadIdx.x; i < ne0; i += blockDim.x) {
            const float g = gate[p*ne0 + i];
            amax = fmaxf(amax, fabsf(g / (1.0f + expf(-g)) * up[p*ne0 + i]));
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
    }
    if (threadIdx.x % 32 == 0) {
        warp_max[threadIdx.x / 32] = amax;
    }
    __syncthreads();
    if (threadIdx.x == 0 && p < n_pairs) {
        float m = 0.0f;
        for (int w = 0; w < 8; ++w) {
            m = fmaxf(m, warp_max[w]);
        }
        m *= 32.0f;
        float s = 1.0f;
        if (m > 32768.0f && m < 3.0e38f) {
            s = exp2f(-ceilf(log2f(m / 32768.0f)));
        }
        scale[p] = s;
    }
}

// silu_quantize_{ds4,d4}(gate, up, scale, rows_src, y, ne0, n_pairs, n_rows):
// row r of y is silu(gate[p]) * up[p] * scale[p] for p = rows_src[r], rows of
// ne0 floats in [n_pairs, ne0] buffers; zeros for r >= n_rows or p >= n_pairs.
#define AIE_MMQ_SILU_QUANTIZE(NAME, LAYOUT)                                      \
extern "C" __global__ void NAME(                                                 \
        const float * __restrict__ gate, const float * __restrict__ up,          \
        const float * __restrict__ scale,                                        \
        const unsigned * __restrict__ rows_src, void * __restrict__ vy,          \
        const int ne0, const int n_pairs, const int n_rows) {                    \
    AIE_MMQ_QUANT_PREAMBLE(ne0)                                                  \
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                       \
    if (r < n_rows) {                                                            \
        const unsigned p = rows_src[r];                                          \
        if (p < (unsigned) n_pairs) {                                            \
            const int64_t at = (int64_t) p * ne0 + i0;                           \
            const float s = scale[p];                                            \
            _Pragma("unroll")                                                    \
            for (int c = 0; c < 4; ++c) {                                        \
                const float g = gate[at + c];                                    \
                v[c] = g / (1.0f + expf(-g)) * up[at + c] * s;                \
            }                                                                    \
        }                                                                        \
    }                                                                            \
    aie_mmq_quantize_store<LAYOUT>(v[0], v[1], v[2], v[3],                       \
        (block_q8_1_mmq *) vy, ib, iqs);                                         \
}

AIE_MMQ_QUANTIZE_X(aie_mmq_quantize_x_ds4, MMQ_Q8_1_DS_LAYOUT_DS4)
AIE_MMQ_QUANTIZE_X(aie_mmq_quantize_x_d4,  MMQ_Q8_1_DS_LAYOUT_D4)
AIE_MMQ_SILU_QUANTIZE(aie_mmq_silu_quantize_ds4, MMQ_Q8_1_DS_LAYOUT_DS4)
AIE_MMQ_SILU_QUANTIZE(aie_mmq_silu_quantize_d4,  MMQ_Q8_1_DS_LAYOUT_D4)

// ---- the tile kernel -------------------------------------------------------

// moe_mmq_<type>_<mmq_x>(x, y, ids_dst, expert_bounds, dst,
//                        ncols_x, nrows_x, ncols_y, n_pairs, n_exp)
//
//   x              n_exp stacked [nrows_x, ncols_x] matrices of `type`
//   y              block_q8_1_mmq, ncols_x / 128 column blocks of ncols_y
//                  rows each; the n_pairs sorted rows come first, then
//                  at least mmq_x rows (ncols_y >= n_pairs + mmq_x)
//   expert_bounds  n_exp + 1 offsets into the sorted rows: expert e owns
//                  rows expert_bounds[e] .. expert_bounds[e + 1]
//   ids_dst        for sorted row r, the row of dst it goes to
//   dst            [n_pairs, nrows_x] floats
// Only dst rows named by an ids_dst of an owned row are written; any value in
// ids_dst or expert_bounds is safe (out-of-range bounds are clamped to
// [0, n_pairs], an out-of-range destination row becomes row 0).
// grid (ceil(nrows_x / 128), tiles of mmq_x rows, n_exp), block (32, 8).
template <ggml_type type, int mmq_x>
static __device__ __forceinline__ void aie_moe_mmq_body(
        const char * __restrict__ x, const int * __restrict__ y,
        const int * __restrict__ ids_dst, const int * __restrict__ expert_bounds,
        float * __restrict__ dst, const int ncols_x, const int nrows_x,
        const int ncols_y, const int n_pairs) {

    constexpr int nwarps    = mmq_get_nwarps_device();
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int qk        = ggml_cuda_type_traits<type>::qk;
    constexpr int mmq_y     = get_mmq_y_device();
    static_assert(nwarps == 8 && warp_size == 32 && mmq_y == 128, "the Rust side assumes this");

    const int zt = blockIdx.z;
    const int jt = blockIdx.y;
    const int it = blockIdx.x;

    int col_low  = min(max(expert_bounds[zt + 0], 0), n_pairs);
    int col_high = min(max(expert_bounds[zt + 1], col_low), n_pairs);
    const int col_diff = col_high - col_low;
    if (jt*mmq_x >= col_diff) {
        return; // the whole block, before any barrier
    }

    extern __shared__ int ids_dst_shared[]; // first mmq_x ints of the shared memory
    for (int j = threadIdx.y*warp_size + threadIdx.x; j < mmq_x; j += nwarps*warp_size) {
        const int c = jt*mmq_x + j;
        int d = c < col_diff ? ids_dst[col_low + c] : 0;
        ids_dst_shared[j] = (unsigned) d < (unsigned) n_pairs ? d : 0;
    }
    __syncthreads();

    const int stride_row_x     = ncols_x / qk;           // blocks
    const int stride_channel_x = nrows_x * stride_row_x; // blocks
    const int offset_x = zt*stride_channel_x + it*mmq_y*stride_row_x;
    const int offset_y = (col_low + jt*mmq_x) * (sizeof(block_q8_1_mmq)/sizeof(int));
    const int tile_x_max_i = nrows_x - it*mmq_y - 1;
    const int tile_y_max_j = col_diff - jt*mmq_x - 1;

    mul_mat_q_process_tile<type, mmq_x, true, false>(
        x, offset_x, y + offset_y, ids_dst_shared, dst + it*mmq_y, nullptr,
        stride_row_x, ncols_y, nrows_x, tile_x_max_i, tile_y_max_j, 0, ncols_x/qk);
}

#ifdef AIE_MMQ_REAL
#define AIE_MMQ_KERNEL(NAME, TYPE, MMQ_X)                                        \
extern "C" __global__ void __launch_bounds__(256, 1) NAME(                       \
        const char * __restrict__ x, const int * __restrict__ y,                 \
        const int * __restrict__ ids_dst, const int * __restrict__ expert_bounds,\
        float * __restrict__ dst, const int ncols_x, const int nrows_x,          \
        const int ncols_y, const int n_pairs, const int n_exp) {                 \
    (void) n_exp;                                                                \
    aie_moe_mmq_body<TYPE, MMQ_X>(x, y, ids_dst, expert_bounds, dst,             \
                                  ncols_x, nrows_x, ncols_y, n_pairs);           \
}
#else
#define AIE_MMQ_KERNEL(NAME, TYPE, MMQ_X)                                        \
extern "C" __global__ void NAME(                                                 \
        const char * __restrict__ x, const int * __restrict__ y,                 \
        const int * __restrict__ ids_dst, const int * __restrict__ expert_bounds,\
        float * __restrict__ dst, const int ncols_x, const int nrows_x,          \
        const int ncols_y, const int n_pairs, const int n_exp) {}
#endif

AIE_MMQ_KERNEL(aie_moe_mmq_q4k_64,   GGML_TYPE_Q4_K, 64)
AIE_MMQ_KERNEL(aie_moe_mmq_q4k_128,  GGML_TYPE_Q4_K, 128)
AIE_MMQ_KERNEL(aie_moe_mmq_q5k_64,   GGML_TYPE_Q5_K, 64)
AIE_MMQ_KERNEL(aie_moe_mmq_q5k_128,  GGML_TYPE_Q5_K, 128)
AIE_MMQ_KERNEL(aie_moe_mmq_q6k_64,   GGML_TYPE_Q6_K, 64)
AIE_MMQ_KERNEL(aie_moe_mmq_q6k_128,  GGML_TYPE_Q6_K, 128)
AIE_MMQ_KERNEL(aie_moe_mmq_q8_0_64,  GGML_TYPE_Q8_0, 64)
AIE_MMQ_KERNEL(aie_moe_mmq_q8_0_128, GGML_TYPE_Q8_0, 128)

// ---- the weighted sum over each token's k rows -----------------------------

// aie_moe_mmq_sum(rows, wt, scale, out, k, width): out[t] = sum_j wt[t*k+j] *
// rows[t*k+j] / scale[t*k+j] (the row scale of the activations of the down
// matrix, see aie_mmq_row_scale). grid (ceil(width / 256), tokens), block (256).
extern "C" __global__ void aie_moe_mmq_sum(
        const float * __restrict__ rows, const float * __restrict__ wt,
        const float * __restrict__ scale,
        float * __restrict__ out, const int k, const int width) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    if (ix >= width) {
        return;
    }
    const int64_t t = blockIdx.y;
    float acc = 0.0f;
    for (int j = 0; j < k; ++j) {
        acc += wt[t*k + j] / scale[t*k + j] * rows[(t*k + j) * (int64_t) width + ix];
    }
    out[t*(int64_t) width + ix] = acc;
}
