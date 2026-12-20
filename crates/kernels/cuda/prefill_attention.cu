// Prefill attention (many queries over a causal prefix) on llama.cpp's
// tensor-core flash attention, for Volta (sm_70).
//
// fattn/ holds llama.cpp's device code unchanged (see fattn/NOTICE).
// What is here is ours:
//   - instantiations of llama.cpp's `flash_attn_ext_f16` (fattn-mma-f16.cuh)
//     and `flash_attn_mask_to_KV_max` (fattn-common.cuh) for head sizes 64
//     and 128, 8 queries x 8 query heads per tile (the 64-column tile
//     llama.cpp picks for a long batch on Volta, GQA ratio a multiple of
//     8). They are `static` templates, so their PTX entry names are mangled;
//     the Rust side finds them by the template arguments in the name;
//   - three small kernels that make their inputs: f32 -> f16 rows with
//     zero padding (K and V), and the f16 causal / sliding-window mask.
//
// Layouts:
//   q     [n_head, n, d] f32, rows of d contiguous, any (even) strides
//   k, v  [n_kv, total_pad, d] f16, zero rows from `total` to `total_pad`
//         (total_pad a multiple of 256, as llama.cpp pads its cache)
//   mask  [n_pad, total_pad] f16, 0 or -inf; n_pad a multiple of 8
//   out   [n, n_head, d] f32 (that is, [n, n_head * d])
//
// Limits the Rust launch checks (cuda.rs `PrefillAttn*`): d is 64 or 128;
// n_head % (8 * n_kv) == 0 ... that is, n_head / n_kv a multiple of 8; the
// grid is exactly one block per output tile (so llama.cpp's stream-k
// fixup, and the metadata buffer it needs, are never used); block (32, 4, 1)
// and dynamic shared memory at least what llama.cpp's launch_fattn gets.

#include "fattn/fattn-mma-f16.cuh"

// The parameter list of `flash_attn_ext_f16`, as in fattn-mma-f16.cuh.
#define AIE_FATTN_PARAMS \
    const float2 *, const char *, const char *, const half *, const float *, const int *,         \
    const int *, float *, float2 *, const float, const float, const float, const float,           \
    const uint32_t, const float, const int32_t, const uint3, const int32_t, const int32_t,        \
    const int32_t, const int32_t, const int32_t, const int32_t, const int32_t,                    \
    const int32_t, const int32_t, const int32_t, const int32_t, const int64_t,                    \
    const int32_t, const int32_t, const int64_t, const int32_t, const int32_t,                    \
    const int32_t, const int32_t, const int64_t, const int64_t, const fattn_bias_indexed

#define AIE_FATTN_INSTANCE(D)                                                                      \
    template __global__ void flash_attn_ext_f16<D, D, 8, 8, false, false, false, GGML_TYPE_F16,    \
                                                GGML_TYPE_F16>(AIE_FATTN_PARAMS)

AIE_FATTN_INSTANCE(64);
AIE_FATTN_INSTANCE(128);

template __global__ void flash_attn_mask_to_KV_max<8>(const half2 *, int *, const int, const int64_t,
                                                      const int64_t);

// The configuration the Rust side assumes (cuda.rs: FATTN_CONFIGS). On
// Volta there is no cp.async, so a single stage of K/V tiles is used.
static_assert(ggml_cuda_fattn_mma_get_config_volta(64, 64, 64).nthreads == 128 &&
              ggml_cuda_fattn_mma_get_config_volta(64, 64, 64).nbatch_fa == 64 &&
              ggml_cuda_fattn_mma_get_config_volta(64, 64, 64).nbatch_K2 == 32 &&
              ggml_cuda_fattn_mma_get_config_volta(64, 64, 64).nbatch_V2 == 32 &&
              ggml_cuda_fattn_mma_get_config_volta(64, 64, 64).nbatch_combine == 32 &&
              ggml_cuda_fattn_mma_get_config_volta(64, 64, 64).Q_in_reg,
              "fattn config for head size 64 changed");
static_assert(ggml_cuda_fattn_mma_get_config_volta(128, 128, 64).nthreads == 128 &&
              ggml_cuda_fattn_mma_get_config_volta(128, 128, 64).nbatch_fa == 64 &&
              ggml_cuda_fattn_mma_get_config_volta(128, 128, 64).nbatch_K2 == 64 &&
              ggml_cuda_fattn_mma_get_config_volta(128, 128, 64).nbatch_V2 == 64 &&
              ggml_cuda_fattn_mma_get_config_volta(128, 128, 64).nbatch_combine == 64 &&
              ggml_cuda_fattn_mma_get_config_volta(128, 128, 64).Q_in_reg,
              "fattn config for head size 128 changed");

// ---- inputs -------------------------------------------------------------

// out[(h * rows_out + r) * d + e] = r < rows_in ? half(in[(h * rows_in + r) * d + e]) : 0
// for h < heads, r < rows_out, e < d; out holds heads * rows_out * d halves.
// A grid-stride loop over the output elements; every element is written.
extern "C" __global__ void aie_fattn_to_f16_padded(const float * in, half * out, const int heads,
                                                   const int rows_in, const int rows_out,
                                                   const int d) {
    const int64_t n = (int64_t) heads * rows_out * d;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const int64_t e = i % d;
        const int64_t r = (i / d) % rows_out;
        const int64_t h = i / ((int64_t) d * rows_out);
        out[i] = r < rows_in ? __float2half(in[(h * rows_in + r) * d + e]) : __float2half(0.0f);
    }
}

// mask[i * total_pad + j]: query i (position start + i) may look at key j when
// j <= start + i, j < total, and with window > 0 also (start + i) - j < window.
// Rows from n to n_pad and columns from total to total_pad are masked.
extern "C" __global__ void aie_fattn_mask(half * mask, const int n, const int n_pad,
                                          const int total, const int total_pad, const int start,
                                          const int window) {
    const int64_t count = (int64_t) n_pad * total_pad;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t x = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; x < count; x += stride) {
        const int64_t i = x / total_pad;
        const int64_t j = x % total_pad;
        const int64_t pos = start + i;
        const bool visible = i < n && j < total && j <= pos && (window <= 0 || pos - j < window);
        mask[x] = visible ? __float2half(0.0f) : __ushort_as_half((unsigned short) 0xFC00);
    }
}
