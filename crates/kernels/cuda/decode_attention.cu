// Decode attention (one query token per sequence, several sequences of
// different lengths) on llama.cpp's flash attention: the `flash_attn_tile`
// kernel and `flash_attn_combine_results`, which is what llama.cpp's own
// selection (`ggml_cuda_get_best_fattn_kernel`) picks on Volta for one query
// token and a GQA ratio that is a multiple of 8, with its "parallel blocks"
// split of the keys.
//
// fattn/ holds llama.cpp's device code unchanged (see fattn/NOTICE).
// What is here is ours:
//   - instantiations of llama.cpp's `flash_attn_tile` (fattn-tile.cuh),
//     `flash_attn_combine_results` and `flash_attn_mask_to_KV_max`
//     (fattn-common.cuh) for head sizes 64, 128 and 256 (QSA), 1 query x 8 query heads
//     per tile (what `launch_fattn_tile_switch_ncols1` picks for one query
//     token, GQA ratio a multiple of 8). They are `static` templates, so
//     their PTX entry names are mangled; the Rust side finds them by the
//     template arguments in the name;
//   - one small kernel that makes their inputs from the paged KV pool: it
//     gathers the pool rows of each sequence, zero pads them, and
//     writes the F16 mask. The pool is F16 on the GPU (kv.rs), so this is a
//     copy; llama.cpp's kernel indexes keys and values by one base pointer
//     and strides per sequence, which a sequence of scattered pool blocks
//     is not, so the copy stays.
//
// The tile kernel is the f32 build of llama.cpp's template. llama.cpp defines
// FAST_FP16_AVAILABLE for sm_70 (common.cuh), and then the kernel holds Q and
// the K tile as half2, the softmax weights as half and accumulates V @ weights
// in half2; candle's path computes all of that in f32 on the same f16 q, k
// and v. Dropping the macro after common.cuh and before the headers that test
// it selects llama.cpp's branch for GPUs with slow f16 (arch 610), with
// `ggml_cuda_fattn_tile_get_config_nvidia_fp32`, for this PTX module only:
// K and V are still read as f16.
//
// Layouts:
//   q      [seqs, n_head, d] f32, contiguous
//   k, v   [seqs, n_kv, total_pad, d] f16 (made by the gather kernel), zero
//          rows from the sequence's length to total_pad, a multiple of 256
//   mask   [seqs, total_pad] f16, 0 or -inf
//   parts  [seqs, n_head, parallel_blocks, d] f32, meta (float2: max, sum)
//          [seqs, n_head, parallel_blocks]
//   out    [seqs, n_head, d] f32 (that is, [seqs, n_head * d])
//
// Limits the Rust launch checks (cuda.rs `Decode*`): d is 64, 128 or 256;
// n_head / n_kv a multiple of 8; block (32, 4, 1) for the tile kernel with
// head sizes 64 and 128, (32, 8, 1) with 256 (what its configuration says for
// 8 columns). Its shared memory is static, below the default limit of 48 KiB:
// 39936 bytes for head size 128, 42496 for 256.

#include "fattn/common.cuh"
#undef FAST_FP16_AVAILABLE
#include "fattn/fattn-tile.cuh"

// The parameter list of `flash_attn_tile`, as in fattn-tile.cuh.
#define AIE_FATTN_PARAMS                                                                           \
    const float2 *, const char *, const char *, const half *, const float *, const int *,         \
    const int *, float *, float2 *, const float, const float, const float, const float,           \
    const uint32_t, const float, const int32_t, const uint3, const int32_t, const int32_t,        \
    const int32_t, const int32_t, const int32_t, const int32_t, const int32_t,                    \
    const int32_t, const int32_t, const int32_t, const int32_t, const int64_t,                    \
    const int32_t, const int32_t, const int64_t, const int32_t, const int32_t,                    \
    const int32_t, const int32_t, const int64_t, const int64_t, const fattn_bias_indexed

#define AIE_FATTN_INSTANCE(D)                                                                      \
    template __global__ void flash_attn_tile<D, D, 1, 8, false, false, GGML_TYPE_F16,              \
                                             GGML_TYPE_F16, false>(AIE_FATTN_PARAMS);              \
    template __global__ void flash_attn_combine_results<D>(const float *, const float2 *, float *, \
                                                           const int)

AIE_FATTN_INSTANCE(64);
AIE_FATTN_INSTANCE(128);
AIE_FATTN_INSTANCE(256);

template __global__ void flash_attn_mask_to_KV_max<1>(const half2 *, int *, const int, const int64_t,
                                                      const int64_t);

// The configuration the Rust side assumes (cuda.rs: `decode_config`).
static_assert(ggml_cuda_fattn_tile_get_config_nvidia_fp32(64, 64, 8) ==
                  ((128 << 0) | (3 << 10) | (32 << 14) | (64 << 23)),
              "fattn fp32 tile config for head size 64 changed");
static_assert(ggml_cuda_fattn_tile_get_config_nvidia_fp32(128, 128, 8) ==
                  ((128 << 0) | (3 << 10) | (64 << 14) | (128 << 23)),
              "fattn fp32 tile config for head size 128 changed");
static_assert(ggml_cuda_fattn_tile_get_config_nvidia_fp32(256, 256, 8) ==
                  ((256 << 0) | (2 << 10) | (32 << 14) | (256 << 23)),
              "fattn fp32 tile config for head size 256 changed");

// ---- inputs -------------------------------------------------------------

// For sequence b = blockIdx.y and position p = blockIdx.x < total_pad:
//   visible = p < min(lens[b], max_len) && rows[b * max_len + p] < slots
//             && (window <= 0 || lens[b] - 1 - p < window)
//   mask[b * total_pad + p] = visible ? 0 : -inf
//   for g < n_kv, e < d:
//     k_out[((b * n_kv + g) * total_pad + p) * d + e]
//         = visible ? k[(row * n_kv + g) * d + e] : 0           (v likewise)
// Every element of the three outputs is written; the pool is read only at
// rows below `slots`.
extern "C" __global__ void aie_fattn_gather_f16(const half * k, const half * v,
                                                const unsigned * rows, const unsigned * lens,
                                                half * k_out, half * v_out, half * mask,
                                                const int n_kv, const int d, const int max_len,
                                                const int total_pad, const unsigned slots,
                                                const int window) {
    const int p = blockIdx.x;
    const int b = blockIdx.y;
    const int64_t len = min((int64_t) lens[b], (int64_t) max_len);
    const unsigned row = p < len ? rows[(int64_t) b * max_len + p] : 0;
    const bool visible = p < len && row < slots && (window <= 0 || len - 1 - p < window);
    if (threadIdx.x == 0) {
        mask[(int64_t) b * total_pad + p] = visible ? __float2half(0.0f) : __ushort_as_half((unsigned short) 0xFC00);
    }
    for (int i = threadIdx.x; i < n_kv * d; i += blockDim.x) {
        const int g = i / d;
        const int e = i % d;
        const int64_t src = ((int64_t) row * n_kv + g) * d + e;
        const int64_t dst = (((int64_t) b * n_kv + g) * total_pad + p) * d + e;
        k_out[dst] = visible ? k[src] : __float2half(0.0f);
        v_out[dst] = visible ? v[src] : __float2half(0.0f);
    }
}
