// Decode attention's tile kernel with f32 arithmetic: the same llama.cpp
// `flash_attn_tile` (fattn-tile.cuh, unchanged, see fattn/NOTICE) as in
// decode_attention.cu, compiled on its `!FAST_FP16_AVAILABLE` branch.
//
// llama.cpp defines FAST_FP16_AVAILABLE for sm_70 (common.cuh), and then the
// tile kernel holds Q and the K tile as half2 (rounding scale * q to f16
// again), the softmax weights as half, and accumulates V @ weights (VKQ) in
// half2. candle's path computes all of that in f32 on the same f16 q, k and
// v, and the owned path has to agree with it. The other branch is what
// llama.cpp builds for GPUs with slow f16 (arch 610): K and V are still read
// as f16, everything else is f32, and the configuration is
// `ggml_cuda_fattn_tile_get_config_nvidia_fp32`. Dropping the macro here,
// after common.cuh and before the headers that test it, selects that branch
// for this PTX module only; decode_attention.cu keeps the f16 one.
//
// Only the tile kernel differs; the gather, KV max and combine kernels are
// those of decode_attention.cu. Shapes and limits are as described there,
// except the block: (32, 4, 1) for head sizes 64 and 128, (32, 8, 1) for 256.
// The shared memory is static: for head size 256 it is Q 8 x 256, K / V
// 32 x (256 + 4) and weights 8 x 32 floats, 42496 bytes, under the default
// limit of 48 KiB; for 128, 39936 bytes.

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
                                             GGML_TYPE_F16, false>(AIE_FATTN_PARAMS)

AIE_FATTN_INSTANCE(64);
AIE_FATTN_INSTANCE(128);
AIE_FATTN_INSTANCE(256);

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
