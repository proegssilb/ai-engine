// QSA's indexer scores of the pooled keys for one query:
//   score[b] = sum_h max(q_h . k_b, 0) * scale
// over the complete blocks b of a sequence. Ours; the math is that of the
// lightning indexer (ggml/src/ggml-cuda/lightning-indexer.cu of llama.cpp)
// with every head weighted `scale`. llama.cpp's kernel is fixed to keys of
// 128 values and takes them contiguous; ours takes any key length and finds
// block b's pooled key where the KV pool put it: the pooled row of the pool
// slot of the block's last position, divided by `stride`.
//
// lens[0] is the sequence's length and rows[p] the pool slot of position p,
// both device memory (so a recorded launch can be replayed). Blocks past
// lens[0] / ratio score 0.
//
// Block (32, 4): a warp a block of keys. Each lane sums its values in the
// same order for every block, so blocks with equal keys score equally, as do
// blocks no head scores above 0: those ties are exact here as in candle's
// ops. candle's matrix product sums in its own order, so two different keys
// whose scores are within f32 rounding of each other may rank differently.
//
// Limits the Rust launch checks: n_blocks, ratio, d, heads, stride > 0; a
// grid of ceil(n_blocks / 4) such blocks; n_blocks * ratio entries of rows.

#include <cuda_fp16.h>
#include <stdint.h>

extern "C" __global__ void aie_index_score(const float * q,       // [heads, d]
                                           const half * pooled,   // [pooled_rows, d]
                                           const unsigned * rows, // [n_blocks * ratio]
                                           const unsigned * lens, // [1]
                                           float * score,         // [n_blocks]
                                           const int heads, const int d, const int n_blocks,
                                           const int ratio, const unsigned stride,
                                           const unsigned pooled_rows, const float scale) {
    const int b = blockIdx.x * 4 + threadIdx.y;
    const int lane = threadIdx.x;
    // whole warps leave, so the shuffles below see all 32 lanes
    if (b >= n_blocks) {
        return;
    }
    const unsigned complete = lens[0] / (unsigned) ratio;
    float total = 0.0f;
    if ((unsigned) b < complete) {
        const unsigned row = rows[(int64_t) (b + 1) * ratio - 1] / stride;
        if (row < pooled_rows) {
            const half * k = pooled + (int64_t) row * d;
            for (int h = 0; h < heads; h++) {
                const float * qh = q + (int64_t) h * d;
                float s = 0.0f;
                for (int i = lane; i < d; i += 32) {
                    s = fmaf(qh[i], __half2float(k[i]), s);
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    s += __shfl_xor_sync(0xffffffffu, s, off);
                }
                total += s > 0.0f ? s : 0.0f;
            }
        }
    }
    if (lane == 0) {
        score[b] = total * scale;
    }
}
