// QSA's choice of the positions one query attends to, as pool slots for the
// decode attention to gather. Ours (llama.cpp's top-k, top-k.cu, allocates
// with CUB at run time, which a CUDA graph cannot record).
//
// Of the complete = len / ratio blocks (len = min(lens[0], max_len)), the
// `slots` with the highest score are kept, the lower block winning a tie;
// scores compare as Rust's f32::total_cmp orders them. Then the unfinished
// block's positions follow. out_rows gets rows[p] for the kept positions in
// ascending order of p (the order in which a mask over all keys reads them),
// then zeros up to cap; out_len their number. If there would be none, the
// last position is kept.
//
// How: the threshold t, the slots-th highest score as an unsigned key, is
// found bit by bit (32 counts over the blocks); the blocks above t are kept,
// and of those equal to t the first slots - (number above). One block of
// 1024 threads, each with a contiguous chunk of the blocks, so that the
// chunks' counts give each kept block its place.
//
// Limits the Rust launch checks: one block of 1024 threads; n_blocks, ratio,
// slots, max_len > 0; cap >= slots * ratio + ratio - 1.

#include <stdint.h>

#define AIE_SELECT_THREADS 1024

// the order of f32::total_cmp, as unsigned
static __device__ __forceinline__ unsigned aie_order_key(float s) {
    int bits = __float_as_int(s);
    bits ^= (int) (((unsigned) (bits >> 31)) >> 1);
    return (unsigned) bits ^ 0x80000000u;
}

extern "C" __global__ void aie_block_select(const float * score,   // [n_blocks]
                                            const unsigned * rows, // [max_len]
                                            const unsigned * lens, // [1]
                                            unsigned * out_rows,   // [cap]
                                            unsigned * out_len,    // [1]
                                            const int n_blocks, const int ratio, const int slots,
                                            const int max_len, const int cap) {
    __shared__ unsigned warp_count[AIE_SELECT_THREADS / 32];
    __shared__ unsigned above[AIE_SELECT_THREADS];
    __shared__ unsigned equal[AIE_SELECT_THREADS];
    __shared__ unsigned total_above;

    const int tid = threadIdx.x;
    const int len = (int) min(lens[0], (unsigned) max_len);
    const int complete = min(len / ratio, n_blocks);
    const bool all = complete <= slots;

    const int chunk = (n_blocks + AIE_SELECT_THREADS - 1) / AIE_SELECT_THREADS;
    const int from = min(tid * chunk, complete);
    const int to = min(from + chunk, complete);

    unsigned t = 0;
    if (!all) {
        for (int bit = 31; bit >= 0; bit--) {
            const unsigned cand = t | (1u << bit);
            unsigned count = 0;
            for (int b = from; b < to; b++) {
                count += aie_order_key(score[b]) >= cand ? 1u : 0u;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                count += __shfl_xor_sync(0xffffffffu, count, off);
            }
            if (tid % 32 == 0) {
                warp_count[tid / 32] = count;
            }
            __syncthreads();
            unsigned total = 0;
#pragma unroll
            for (int w = 0; w < AIE_SELECT_THREADS / 32; w++) {
                total += warp_count[w];
            }
            __syncthreads();
            if (total >= (unsigned) slots) {
                t = cand;
            }
        }
    }

    unsigned n_above = 0;
    unsigned n_equal = 0;
    for (int b = from; b < to; b++) {
        const unsigned key = aie_order_key(score[b]);
        n_above += key > t ? 1u : 0u;
        n_equal += key == t ? 1u : 0u;
    }
    above[tid] = n_above;
    equal[tid] = n_equal;
    __syncthreads();
    // exclusive prefix sums over the chunks
    if (tid == 0) {
        unsigned a = 0;
        unsigned e = 0;
        for (int i = 0; i < AIE_SELECT_THREADS; i++) {
            const unsigned ai = above[i];
            const unsigned ei = equal[i];
            above[i] = a;
            equal[i] = e;
            a += ai;
            e += ei;
        }
        total_above = a;
    }
    __syncthreads();
    // how many of the blocks equal to t are kept
    const unsigned need = all ? 0u : (unsigned) slots - total_above;

    unsigned a = above[tid];
    unsigned e = equal[tid];
    for (int b = from; b < to; b++) {
        bool keep = true;
        unsigned at = (unsigned) b;
        if (!all) {
            const unsigned key = aie_order_key(score[b]);
            at = a + min(e, need);
            keep = key > t || (key == t && e < need);
            a += key > t ? 1u : 0u;
            e += key == t ? 1u : 0u;
        }
        if (keep) {
            for (int j = 0; j < ratio; j++) {
                const int64_t dst = (int64_t) at * ratio + j;
                if (dst < cap) {
                    out_rows[dst] = rows[(int64_t) b * ratio + j];
                }
            }
        }
    }

    // the unfinished block, then zeros
    const int64_t head = (int64_t) (all ? complete : slots) * ratio;
    const int64_t first_tail = (int64_t) complete * ratio;
    int64_t n = head + (len - first_tail);
    for (int64_t i = head + tid; i < cap; i += AIE_SELECT_THREADS) {
        out_rows[i] = i < n ? rows[first_tail + (i - head)] : 0u;
    }
    n = min(n, (int64_t) cap);
    if (n == 0 && len > 0) {
        if (tid == 0) {
            out_rows[0] = rows[len - 1];
        }
        n = 1;
    }
    if (tid == 0) {
        out_len[0] = (unsigned) n;
    }
}
