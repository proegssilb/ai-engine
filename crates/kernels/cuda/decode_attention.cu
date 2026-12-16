// Attention for decoding rows (one new query per sequence), reading the keys
// and values in place from the paged KV pool: no gather copy, no mask
// tensor, no separate softmax. Two launches ("flash decoding"):
//
//   1. split: block (seq b, kv head g, split s) takes positions
//      [s * CHUNK, (s + 1) * CHUNK) of sequence b. For each of the `group`
//      query heads that share kv head g it computes the scores of those
//      positions, their max m and sum l of exp(score - m), and the
//      unnormalised sum of exp(score - m) * v. The chunk's pool rows go to
//      shared memory first; then one warp per position for the scores (lane
//      i holds elements i, i + 32, ... of the head), and one thread per
//      element for the values, all the group's heads at once.
//   2. combine: block (seq b, query head h), one thread per element, merges
//      the splits: out = sum_s e^(m_s - M) acc_s / sum_s e^(m_s - M) l_s.
//
// Layouts:
//   q      [seqs, n_head, dim]           f32, contiguous
//   k, v   [slots, n_kv, dim]            f32 (the pool of one layer)
//   rows   [seqs, max_len]               u32, pool row of each position
//   lens   [seqs]                        u32, positions each sequence has
//   out    [seqs, n_head * dim]          f32 (query head h = g * group + j)
//   acc    [seqs, n_kv, splits, group, dim]  f32 (scratch)
//   ml     [seqs, n_kv, splits, group, 2]    f32 (scratch)
//
// Limits the host checks before launching: dim % 32 == 0 and dim <= 256;
// 1 <= group <= MAX_GROUP; n_head = n_kv * group; splits =
// ceil(max_len / CHUNK) >= 1; every count fits an int. Checked here: a
// length above max_len counts as max_len, and a position whose row is
// >= slots is skipped (as if masked), so no read leaves the buffers.
//
// The query is at position len - 1 and sees every earlier position, or with
// a sliding `window` > 0 only those with (len - 1) - p < window.

#include <stdint.h>
#include <math.h>

#define CHUNK 64
#define MAX_GROUP 16
#define MAX_PER_LANE 8 // dim / 32
#define THREADS 256
#define DEAD 0xffffffffu
#define FULL_MASK 0xffffffffu

extern "C" __global__ void aie_decode_attn_split(
    const float *__restrict__ q,
    const float *__restrict__ k,
    const float *__restrict__ v,
    const uint32_t *__restrict__ rows,
    const uint32_t *__restrict__ lens,
    float *__restrict__ acc,
    float *__restrict__ ml,
    const int n_kv,
    const int group,
    const int dim,
    const int max_len,
    const int splits,
    const unsigned int slots,
    const float scale,
    const int window)
{
    __shared__ float qs[MAX_GROUP * 256];
    __shared__ float sc[MAX_GROUP * CHUNK];
    __shared__ float mx[MAX_GROUP];
    __shared__ float sm[MAX_GROUP];
    // the chunk's pool rows, DEAD for a masked or out-of-range position
    __shared__ uint32_t rw[CHUNK];

    const int g = blockIdx.x % n_kv;
    const size_t b = blockIdx.x / n_kv;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int n_head = n_kv * group;

    int len = (int)lens[b];
    if (len > max_len) {
        len = max_len;
    }
    const int first = s * CHUNK;
    const int last = min(first + CHUNK, len); // exclusive

    // this group's queries, scaled, and the chunk's rows
    for (int i = tid; i < group * dim; i += THREADS) {
        const int j = i / dim;
        qs[i] = q[(b * n_head + (size_t)g * group + j) * dim + i % dim] * scale;
    }
    for (int c = tid; c < CHUNK; c += THREADS) {
        const int p = first + c;
        uint32_t row = DEAD;
        if (p < last && (window <= 0 || (len - 1) - p < window)) {
            row = rows[b * (size_t)max_len + p];
            if (row >= slots) {
                row = DEAD;
            }
        }
        rw[c] = row;
    }
    __syncthreads();

    // scores: one warp per position
    const int per_lane = dim / 32;
    for (int c = warp; c < CHUNK; c += THREADS / 32) {
        const uint32_t row = rw[c];
        if (row == DEAD) {
            // the same for the whole warp
            for (int j = lane; j < group; j += 32) {
                sc[j * CHUNK + c] = -INFINITY;
            }
            continue;
        }
        const float *kr = k + ((size_t)row * n_kv + g) * dim;
        float kv[MAX_PER_LANE];
#pragma unroll
        for (int e = 0; e < MAX_PER_LANE; e++) {
            kv[e] = e < per_lane ? kr[lane + 32 * e] : 0.0f;
        }
        for (int j = 0; j < group; j++) {
            float d = 0.0f;
#pragma unroll
            for (int e = 0; e < MAX_PER_LANE; e++) {
                if (e < per_lane) {
                    d += qs[j * dim + lane + 32 * e] * kv[e];
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                d += __shfl_xor_sync(FULL_MASK, d, o);
            }
            if (lane == 0) {
                sc[j * CHUNK + c] = d;
            }
        }
    }
    __syncthreads();

    // per head: max and sum over the chunk (one warp per head)
    for (int j = warp; j < group; j += THREADS / 32) {
        float m = -INFINITY;
        for (int c = lane; c < CHUNK; c += 32) {
            m = fmaxf(m, sc[j * CHUNK + c]);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(FULL_MASK, m, o));
        }
        float l = 0.0f;
        for (int c = lane; c < CHUNK; c += 32) {
            const float x = sc[j * CHUNK + c];
            const float e = m == -INFINITY ? 0.0f : expf(x - m);
            sc[j * CHUNK + c] = e;
            l += e;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            l += __shfl_xor_sync(FULL_MASK, l, o);
        }
        if (lane == 0) {
            mx[j] = m;
            sm[j] = l;
        }
    }
    __syncthreads();

    // values: one thread per element, all heads of the group at once (each
    // value is loaded once; the rows come from shared memory)
    const size_t part = ((b * n_kv + g) * (size_t)splits + s) * group;
    const int n = last > first ? last - first : 0;
    for (int e = tid; e < dim; e += THREADS) {
        float a[MAX_GROUP];
#pragma unroll
        for (int j = 0; j < MAX_GROUP; j++) {
            a[j] = 0.0f;
        }
        for (int c = 0; c < n; c++) {
            const uint32_t row = rw[c];
            if (row == DEAD) {
                continue;
            }
            const float x = v[((size_t)row * n_kv + g) * dim + e];
#pragma unroll
            for (int j = 0; j < MAX_GROUP; j++) {
                if (j < group) {
                    a[j] += sc[j * CHUNK + c] * x;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < MAX_GROUP; j++) {
            if (j < group) {
                acc[(part + j) * dim + e] = a[j];
            }
        }
    }
    for (int j = tid; j < group; j += THREADS) {
        ml[(part + j) * 2] = mx[j];
        ml[(part + j) * 2 + 1] = sm[j];
    }
}

extern "C" __global__ void aie_decode_attn_combine(
    const float *__restrict__ acc,
    const float *__restrict__ ml,
    float *__restrict__ out,
    const int n_kv,
    const int group,
    const int dim,
    const int splits)
{
    const int n_head = n_kv * group;
    const int h = blockIdx.x % n_head;
    const size_t b = blockIdx.x / n_head;
    const int g = h / group;
    const int j = h % group;
    const int e = threadIdx.x;
    if (e >= dim) {
        return;
    }
    float m = -INFINITY;
    for (int s = 0; s < splits; s++) {
        m = fmaxf(m, ml[((((b * n_kv + g) * (size_t)splits + s) * group) + j) * 2]);
    }
    float num = 0.0f;
    float den = 0.0f;
    if (m != -INFINITY) {
        for (int s = 0; s < splits; s++) {
            const size_t at = (((b * n_kv + g) * (size_t)splits + s) * group) + j;
            const float ms = ml[at * 2];
            if (ms == -INFINITY) {
                continue;
            }
            const float f = expf(ms - m);
            num += f * acc[at * dim + e];
            den += f * ml[at * 2 + 1];
        }
    }
    out[(b * n_head + h) * (size_t)dim + e] = den > 0.0f ? num / den : 0.0f;
}
