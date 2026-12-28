//! A Q8_0 matrix product for CPUs with AVX2 and no VNNI.
//!
//! candle 0.11 has fast (repacked, many rows at once) Q8_0 kernels for CPUs
//! with AVX512-VNNI or AVX-VNNI only. With plain AVX2 it takes one dot product
//! per pair of rows, converting both f16 scales in every block, which embeds
//! text at under a third of llama.cpp's speed. [`matmul`] is our own duplicate
//! of the idea of llama.cpp's tinyBLAS (`gemm4xN` in `llamafile/sgemm.cpp`):
//! tiles of 4 activation rows by 2 weight rows, one accumulator register
//! per pair. Delete it once candle has such a product.
//!
//! The results are bit for bit those of candle's AVX2 path: activations are
//! quantized as its `BlockQ8_0::from_float`, and every pair of rows sees the
//! same operations in the same order as its `vec_dot_q8_0_q8_0`. Weights are
//! read where they are, so this takes no memory.
//!
//! `AIE_CANDLE_Q8=candle` turns it off.

use candle_core::quantized::QTensor;
use candle_core::{Result, Tensor};

/// `x * w^T` for a Q8_0 matrix `w`, `(n, k)`, and f32 rows `x`, `(.., k)`:
/// `(.., n)`, as `QMatMul::forward`. `None` for what is left to candle:
/// another dtype, device or layout, a shape it would reject, and CPUs without
/// AVX2 or with VNNI.
pub(crate) fn matmul(w: &QTensor, x: &Tensor) -> Result<Option<Tensor>> {
    #[cfg(target_arch = "x86_64")]
    if let Some(simd) = x86::gate() {
        return x86::matmul(simd, w, x);
    }
    let _ = (w, x);
    Ok(None)
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use candle_core::quantized::{GgmlDType, QTensor};
    use candle_core::{DType, Result, Storage, Tensor};
    use core::arch::x86_64::{__m256, __m256i};
    use pulp::x86::V3;
    use rayon::prelude::*;
    use std::borrow::Cow;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Mutex, PoisonError};

    /// Values in one Q8_0 block.
    const QK: usize = 32;
    /// One Q8_0 block of the weights: its f16 scale (little endian), then
    /// [`QK`] i8.
    type Block = [u8; 34];
    /// Some rows of `x`, and where their blocks and scales go.
    type Task<'a> = (&'a [f32], (&'a mut [[i8; QK]], &'a mut [f32]));
    /// Activation rows in a tile.
    const TILE_A: usize = 4;
    /// Weight rows in a tile.
    const TILE_W: usize = 2;
    /// Activation rows that are run against all of a task's weight rows before
    /// the next ones: their quantized values stay in the L2 cache.
    const ROWS: usize = 64;
    /// Products of fewer multiply-adds than this run on the calling thread.
    const INLINE: usize = 1 << 16;

    /// The CPU's AVX2, if this module is to be used: it is on, the CPU has
    /// AVX2 and FMA, and candle would not take a VNNI path of its own.
    pub(super) fn gate() -> Option<V3> {
        static ON: std::sync::OnceLock<Option<V3>> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            if std::env::var("AIE_CANDLE_Q8").is_ok_and(|v| v.trim() == "candle") {
                return None;
            }
            // candle's choice (`repack_x86::level`), its two test switches
            // included
            let set = |name| std::env::var(name).as_deref() == Ok("1");
            let vnni = !set("MISTRALRS_FORCE_AVX2")
                && (set("MISTRALRS_FORCE_AVXVNNI")
                    || std::arch::is_x86_feature_detected!("avxvnni")
                    || (std::arch::is_x86_feature_detected!("avx512f")
                        && std::arch::is_x86_feature_detected!("avx512vnni")));
            if vnni { None } else { V3::try_new() }
        })
    }

    /// [`super::matmul`] past the gate.
    pub(super) fn matmul(simd: V3, w: &QTensor, x: &Tensor) -> Result<Option<Tensor>> {
        if !w.device().is_cpu()
            || !x.device().is_cpu()
            || w.dtype() != GgmlDType::Q8_0
            || x.dtype() != DType::F32
            || !x.is_contiguous()
        {
            return Ok(None);
        }
        let Ok((n, k)) = w.shape().dims2() else {
            return Ok(None);
        };
        let mut dims = x.dims().to_vec();
        if dims.len() < 2 || dims.pop() != Some(k) || k == 0 || !k.is_multiple_of(QK) {
            return Ok(None);
        }
        let m: usize = dims.iter().product();
        if m == 0 || n == 0 {
            return Ok(None);
        }
        let Cow::Borrowed(data) = w.data()? else {
            return Ok(None);
        };
        let (weights, rest) = data.as_chunks::<34>();
        if !rest.is_empty() || weights.len() != n * (k / QK) {
            return Ok(None);
        }
        let out = {
            let (storage, layout) = x.storage_and_layout();
            let Storage::Cpu(cpu) = &*storage else {
                return Ok(None);
            };
            let start = layout.start_offset();
            let Some(x) = cpu.as_slice::<f32>()?.get(start..start + m * k) else {
                return Ok(None);
            };
            product(simd, weights, x, k)
        };
        dims.push(n);
        Ok(Some(Tensor::from_vec(out, dims, x.device())?))
    }

    /// The kernel: `(m, n)` from the `n * k / 32` blocks of the weights and
    /// the `m * k` values of `x`. `k` is a multiple of 32, `m` and `n` are not
    /// zero.
    fn product(simd: V3, weights: &[Block], x: &[f32], k: usize) -> Vec<f32> {
        let kb = k / QK;
        let (m, n) = (x.len() / k, weights.len() / kb);
        // on a worker of candle's pool everything runs here: waiting for a
        // pool inside its job could deadlock
        let threads = if m * n * k < INLINE || on_worker() {
            1
        } else {
            rayon::current_num_threads()
        };

        let mut blocks = vec![[0i8; QK]; m * kb];
        let mut scales = vec![0f32; m * kb];
        let quantize = |(x, (blocks, scales)): Task| {
            simd.vectorize(Quantize {
                simd,
                x,
                blocks,
                scales,
            });
        };
        if threads > 1 && m * k >= INLINE {
            // some rows per task: one row is too little work to hand out
            let rows = m.div_ceil(threads * 2);
            x.par_chunks(rows * k)
                .zip(
                    blocks
                        .par_chunks_mut(rows * kb)
                        .zip(scales.par_chunks_mut(rows * kb)),
                )
                .for_each(quantize);
        } else {
            quantize((x, (&mut blocks, &mut scales)));
        }

        // With rows enough for every thread a task takes a run of activation
        // rows, whose part of the `(m, n)` output is one slice.
        if threads == 1 || m >= threads * 4 * TILE_A {
            let mut out = vec![0f32; m * n];
            let task = |first: usize, out: &mut [f32]| {
                let rows = first * kb..(first + out.len() / n) * kb;
                simd.vectorize(Tiles {
                    simd,
                    weights,
                    blocks: &blocks[rows.clone()],
                    scales: &scales[rows],
                    kb,
                    out,
                    per_a: n,
                    per_w: 1,
                });
            };
            if threads > 1 {
                // more tasks than threads, for a thread that is slower
                let rows = m.div_ceil(threads * 4).next_multiple_of(TILE_A);
                on_pool(&mut out, rows * n, &|i, out| task(i * rows, out));
            } else {
                task(0, &mut out);
            }
            return out;
        }

        // With fewer it takes a run of weight rows. Its part is one slice of
        // the product by weight row, `(n, m)`, transposed afterwards.
        let mut by_weight = vec![0f32; n * m];
        let rows = n.div_ceil(threads * 4).next_multiple_of(TILE_W);
        on_pool(&mut by_weight, rows * m, &|i, out| {
            simd.vectorize(Tiles {
                simd,
                weights: &weights[i * rows * kb..][..out.len() / m * kb],
                blocks: &blocks,
                scales: &scales,
                kb,
                out,
                per_a: 1,
                per_w: m,
            });
        });
        if m == 1 {
            return by_weight;
        }

        let mut out = vec![0f32; m * n];
        // a few rows at a time, over a run of columns, so that the lines read
        // are used up before they leave the cache
        const BAND: usize = 16;
        const RUN: usize = 64;
        let transpose = |(band, out): (usize, &mut [f32])| {
            for first in (0..n).step_by(RUN) {
                for (i, row) in out.chunks_exact_mut(n).enumerate() {
                    let i = band * BAND + i;
                    for (j, v) in row.iter_mut().enumerate().skip(first).take(RUN) {
                        *v = by_weight[j * m + i];
                    }
                }
            }
        };
        if threads > 1 && m * n >= INLINE {
            out.par_chunks_mut(BAND * n).enumerate().for_each(transpose);
        } else {
            out.chunks_mut(BAND * n).enumerate().for_each(transpose);
        }
        out
    }

    /// Whether this thread is a worker of candle's barrier pool.
    fn on_worker() -> bool {
        std::thread::current()
            .name()
            .is_some_and(|n| n.starts_with("candle-bp-"))
    }

    /// `f(i, chunk)` for each `chunk` values of `out`, on candle's barrier
    /// pool, whose threads take the chunks one by one. Not to be called inside
    /// a job of that pool. (Short prompts run about 9% faster than on rayon's
    /// pool, long ones the same.)
    fn on_pool(out: &mut [f32], chunk: usize, f: &(dyn Fn(usize, &mut [f32]) + Sync)) {
        // each chunk is locked once, by the thread that took its number
        let chunks: Vec<Mutex<&mut [f32]>> = out.chunks_mut(chunk).map(Mutex::new).collect();
        let next = AtomicUsize::new(0);
        candle_core::utils::barrier_pool().execute(|_| {
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(chunk) = chunks.get(i) else { break };
                f(i, &mut chunk.lock().unwrap_or_else(PoisonError::into_inner));
            }
        });
    }

    /// Quantize rows of `x` to blocks and their scales, as candle's
    /// `BlockQ8_0::from_float` does: `d = amax / 127` of each block, each
    /// value times `1 / d` rounded half away from zero, and `d` kept at f16
    /// precision.
    struct Quantize<'a> {
        simd: V3,
        x: &'a [f32],
        blocks: &'a mut [[i8; QK]],
        scales: &'a mut [f32],
    }

    impl pulp::NullaryFnOnce for Quantize<'_> {
        type Output = ();

        #[inline(always)]
        fn call(self) {
            let V3 { avx, avx2, .. } = self.simd;
            let sign = avx._mm256_set1_ps(-0.0);
            // the largest f32 below one half: adding it (with the value's
            // sign) and truncating rounds half away from zero, which 0.5
            // itself would not for the value just below one half
            let half = avx._mm256_set1_ps(0.5f32.next_down());
            let low = avx._mm256_set1_ps(-128.0);
            let high = avx._mm256_set1_ps(127.0);
            let order = avx._mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
            let (values, _) = self.x.as_chunks::<8>();
            let (values, _) = values.as_chunks::<4>();
            for ((v, block), scale) in values.iter().zip(self.blocks).zip(self.scales) {
                let v: [__m256; 4] = pulp::cast(*v);
                let mut amax = avx._mm256_setzero_ps();
                for &v in &v {
                    // (value, so far): a NaN leaves the maximum as it was
                    amax = avx._mm256_max_ps(avx._mm256_andnot_ps(sign, v), amax);
                }
                let amax: [f32; 8] = pulp::cast(amax);
                let mut max = 0f32;
                for a in amax {
                    max = if a > max { a } else { max };
                }
                let d = max / 127.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                *scale = f16_to_f32(half::f16::from_f32(d).to_bits());
                let id = avx._mm256_set1_ps(id);
                let mut q = [avx._mm256_setzero_si256(); 4];
                for (q, &v) in q.iter_mut().zip(&v) {
                    let v = avx._mm256_mul_ps(v, id);
                    // as `as i8`: NaN is 0 and the rest saturates
                    let v = avx._mm256_and_ps(v, avx._mm256_cmp_ps::<0x07>(v, v));
                    let v = avx._mm256_min_ps(avx._mm256_max_ps(v, low), high);
                    let away = avx._mm256_or_ps(half, avx._mm256_and_ps(v, sign));
                    *q = avx._mm256_cvttps_epi32(avx._mm256_add_ps(v, away));
                }
                // the packs work within each half of a register: put the
                // groups of four back in order
                let bytes = avx2._mm256_packs_epi16(
                    avx2._mm256_packs_epi32(q[0], q[1]),
                    avx2._mm256_packs_epi32(q[2], q[3]),
                );
                *block = pulp::cast(avx2._mm256_permutevar8x32_epi32(bytes, order));
            }
        }
    }

    /// An f16 as f32, inline (a call per weight block would cost the tile its
    /// registers).
    #[inline(always)]
    pub(super) fn f16_to_f32(bits: u16) -> f32 {
        let sign = u32::from(bits & 0x8000) << 16;
        let rest = u32::from(bits & 0x7fff);
        let value = if rest >= 0x7c00 {
            // infinity and NaN
            f32::from_bits((rest << 13) | 0x7f80_0000)
        } else if rest >= 0x0400 {
            f32::from_bits((rest << 13) + (112 << 23))
        } else {
            // zero and subnormals: multiples of 2^-24
            rest as f32 * f32::from_bits(103 << 23)
        };
        f32::from_bits(value.to_bits() | sign)
    }

    /// The sum of the eight lanes, in candle's `hsum_float_8` order.
    #[inline(always)]
    fn hsum(simd: V3, x: __m256) -> f32 {
        let V3 { sse, sse3, avx, .. } = simd;
        let x = sse._mm_add_ps(
            avx._mm256_extractf128_ps::<1>(x),
            avx._mm256_castps256_ps128(x),
        );
        let x = sse._mm_add_ps(x, sse._mm_movehl_ps(x, x));
        let x = sse._mm_add_ss(x, sse3._mm_movehdup_ps(x));
        sse._mm_cvtss_f32(x)
    }

    /// The dot products of some weight rows with some activation rows. That of
    /// activation row `i` and weight row `j` goes to
    /// `out[i * per_a + j * per_w]`.
    struct Tiles<'a> {
        simd: V3,
        weights: &'a [Block],
        blocks: &'a [[i8; QK]],
        scales: &'a [f32],
        kb: usize,
        out: &'a mut [f32],
        per_a: usize,
        per_w: usize,
    }

    impl pulp::NullaryFnOnce for Tiles<'_> {
        type Output = ();

        #[inline(always)]
        fn call(mut self) {
            let kb = self.kb;
            let m = self.blocks.len() / kb;
            let n = self.weights.len() / kb;
            // the scales of one tile's weight rows as f32
            let mut scales = vec![0f32; TILE_W * kb];
            // the products of a tile's two scales, per pair and block
            let mut d = vec![0f32; TILE_A * TILE_W * kb];
            for first_a in (0..m).step_by(ROWS) {
                let end_a = m.min(first_a + ROWS);
                let mut j = 0;
                while j < n {
                    let w = (n - j).min(TILE_W);
                    let blocks = &self.weights[j * kb..(j + w) * kb];
                    for (d, block) in scales.iter_mut().zip(blocks) {
                        *d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                    }
                    let mut i = first_a;
                    while i < end_a {
                        let a = (end_a - i).min(TILE_A);
                        match (a, w) {
                            (4, 2) => self.tile::<4, 2>(i, j, &scales, &mut d),
                            (4, 1) => self.tile::<4, 1>(i, j, &scales, &mut d),
                            (3, 2) => self.tile::<3, 2>(i, j, &scales, &mut d),
                            (3, 1) => self.tile::<3, 1>(i, j, &scales, &mut d),
                            (2, 2) => self.tile::<2, 2>(i, j, &scales, &mut d),
                            (2, 1) => self.tile::<2, 1>(i, j, &scales, &mut d),
                            (1, 2) => self.tile::<1, 2>(i, j, &scales, &mut d),
                            _ => self.tile::<1, 1>(i, j, &scales, &mut d),
                        }
                        i += a;
                    }
                    j += w;
                }
            }
        }
    }

    impl Tiles<'_> {
        /// Activation rows `i..i + A` with weight rows `j..j + W`.
        #[inline(always)]
        fn tile<const A: usize, const W: usize>(
            &mut self,
            i: usize,
            j: usize,
            dw: &[f32],
            d: &mut [f32],
        ) {
            let V3 { avx, avx2, fma, .. } = self.simd;
            let kb = self.kb;
            let mut weights: [&[Block]; W] = [&[]; W];
            let mut wscales: [&[f32]; W] = [&[]; W];
            for w in 0..W {
                weights[w] = &self.weights[(j + w) * kb..][..kb];
                wscales[w] = &dw[w * kb..][..kb];
            }
            let mut blocks: [&[[i8; QK]]; A] = [&[]; A];
            let mut scales: [&[f32]; A] = [&[]; A];
            for a in 0..A {
                blocks[a] = &self.blocks[(i + a) * kb..][..kb];
                scales[a] = &self.scales[(i + a) * kb..][..kb];
            }
            // all of them first: here they are multiplied eight at a time, in
            // the loop below it would be one by one
            for a in 0..A {
                for w in 0..W {
                    let d = &mut d[(a * W + w) * kb..][..kb];
                    for ((d, &da), &dw) in d.iter_mut().zip(scales[a]).zip(wscales[w]) {
                        *d = dw * da;
                    }
                }
            }
            let mut products: [[&[f32]; W]; A] = [[&[]; W]; A];
            for a in 0..A {
                for w in 0..W {
                    products[a][w] = &d[(a * W + w) * kb..][..kb];
                }
            }
            let ones = avx._mm256_set1_epi16(1);
            let mut acc = [[avx._mm256_setzero_ps(); W]; A];
            for b in 0..kb {
                let mut qw = [avx._mm256_setzero_si256(); W];
                let mut abs = [avx._mm256_setzero_si256(); W];
                for w in 0..W {
                    let mut q = [0u8; QK];
                    q.copy_from_slice(&weights[w][b][2..]);
                    qw[w] = pulp::cast(q);
                    abs[w] = avx2._mm256_sign_epi8(qw[w], qw[w]);
                }
                for a in 0..A {
                    let qa: __m256i = pulp::cast(blocks[a][b]);
                    for w in 0..W {
                        // |w| (unsigned) times a with w's sign: the pairs of
                        // neighbours as i16, then as i32, then as f32
                        let pairs =
                            avx2._mm256_maddubs_epi16(abs[w], avx2._mm256_sign_epi8(qa, qw[w]));
                        let sums = avx._mm256_cvtepi32_ps(avx2._mm256_madd_epi16(pairs, ones));
                        let d = avx._mm256_set1_ps(products[a][w][b]);
                        acc[a][w] = fma._mm256_fmadd_ps(d, sums, acc[a][w]);
                    }
                }
            }
            for a in 0..A {
                for w in 0..W {
                    self.out[(i + a) * self.per_a + (j + w) * self.per_w] =
                        hsum(self.simd, acc[a][w]);
                }
            }
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    //! The kernel is called past its gate, so a CPU with VNNI tests it too.

    use super::{matmul, x86};
    use crate::ops;
    use candle_core::quantized::ggml_file::qtensor_from_ggml;
    use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
    use candle_core::{Device, Module, Tensor};
    use pulp::x86::V3;

    /// A fixed sequence of pseudorandom numbers.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// A value of either sign and of very different sizes.
        fn value(&mut self) -> f32 {
            let unit = (self.next() % 2_000_001) as f32 / 1_000_000.0 - 1.0;
            unit * [0.01, 1.0, 37.0][(self.next() % 3) as usize]
        }
    }

    /// `(m, k)` activations. The second row is all zero; the first block of
    /// the first has `amax = 127`, so `d = 1`, and values that round at
    /// exactly one half or just below it.
    fn activations(rng: &mut Rng, m: usize, k: usize) -> Vec<f32> {
        let mut x: Vec<f32> = (0..m * k).map(|_| rng.value()).collect();
        let below = 0.5f32.next_down();
        let halves = [
            127.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 126.5, -126.5, below, -below, -127.0, 0.0, -0.0,
        ];
        x[..halves.len()].copy_from_slice(&halves);
        x[halves.len()..32].fill(63.5);
        if m > 1 {
            x[k..2 * k].fill(0.0);
        }
        x
    }

    /// The blocks of `(n, k)` weights. The second row is all zero, the third
    /// all -128, and -128 is frequent in the others.
    fn weights(rng: &mut Rng, n: usize, k: usize) -> Vec<u8> {
        let mut data = Vec::new();
        for row in 0..n {
            for _ in 0..k / 32 {
                let scale = half::f16::from_f32((rng.next() % 1000) as f32 * 1e-5);
                data.extend(scale.to_le_bytes());
                data.extend((0..32).map(|_| match row {
                    1 => 0,
                    2 => 0x80,
                    _ if rng.next().is_multiple_of(8) => 0x80,
                    _ => rng.next() as u8,
                }));
            }
        }
        data
    }

    /// candle's `BlockQ8_0::from_float`, one block.
    fn quantize(x: &[f32]) -> (f32, Vec<i8>) {
        let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let q = x.iter().map(|&v| f32::round(v * id) as i8).collect();
        (half::f16::from_f32(d).to_f32(), q)
    }

    /// candle's `vec_dot_q8_0_q8_0` in scalar code: eight lanes of four
    /// products each, then `hsum_float_8`.
    fn dot(weights: &[u8], x: &[f32]) -> f32 {
        let mut acc = [0f32; 8];
        for (w, x) in weights
            .as_chunks::<34>()
            .0
            .iter()
            .zip(x.as_chunks::<32>().0)
        {
            let dw = half::f16::from_le_bytes([w[0], w[1]]).to_f32();
            let (da, a) = quantize(x);
            // |w| times a with w's sign, the two of a pair added with i16
            // saturation
            let pair = |i: usize| {
                let product = |i: usize| {
                    let w = w[2 + i] as i8;
                    let a = match w.signum() {
                        1 => a[i],
                        -1 => a[i].wrapping_neg(),
                        _ => 0,
                    };
                    i32::from(w.unsigned_abs()) * i32::from(a)
                };
                (product(i) + product(i + 1)).clamp(-32768, 32767)
            };
            for (lane, acc) in acc.iter_mut().enumerate() {
                let sum = pair(4 * lane) + pair(4 * lane + 2);
                *acc = (dw * da).mul_add(sum as f32, *acc);
            }
        }
        let four: [f32; 4] = std::array::from_fn(|i| acc[i + 4] + acc[i]);
        (four[0] + four[2]) + (four[1] + four[3])
    }

    fn tensor(data: &[u8], n: usize, k: usize) -> QTensor {
        qtensor_from_ggml(GgmlDType::Q8_0, data, vec![n, k], &Device::Cpu).unwrap()
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    /// The kernel on `(m, n, k)` against [`dot`].
    fn check(simd: V3, m: usize, n: usize, k: usize) {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (m * 1_000_000 + n * 1000 + k) as u64);
        let w = weights(&mut rng, n, k);
        let x = activations(&mut rng, m, k);
        let expected: Vec<f32> = x
            .chunks_exact(k)
            .flat_map(|x| w.chunks_exact(k / 32 * 34).map(move |w| dot(w, x)))
            .collect();
        let xt = Tensor::from_slice(&x, (m, k), &Device::Cpu).unwrap();
        let got = x86::matmul(simd, &tensor(&w, n, k), &xt).unwrap().unwrap();
        assert_eq!(got.dims(), [m, n]);
        let got = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(bits(&got), bits(&expected), "m {m}, n {n}, k {k}");
    }

    #[test]
    fn every_shape_of_tile_matches_the_scalar_reference() {
        let Some(simd) = V3::try_new() else { return };
        for m in [1, 3, 4, 5, 9] {
            for n in [1, 2, 3, 7, 16] {
                for k in [32, 64, 256] {
                    check(simd, m, n, k);
                }
            }
        }
    }

    /// Sizes that are shared out over threads: by activation rows, and by
    /// weight rows with the transpose (few rows, and one).
    #[test]
    fn threaded_products_match_the_scalar_reference() {
        let Some(simd) = V3::try_new() else { return };
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                for (m, n, k) in [(131, 67, 256), (19, 205, 512), (1, 301, 512)] {
                    check(simd, m, n, k);
                }
            });
        }
    }

    /// The activations' quantization, seen through weights that pick one
    /// value each: a scale of 1 and a single weight of 1 give `d * q`.
    #[test]
    fn quantization_rounds_as_candle() {
        let Some(simd) = V3::try_new() else { return };
        let k = 32 * 64;
        let mut rng = Rng(7);
        let mut x = activations(&mut rng, 1, k);
        // blocks with `d = 1` full of values next to each half
        let blocks = x.as_chunks_mut::<32>().0;
        for (b, block) in blocks.iter_mut().enumerate().skip(1).take(8) {
            block[0] = 127.0;
            for (i, v) in block.iter_mut().enumerate().skip(1) {
                let half = (b * 31 + i) as f32 % 126.0 + 0.5;
                let half = if i % 2 == 0 { -half } else { half };
                *v = [half.next_down(), half, half.next_up()][i % 3];
            }
        }
        // values that are not finite, and a scale too small for `1 / d`
        x[9 * 32] = f32::NAN;
        x[10 * 32] = f32::INFINITY;
        x[11 * 32..12 * 32].fill(1e-45);
        x[12 * 32..13 * 32].fill(1e-39);
        let n = k;
        let mut w = Vec::new();
        for row in 0..n {
            for block in 0..k / 32 {
                w.extend(half::f16::ONE.to_le_bytes());
                w.extend((0..32).map(|i| u8::from(block * 32 + i == row)));
            }
        }
        let expected: Vec<f32> = w.chunks_exact(k / 32 * 34).map(|w| dot(w, &x)).collect();
        let xt = Tensor::from_slice(&x, (1, k), &Device::Cpu).unwrap();
        let got = x86::matmul(simd, &tensor(&w, n, k), &xt).unwrap().unwrap();
        let got = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(bits(&got), bits(&expected));
    }

    #[test]
    fn leading_dimensions_are_kept() {
        let Some(simd) = V3::try_new() else { return };
        let mut rng = Rng(11);
        let w = tensor(&weights(&mut rng, 5, 64), 5, 64);
        let x = Tensor::from_vec(activations(&mut rng, 6, 64), (6, 64), &Device::Cpu).unwrap();
        let flat = x86::matmul(simd, &w, &x).unwrap().unwrap();
        let deep = x.reshape((1, 2, 3, 64)).unwrap();
        let deep = x86::matmul(simd, &w, &deep).unwrap().unwrap();
        assert_eq!(deep.dims(), [1, 2, 3, 5]);
        let values = |t: Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(bits(&values(deep)), bits(&values(flat)));
    }

    #[test]
    fn what_it_does_not_take_is_left_to_candle() {
        let Some(simd) = V3::try_new() else { return };
        let cpu = &Device::Cpu;
        let mut rng = Rng(13);
        let w = tensor(&weights(&mut rng, 4, 64), 4, 64);
        let none = |w: &QTensor, x: &Tensor| x86::matmul(simd, w, x).unwrap().is_none();
        let x = Tensor::zeros((3, 64), candle_core::DType::F32, cpu).unwrap();
        assert!(!none(&w, &x));
        assert!(none(&w, &x.to_dtype(candle_core::DType::F16).unwrap()));
        let q4 = QTensor::quantize(
            &Tensor::zeros((4, 64), candle_core::DType::F32, cpu).unwrap(),
            GgmlDType::Q4_0,
        )
        .unwrap();
        assert!(none(&q4, &x));
        let transposed = Tensor::zeros((64, 3), candle_core::DType::F32, cpu)
            .unwrap()
            .t()
            .unwrap();
        assert!(none(&w, &transposed));
        assert!(none(&w, &x.get(0).unwrap()));
        // a `k` that does not fit: candle's own error, through `matvec`
        let short = Tensor::zeros((3, 32), candle_core::DType::F32, cpu).unwrap();
        assert!(none(&w, &short));
        assert!(matmul(&w, &short).unwrap().is_none());
        let w = QMatMul::QTensor(std::sync::Arc::new(w));
        let error = ops::matvec(&w, &short, false).unwrap_err().to_string();
        assert!(error.contains("incompatible"), "{error}");
    }

    /// With the gate open (no VNNI, or `MISTRALRS_FORCE_AVX2=1`) candle's
    /// product is its AVX2 one, which ours must equal.
    #[test]
    fn equals_candles_avx2_product() {
        if x86::gate().is_none() {
            return;
        }
        let mut rng = Rng(17);
        for (m, n, k) in [(1, 19, 128), (27, 130, 512), (150, 37, 1024)] {
            let w = tensor(&weights(&mut rng, n, k), n, k);
            let x = Tensor::from_vec(activations(&mut rng, m, k), (m, k), &Device::Cpu).unwrap();
            let ours = matmul(&w, &x).unwrap().unwrap();
            let theirs = QMatMul::QTensor(std::sync::Arc::new(w))
                .forward(&x)
                .unwrap();
            let values = |t: Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            assert_eq!(bits(&values(ours)), bits(&values(theirs)), "{m} {n} {k}");
        }
    }

    #[test]
    fn scales_convert_as_the_half_crate_does() {
        for b in 0..=u16::MAX {
            let ours = x86::f16_to_f32(b);
            let theirs = half::f16::from_bits(b).to_f32();
            assert!(
                ours.to_bits() == theirs.to_bits() || (ours.is_nan() && theirs.is_nan()),
                "{b:04x}: {ours} {theirs}"
            );
        }
    }
}
