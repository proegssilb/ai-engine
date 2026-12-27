//! Attention for decoding rows, from a paged KV pool, on llama.cpp's flash
//! attention.

use candle_core::{Result, Tensor};

/// Attention of one new query per sequence over that sequence's cached keys
/// and values, read from a paged pool, on llama.cpp's flash attention
/// (`flash_attn_tile` and `flash_attn_combine_results`, what llama.cpp
/// itself picks on Volta for one query token). A kernel gathers each
/// sequence's rows of the pool into padded buffers first (the engine's cache
/// holds F16 values on a GPU, so that is a copy). The arithmetic is f32
/// (llama.cpp's fp32 build of the kernel).
///
/// - `q`: `[seqs, n_head, dim]` F32, the new rows' queries (already rotated).
/// - `k`, `v`: `[slots, n_kv, dim]` F16, one layer's pool (the cache's
///   storage type on a GPU), contiguous.
/// - `rows`: `[seqs * max_len]` U32, the pool row of each position of each
///   sequence, padded to `max_len` (the padding is not read).
/// - `lens`: `[seqs]` U32, how many positions each sequence has, the new one
///   included (it is the query's position + 1).
/// - `scale` multiplies the scores; `window` hides positions `window` or
///   more before the query (sliding-window layers).
///
/// Returns `[seqs, n_head * dim]`, query head `h` using kv head
/// `h / (n_head / n_kv)`. `Ok(None)` when the kernels are off, the crate
/// was built without `cuda`, or the inputs are not ones the kernel takes
/// (see [`decode_attention_supported`]); the caller then gathers and attends
/// another way.
#[allow(clippy::too_many_arguments)]
pub fn decode_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    rows: &Tensor,
    lens: &Tensor,
    max_len: usize,
    scale: f32,
    window: Option<usize>,
) -> Result<Option<Tensor>> {
    #[cfg(feature = "cuda")]
    if crate::enabled() {
        let args: &[&dyn crate::probe::Capture] =
            &[&q, &k, &v, &rows, &lens, &max_len, &scale, &window];
        return crate::probe::run("decode_attention", args, || {
            if !supported(q, k, v, rows, lens, max_len) {
                return Ok(None);
            }
            crate::cuda::decode_attention(q, k, v, rows, lens, max_len, scale, window).map(Some)
        });
    }
    let _ = (q, k, v, rows, lens, max_len, scale, window);
    Ok(None)
}

/// Whether [`decode_attention`] takes a model of this shape on this device
/// (kernels on, a Volta GPU, `dim` 64 or 128, a multiple of 8 query heads
/// per kv head).
pub fn decode_attention_supported(
    device: &candle_core::Device,
    n_head: usize,
    n_kv: usize,
    dim: usize,
) -> bool {
    #[cfg(feature = "cuda")]
    if crate::enabled() {
        return crate::cuda::fattn_device_ok(device)
            && crate::cuda::fattn_supported(n_head, n_kv, dim);
    }
    let _ = (device, n_head, n_kv, dim);
    false
}

/// Whether [`decode_attention`] takes heads of this shape on this device:
/// wider than [`decode_attention_supported`], which is also about the prefill
/// kernels (those have no head size 256, the decode kernels do).
pub fn decode_attention_takes(
    device: &candle_core::Device,
    n_head: usize,
    n_kv: usize,
    dim: usize,
) -> bool {
    #[cfg(feature = "cuda")]
    if crate::enabled() {
        return crate::cuda::fattn_device_ok(device)
            && crate::cuda::decode_fattn_supported(n_head, n_kv, dim);
    }
    let _ = (device, n_head, n_kv, dim);
    false
}

/// Whether [`prefill_attention`] takes heads of this shape: `dim` 64 or 128,
/// a multiple of 8 query heads per kv head. The shape half of the choice;
/// the other half is [`flash_attention_device`]. Needs no GPU, so that memory
/// can be predicted by the same rule the launch follows.
pub fn prefill_attention_shape(n_head: usize, n_kv: usize, dim: usize) -> bool {
    n_kv > 0 && n_head.is_multiple_of(8 * n_kv) && matches!(dim, 64 | 128)
}

/// Whether the flash-attention kernels run on this device: the crate built
/// with `cuda`, the kernels on, and a Volta GPU.
pub fn flash_attention_device(device: &candle_core::Device) -> bool {
    #[cfg(feature = "cuda")]
    if crate::enabled() {
        return crate::cuda::fattn_device_ok(device);
    }
    let _ = device;
    false
}

/// Attention of `n` queries over a causal prefix, on llama.cpp's
/// tensor-core flash attention (prefill; the keys and values are made
/// contiguous by the caller's gather, then converted to F16 for the kernel).
///
/// - `q`: `(1, n_head, n, dim)` F32 (any strides, last one 1), the queries,
///   already rotated.
/// - `k`, `v`: `(1, n_kv, total, dim)` F32, contiguous, the sequence's keys
///   and values from position 0 up to and including the new ones, so the
///   queries sit at positions `total - n ..`. (Keys and values are
///   rounded to F16 for the kernel; the engine's cache already holds F16
///   values.)
/// - `scale` multiplies the scores; `window` hides keys `window` or more
///   before the query (sliding-window layers).
///
/// Returns `(n, n_head * dim)`, as [`decode_attention`] does for rows.
/// `Ok(None)` when the kernels are off, the crate was built without `cuda`,
/// or the inputs are not ones the kernel takes (`dim` 64 or 128, a multiple
/// of 8 query heads per kv head, `n >= 1`); the caller attends another way.
pub fn prefill_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    window: Option<usize>,
) -> Result<Option<Tensor>> {
    #[cfg(feature = "cuda")]
    if crate::enabled() && prefill_supported(q, k, v) {
        return crate::cuda::prefill_attention(q, k, v, scale, window).map(Some);
    }
    let _ = (q, k, v, scale, window);
    Ok(None)
}

#[cfg(feature = "cuda")]
fn prefill_supported(q: &Tensor, k: &Tensor, v: &Tensor) -> bool {
    use candle_core::DType;
    let (Ok((1, n_head, n, dim)), Ok((1, n_kv, total, dk))) = (q.dims4(), k.dims4()) else {
        return false;
    };
    n > 0
        && total >= n
        && dk == dim
        && crate::cuda::fattn_supported(n_head, n_kv, dim)
        && v.dims4().ok() == Some((1, n_kv, total, dim))
        && [q, k, v].iter().all(|t| t.dtype() == DType::F32)
        && k.is_contiguous()
        && v.is_contiguous()
        && q.stride()[3] == 1
        && q.stride()[1].is_multiple_of(2)
        && q.stride()[2].is_multiple_of(2)
        && [k, v].iter().all(|t| t.device().same_device(q.device()))
        && q.device().is_cuda()
        && crate::cuda::fattn_device_ok(q.device())
}

#[cfg(feature = "cuda")]
fn supported(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    rows: &Tensor,
    lens: &Tensor,
    max_len: usize,
) -> bool {
    use candle_core::DType;
    let (Ok((seqs, n_head, dim)), Ok((slots, n_kv, dk))) = (q.dims3(), k.dims3()) else {
        return false;
    };
    crate::cuda::decode_fattn_supported(n_head, n_kv, dim)
        && crate::cuda::fattn_device_ok(q.device())
        && dk == dim
        && v.dims3().ok() == Some((slots, n_kv, dim))
        && max_len > 0
        && rows.dims1().ok() == Some(seqs * max_len)
        && lens.dims1().ok() == Some(seqs)
        && q.dtype() == DType::F32
        && [k, v].iter().all(|t| t.dtype() == DType::F16)
        && [rows, lens].iter().all(|t| t.dtype() == DType::U32)
        && k.is_contiguous()
        && v.is_contiguous()
        && [k, v, rows, lens]
            .iter()
            .all(|t| t.device().same_device(q.device()))
        && q.device().is_cuda()
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use candle_core::Device;

    fn values(n: usize, salt: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 2_654_435_761 + salt * 7919) % 2001) as f32 / 1000.0) - 1.0)
            .collect()
    }

    /// Plain Rust, from the same inputs.
    #[allow(clippy::too_many_arguments)]
    fn naive(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        rows: &[u32],
        lens: &[u32],
        (n_head, n_kv, dim, max_len): (usize, usize, usize, usize),
        scale: f32,
        window: Option<usize>,
    ) -> Vec<f32> {
        let group = n_head / n_kv;
        let mut out = vec![0.0; lens.len() * n_head * dim];
        for (b, &len) in lens.iter().enumerate() {
            let len = len as usize;
            for h in 0..n_head {
                let g = h / group;
                let qh = &q[(b * n_head + h) * dim..][..dim];
                let live: Vec<usize> = (0..len)
                    .filter(|p| window.is_none_or(|w| len - 1 - p < w))
                    .collect();
                let scores: Vec<f32> = live
                    .iter()
                    .map(|&p| {
                        let r = rows[b * max_len + p] as usize;
                        let kr = &k[(r * n_kv + g) * dim..][..dim];
                        qh.iter().zip(kr).map(|(a, b)| a * b).sum::<f32>() * scale
                    })
                    .collect();
                let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
                let sum: f32 = e.iter().sum();
                for (&p, w) in live.iter().zip(&e) {
                    let r = rows[b * max_len + p] as usize;
                    let vr = &v[(r * n_kv + g) * dim..][..dim];
                    for (o, x) in out[(b * n_head + h) * dim..][..dim].iter_mut().zip(vr) {
                        *o += w / sum * x;
                    }
                }
            }
        }
        out
    }

    #[test]
    fn the_kernel_matches_plain_rust() {
        let _gpu = crate::gpu_test_lock();
        let Ok(gpu) = Device::new_cuda(0) else {
            eprintln!("no CUDA device: skipped");
            return;
        };
        if !crate::cuda::fattn_device_ok(&gpu) {
            eprintln!("not a Volta device: skipped");
            return;
        }
        // (lens, n_head, n_kv, dim, window)
        for (lens, n_head, n_kv, dim, window) in [
            (vec![1u32], 32, 4, 128, None),
            (vec![63], 32, 4, 128, None),
            (vec![570], 32, 4, 128, None),
            (vec![4140], 32, 4, 128, None),
            // several sequences of different lengths in one launch
            (vec![7, 300, 570, 1, 4140, 256, 257], 32, 4, 128, None),
            (vec![65, 64, 129], 16, 2, 64, None),
            (vec![500, 3], 16, 2, 128, Some(100)),
            (vec![1000], 8, 1, 64, Some(64)),
            (vec![300, 17], 64, 4, 128, None),
        ] {
            let seqs = lens.len();
            let max_len = *lens.iter().max().unwrap() as usize;
            let slots = seqs * max_len + 5;
            // scatter the positions over the pool, out of order
            let rows: Vec<u32> = (0..seqs * max_len)
                .map(|i| ((i * 7 + 3) % slots) as u32)
                .collect();
            let q = f16_values(seqs * n_head * dim, 1);
            let k = f16_values(slots * n_kv * dim, 2);
            let v = f16_values(slots * n_kv * dim, 3);
            let scale = 1.0 / (dim as f32).sqrt();
            let t = |x: &[f32], s: (usize, usize, usize)| Tensor::from_slice(x, s, &gpu).unwrap();
            let want = naive(
                &q,
                &k,
                &v,
                &rows,
                &lens,
                (n_head, n_kv, dim, max_len),
                scale,
                window,
            );
            let got = crate::cuda::decode_attention(
                &t(&q, (seqs, n_head, dim)),
                &t(&k, (slots, n_kv, dim))
                    .to_dtype(candle_core::DType::F16)
                    .unwrap(),
                &t(&v, (slots, n_kv, dim))
                    .to_dtype(candle_core::DType::F16)
                    .unwrap(),
                &Tensor::from_slice(&rows, seqs * max_len, &gpu).unwrap(),
                &Tensor::from_slice(&lens, seqs, &gpu).unwrap(),
                max_len,
                scale,
                window,
            )
            .unwrap();
            assert_eq!(got.dims(), &[seqs, n_head * dim]);
            let got: Vec<f32> = got.flatten_all().unwrap().to_vec1().unwrap();
            let err = got
                .iter()
                .zip(&want)
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(
                err < 5e-3,
                "lens {lens:?} heads {n_head}/{n_kv} dim {dim}: error {err}"
            );
        }
    }

    /// The decode kernel against f32 attention on the same
    /// F16-valued q, k and v (summed in f64 here, so that the reference's own
    /// rounding does not count), at the head sizes of Qwen3 and of Qwen4's
    /// QSA, over one to 2048 keys. The values are all positive, so that an
    /// output is not a near cancellation and its relative error means
    /// something.
    #[test]
    fn the_f32_decode_kernel_matches_an_f32_reference() {
        let _gpu = crate::gpu_test_lock();
        let Ok(gpu) = Device::new_cuda(0) else {
            eprintln!("no CUDA device: skipped");
            return;
        };
        if !crate::cuda::fattn_device_ok(&gpu) {
            eprintln!("not a Volta device: skipped");
            return;
        }
        let (n_head, n_kv) = (16usize, 2usize);
        for dim in [128usize, 256] {
            for len in [
                1usize, 2, 31, 32, 33, 63, 64, 65, 255, 256, 257, 570, 1024, 2047, 2048,
            ] {
                let q = f16_values(n_head * dim, 1);
                let k = f16_values(len * n_kv * dim, 2);
                // in [1, 3], still on the F16 grid after the round trip
                let v: Vec<f32> = f16_values(len * n_kv * dim, 3)
                    .iter()
                    .map(|x| half::f16::from_f32(x + 2.0).to_f32())
                    .collect();
                // wider scores than 1 / sqrt(dim) gives, so that the softmax
                // weights differ
                let scale = 4.0 / (dim as f32).sqrt();
                let rows: Vec<u32> = (0..len as u32).collect();
                let pool = |x: &[f32]| {
                    Tensor::from_slice(x, (len, n_kv, dim), &gpu)
                        .and_then(|t| t.to_dtype(candle_core::DType::F16))
                        .unwrap()
                };
                let got: Vec<f32> = crate::cuda::decode_attention(
                    &Tensor::from_slice(&q, (1, n_head, dim), &gpu).unwrap(),
                    &pool(&k),
                    &pool(&v),
                    &Tensor::from_slice(&rows, len, &gpu).unwrap(),
                    &Tensor::from_slice(&[len as u32], 1, &gpu).unwrap(),
                    len,
                    scale,
                    None,
                )
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap();
                for (h, (qh, got)) in q.chunks(dim).zip(got.chunks(dim)).enumerate() {
                    let g = h / (n_head / n_kv);
                    let scores: Vec<f64> = (0..len)
                        .map(|p| {
                            let kr = &k[(p * n_kv + g) * dim..][..dim];
                            qh.iter()
                                .zip(kr)
                                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                                .sum::<f64>()
                                * f64::from(scale)
                        })
                        .collect();
                    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                    let total: f64 = weights.iter().sum();
                    let mut want = vec![0.0f64; dim];
                    for (p, w) in weights.iter().enumerate() {
                        let vr = &v[(p * n_kv + g) * dim..][..dim];
                        for (o, x) in want.iter_mut().zip(vr) {
                            *o += w / total * f64::from(*x);
                        }
                    }
                    let norm = want.iter().fold(0.0f64, |m, x| m.max(x.abs()));
                    let err = got
                        .iter()
                        .zip(&want)
                        .fold(0.0f64, |m, (a, b)| m.max((f64::from(*a) - b).abs()));
                    assert!(
                        err <= 1e-5 * norm,
                        "dim {dim}, {len} keys, head {h}: relative error {}",
                        err / norm
                    );
                }
            }
        }
    }

    #[test]
    fn the_decode_kernel_declines_what_it_does_not_take() {
        let _gpu = crate::gpu_test_lock();
        let Ok(gpu) = Device::new_cuda(0) else {
            return;
        };
        let z = |s: (usize, usize, usize)| Tensor::zeros(s, candle_core::DType::F32, &gpu).unwrap();
        let z16 =
            |s: (usize, usize, usize)| Tensor::zeros(s, candle_core::DType::F16, &gpu).unwrap();
        let rows = Tensor::from_slice(&[0u32], 1, &gpu).unwrap();
        // 4 query heads per kv head, and a head size of 96
        for (n_head, n_kv, dim) in [(8, 2, 128), (8, 1, 96)] {
            assert!(
                decode_attention(
                    &z((1, n_head, dim)),
                    &z16((4, n_kv, dim)),
                    &z16((4, n_kv, dim)),
                    &rows,
                    &rows,
                    1,
                    1.0,
                    None
                )
                .unwrap()
                .is_none()
            );
        }
    }

    /// `prefill_attention`'s reference in plain Rust: `q` is `(n_head, n,
    /// dim)`, `k` and `v` `(n_kv, total, dim)`; result `(n, n_head * dim)`.
    #[allow(clippy::too_many_arguments)]
    fn naive_prefill(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        (n_head, n_kv, n, total, dim): (usize, usize, usize, usize, usize),
        scale: f32,
        window: Option<usize>,
    ) -> Vec<f32> {
        let group = n_head / n_kv;
        let mut out = vec![0.0; n * n_head * dim];
        for i in 0..n {
            let pos = total - n + i;
            for h in 0..n_head {
                let g = h / group;
                let qh = &q[(h * n + i) * dim..][..dim];
                let live: Vec<usize> = (0..=pos)
                    .filter(|p| window.is_none_or(|w| pos - p < w))
                    .collect();
                let scores: Vec<f32> = live
                    .iter()
                    .map(|&p| {
                        let kr = &k[(g * total + p) * dim..][..dim];
                        qh.iter().zip(kr).map(|(a, b)| a * b).sum::<f32>() * scale
                    })
                    .collect();
                let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
                let sum: f32 = e.iter().sum();
                for (&p, w) in live.iter().zip(&e) {
                    let vr = &v[(g * total + p) * dim..][..dim];
                    for (o, x) in out[(i * n_head + h) * dim..][..dim].iter_mut().zip(vr) {
                        *o += w / sum * x;
                    }
                }
            }
        }
        out
    }

    /// Values on the F16 grid, as the engine's cache holds them (the kernel
    /// converts keys and values to F16).
    fn f16_values(n: usize, salt: usize) -> Vec<f32> {
        use candle_core::DType;
        Tensor::from_vec(values(n, salt), n, &Device::Cpu)
            .and_then(|t| t.to_dtype(DType::F16)?.to_dtype(DType::F32)?.to_vec1())
            .unwrap()
    }

    #[test]
    fn the_prefill_kernel_matches_plain_rust() {
        let _gpu = crate::gpu_test_lock();
        let Ok(gpu) = Device::new_cuda(0) else {
            eprintln!("no CUDA device: skipped");
            return;
        };
        if !crate::cuda::fattn_device_ok(&gpu) {
            eprintln!("not a Volta device: skipped");
            return;
        }
        // (n new tokens, total with the cache, n_head, n_kv, dim, window)
        for (n, total, n_head, n_kv, dim, window) in [
            (33, 33, 32, 4, 128, None),
            (64, 64, 32, 4, 128, None),
            (512, 512, 32, 4, 128, None),
            (100, 700, 32, 4, 128, None),
            (37, 1100, 16, 2, 128, None),
            (512, 1536, 32, 4, 128, Some(300)),
            (45, 45, 16, 2, 64, None),
            (130, 400, 8, 1, 64, Some(64)),
            (5, 261, 8, 1, 128, None),
        ] {
            let q = f16_values(n_head * n * dim, 1);
            let k = f16_values(n_kv * total * dim, 2);
            let v = f16_values(n_kv * total * dim, 3);
            let scale = 1.0 / (dim as f32).sqrt();
            let t = |x: &[f32], s: (usize, usize, usize, usize)| {
                Tensor::from_slice(x, s, &gpu).unwrap()
            };
            let got = prefill_attention(
                &t(&q, (1, n_head, n, dim)),
                &t(&k, (1, n_kv, total, dim)),
                &t(&v, (1, n_kv, total, dim)),
                scale,
                window,
            )
            .unwrap()
            .expect("the kernel takes these");
            assert_eq!(got.dims(), &[n, n_head * dim]);
            let got: Vec<f32> = got.flatten_all().unwrap().to_vec1().unwrap();
            let want = naive_prefill(&q, &k, &v, (n_head, n_kv, n, total, dim), scale, window);
            let err = got
                .iter()
                .zip(&want)
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(
                err < 5e-3,
                "{n} of {total} tokens, heads {n_head}/{n_kv}, dim {dim}, window {window:?}: error {err}"
            );
        }
    }

    #[test]
    fn the_prefill_kernel_reads_a_strided_query() {
        let _gpu = crate::gpu_test_lock();
        let Ok(gpu) = Device::new_cuda(0) else {
            return;
        };
        if !crate::cuda::fattn_device_ok(&gpu) {
            return;
        }
        // the rows of one sequence inside a batch: q is a narrow of (1, heads, rows, d)
        let (n_head, n_kv, dim, rows, first, n, total) = (16, 2, 64, 90, 17, 40, 70);
        let all = f16_values(n_head * rows * dim, 4);
        let k = f16_values(n_kv * total * dim, 5);
        let v = f16_values(n_kv * total * dim, 6);
        let q_all = Tensor::from_slice(&all, (1, n_head, rows, dim), &gpu).unwrap();
        let q = q_all.narrow(2, first, n).unwrap();
        let got = prefill_attention(
            &q,
            &Tensor::from_slice(&k, (1, n_kv, total, dim), &gpu).unwrap(),
            &Tensor::from_slice(&v, (1, n_kv, total, dim), &gpu).unwrap(),
            0.125,
            None,
        )
        .unwrap()
        .expect("the kernel takes a strided query");
        let q_host: Vec<f32> = q
            .contiguous()
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let got: Vec<f32> = got.flatten_all().unwrap().to_vec1().unwrap();
        let want = naive_prefill(&q_host, &k, &v, (n_head, n_kv, n, total, dim), 0.125, None);
        let err = got
            .iter()
            .zip(&want)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(err < 5e-3, "error {err}");
    }

    #[test]
    fn the_prefill_kernel_declines_what_it_does_not_take() {
        let _gpu = crate::gpu_test_lock();
        let Ok(gpu) = Device::new_cuda(0) else {
            return;
        };
        let z = |s: (usize, usize, usize, usize)| {
            Tensor::zeros(s, candle_core::DType::F32, &gpu).unwrap()
        };
        // 4 query heads per kv head, and a head size of 96
        assert!(
            prefill_attention(
                &z((1, 8, 40, 128)),
                &z((1, 2, 40, 128)),
                &z((1, 2, 40, 128)),
                1.0,
                None
            )
            .unwrap()
            .is_none()
        );
        assert!(
            prefill_attention(
                &z((1, 8, 40, 96)),
                &z((1, 1, 40, 96)),
                &z((1, 1, 40, 96)),
                1.0,
                None
            )
            .unwrap()
            .is_none()
        );
    }

    #[test]
    fn bad_rows_are_skipped_not_read() {
        let _gpu = crate::gpu_test_lock();
        let Ok(gpu) = Device::new_cuda(0) else {
            return;
        };
        if !crate::cuda::fattn_device_ok(&gpu) {
            return;
        }
        let (n_head, n_kv, dim, slots) = (16, 2, 64, 10);
        let q = Tensor::ones((1, n_head, dim), candle_core::DType::F32, &gpu).unwrap();
        let k = Tensor::ones((slots, n_kv, dim), candle_core::DType::F16, &gpu).unwrap();
        let v = Tensor::ones((slots, n_kv, dim), candle_core::DType::F16, &gpu).unwrap();
        // one good row, one far outside the pool, and a length past max_len
        let rows = Tensor::from_slice(&[3u32, 1_000_000], 2, &gpu).unwrap();
        let lens = Tensor::from_slice(&[5u32], 1, &gpu).unwrap();
        let out = decode_attention(&q, &k, &v, &rows, &lens, 2, 1.0, None)
            .unwrap()
            .unwrap();
        let out: Vec<f32> = out.flatten_all().unwrap().to_vec1().unwrap();
        assert!(out.iter().all(|x| (x - 1.0).abs() < 1e-3), "{out:?}");
    }
}
