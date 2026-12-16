//! Attention for decoding rows, read straight from a paged KV pool.

use candle_core::{Result, Tensor};

/// Attention of one new query per sequence over that sequence's cached keys
/// and values, read in place from a paged pool.
///
/// - `q`: `[seqs, n_head, dim]` F32, the new rows' queries (already rotated).
/// - `k`, `v`: `[slots, n_kv, dim]` F32, one layer's pool, contiguous.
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
/// (`dim` a multiple of 32 up to 256, at most 16 query heads per kv head);
/// the caller then gathers and attends another way.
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
    if crate::enabled() && supported(q, k, v, rows, lens, max_len) {
        return crate::cuda::decode_attention(q, k, v, rows, lens, max_len, scale, window)
            .map(Some);
    }
    let _ = (q, k, v, rows, lens, max_len, scale, window);
    Ok(None)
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
    n_kv > 0
        && n_head % n_kv == 0
        && n_head / n_kv <= crate::cuda::ATTN_MAX_GROUP
        && dim > 0
        && dim % 32 == 0
        && dim <= crate::cuda::ATTN_MAX_DIM
        && dk == dim
        && v.dims3().ok() == Some((slots, n_kv, dim))
        && max_len > 0
        && max_len.div_ceil(64) <= 65_535
        && rows.dims1().ok() == Some(seqs * max_len)
        && lens.dims1().ok() == Some(seqs)
        && [q, k, v].iter().all(|t| t.dtype() == DType::F32)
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
        let Ok(gpu) = Device::new_cuda(0) else {
            eprintln!("no CUDA device: skipped");
            return;
        };
        // (lens, n_head, n_kv, dim, window)
        for (lens, n_head, n_kv, dim, window) in [
            (vec![1u32], 32, 4, 128, None),
            (vec![7, 300], 32, 4, 128, None),
            (vec![65, 64, 129], 16, 2, 64, None),
            (vec![500, 3], 8, 8, 256, Some(100)),
            (vec![1000], 16, 1, 32, Some(64)),
        ] {
            let seqs = lens.len();
            let max_len = *lens.iter().max().unwrap() as usize;
            let slots = seqs * max_len + 5;
            // scatter the positions over the pool, out of order
            let rows: Vec<u32> = (0..seqs * max_len)
                .map(|i| ((i * 7 + 3) % slots) as u32)
                .collect();
            let q = values(seqs * n_head * dim, 1);
            let k = values(slots * n_kv * dim, 2);
            let v = values(slots * n_kv * dim, 3);
            let scale = 1.0 / (dim as f32).sqrt();
            let t = |x: &[f32], s: (usize, usize, usize)| Tensor::from_slice(x, s, &gpu).unwrap();
            let got = decode_attention(
                &t(&q, (seqs, n_head, dim)),
                &t(&k, (slots, n_kv, dim)),
                &t(&v, (slots, n_kv, dim)),
                &Tensor::from_slice(&rows, seqs * max_len, &gpu).unwrap(),
                &Tensor::from_slice(&lens, seqs, &gpu).unwrap(),
                max_len,
                scale,
                window,
            )
            .unwrap()
            .expect("the kernel takes these");
            assert_eq!(got.dims(), &[seqs, n_head * dim]);
            let got: Vec<f32> = got.flatten_all().unwrap().to_vec1().unwrap();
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
            let err = got
                .iter()
                .zip(&want)
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(
                err < 1e-4,
                "lens {lens:?} heads {n_head}/{n_kv} dim {dim}: error {err}"
            );
        }
    }

    #[test]
    fn bad_rows_are_skipped_not_read() {
        let Ok(gpu) = Device::new_cuda(0) else {
            return;
        };
        let (n_head, n_kv, dim, slots) = (4, 2, 32, 10);
        let q = Tensor::ones((1, n_head, dim), candle_core::DType::F32, &gpu).unwrap();
        let k = Tensor::ones((slots, n_kv, dim), candle_core::DType::F32, &gpu).unwrap();
        let v = Tensor::ones((slots, n_kv, dim), candle_core::DType::F32, &gpu).unwrap();
        // one good row, one far outside the pool, and a length past max_len
        let rows = Tensor::from_slice(&[3u32, 1_000_000], 2, &gpu).unwrap();
        let lens = Tensor::from_slice(&[5u32], 1, &gpu).unwrap();
        let out = decode_attention(&q, &k, &v, &rows, &lens, 2, 1.0, None)
            .unwrap()
            .unwrap();
        let out: Vec<f32> = out.flatten_all().unwrap().to_vec1().unwrap();
        assert!(out.iter().all(|x| (x - 1.0).abs() < 1e-6), "{out:?}");
    }
}
