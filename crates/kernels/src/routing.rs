//! MoE routing: which experts each token goes to, and with what weight.

use candle_core::{D, DType, Result, Tensor};

/// The experts picked for each token and their weights.
#[derive(Debug)]
pub struct Routing {
    /// `[tokens, k]`, `U32`: expert numbers, best first.
    pub ids: Tensor,
    /// `[tokens, k]`, `F32`: the softmax probability of each pick, divided by
    /// the picks' sum when `normalize` was set.
    pub weights: Tensor,
}

/// Softmax over `logits` (`[tokens, experts]`), then the `k` most probable
/// experts per token. With `normalize`, their weights are divided by their
/// sum (Qwen 3 MoE's `norm_topk_prob`).
///
/// One kernel launch on a CUDA device for `F32` logits with at most 256
/// experts and `k <= 32`; the reference (candle's softmax, arg_sort and
/// gather) otherwise. On a tie the kernel picks the lower expert number;
/// the reference's order on ties is candle's.
pub fn topk_softmax(logits: &Tensor, k: usize, normalize: bool) -> Result<Routing> {
    let (_, n_exp) = logits.dims2()?;
    if k == 0 || k > n_exp {
        candle_core::bail!("can't pick {k} of {n_exp} experts");
    }
    #[cfg(feature = "cuda")]
    if crate::enabled() && logits.device().is_cuda() {
        let flag = usize::from(normalize);
        let args: &[&dyn crate::probe::Capture] = &[&logits, &k, &flag];
        let routed = crate::probe::run("topk_softmax", args, || {
            if logits.dtype() != DType::F32
                || n_exp > crate::cuda::ROUTING_MAX_EXPERTS
                || k > crate::cuda::ROUTING_MAX_K
            {
                return Ok(None);
            }
            let (ids, weights) = crate::cuda::topk_softmax(logits, k, normalize)?;
            Ok(Some(Routing { ids, weights }))
        })?;
        if let Some(routed) = routed {
            return Ok(routed);
        }
    }
    reference(logits, k, normalize)
}

static NUDGE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// For tests only: make the reference scale the router logits by
/// `1 + 2^-20` (a change about the size of rounding) before routing. Comparing
/// a model with and without the nudge shows how far rounding-sized routing
/// changes move its final logits, the bar a kernel is held to.
#[doc(hidden)]
pub fn set_reference_nudge(on: bool) {
    NUDGE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// [`topk_softmax`] in candle ops (what `candle_transformers::fused_moe` does).
pub(crate) fn reference(logits: &Tensor, k: usize, normalize: bool) -> Result<Routing> {
    let mut logits = logits.to_dtype(DType::F32)?;
    if NUDGE.load(std::sync::atomic::Ordering::Relaxed) {
        logits = logits.affine(1.0 + 2f64.powi(-20), 0.0)?;
    }
    let probs = candle_nn_softmax(&logits)?;
    let ids = probs
        .arg_sort_last_dim(false)?
        .narrow(D::Minus1, 0, k)?
        .contiguous()?;
    let mut weights = probs.gather(&ids, D::Minus1)?;
    if normalize {
        weights = weights.broadcast_div(&weights.sum_keepdim(D::Minus1)?)?;
    }
    Ok(Routing { ids, weights })
}

/// Softmax over the last dimension (candle-nn's, without depending on it).
fn candle_nn_softmax(x: &Tensor) -> Result<Tensor> {
    let max = x.max_keepdim(D::Minus1)?;
    let e = x.broadcast_sub(&max)?.exp()?;
    e.broadcast_div(&e.sum_keepdim(D::Minus1)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    /// Logits with no ties: a fixed shuffle of distinct values.
    fn logits(tokens: usize, experts: usize, device: &Device) -> Tensor {
        let v: Vec<f32> = (0..tokens * experts)
            .map(|i| ((i * 7919 + 13) % 1009) as f32 / 97.0 - 5.0)
            .collect();
        Tensor::from_vec(v, (tokens, experts), device).unwrap()
    }

    /// `(id, weight)` per token, sorted by id, for comparing picks made in
    /// any order.
    fn picks(r: &Routing) -> Vec<Vec<(u32, f32)>> {
        let ids: Vec<Vec<u32>> = r.ids.to_vec2().unwrap();
        let w: Vec<Vec<f32>> = r.weights.to_vec2().unwrap();
        ids.into_iter()
            .zip(w)
            .map(|(i, w)| {
                let mut p: Vec<_> = i.into_iter().zip(w).collect();
                p.sort_by_key(|x| x.0);
                p
            })
            .collect()
    }

    /// Plain Rust: the answer both versions must give.
    fn naive(l: &Tensor, k: usize, normalize: bool) -> Vec<Vec<(u32, f32)>> {
        let rows: Vec<Vec<f32>> = l.to_vec2().unwrap();
        rows.into_iter()
            .map(|r| {
                let mx = r.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = r.iter().map(|x| (x - mx).exp()).collect();
                let s: f32 = e.iter().sum();
                let mut idx: Vec<usize> = (0..e.len()).collect();
                idx.sort_by(|a, b| e[*b].total_cmp(&e[*a]).then(a.cmp(b)));
                idx.truncate(k);
                let top: f32 = idx.iter().map(|i| e[*i]).sum();
                let d = if normalize { top } else { s };
                let mut p: Vec<_> = idx.iter().map(|i| (*i as u32, e[*i] / d)).collect();
                p.sort_by_key(|x| x.0);
                p
            })
            .collect()
    }

    fn assert_close(a: &[Vec<(u32, f32)>], b: &[Vec<(u32, f32)>]) {
        assert_eq!(a.len(), b.len());
        for (t, (x, y)) in a.iter().zip(b).enumerate() {
            let xi: Vec<u32> = x.iter().map(|p| p.0).collect();
            let yi: Vec<u32> = y.iter().map(|p| p.0).collect();
            assert_eq!(xi, yi, "token {t}: different experts");
            for ((_, wx), (_, wy)) in x.iter().zip(y) {
                assert!((wx - wy).abs() < 1e-5, "token {t}: {wx} vs {wy}");
            }
        }
    }

    #[test]
    fn the_reference_matches_plain_rust() {
        for (tokens, experts, k, norm) in [(1, 128, 8, true), (5, 128, 8, false), (3, 60, 4, true)]
        {
            let l = logits(tokens, experts, &Device::Cpu);
            let r = topk_softmax(&l, k, norm).unwrap();
            assert_eq!(r.ids.dims(), &[tokens, k]);
            assert_eq!(r.ids.dtype(), DType::U32);
            assert_close(&picks(&r), &naive(&l, k, norm));
        }
    }

    #[test]
    fn impossible_picks_are_errors() {
        let l = logits(2, 8, &Device::Cpu);
        assert!(topk_softmax(&l, 0, true).is_err());
        assert!(topk_softmax(&l, 9, true).is_err());
    }

    /// The kernel against plain Rust, on the first GPU (skipped without one).
    /// Covers decode (1 token), a batch, prefill sizes, odd expert counts,
    /// k = 1 and k = 32, and the limits (256 experts).
    #[cfg(feature = "cuda")]
    #[test]
    fn the_kernel_matches_plain_rust() {
        let _gpu = crate::gpu_test_lock();
        let Ok(gpu) = Device::new_cuda(0) else {
            eprintln!("no CUDA device: skipped");
            return;
        };
        for (tokens, experts, k, norm) in [
            (1, 128, 8, true),
            (4, 128, 8, true),
            (37, 128, 8, false),
            (512, 128, 8, true),
            (3, 60, 4, true),
            (2, 33, 1, false),
            (2, 256, 32, true),
            (1, 32, 32, false),
        ] {
            let l = logits(tokens, experts, &gpu);
            let r = topk_softmax(&l, k, norm).unwrap();
            assert!(r.ids.device().is_cuda());
            assert_eq!(r.ids.dims(), &[tokens, k]);
            assert_close(&picks(&r), &naive(&l, k, norm));
            // best first, like the reference
            let w: Vec<Vec<f32>> = r.weights.to_vec2().unwrap();
            for row in w {
                assert!(row.windows(2).all(|p| p[0] >= p[1]));
            }
        }
        // NaN and infinite logits still pick real experts, with finite weights
        let mut v: Vec<f32> = (0..2 * 64).map(|i| i as f32 / 10.0).collect();
        v[3] = f32::NAN;
        v[64..].fill(f32::NAN);
        v[70] = f32::INFINITY;
        v[71] = f32::NEG_INFINITY;
        let l = Tensor::from_vec(v, (2, 64), &gpu).unwrap();
        let r = topk_softmax(&l, 8, true).unwrap();
        for row in r.ids.to_vec2::<u32>().unwrap() {
            assert!(row.iter().all(|e| *e < 64), "{row:?}");
        }
        for row in r.weights.to_vec2::<f32>().unwrap() {
            assert!(row.iter().all(|w| w.is_finite()), "{row:?}");
        }
        // too many experts for the kernel: the reference still answers
        let l = logits(2, 300, &gpu);
        assert_close(
            &picks(&topk_softmax(&l, 8, true).unwrap()),
            &naive(&l, 8, true),
        );
    }
}
