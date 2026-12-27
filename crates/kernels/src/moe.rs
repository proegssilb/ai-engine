//! The MoE feed-forward (SiLU-gated experts) for a few tokens at a time.

use crate::Routing;
use candle_core::quantized::QTensor;
use candle_core::{Result, Tensor};

/// `out[t] = sum_j w[t,j] * down_e (silu(gate_e x_t) * up_e x_t)` over the
/// experts `e = ids[t,j]` that `routing` picked for each token: the whole
/// MoE layer after routing, for `xs` `[tokens, width]` in F32.
///
/// `gate` and `up` are `[experts, ff, width]` stacks of one type, `down` is
/// `[experts, width, ff]`; Q8_0, Q4_K, Q5_K and Q6_K are taken. Four kernel
/// launches; the activations are rounded to 8 bits per value on the way in,
/// as in candle's own `moe_gemm_gguf` decode path.
///
/// `Ok(None)` when the kernels are off, the crate was built without `cuda`,
/// or the inputs are not ones the kernels take (another device, type or
/// shape); the caller then does it another way. Meant for decoding: it reads
/// every picked expert's rows once per token, where a prefill kernel tiles
/// tokens to reuse them.
pub fn moe_ffn(
    xs: &Tensor,
    routing: &Routing,
    gate: &QTensor,
    up: &QTensor,
    down: &QTensor,
) -> Result<Option<Tensor>> {
    #[cfg(feature = "cuda")]
    if crate::enabled() {
        let args: &[&dyn crate::probe::Capture] =
            &[&xs, &routing.ids, &routing.weights, &gate, &up, &down];
        return crate::probe::run("moe_ffn", args, || {
            if crate::cuda::moe_ffn_supported(xs, &routing.ids, gate, up, down).is_none() {
                return Ok(None);
            }
            crate::cuda::moe_ffn(xs, &routing.ids, &routing.weights, gate, up, down).map(Some)
        });
    }
    let _ = (xs, routing, gate, up, down);
    Ok(None)
}

/// The same layer as [`moe_ffn`] for many tokens (a prefill): the (token,
/// expert) pairs are sorted by expert on the host (one device-to-host copy of
/// `routing.ids`) and cut into tiles of up to 8 pairs of one expert, and each
/// weight row is read once per tile instead of once per pair. Six launches
/// per chunk of tokens; a long prompt is done in chunks so a launch has at
/// most 65535 tile slots.
///
/// The same types, shapes and `Ok(None)` rules as [`moe_ffn`], without its
/// limit on the number of tokens.
pub fn moe_prefill(
    xs: &Tensor,
    routing: &Routing,
    gate: &QTensor,
    up: &QTensor,
    down: &QTensor,
) -> Result<Option<Tensor>> {
    #[cfg(feature = "cuda")]
    if crate::enabled()
        && crate::cuda::moe_prefill_supported(xs, &routing.ids, gate, up, down).is_some()
    {
        return crate::cuda::moe_prefill(xs, &routing.ids, &routing.weights, gate, up, down)
            .map(Some);
    }
    let _ = (xs, routing, gate, up, down);
    Ok(None)
}

/// The same layer as [`moe_prefill`], on llama.cpp's MMQ tiles (vendored in
/// `cuda/mmq/`): the pairs are sorted by expert as there, but each expert's
/// rows are one matrix product, in tiles of 64 or 128 rows (picked per chunk
/// from the rows per expert), against the 8-bit quantized activations. Five
/// launches per chunk of 2048 tokens. The activations are rounded to 8 bits
/// per value on the way in and between the layers, as in [`moe_prefill`].
///
/// Taken only on a Volta GPU (compute capability 7.0 or 7.2), for Q4_K, Q5_K,
/// Q6_K or Q8_0 weights with `width` and `ff` multiples of 256, plus the
/// shapes and `Ok(None)` rules of [`moe_ffn`]; `Ok(None)` otherwise.
pub fn moe_prefill_mmq(
    xs: &Tensor,
    routing: &Routing,
    gate: &QTensor,
    up: &QTensor,
    down: &QTensor,
) -> Result<Option<Tensor>> {
    #[cfg(feature = "cuda")]
    if crate::enabled()
        && crate::cuda::moe_prefill_mmq_supported(xs, &routing.ids, gate, up, down).is_some()
    {
        return crate::cuda::moe_prefill_mmq(
            xs,
            &routing.ids,
            &routing.weights,
            gate,
            up,
            down,
            None,
        )
        .map(Some);
    }
    let _ = (xs, routing, gate, up, down);
    Ok(None)
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use candle_core::quantized::GgmlDType;
    use candle_core::{DType, Device};

    /// Deterministic values in [-1, 1).
    fn values(n: usize, salt: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 2_654_435_761 + salt * 97) % 2001) as f32 / 1000.0) - 1.0)
            .collect()
    }

    fn stack(
        dims: (usize, usize, usize),
        dtype: GgmlDType,
        salt: usize,
        gpu: &Device,
    ) -> (QTensor, Vec<f32>) {
        let v = values(dims.0 * dims.1 * dims.2, salt);
        let t = Tensor::from_vec(v, dims, gpu).unwrap();
        let q = QTensor::quantize(&t, dtype).unwrap();
        // the reference uses the quantized weights too
        let back = q
            .dequantize(&Device::Cpu)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        (q, back)
    }

    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    #[test]
    fn the_kernels_match_plain_rust() {
        let _gpu = crate::gpu_test_lock();
        let Ok(gpu) = Device::new_cuda(0) else {
            eprintln!("no CUDA device: skipped");
            return;
        };
        let (n_exp, ff, width) = (6, 256, 512);
        for (gtype, dtype, tokens, k) in [
            (GgmlDType::Q4K, GgmlDType::Q6K, 1, 2),
            (GgmlDType::Q4K, GgmlDType::Q4K, 3, 4),
            (GgmlDType::Q5K, GgmlDType::Q8_0, 2, 1),
            (GgmlDType::Q8_0, GgmlDType::Q6K, 5, 6),
            (GgmlDType::Q6K, GgmlDType::Q5K, 2, 3),
        ] {
            let (gate, g) = stack((n_exp, ff, width), gtype, 1, &gpu);
            let (up, u) = stack((n_exp, ff, width), gtype, 2, &gpu);
            let (down, d) = stack((n_exp, width, ff), dtype, 3, &gpu);
            let x = values(tokens * width, 4);
            let xs = Tensor::from_vec(x.clone(), (tokens, width), &gpu).unwrap();
            // expert (t + j) % n_exp, weight 1 / (j + 1)
            let ids: Vec<u32> = (0..tokens * k)
                .map(|p| ((p / k + p % k) % n_exp) as u32)
                .collect();
            let w: Vec<f32> = (0..tokens * k).map(|p| 1.0 / (p % k + 1) as f32).collect();
            let routing = Routing {
                ids: Tensor::from_vec(ids.clone(), (tokens, k), &gpu).unwrap(),
                weights: Tensor::from_vec(w.clone(), (tokens, k), &gpu).unwrap(),
            };
            let got = moe_ffn(&xs, &routing, &gate, &up, &down)
                .unwrap()
                .expect("the kernels take these");
            assert_eq!(got.dims(), &[tokens, width]);
            assert_eq!(got.dtype(), DType::F32);
            let got: Vec<Vec<f32>> = got.to_vec2().unwrap();

            for t in 0..tokens {
                let xt = &x[t * width..(t + 1) * width];
                let mut want = vec![0.0f32; width];
                for j in 0..k {
                    let e = ids[t * k + j] as usize;
                    let act: Vec<f32> = (0..ff)
                        .map(|r| {
                            let at = (e * ff + r) * width;
                            let a = dot(&g[at..at + width], xt);
                            let b = dot(&u[at..at + width], xt);
                            a / (1.0 + (-a).exp()) * b
                        })
                        .collect();
                    for (r, o) in want.iter_mut().enumerate() {
                        let at = (e * width + r) * ff;
                        *o += w[t * k + j] * dot(&d[at..at + ff], &act);
                    }
                }
                let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let err = got[t]
                    .iter()
                    .zip(&want)
                    .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
                // the activations go through 8-bit rounding twice
                assert!(
                    err <= 0.03 * scale,
                    "{gtype:?}/{dtype:?} token {t}: error {err} vs scale {scale}"
                );
            }
        }
    }

    #[test]
    fn other_inputs_are_declined() {
        let _gpu = crate::gpu_test_lock();
        let Ok(gpu) = Device::new_cuda(0) else {
            return;
        };
        let (gate, _) = stack((2, 256, 512), GgmlDType::Q4K, 1, &gpu);
        let (up, _) = stack((2, 256, 512), GgmlDType::Q4K, 2, &gpu);
        let (down, _) = stack((2, 512, 256), GgmlDType::Q6K, 3, &gpu);
        let routing = Routing {
            ids: Tensor::zeros((1, 1), DType::U32, &gpu).unwrap(),
            weights: Tensor::ones((1, 1), DType::F32, &gpu).unwrap(),
        };
        // on the CPU, or the wrong width
        let cpu = Tensor::zeros((1, 512), DType::F32, &Device::Cpu).unwrap();
        assert!(
            moe_ffn(&cpu, &routing, &gate, &up, &down)
                .unwrap()
                .is_none()
        );
        let wrong = Tensor::zeros((1, 256), DType::F32, &gpu).unwrap();
        assert!(
            moe_ffn(&wrong, &routing, &gate, &up, &down)
                .unwrap()
                .is_none()
        );
        // more (token, expert) pairs than one launch takes: 8192 * 8 > 65535
        let big = Routing {
            ids: Tensor::zeros((8192, 8), DType::U32, &gpu).unwrap(),
            weights: Tensor::ones((8192, 8), DType::F32, &gpu).unwrap(),
        };
        let xs = Tensor::zeros((8192, 512), DType::F32, &gpu).unwrap();
        assert!(moe_ffn(&xs, &big, &gate, &up, &down).unwrap().is_none());
    }

    #[test]
    fn the_prefill_kernels_match_plain_rust() {
        let _gpu = crate::gpu_test_lock();
        let Ok(gpu) = Device::new_cuda(0) else {
            eprintln!("no CUDA device: skipped");
            return;
        };
        let (n_exp, ff, width, k) = (7, 256, 512, 3);
        for (gtype, dtype) in [
            (GgmlDType::Q4K, GgmlDType::Q6K),
            (GgmlDType::Q5K, GgmlDType::Q8_0),
            (GgmlDType::Q8_0, GgmlDType::Q4K),
            (GgmlDType::Q6K, GgmlDType::Q5K),
        ] {
            let (gate, g) = stack((n_exp, ff, width), gtype, 1, &gpu);
            let (up, u) = stack((n_exp, ff, width), gtype, 2, &gpu);
            let (down, d) = stack((n_exp, width, ff), dtype, 3, &gpu);
            for tokens in [1usize, 7, 33, 200] {
                let x = values(tokens * width, 4 + tokens);
                let xs = Tensor::from_vec(x.clone(), (tokens, width), &gpu).unwrap();
                // skewed: slot 0 is expert 0 for three tokens in four (full
                // tiles and a partial one), slot 1 spreads over 1..=3 and
                // slot 2 is expert 5; expert 4 and 6 are never picked
                let ids: Vec<u32> = (0..tokens * k)
                    .map(|p| {
                        let t = p / k;
                        match p % k {
                            0 => {
                                if t % 4 == 3 {
                                    2
                                } else {
                                    0
                                }
                            }
                            1 => 1 + (t * 5 % 3) as u32,
                            _ => 5,
                        }
                    })
                    .collect();
                let w: Vec<f32> = (0..tokens * k)
                    .map(|p| 1.0 / (p % k + 1) as f32 + (p % 5) as f32 * 0.01)
                    .collect();
                let routing = Routing {
                    ids: Tensor::from_vec(ids.clone(), (tokens, k), &gpu).unwrap(),
                    weights: Tensor::from_vec(w.clone(), (tokens, k), &gpu).unwrap(),
                };
                let got = moe_prefill(&xs, &routing, &gate, &up, &down)
                    .unwrap()
                    .expect("the kernels take these");
                assert_eq!(got.dims(), &[tokens, width]);
                assert_eq!(got.dtype(), DType::F32);
                let got: Vec<Vec<f32>> = got.to_vec2().unwrap();

                for t in 0..tokens {
                    let xt = &x[t * width..(t + 1) * width];
                    let mut want = vec![0.0f32; width];
                    for j in 0..k {
                        let e = ids[t * k + j] as usize;
                        let act: Vec<f32> = (0..ff)
                            .map(|r| {
                                let at = (e * ff + r) * width;
                                let a = dot(&g[at..at + width], xt);
                                let b = dot(&u[at..at + width], xt);
                                a / (1.0 + (-a).exp()) * b
                            })
                            .collect();
                        for (r, o) in want.iter_mut().enumerate() {
                            let at = (e * width + r) * ff;
                            *o += w[t * k + j] * dot(&d[at..at + ff], &act);
                        }
                    }
                    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    let err = got[t]
                        .iter()
                        .zip(&want)
                        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
                    assert!(
                        err <= 0.03 * scale,
                        "{gtype:?}/{dtype:?} {tokens} tokens, token {t}: error {err} vs scale {scale}"
                    );
                }
            }
        }
    }

    /// Largest allowed error of a token's row, relative to its largest value.
    const TOLERANCE: f32 = 0.03;

    struct Compared {
        /// largest error / scale over the tokens
        max_rel: f32,
        /// the token it is at
        worst: usize,
        /// the tokens over `TOLERANCE`
        bad: Vec<usize>,
    }

    /// Per token: max |got - want| over the row's max |want|.
    fn compare(got: &[Vec<f32>], want: &[Vec<f32>]) -> Compared {
        let mut c = Compared {
            max_rel: 0.0,
            worst: 0,
            bad: Vec::new(),
        };
        for (t, (g, w)) in got.iter().zip(want).enumerate() {
            let scale = w.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let err = g
                .iter()
                .zip(w)
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            let rel = err / scale;
            if rel > c.max_rel {
                (c.max_rel, c.worst) = (rel, t);
            }
            if err > TOLERANCE * scale {
                c.bad.push(t);
            }
        }
        c
    }

    /// The MMQ path against plain Rust, for both tile widths, tokens that
    /// fill part of a tile or several, and skewed experts.
    #[test]
    fn the_mmq_kernels_match_plain_rust() {
        let _gpu = crate::gpu_test_lock();
        let Ok(gpu) = Device::new_cuda(0) else {
            eprintln!("no CUDA device: skipped");
            return;
        };
        let (n_exp, ff, width, k) = (7, 256, 512, 3);
        let mut failures = Vec::new();
        for (gtype, dtype) in [
            (GgmlDType::Q4K, GgmlDType::Q6K),
            (GgmlDType::Q4K, GgmlDType::Q4K),
            (GgmlDType::Q5K, GgmlDType::Q8_0),
            (GgmlDType::Q8_0, GgmlDType::Q5K),
        ] {
            let (gate, g) = stack((n_exp, ff, width), gtype, 1, &gpu);
            let (up, u) = stack((n_exp, ff, width), gtype, 2, &gpu);
            let (down, d) = stack((n_exp, width, ff), dtype, 3, &gpu);
            for tokens in [33usize, 200, 600] {
                let x = values(tokens * width, 4 + tokens);
                let xs = Tensor::from_vec(x.clone(), (tokens, width), &gpu).unwrap();
                // skewed: slot 0 is expert 0 for three tokens in four and 2
                // for the rest, slot 1 spreads over 1..=3 and slot 2 is
                // expert 5; experts 4 and 6 are never picked
                let ids: Vec<u32> = (0..tokens * k)
                    .map(|p| {
                        let t = p / k;
                        match p % k {
                            0 => {
                                if t % 4 == 3 {
                                    2
                                } else {
                                    0
                                }
                            }
                            1 => 1 + (t * 5 % 3) as u32,
                            _ => 5,
                        }
                    })
                    .collect();
                let w: Vec<f32> = (0..tokens * k)
                    .map(|p| 1.0 / (p % k + 1) as f32 + (p % 5) as f32 * 0.01)
                    .collect();
                let routing = Routing {
                    ids: Tensor::from_vec(ids.clone(), (tokens, k), &gpu).unwrap(),
                    weights: Tensor::from_vec(w.clone(), (tokens, k), &gpu).unwrap(),
                };
                let on_volta =
                    crate::cuda::moe_prefill_mmq_supported(&xs, &routing.ids, &gate, &up, &down)
                        .is_some();
                if !on_volta {
                    eprintln!("not a Volta GPU: the MMQ path declines, skipped");
                    assert!(
                        moe_prefill_mmq(&xs, &routing, &gate, &up, &down)
                            .unwrap()
                            .is_none()
                    );
                    return;
                }
                // the reference, once per case
                let want: Vec<Vec<f32>> = (0..tokens)
                    .map(|t| {
                        let xt = &x[t * width..(t + 1) * width];
                        let mut want = vec![0.0f32; width];
                        for j in 0..k {
                            let e = ids[t * k + j] as usize;
                            let act: Vec<f32> = (0..ff)
                                .map(|r| {
                                    let at = (e * ff + r) * width;
                                    let a = dot(&g[at..at + width], xt);
                                    let b = dot(&u[at..at + width], xt);
                                    a / (1.0 + (-a).exp()) * b
                                })
                                .collect();
                            for (r, o) in want.iter_mut().enumerate() {
                                let at = (e * width + r) * ff;
                                *o += w[t * k + j] * dot(&d[at..at + ff], &act);
                            }
                        }
                        want
                    })
                    .collect();
                // the tiled kernel's error on the same case: what the 8-bit
                // activations cost by themselves
                let tiled: Vec<Vec<f32>> = moe_prefill(&xs, &routing, &gate, &up, &down)
                    .unwrap()
                    .expect("the tiled kernels take these")
                    .to_vec2()
                    .unwrap();
                let base = compare(&tiled, &want);
                for mmq_x in [Some(64), Some(128), None] {
                    let got = crate::cuda::moe_prefill_mmq(
                        &xs,
                        &routing.ids,
                        &routing.weights,
                        &gate,
                        &up,
                        &down,
                        mmq_x,
                    )
                    .unwrap();
                    assert_eq!(got.dims(), &[tokens, width]);
                    assert_eq!(got.dtype(), DType::F32);
                    let got: Vec<Vec<f32>> = got.to_vec2().unwrap();
                    let c = compare(&got, &want);
                    let line = format!(
                        "{gtype:?}/{dtype:?} {tokens} tokens, tile {mmq_x:?}: max error {:.4} of scale (token {}), {} over {TOLERANCE}, first {:?}; tiled kernel: max {:.4}, {} over",
                        c.max_rel,
                        c.worst,
                        c.bad.len(),
                        &c.bad[..c.bad.len().min(5)],
                        base.max_rel,
                        base.bad.len(),
                    );
                    eprintln!("{line}");
                    // At 600 tokens the 8-bit activations alone (the tiled
                    // kernel's error) can pass 3%, so MMQ may go as far as
                    // 1.25 times the tiled kernel's error on the same case.
                    if c.max_rel > TOLERANCE.max(1.25 * base.max_rel) {
                        failures.push(line);
                    }
                }
            }
        }
        assert!(
            failures.is_empty(),
            "MMQ error above max({TOLERANCE}, 1.25 x the tiled kernel's) of scale:\n{}",
            failures.join("\n")
        );
    }

    #[test]
    fn prefill_declines_other_inputs() {
        let _gpu = crate::gpu_test_lock();
        let Ok(gpu) = Device::new_cuda(0) else {
            return;
        };
        let (gate, _) = stack((2, 256, 512), GgmlDType::Q4K, 1, &gpu);
        let (up, _) = stack((2, 256, 512), GgmlDType::Q4K, 2, &gpu);
        let (down, _) = stack((2, 512, 256), GgmlDType::Q6K, 3, &gpu);
        let routing = Routing {
            ids: Tensor::zeros((1, 1), DType::U32, &gpu).unwrap(),
            weights: Tensor::ones((1, 1), DType::F32, &gpu).unwrap(),
        };
        let wrong = Tensor::zeros((1, 256), DType::F32, &gpu).unwrap();
        assert!(
            moe_prefill(&wrong, &routing, &gate, &up, &down)
                .unwrap()
                .is_none()
        );
    }
}
