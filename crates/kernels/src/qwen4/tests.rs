use super::*;
use candle_core::{DType, Device};

#[test]
fn limits() {
    assert!(gdn_supported(2, 4, 128) && !gdn_supported(3, 4, 128) && !gdn_supported(2, 4, 48));
    assert!(conv_step_supported(8, 4, 3) && !conv_step_supported(8, 1, 1));
    assert!(rope_partial_supported(256, 64) && !rope_partial_supported(64, 66));
    assert!(index_store_supported(128, 16, 64) && !index_store_supported(2048, 16, 64));
    assert!(index_score_supported(4, 128, 4) && !index_score_supported(65, 128, 4));
    assert!(block_select_supported(4, 512) && !block_select_supported(4, 0));
}

/// Without a GPU (or `cuda`) nothing is run and nothing is changed.
#[test]
fn says_none_on_the_cpu() {
    let x = Tensor::zeros((1, 2, 4), DType::F32, &Device::Cpu).unwrap();
    let gate = Tensor::zeros((1, 8), DType::F32, &Device::Cpu).unwrap();
    assert!(hc_pre(&x, &gate, 0.5).unwrap().is_none());
    let want = reference::hc_pre(&x, &gate, 0.5).unwrap();
    assert_eq!(want.dims(), &[1, 4]);
}

/// The reference's choice: the lower block wins a tie, positions come out in
/// ascending order, and the unfinished block follows.
#[test]
fn the_reference_selection_breaks_ties_by_the_lower_block() {
    let dev = Device::Cpu;
    let u = |v: &[u32]| Tensor::from_slice(v, v.len(), &dev).unwrap();
    let scores = Tensor::new(&[1.0f32, 3.0, 1.0, 3.0, 1.0], &dev).unwrap();
    let rows = u(&(100..111).collect::<Vec<u32>>());
    let (got, n) = reference::block_select(&scores, &rows, &u(&[11]), 2, 3).unwrap();
    // blocks 1 and 3, then of the equal ones block 0
    assert_eq!(n.to_vec1::<u32>().unwrap(), [7]);
    assert_eq!(
        got.to_vec1::<u32>().unwrap(),
        [100, 101, 102, 103, 106, 107, 110]
    );
}

/// One delta-rule step against the same recurrence written out in scalars.
#[test]
fn the_reference_delta_rule_is_in_ggml_order() {
    let dev = Device::Cpu;
    let t = |v: &[f32], s: (usize, usize)| Tensor::from_slice(v, s, &dev).unwrap();
    // one head of size 2: M[value][key]
    let (q, k, v) = ([0.6f32, 0.8], [1.0f32, 0.0], [2.0f32, 3.0]);
    let m0 = [1.0f32, 2.0, 3.0, 4.0];
    let (g, beta) = (-0.5f32, 0.25f32);
    let state = Tensor::from_slice(&m0, (1, 2, 2), &dev).unwrap();
    let (out, new) = reference::gdn(
        &t(&q, (1, 2)),
        &t(&k, (1, 2)),
        &t(&v, (1, 2)),
        &Tensor::new(&[g], &dev).unwrap(),
        &Tensor::new(&[beta], &dev).unwrap(),
        &state,
        2.0,
    )
    .unwrap();
    let keep = g.exp();
    let mut m = m0;
    for val in 0..2 {
        let mk: f32 = (0..2).map(|i| m0[val * 2 + i] * k[i]).sum();
        let delta = (v[val] - keep * mk) * beta;
        for i in 0..2 {
            m[val * 2 + i] = keep * m0[val * 2 + i] + k[i] * delta;
        }
    }
    close(&new, &m, 1e-6);
    let want: Vec<f32> = (0..2)
        .map(|val| 2.0 * (m[val * 2] * q[0] + m[val * 2 + 1] * q[1]))
        .collect();
    close(&out, &want, 1e-6);
}

fn flat(t: &Tensor) -> Vec<f32> {
    t.to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap()
}

fn close(a: &Tensor, b: &[f32], tol: f32) {
    let a = flat(a);
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= tol * y.abs().max(1.0),
            "element {i}: {x} vs {y}"
        );
    }
}

/// Each kernel against its reference on the first GPU (skipped without one).
#[cfg(feature = "cuda")]
mod gpu {
    use super::*;

    fn gpu() -> Option<Device> {
        let d = Device::new_cuda(0).ok();
        if d.is_none() {
            eprintln!("no CUDA device: skipped");
        }
        d
    }

    /// Fixed pseudo-random values in -1..1.
    fn values(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 7919 + seed * 104_729 + 13) % 2003) as f32 / 1001.0) - 1.0)
            .collect()
    }

    fn rand(shape: impl Into<candle_core::Shape>, seed: usize, dev: &Device) -> Tensor {
        let shape = shape.into();
        Tensor::from_vec(values(shape.elem_count(), seed), shape, dev).unwrap()
    }

    fn same(a: &Tensor, b: &Tensor, tol: f32) {
        assert_eq!(a.dims(), b.dims());
        close(a, &flat(b), tol);
    }

    #[test]
    fn hyper_connections() {
        let _gpu = crate::gpu_test_lock();
        let Some(dev) = gpu() else { return };
        for (rows, streams, n) in [(1, 4, 2048), (1, 2, 7), (3, 4, 64), (70, 3, 33), (2, 64, 5)] {
            let xn = rand((rows, streams, n), 1, &dev);
            let gate = rand((rows, streams * n), 2, &dev);
            let scale = 1.0 / streams as f32;
            let got = hc_pre(&xn, &gate, scale).unwrap().unwrap();
            same(&got, &reference::hc_pre(&xn, &gate, scale).unwrap(), 1e-5);

            let y = rand((rows, n), 3, &dev);
            let h = rand((rows, streams * n), 4, &dev);
            let inject = rand((rows, streams), 5, &dev);
            let got = hc_post(&y, &h, &inject, scale, 2.0).unwrap().unwrap();
            let want = reference::hc_post(&y, &h, &inject, scale, 2.0).unwrap();
            same(&got, &want, 1e-5);
        }
    }

    #[test]
    fn delta_rule() {
        let _gpu = crate::gpu_test_lock();
        let Some(dev) = gpu() else { return };
        for (nk, nv, d) in [
            (2, 4, 128),
            (16, 32, 128),
            (1, 1, 128),
            (3, 90, 64),
            (2, 4, 32),
            (1, 3, 16),
        ] {
            let norm = (d as f64).sqrt();
            let q = (rand((nk, d), 1, &dev) / norm).unwrap();
            let k = (rand((nk, d), 2, &dev) / norm).unwrap();
            let v = rand((nv, d), 3, &dev);
            let g = (rand(nv, 4, &dev) - 1.0).unwrap();
            let beta = (rand(nv, 5, &dev).abs()).unwrap();
            // a slot inside a larger slab: the neighbours must not change
            let elems = nv * d * d;
            let slab = (rand((3, elems), 6, &dev) * 0.1).unwrap();
            let before = flat(&slab);
            let state = slab.narrow(0, 1, 1).unwrap().reshape((nv, d, d)).unwrap();
            let mut want = state.copy().unwrap();
            let scale = 1.0 / (d as f32).sqrt();
            for _ in 0..3 {
                let (out, next) = reference::gdn(&q, &k, &v, &g, &beta, &want, scale).unwrap();
                want = next;
                let got = gdn(&q, &k, &v, &g, &beta, &state, scale).unwrap().unwrap();
                same(&got, &out, 1e-4);
                same(&state, &want, 1e-4);
            }
            let after = flat(&slab);
            assert_eq!(before[..elems], after[..elems]);
            assert_eq!(before[2 * elems..], after[2 * elems..]);
        }
    }

    #[test]
    fn convolution_step() {
        let _gpu = crate::gpu_test_lock();
        let Some(dev) = gpu() else { return };
        for (channels, kernel, dilation, silu) in [
            (8192, 4, 1, true),
            (10240, 4, 3, true),
            (7, 2, 1, false),
            (300, 16, 16, true),
        ] {
            let w = rand((channels, kernel), 1, &dev);
            let history = rand(((kernel - 1) * dilation, channels), 2, &dev);
            let mut want = history.copy().unwrap();
            // enough tokens for every history row to be replaced
            for t in 0..(kernel - 1) * dilation + 2 {
                let x = rand(channels, 3 + t, &dev);
                let (out, next) = reference::conv_step(&x, &w, &want, dilation, silu).unwrap();
                want = next;
                let got = conv_step(&x, &w, &history, dilation, silu)
                    .unwrap()
                    .unwrap();
                same(&got, &out, 1e-5);
                same(&history, &want, 0.0);
            }
        }
    }

    #[test]
    fn partial_rotation() {
        let _gpu = crate::gpu_test_lock();
        let Some(dev) = gpu() else { return };
        for (tokens, heads, d, rot) in [
            (1, 16, 256, 64),
            (1, 4, 128, 64),
            (5, 3, 64, 64),
            (2, 2, 1024, 2),
            (700, 1, 6, 4),
        ] {
            let x = rand((tokens, heads, d), 1, &dev);
            let angles: Vec<f32> = (0..tokens * rot / 2)
                .map(|i| (i % 97) as f32 * 0.1)
                .collect();
            let table = |f: fn(f32) -> f32| {
                let v: Vec<f32> = angles.iter().map(|&a| f(a)).collect();
                Tensor::from_vec(v, (tokens, rot / 2), &dev).unwrap()
            };
            let (cos, sin) = (table(f32::cos), table(f32::sin));
            let got = rope_partial(&x, &cos, &sin, rot).unwrap().unwrap();
            let want = reference::rope_partial(&x, &cos, &sin, rot).unwrap();
            same(&got, &want, 1e-5);
        }
    }

    #[test]
    fn indexer_store() {
        let _gpu = crate::gpu_test_lock();
        let Some(dev) = gpu() else { return };
        for (d, ratio, rot) in [(128, 16, 64), (128, 4, 128), (33, 1, 2), (1024, 3, 64)] {
            let (aux_rows, pooled_rows) = (40usize, 10);
            let half = |t: Tensor| t.to_dtype(DType::F16).unwrap();
            let aux = half(rand((aux_rows, d), 1, &dev));
            let pooled = half(rand((pooled_rows, d), 2, &dev));
            let key = rand(d, 3, &dev);
            let norm = rand(d, 4, &dev);
            let slot = 20u32;
            let angle = |i: usize| i as f32 * 0.3;
            let cos = Tensor::from_iter((0..rot / 2).map(|i| angle(i).cos()), &dev).unwrap();
            let sin = Tensor::from_iter((0..rot / 2).map(|i| angle(i).sin()), &dev).unwrap();
            let block: Vec<u32> = (0..ratio as u32).map(|i| slot - i).collect();
            // a completed block, then no block
            for row in [3u32, u32::MAX] {
                let mut step = vec![slot, row];
                step.extend(&block);
                let step = Tensor::from_vec(step, 2 + ratio, &dev).unwrap();
                let (want_aux, want_pooled) = reference::index_store(
                    &key, &step, &norm, &aux, &pooled, ratio, &cos, &sin, 1e-6,
                )
                .unwrap();
                index_store(&key, &step, &norm, &aux, &pooled, ratio, &cos, &sin, 1e-6)
                    .unwrap()
                    .unwrap();
                same(&aux.to_dtype(DType::F32).unwrap(), &want_aux, 0.0);
                same(&pooled.to_dtype(DType::F32).unwrap(), &want_pooled, 2e-3);
            }
        }
    }

    fn u32s(v: Vec<u32>, dev: &Device) -> Tensor {
        let n = v.len();
        Tensor::from_vec(v, n, dev).unwrap()
    }

    #[test]
    fn indexer_score() {
        let _gpu = crate::gpu_test_lock();
        let Some(dev) = gpu() else { return };
        for (heads, d, ratio, stride, n_blocks) in [
            (4, 128, 4, 4, 512),
            (2, 32, 4, 4, 5),
            (1, 33, 3, 1, 129),
            (4, 128, 16, 16, 1),
        ] {
            let positions: usize = n_blocks * ratio;
            // blocks of the pool in reverse order, so rows are scattered
            let rows: Vec<u32> = (0..positions)
                .map(|p| ((n_blocks - 1 - p / ratio) * ratio + p % ratio) as u32)
                .collect();
            let q = rand((heads, d), 1, &dev);
            let pooled = rand((positions.div_ceil(stride), d), 2, &dev)
                .to_dtype(DType::F16)
                .unwrap();
            let rows = u32s(rows, &dev);
            for len in [positions, positions / 2 + 1, 0] {
                let lens = u32s(vec![len as u32], &dev);
                let got = index_score(&q, &pooled, &rows, &lens, n_blocks, ratio, stride)
                    .unwrap()
                    .unwrap();
                let want =
                    reference::index_score(&q, &pooled, &rows, &lens, n_blocks, ratio, stride)
                        .unwrap();
                same(&got, &want, 1e-5);
            }
        }
    }

    #[test]
    fn selection_of_blocks() {
        let _gpu = crate::gpu_test_lock();
        let Some(dev) = gpu() else { return };
        // (blocks, ratio, slots): around the slot count, around one chunk
        // per thread (1024 blocks) and several
        for (n_blocks, ratio, slots) in [
            (1, 4, 1),
            (70, 4, 70),
            (71, 4, 70),
            (512, 4, 512),
            (513, 4, 512),
            (1023, 3, 500),
            (1025, 4, 512),
            (8192, 4, 512),
            (5000, 1, 4999),
            (3000, 16, 1),
        ] {
            let positions = n_blocks * ratio + ratio - 1;
            let rows = u32s((0..positions as u32).map(|p| p * 7 + 5).collect(), &dev);
            // distinct values; a few values only (many ties); all equal;
            // zeros among positives, as the rectified sum gives; signed
            let scores: [Vec<f32>; 5] = [
                values(n_blocks, 1),
                (0..n_blocks).map(|b| ((b * 7) % 5) as f32).collect(),
                vec![0.0; n_blocks],
                values(n_blocks, 2).iter().map(|x| x.max(0.0)).collect(),
                (0..n_blocks)
                    .map(|b| [-1.0, -0.0, 0.0, f32::INFINITY][b % 4])
                    .collect(),
            ];
            for s in scores {
                let s = Tensor::from_vec(s, n_blocks, &dev).unwrap();
                let lengths = [
                    n_blocks * ratio,
                    positions,
                    slots * ratio,
                    (slots + 1) * ratio,
                    ratio.saturating_sub(1),
                    1,
                ];
                for len in lengths.into_iter().filter(|&l| l <= positions) {
                    let lens = u32s(vec![len as u32], &dev);
                    let got = block_select(&s, &rows, &lens, ratio, slots)
                        .unwrap()
                        .unwrap();
                    let want = reference::block_select(&s, &rows, &lens, ratio, slots).unwrap();
                    for (g, w) in [(&got.0, &want.0), (&got.1, &want.1)] {
                        assert_eq!(
                            g.to_vec1::<u32>().unwrap(),
                            w.to_vec1::<u32>().unwrap(),
                            "{n_blocks} blocks of {ratio}, {slots} slots, length {len}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn elementwise_ops() {
        let _gpu = crate::gpu_test_lock();
        let Some(dev) = gpu() else { return };
        for n in [1usize, 32, 257, 10_000] {
            let a = (rand(n, 1, &dev) * 30.0).unwrap();
            let b = rand(n, 2, &dev);
            let c = rand(n, 3, &dev);
            let one = rand(1, 4, &dev);
            for op in [
                Op::SiluScaled(0.25),
                Op::SigmoidScaled(1.0),
                Op::SiluMul,
                Op::MulSigmoid,
                Op::AddMulSigmoid,
                Op::SoftplusScale,
                Op::MulSignedSqrtGate(0.25),
            ] {
                let scalar = matches!(op, Op::AddMulSigmoid | Op::MulSignedSqrtGate(_));
                let c = if scalar { &one } else { &c };
                let b = (op.inputs() >= 2).then_some(&b);
                let c = (op.inputs() >= 3).then_some(c);
                let got = elementwise(op, &a, b, c).unwrap().unwrap();
                let want = reference::elementwise(op, &a, b, c).unwrap();
                same(&got, &want, 1e-5);
            }
        }
    }
}

#[test]
fn columns_are_launched_four_at_a_time_at_most() {
    let chunks = |n, rows| super::mmvq_chunks(n, rows).collect::<Vec<_>>();
    assert_eq!(chunks(1, 64), [(0, 1)]);
    assert_eq!(chunks(4, 64), [(0, 4)]);
    assert_eq!(chunks(5, 64), [(0, 4), (4, 1)]);
    assert_eq!(chunks(11, 64), [(0, 4), (4, 4), (8, 3)]);
    // an odd number of weight rows: one column at a time
    assert_eq!(chunks(3, 63), [(0, 1), (1, 1), (2, 1)]);
    assert_eq!(chunks(0, 64), []);
}
