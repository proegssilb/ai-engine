//! The f64 check of `common/f64check.rs` itself, on the CPU: it accepts what
//! the reference versions of the kernels (candle's ops) and plain f32 code
//! compute, and rejects a result that is off.

#[path = "common/f64check.rs"]
mod f64check;

use aie_kernels::probe::{Capture, Record, Value};
use aie_kernels::qwen4::{Op, reference};
use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{DType, Device, Result, Tensor};
use f64check::{Stats, check};

/// Values in `-scale..scale`, the same every run.
fn values(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ (seed.wrapping_mul(0x1234_5678_9ABC_DEF1) | 1);
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * scale
        })
        .collect()
}

fn tensor(shape: &[usize], seed: u64, scale: f32) -> Tensor {
    let n = shape.iter().product();
    Tensor::from_vec(values(n, seed, scale), shape, &Device::Cpu).unwrap()
}

fn f16(t: &Tensor) -> Tensor {
    t.to_dtype(DType::F16).unwrap()
}

fn u32s(v: Vec<u32>) -> Tensor {
    let n = v.len();
    Tensor::from_vec(v, n, &Device::Cpu).unwrap()
}

fn capture(args: &[&dyn Capture]) -> Vec<Value> {
    args.iter().map(|a| a.capture().unwrap()).collect()
}

/// The record passes; with `out` result `which` moved by `by`, it fails.
fn passes_and_catches(record: Record, which: usize, by: f32) {
    let mut stats = Stats::default();
    check(std::slice::from_ref(&record), &mut stats).unwrap();
    let mut bad = record;
    let name = bad.name;
    match &mut bad.out[which] {
        Value::F32(_, d) => {
            let at = d.len() / 2;
            d[at] += by;
        }
        Value::U32(_, d) => d[0] += 1,
        other => panic!("{other:?}"),
    }
    assert!(
        check(&[bad], &mut stats).is_err(),
        "{name}: a wrong value passed"
    );
}

/// A record of a call whose arguments `args` did not change.
fn record(name: &'static str, args: &[&dyn Capture], out: &[&dyn Capture]) -> Record {
    let args = capture(args);
    Record {
        name,
        after: args.clone(),
        args,
        out: capture(out),
    }
}

#[test]
fn matvecs() -> Result<()> {
    let (n, cols) = (48, 128);
    let w = tensor(&[n, cols], 1, 0.2);
    let x = tensor(&[3, cols], 2, 1.5);
    let quant = QMatMul::from_qtensor(QTensor::quantize(&w, GgmlDType::Q8_0)?)?;
    for m in [QMatMul::Tensor(w.clone()), quant] {
        let y = candle_core::Module::forward(&m, &x)?;
        passes_and_catches(record("matvec", &[&m, &x], &[&y]), 0, 1e-2);
    }
    Ok(())
}

#[test]
fn norms_and_elementwise() -> Result<()> {
    let x = tensor(&[2, 96], 3, 2.0);
    let w = tensor(&[96], 4, 1.0);
    let eps = 1e-6f32;
    let y = candle_nn::ops::rms_norm(&x, &w, eps)?;
    passes_and_catches(record("rms_norm", &[&x, &w, &eps], &[&y]), 0, 1e-3);

    let (a, b) = (tensor(&[64], 5, 6.0), tensor(&[64], 6, 2.0));
    let (c, one) = (tensor(&[64], 7, 1.0), tensor(&[1], 8, 3.0));
    for op in [
        Op::SiluScaled(0.25),
        Op::SigmoidScaled(0.25),
        Op::SiluMul,
        Op::MulSigmoid,
        Op::AddMulSigmoid,
        Op::SoftplusScale,
        Op::MulSignedSqrtGate(0.125),
    ] {
        let third = match op {
            Op::AddMulSigmoid | Op::MulSignedSqrtGate(_) => &one,
            _ => &c,
        };
        let y = reference::elementwise(op, &a, Some(&b), Some(third))?;
        let args: [&dyn Capture; 4] = [&op, &a, &b, third];
        passes_and_catches(record("elementwise", &args, &[&y]), 0, 1e-3);
    }
    Ok(())
}

#[test]
fn hyper_connections() -> Result<()> {
    let (rows, streams, n) = (2, 4, 32);
    let xn = tensor(&[rows, streams, n], 9, 1.0);
    let gate = tensor(&[rows, streams * n], 10, 3.0);
    let scale = 0.25f32;
    let y = reference::hc_pre(&xn, &gate, scale)?;
    passes_and_catches(record("hc_pre", &[&xn, &gate, &scale], &[&y]), 0, 1e-3);

    let y = tensor(&[rows, n], 11, 1.0);
    let residual = tensor(&[rows, streams * n], 12, 1.0);
    let inject = tensor(&[rows, streams], 13, 3.0);
    let (gate_in, gate_out) = (0.25f32, 2.0f32);
    let out = reference::hc_post(&y, &residual, &inject, gate_in, gate_out)?;
    let args: [&dyn Capture; 5] = [&y, &residual, &inject, &gate_in, &gate_out];
    passes_and_catches(record("hc_post", &args, &[&out]), 0, 1e-3);
    Ok(())
}

#[test]
fn recurrent_kernels() -> Result<()> {
    let (nk, nv, d) = (2, 4, 16);
    let q = tensor(&[nk, d], 14, 0.3);
    let k = tensor(&[nk, d], 15, 0.3);
    let v = tensor(&[nv, d], 16, 1.0);
    let g = (tensor(&[nv], 17, 0.5) - 0.6)?;
    let beta = (tensor(&[nv], 18, 0.4) + 0.5)?;
    let state = tensor(&[nv, d, d], 19, 0.5);
    let scale = 0.25f32;
    let (out, next) = reference::gdn(&q, &k, &v, &g, &beta, &state, scale)?;
    let args: [&dyn Capture; 7] = [&q, &k, &v, &g, &beta, &state, &scale];
    let mut r = record("gdn", &args, &[&out]);
    r.after[5] = next.capture().unwrap();
    passes_and_catches(r, 0, 1e-3);

    let (channels, taps, dilation) = (48, 4, 2);
    let x = tensor(&[channels], 20, 1.0);
    let w = tensor(&[channels, taps], 21, 0.5);
    let history = tensor(&[(taps - 1) * dilation, channels], 22, 1.0);
    for silu in [false, true] {
        let (out, next) = reference::conv_step(&x, &w, &history, dilation, silu)?;
        let args: [&dyn Capture; 5] = [&x, &w, &history, &dilation, &silu];
        let mut r = record("conv_step", &args, &[&out]);
        r.after[2] = next.capture().unwrap();
        passes_and_catches(r, 0, 1e-3);
    }
    Ok(())
}

#[test]
fn sparse_attention_kernels() -> Result<()> {
    let (tokens, heads, d, rot) = (3, 4, 16, 8);
    let x = tensor(&[tokens, heads, d], 23, 1.0);
    let angle = values(tokens * rot / 2, 24, 3.0);
    let cos: Vec<f32> = angle.iter().map(|a| a.cos()).collect();
    let sin: Vec<f32> = angle.iter().map(|a| a.sin()).collect();
    let cos = Tensor::from_vec(cos, (tokens, rot / 2), &Device::Cpu)?;
    let sin = Tensor::from_vec(sin, (tokens, rot / 2), &Device::Cpu)?;
    let y = reference::rope_partial(&x, &cos, &sin, rot)?;
    passes_and_catches(
        record("rope_partial", &[&x, &cos, &sin, &rot], &[&y]),
        0,
        1e-3,
    );

    let (kl, ratio, rows) = (32, 4, 16);
    let key = tensor(&[kl], 25, 1.0);
    let step = u32s(vec![7, 1, 4, 5, 6, 7]);
    let norm = tensor(&[kl], 26, 1.0);
    let aux = f16(&tensor(&[rows, kl], 27, 1.0));
    let pooled = f16(&tensor(&[rows / ratio, kl], 28, 1.0));
    let (c1, s1) = (cos.get(0)?, sin.get(0)?);
    let eps = 1e-6f32;
    let (aux2, pooled2) =
        reference::index_store(&key, &step, &norm, &aux, &pooled, ratio, &c1, &s1, eps)?;
    let args: [&dyn Capture; 9] = [&key, &step, &norm, &aux, &pooled, &ratio, &c1, &s1, &eps];
    let mut r = record("index_store", &args, &[]);
    r.after[3] = aux2.capture().unwrap();
    r.after[4] = pooled2.capture().unwrap();
    let mut stats = Stats::default();
    check(std::slice::from_ref(&r), &mut stats).unwrap();
    if let Value::F32(_, d) = &mut r.after[4] {
        d[kl + 3] += 0.01;
    }
    assert!(check(&[r], &mut stats).is_err());

    let (nh, n_blocks, stride) = (2, 8, 4);
    let q = tensor(&[nh, kl], 29, 1.0);
    let pooled = f16(&tensor(&[n_blocks, kl], 30, 1.0));
    let slots = u32s((0..(n_blocks * ratio) as u32).collect());
    let len = u32s(vec![27]);
    let scores = reference::index_score(&q, &pooled, &slots, &len, n_blocks, ratio, stride)?;
    let args: [&dyn Capture; 7] = [&q, &pooled, &slots, &len, &n_blocks, &ratio, &stride];
    passes_and_catches(record("index_score", &args, &[&scores]), 0, 1e-3);

    let keep = 3usize;
    let (chosen, n) = reference::block_select(&scores, &slots, &len, ratio, keep)?;
    let args: [&dyn Capture; 5] = [&scores, &slots, &len, &ratio, &keep];
    passes_and_catches(record("block_select", &args, &[&chosen, &n]), 0, 1.0);
    Ok(())
}

#[test]
fn routing_experts_and_attention() -> Result<()> {
    let logits = tensor(&[2, 8], 31, 3.0);
    let k = 2usize;
    let routed = aie_kernels::topk_softmax(&logits, k, true)?;
    let normalize = true;
    let args: [&dyn Capture; 3] = [&logits, &k, &normalize];
    let mut r = record("topk_softmax", &args, &[&routed.ids, &routed.weights]);
    r.after = r.args.clone();
    passes_and_catches(r, 1, 1e-3);

    // two tokens, experts in f32 by hand, their weights quantized
    let (width, ff, n_exp) = (64, 32, 8);
    let x = tensor(&[2, width], 32, 1.0);
    let stack = |rows: usize, cols: usize, seed: u64| {
        let t = tensor(&[n_exp * rows, cols], seed, 0.2);
        let q = QTensor::quantize(&t, GgmlDType::Q8_0).unwrap();
        let dense = q.dequantize(&Device::Cpu).unwrap();
        let data = dense.flatten_all().unwrap().to_vec1().unwrap();
        let weights = Value::Weights(vec![n_exp, rows, cols], data, "Q8_0".into());
        let experts: Vec<QMatMul> = (0..n_exp)
            .map(|e| {
                let t = t
                    .narrow(0, e * rows, rows)
                    .unwrap()
                    .force_contiguous()
                    .unwrap();
                QMatMul::from_qtensor(QTensor::quantize(&t, GgmlDType::Q8_0).unwrap()).unwrap()
            })
            .collect();
        (weights, experts)
    };
    let (gate, gates) = stack(ff, width, 33);
    let (up, ups) = stack(ff, width, 34);
    let (down, downs) = stack(width, ff, 35);
    let ids: Vec<Vec<u32>> = routed.ids.to_vec2()?;
    let w: Vec<Vec<f32>> = routed.weights.to_vec2()?;
    let mut out = Vec::new();
    for t in 0..2 {
        let row = x.narrow(0, t, 1)?;
        let mut sum = Tensor::zeros((1, width), DType::F32, &Device::Cpu)?;
        for j in 0..k {
            let e = ids[t][j] as usize;
            use candle_core::Module;
            let g = candle_nn::ops::silu(&gates[e].forward(&row)?)?;
            let act = (g * ups[e].forward(&row)?)?;
            sum = (sum + (downs[e].forward(&act)? * f64::from(w[t][j]))?)?;
        }
        out.push(sum);
    }
    let out = Tensor::cat(&out, 0)?;
    let mut args = capture(&[&x, &routed.ids, &routed.weights]);
    args.extend([gate, up, down]);
    let r = Record {
        name: "moe_ffn",
        after: args.clone(),
        args,
        out: capture(&[&out]),
    };
    passes_and_catches(r, 0, 1e-2);

    // attention of one query over 300 keys, in plain f32
    let (nh, d, len) = (8, 16, 300);
    let q = tensor(&[1, nh, d], 36, 1.0);
    let keys = f16(&tensor(&[len, 1, d], 37, 1.0));
    let values_ = f16(&tensor(&[len, 1, d], 38, 1.0));
    let rows = u32s((0..len as u32).collect());
    let lens = u32s(vec![len as u32]);
    let scale = 0.25f32;
    let k3 = keys.to_dtype(DType::F32)?.reshape((len, d))?;
    let v3 = values_.to_dtype(DType::F32)?.reshape((len, d))?;
    let scores = (q.reshape((nh, d))?.matmul(&k3.t()?)? * f64::from(scale))?;
    let out = candle_nn::ops::softmax_last_dim(&scores)?
        .matmul(&v3)?
        .reshape((1, nh * d))?;
    let window: Option<usize> = None;
    let args: [&dyn Capture; 8] = [&q, &keys, &values_, &rows, &lens, &len, &scale, &window];
    passes_and_catches(record("decode_attention", &args, &[&out]), 0, 1e-2);
    Ok(())
}
