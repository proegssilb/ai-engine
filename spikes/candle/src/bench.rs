//! `bench-matvec` and `bench-moe`: time candle's quantized CPU kernels on
//! one token (the decode case) at Qwen3-30B-A3B's expert shapes, to see
//! where candle's CPU decode and prefill time goes.

use anyhow::Result;
use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::Linear;
use candle_transformers::models::with_tracing::QMatMul;
use std::sync::Arc;
use std::time::{Duration, Instant};

fn lcg(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

fn qmat(n: usize, k: usize, dt: GgmlDType, seed: u64) -> Result<QMatMul> {
    let mut s = seed;
    let v: Vec<f32> = (0..n * k).map(|_| lcg(&mut s)).collect();
    let t = Tensor::from_vec(v, (n, k), &Device::Cpu)?;
    Ok(QMatMul::from_weights(Arc::new(QTensor::quantize(&t, dt)?))?)
}

fn rand_x(rows: usize, k: usize, seed: u64) -> Result<Tensor> {
    let mut s = seed;
    let v: Vec<f32> = (0..rows * k).map(|_| lcg(&mut s)).collect();
    Ok(Tensor::from_vec(v, (rows, k), &Device::Cpu)?)
}

const DTYPES: [(&str, GgmlDType); 3] = [
    ("Q8_0", GgmlDType::Q8_0),
    ("Q4_K", GgmlDType::Q4K),
    ("Q6_K", GgmlDType::Q6K),
];

/// us per call of QMatMul::forward on `rows` x k, over `pool` different
/// weight matrices used in turn (1 = cache-hot, 128 = like the experts).
pub fn matvec(rows: usize) -> Result<()> {
    let threads = std::env::var("CANDLE_NUM_THREADS")
        .or_else(|_| std::env::var("RAYON_NUM_THREADS"))
        .unwrap_or_else(|_| "default".into());
    println!("threads={threads} rows={rows}");
    println!(
        "| dtype | shape (n x k) | weights | first call us | us/call | GFLOP/s | weight GB/s |"
    );
    println!("|---|---|---|---|---|---|---|");
    for (name, dt) in DTYPES {
        for (n, k) in [(768usize, 2048usize), (2048, 768)] {
            for pool in [1usize, 128] {
                let ms: Vec<QMatMul> = (0..pool)
                    .map(|i| qmat(n, k, dt, i as u64 + 1))
                    .collect::<Result<_>>()?;
                let x = rand_x(rows, k, 99)?;
                let t0 = Instant::now();
                ms[0].forward(&x)?;
                let first = t0.elapsed();
                let iters = if pool == 1 { 2000 } else { 4 * pool };
                for m in ms.iter().take(pool.min(iters)) {
                    m.forward(&x)?; // repack every matrix before timing
                }
                let t0 = Instant::now();
                for i in 0..iters {
                    ms[i % pool].forward(&x)?;
                }
                let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                let flop = 2.0 * rows as f64 * n as f64 * k as f64;
                let bytes = (n * k) as f64 / dt.block_size() as f64 * dt.type_size() as f64;
                println!(
                    "| {name} | {n}x{k} | {} | {:.0} | {us:.1} | {:.1} | {:.1} |",
                    if pool == 1 { "1 (hot)" } else { "128 (cold)" },
                    first.as_secs_f64() * 1e6,
                    flop / us / 1e3,
                    bytes / us / 1e3,
                );
            }
        }
    }
    Ok(())
}

#[derive(Default)]
struct Parts {
    router: Duration,
    index_select: Duration,
    gate_up: Duration,
    silu_mul: Duration,
    down: Duration,
    scale: Duration,
    index_add: Duration,
    other: Duration,
}

/// One-token CpuMoe forward (copy of `qwen3_moe_cpu::CpuMoe::forward`) with
/// timers, for 8 of 128 experts.
pub fn moe(dt_name: &str, rows: usize) -> Result<()> {
    let dt = DTYPES
        .iter()
        .find(|(n, _)| n.eq_ignore_ascii_case(dt_name))
        .map(|d| d.1)
        .ok_or_else(|| anyhow::anyhow!("dtype Q8_0|Q4_K|Q6_K"))?;
    let (e, h, ff, top_k) = (128usize, 2048usize, 768usize, 8usize);
    let mut s = 5u64;
    let gate_w: Vec<f32> = (0..e * h).map(|_| lcg(&mut s) * 0.05).collect();
    let gate = Linear::new(Tensor::from_vec(gate_w, (e, h), &Device::Cpu)?, None);
    let mut experts = Vec::new();
    for i in 0..e {
        let sd = 1000 + i as u64;
        experts.push((
            qmat(ff, h, dt, sd)?,
            qmat(ff, h, dt, sd + 5000)?,
            qmat(h, ff, dt, sd + 9000)?,
        ));
    }
    let mut p = Parts::default();
    let mut total = Duration::ZERO;
    let mut ideal = Duration::ZERO;
    let iters = 300;
    let mut cold = [Duration::ZERO; 4];
    for it in 0..(iters + 200) {
        let measure = it >= 200; // the first 200 repack and warm up
        let x = rand_x(rows, h, it as u64 + 7)?;
        let t_all = Instant::now();
        let mut t = Instant::now();
        let lap = |d: &mut Duration, t: &mut Instant| {
            if measure {
                *d += t.elapsed();
            }
            *t = Instant::now();
        };
        let probs = candle_nn::ops::softmax_last_dim(&gate.forward(&x)?)?;
        let probs: Vec<Vec<f32>> = probs.to_vec2()?;
        let mut routed: Vec<(Vec<u32>, Vec<f32>)> = vec![(vec![], vec![]); e];
        for (tk, pr) in probs.iter().enumerate() {
            let mut order: Vec<usize> = (0..pr.len()).collect();
            order.sort_by(|&a, &b| pr[b].total_cmp(&pr[a]));
            let top = &order[..top_k];
            let sum: f32 = top.iter().map(|&i| pr[i]).sum();
            for &i in top {
                routed[i].0.push(tk as u32);
                routed[i].1.push(pr[i] / sum);
            }
        }
        lap(&mut p.router, &mut t);
        let mut ys = Tensor::zeros((rows, h), DType::F32, &Device::Cpu)?;
        for (i, (tokens, weights)) in routed.into_iter().enumerate() {
            if tokens.is_empty() {
                continue;
            }
            let n = tokens.len();
            let idx = Tensor::from_vec(tokens, n, &Device::Cpu)?;
            let w = Tensor::from_vec(weights, (n, 1), &Device::Cpu)?;
            lap(&mut p.other, &mut t);
            let xe = x.index_select(&idx, 0)?;
            lap(&mut p.index_select, &mut t);
            let (g, u, d) = &experts[i];
            let (gx, ux) = (g.forward(&xe)?, u.forward(&xe)?);
            lap(&mut p.gate_up, &mut t);
            let hidden = (candle_nn::ops::silu(&gx)? * ux)?;
            lap(&mut p.silu_mul, &mut t);
            let o = d.forward(&hidden)?;
            lap(&mut p.down, &mut t);
            let out = o.broadcast_mul(&w)?;
            lap(&mut p.scale, &mut t);
            ys = ys.index_add(&idx, &out, 0)?;
            lap(&mut p.index_add, &mut t);
        }
        if measure {
            total += t_all.elapsed();
        } else {
            cold[it / 50] += t_all.elapsed();
        }
    }
    // the matmuls alone, same 8 experts, no glue
    let x = rand_x(rows, h, 3)?;
    let hid = rand_x(rows, ff, 4)?;
    let t0 = Instant::now();
    for it in 0..iters {
        for j in 0..top_k {
            let (g, u, d) = &experts[(it * 13 + j * 7) % e];
            g.forward(&x)?;
            u.forward(&x)?;
            d.forward(&hid)?;
        }
    }
    ideal += t0.elapsed();
    let per = |d: Duration| d.as_secs_f64() * 1e6 / iters as f64;
    println!("{dt_name} CpuMoe forward, {rows} token(s), 8 of 128 experts, us per layer-call:");
    println!("  total        {:8.1}", per(total));
    println!(
        "  router (gate matmul, softmax, to_vec2, sort) {:8.1}",
        per(p.router)
    );
    println!("  idx/weight tensor creation  {:8.1}", per(p.other));
    println!("  index_select {:8.1}", per(p.index_select));
    println!("  gate+up matmuls {:8.1}", per(p.gate_up));
    println!("  silu*mul     {:8.1}", per(p.silu_mul));
    println!("  down matmul  {:8.1}", per(p.down));
    println!("  broadcast_mul {:7.1}", per(p.scale));
    println!("  index_add    {:8.1}", per(p.index_add));
    println!(
        "  cold start, us per call over tokens 0-49 / 50-99 / 100-149 / 150-199 (experts repack on first use): {:.0} / {:.0} / {:.0} / {:.0}",
        cold[0].as_secs_f64() * 1e6 / 50.0,
        cold[1].as_secs_f64() * 1e6 / 50.0,
        cold[2].as_secs_f64() * 1e6 / 50.0,
        cold[3].as_secs_f64() * 1e6 / 50.0
    );
    println!(
        "  (matmuls only, 8 experts back to back: {:.1})",
        per(ideal)
    );
    Ok(())
}
