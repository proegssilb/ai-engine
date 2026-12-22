//! The same steps in candle ops and plain Rust: what the kernels are tested
//! against, and what a caller runs when a kernel says `None`. State is not
//! changed in place: the new state is returned.

use super::Op;
use candle_core::{DType, Result, Tensor, bail};

/// [`super::hc_pre`].
pub fn hc_pre(xn: &Tensor, gate: &Tensor, scale: f32) -> Result<Tensor> {
    let gate = sigmoid(&gate.reshape(xn.shape())?)?;
    (xn * gate)?.sum(1)? * f64::from(scale)
}

/// [`super::hc_post`].
pub fn hc_post(
    y: &Tensor,
    residual: &Tensor,
    inject: &Tensor,
    gate_in: f32,
    gate_out: f32,
) -> Result<Tensor> {
    let (rows, wide) = residual.dims2()?;
    let w = (sigmoid(&(inject * f64::from(gate_in))?)? * f64::from(gate_out))?;
    let add = y
        .unsqueeze(1)?
        .broadcast_mul(&w.unsqueeze(2)?)?
        .reshape((rows, wide))?;
    residual + add
}

/// [`super::gdn`]: returns the read and the new state.
pub fn gdn(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &Tensor,
    scale: f32,
) -> Result<(Tensor, Tensor)> {
    let (nk, d) = k.dims2()?;
    let (nv, _) = v.dims2()?;
    if nk == 0 || nv % nk != 0 {
        bail!("gdn: {nv} value heads over {nk} key heads");
    }
    // value head h uses key head h % nk
    let tile = |t: &Tensor| Tensor::cat(&vec![t; nv / nk], 0);
    let (q, k) = (tile(q)?, tile(k)?);
    let keep = g.exp()?.reshape((nv, 1, 1))?;
    let m = state.reshape((nv, d, d))?;
    // M is (value, key): M k sums over the last axis
    let mk = m.broadcast_mul(&k.unsqueeze(1)?)?.sum(2)?;
    let delta =
        (v - mk.broadcast_mul(&keep.reshape((nv, 1))?)?)?.broadcast_mul(&beta.reshape((nv, 1))?)?;
    let m = (m.broadcast_mul(&keep)? + delta.unsqueeze(2)?.broadcast_mul(&k.unsqueeze(1)?)?)?;
    let out = (m.broadcast_mul(&q.unsqueeze(1)?)?.sum(2)? * f64::from(scale))?;
    Ok((out, m.reshape(state.shape())?))
}

/// [`super::conv_step`]: returns the output and the new history.
pub fn conv_step(
    x: &Tensor,
    weights: &Tensor,
    history: &Tensor,
    dilation: usize,
    silu: bool,
) -> Result<(Tensor, Tensor)> {
    let (channels, kernel) = weights.dims2()?;
    let rows = (kernel - 1) * dilation;
    let history2 = history.reshape((rows, channels))?;
    let padded = Tensor::cat(&[&history2, &x.reshape((1, channels))?], 0)?;
    let mut out = Tensor::zeros(channels, DType::F32, x.device())?;
    for t in 0..kernel {
        let past = padded.narrow(0, t * dilation, 1)?.reshape(channels)?;
        let tap = weights.narrow(1, t, 1)?.reshape(channels)?;
        out = (out + (past * tap)?)?;
    }
    if silu {
        out = (&out * sigmoid(&out)?)?;
    }
    let next = padded
        .narrow(0, 1, rows)?
        .contiguous()?
        .reshape(history.shape())?;
    Ok((out, next))
}

/// [`super::rope_partial`].
pub fn rope_partial(x: &Tensor, cos: &Tensor, sin: &Tensor, rope_dim: usize) -> Result<Tensor> {
    let (tokens, heads, d) = x.dims3()?;
    let half = rope_dim / 2;
    let cos: Vec<f32> = cos.flatten_all()?.to_vec1()?;
    let sin: Vec<f32> = sin.flatten_all()?.to_vec1()?;
    if cos.len() != tokens * half || sin.len() != cos.len() {
        bail!(
            "rope_partial: {} cosines, {tokens} tokens of {half}",
            cos.len()
        );
    }
    let mut data: Vec<f32> = x.flatten_all()?.to_vec1()?;
    for (i, head) in data.chunks_mut(d).enumerate() {
        let at = (i / heads) * half;
        rotate(
            &mut head[..2 * half],
            &cos[at..at + half],
            &sin[at..at + half],
        );
    }
    Tensor::from_vec(data, (tokens, heads, d), x.device())
}

/// Rotate all of `x`, halves paired, by the table row `cos`, `sin`.
fn rotate(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = x.len() / 2;
    for j in 0..half {
        let (a, b) = (x[j], x[j + half]);
        x[j] = a * cos[j] - b * sin[j];
        x[j + half] = a * sin[j] + b * cos[j];
    }
}

/// [`super::index_store`]: returns the new `aux` and `pooled`, F32 copies of
/// F16 values.
#[allow(clippy::too_many_arguments)]
pub fn index_store(
    key: &Tensor,
    step: &Tensor,
    norm: &Tensor,
    aux: &Tensor,
    pooled: &Tensor,
    ratio: usize,
    cos: &Tensor,
    sin: &Tensor,
    eps: f32,
) -> Result<(Tensor, Tensor)> {
    let round = |t: &Tensor| t.to_dtype(DType::F16)?.to_dtype(DType::F32);
    let (aux_rows, d) = aux.dims2()?;
    let (pooled_rows, _) = pooled.dims2()?;
    let step: Vec<u32> = step.to_vec1()?;
    let norm: Vec<f32> = norm.to_vec1()?;
    let cos: Vec<f32> = cos.to_vec1()?;
    let sin: Vec<f32> = sin.to_vec1()?;
    let mut new_aux: Vec<Vec<f32>> = round(aux)?.to_vec2()?;
    let mut new_pooled: Vec<Vec<f32>> = round(pooled)?.to_vec2()?;
    let slot = step[0] as usize;
    let raw: Vec<f32> = round(key)?.flatten_all()?.to_vec1()?;
    if slot < aux_rows {
        new_aux[slot].clone_from(&raw);
    }
    let row = step[1] as usize;
    if row < pooled_rows {
        let mut mean = vec![0f32; d];
        for &at in &step[2..2 + ratio] {
            let values = if at == step[0] {
                &raw
            } else if (at as usize) < aux_rows {
                &new_aux[at as usize]
            } else {
                continue;
            };
            for (m, v) in mean.iter_mut().zip(values) {
                *m += v;
            }
        }
        mean.iter_mut().for_each(|m| *m /= ratio as f32);
        let inv = 1.0 / (mean.iter().map(|m| m * m).sum::<f32>() / d as f32 + eps).sqrt();
        let mut out: Vec<f32> = mean.iter().zip(&norm).map(|(m, w)| m * inv * w).collect();
        rotate(&mut out[..2 * cos.len()], &cos, &sin);
        new_pooled[row] = round(&Tensor::from_vec(out, d, key.device())?)?.to_vec1()?;
    }
    let tensor = |v: Vec<Vec<f32>>, rows| Tensor::from_vec(v.concat(), (rows, d), key.device());
    Ok((tensor(new_aux, aux_rows)?, tensor(new_pooled, pooled_rows)?))
}

/// [`super::index_score`].
pub fn index_score(
    q: &Tensor,
    pooled: &Tensor,
    rows: &Tensor,
    lens: &Tensor,
    n_blocks: usize,
    ratio: usize,
    stride: usize,
) -> Result<Tensor> {
    let q: Vec<Vec<f32>> = q.to_vec2()?;
    let pooled: Vec<Vec<f32>> = pooled.to_dtype(DType::F32)?.to_vec2()?;
    let rows: Vec<u32> = rows.to_vec1()?;
    let complete = lens.to_vec1::<u32>()?[0] as usize / ratio;
    let scores: Vec<f32> = (0..n_blocks)
        .map(|b| {
            if b >= complete {
                return 0.0;
            }
            let Some(k) = pooled.get(rows[(b + 1) * ratio - 1] as usize / stride) else {
                return 0.0;
            };
            let sum: f32 = q
                .iter()
                .map(|h| h.iter().zip(k).map(|(a, b)| a * b).sum::<f32>().max(0.0))
                .sum();
            sum * (1.0 / (k.len() as f64).sqrt()) as f32
        })
        .collect();
    Tensor::from_vec(scores, n_blocks, lens.device())
}

/// [`super::block_select`], by sorting, as QSA's candle `select` does.
pub fn block_select(
    scores: &Tensor,
    rows: &Tensor,
    lens: &Tensor,
    ratio: usize,
    slots: usize,
) -> Result<(Tensor, Tensor)> {
    let scores: Vec<f32> = scores.to_vec1()?;
    let rows: Vec<u32> = rows.to_vec1()?;
    let len = (lens.to_vec1::<u32>()?[0] as usize).min(rows.len());
    let complete = (len / ratio).min(scores.len());
    let mut order: Vec<usize> = (0..complete).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    order.truncate(slots);
    order.sort_unstable();
    let mut out: Vec<u32> = order
        .iter()
        .flat_map(|&b| &rows[b * ratio..(b + 1) * ratio])
        .chain(&rows[complete * ratio..len])
        .copied()
        .collect();
    if out.is_empty() && len > 0 {
        out.push(rows[len - 1]);
    }
    let cap = slots * ratio + ratio - 1;
    out.truncate(cap);
    let n = out.len() as u32;
    out.resize(cap, 0);
    Ok((
        Tensor::from_vec(out, cap, lens.device())?,
        Tensor::from_vec(vec![n], 1, lens.device())?,
    ))
}

/// [`super::elementwise`].
pub fn elementwise(op: Op, a: &Tensor, b: Option<&Tensor>, c: Option<&Tensor>) -> Result<Tensor> {
    let need = |t: Option<&Tensor>| match t {
        Some(t) => Ok(t.clone()),
        None => bail!("elementwise: {op:?} reads {} inputs", op.inputs()),
    };
    let silu = |x: &Tensor| x * sigmoid(x)?;
    match op {
        Op::SiluScaled(s) => silu(&(a * f64::from(s))?),
        Op::SigmoidScaled(s) => sigmoid(&(a * f64::from(s))?),
        Op::SiluMul => silu(a)? * need(b)?,
        Op::MulSigmoid => a * sigmoid(&need(b)?)?,
        Op::AddMulSigmoid => {
            let gate = sigmoid(&need(c)?)?.flatten_all()?.to_vec1::<f32>()?[0];
            a + (need(b)? * f64::from(gate))?
        }
        Op::MulSignedSqrtGate(s) => {
            let z = (need(c)?.flatten_all()? * f64::from(s))?;
            let sign = (z.gt(0f32)?.to_dtype(DType::F32)? - z.lt(0f32)?.to_dtype(DType::F32)?)?;
            let gate = sigmoid(&(z.abs()?.clamp(1e-6, f64::INFINITY)?.sqrt()? * sign)?)?;
            a * f64::from(gate.to_vec1::<f32>()?[0])
        }
        Op::SoftplusScale => {
            let z = (a + need(b)?)?;
            let soft = (z.relu()? + (z.abs()?.neg()?.exp()? + 1.0)?.log()?)?;
            soft * need(c)?
        }
    }
}

fn sigmoid(x: &Tensor) -> Result<Tensor> {
    (x.neg()?.exp()? + 1.0)?.recip()
}
