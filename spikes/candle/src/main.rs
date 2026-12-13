//! Phase 1 spike of docs/backend-replacement.md: run the same GGUF through
//! candle and through llama.cpp, greedy, single sequence, and compare.
//!
//! - `compare <model.gguf>...`: for each model and each prompt, the first
//!   `--tokens` greedy tokens of both engines (where they first differ, if
//!   they do), and prompt and decode speed. Prints a Markdown table.
//! - `bench-matvec [rows]`, `bench-moe [dtype] [tokens]`: kernel and MoE-layer
//!   timings (see bench.rs).
//! - `tiny-moe <out.gguf>`: write a small Qwen 3 MoE with random weights and
//!   llama.cpp's Qwen 2 test vocabulary, to check candle's MoE path against
//!   llama.cpp without downloading a 30B model.
//!
//! The candle side uses candle-transformers' own model code: this measures
//! candle's kernels and its reference models, not code of ours yet.

mod bench;
mod gemma3_fixed;
mod qwen3_moe_cpu;

use aie_backend::Sampling;
use aie_llama::{ContextParams, LoadOptions};
use anyhow::{Context as _, Result, bail};
use candle_core::quantized::{GgmlDType, QTensor, gguf_file};
use candle_core::{DType, Device, Tensor};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Prompts: short ones for agreement, one long one for prompt speed.
mod profile;

fn prompts() -> Vec<(&'static str, String)> {
    let para = "The history of computing is a story of layers. Each generation of \
                engineers built on the abstractions of the last, hiding detail \
                behind interfaces so that the next could think about bigger \
                problems. ";
    vec![
        ("fact", "The capital of France is".to_string()),
        (
            "code",
            "fn fibonacci(n: u64) -> u64 {\n    // returns the n-th Fibonacci number\n".to_string(),
        ),
        (
            "list",
            "Three things to check before a long hike:\n1.".to_string(),
        ),
        ("long", para.repeat(12)),
    ]
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("compare") => {
            let mut tokens = 64;
            let mut models = Vec::new();
            let mut short_only = false;
            let mut warm_long = false;
            let mut profile: Option<String> = None;
            let mut it = args[1..].iter();
            while let Some(a) = it.next() {
                if a == "--tokens" {
                    tokens = it.next().context("--tokens N")?.parse()?;
                } else if a == "--prompts" {
                    match it.next().map(String::as_str) {
                        Some("short") => short_only = true,
                        Some("all") => short_only = false,
                        _ => bail!("--prompts short|all"),
                    }
                } else if a == "--warm" {
                    match it.next().map(String::as_str) {
                        Some("long") => warm_long = true,
                        Some("short") => warm_long = false,
                        _ => bail!("--warm short|long"),
                    }
                } else if a == "--profile" {
                    if !cfg!(feature = "profile") {
                        bail!(
                            "--profile needs the cargo feature: cargo build --release --features profile"
                        );
                    }
                    profile = Some(it.next().context("--profile <out-prefix>")?.clone());
                } else {
                    models.push(PathBuf::from(a));
                }
            }
            if models.is_empty() {
                bail!("compare <model.gguf>... [--tokens N] [--prompts short] [--warm long] [--profile PREFIX]");
            }
            aie_llama::init();
            let candle_threads = ["CANDLE_NUM_THREADS", "RAYON_NUM_THREADS"]
                .iter()
                .find_map(|k| std::env::var(k).ok().map(|v| format!("{v} (from {k})")))
                .unwrap_or_else(|| format!("{} (physical cores)", num_cpus::get_physical()));
            eprintln!(
                "threads: candle {candle_threads}, llama.cpp {}",
                ContextParams::default().threads
            );
            println!(
                "| model | prompt | prompt tok | free-running agree (of {tokens}) | teacher-forced agree | llama.cpp pp t/s | candle pp t/s | llama.cpp tg t/s | candle tg t/s |"
            );
            println!("|---|---|---|---|---|---|---|---|---|");
            for m in &models {
                compare(m, tokens, short_only, warm_long, profile.as_deref())?;
            }
            Ok(())
        }
        Some("tiny-moe") => {
            let out = args.get(1).context("tiny-moe <out.gguf> [a3b LAYERS]")?;
            let mut shape = match (args.get(2).map(String::as_str), args.get(3)) {
                (None, _) => Shape::TINY,
                (Some("a3b"), Some(n)) => Shape::a3b(n.parse()?),
                _ => bail!("tiny-moe <out.gguf> [a3b LAYERS [q8_0|q4_k|q4_k_m]]"),
            };
            if let Some(q) = args.get(4) {
                shape.quant = match q.as_str() {
                    "f32" => Quant::F32,
                    "q8_0" => Quant::Q8_0,
                    "q4_k" => Quant::Q4K,
                    "q4_k_m" => Quant::Q4KM,
                    _ => bail!("quantization: f32|q8_0|q4_k|q4_k_m"),
                };
            }
            tiny_moe(Path::new(out), &shape)
        }
        Some("moe-check") => qwen3_moe_cpu::moe_check(
            Path::new(args.get(1).context("moe-check <model.gguf> [TOKENS]")?),
            args.get(2).map_or(Ok(1), |a| a.parse())?,
        )
        .map_err(Into::into),
        Some("bench-matvec") => bench::matvec(args.get(1).map_or(Ok(1), |a| a.parse())?),
        Some("bench-moe") => bench::moe(
            args.get(1).map_or("Q4_K", String::as_str),
            args.get(2).map_or(Ok(1), |a| a.parse())?,
        ),
        _ => {
            bail!(
                "usage: candle-spike compare <model.gguf>... [--tokens N] [--prompts short] [--warm long] [--profile PREFIX] | tiny-moe <out.gguf> [a3b LAYERS [f32|q8_0|q4_k|q4_k_m]] | bench-matvec [ROWS] | bench-moe [Q8_0|Q4_K|Q6_K] [TOKENS]"
            )
        }
    }
}

/// One engine's greedy run.
struct Run {
    tokens: Vec<i32>,
    prefill: Duration,
    decode: Duration,
}

fn compare(
    path: &Path,
    n: usize,
    short_only: bool,
    warm_long: bool,
    profile: Option<&str>,
) -> Result<()> {
    let (mut prof_llama, mut prof_candle) = (profile::Prof::new(), profile::Prof::new());
    let g = aie_gguf::Gguf::open_header(path)?;
    let tok = aie_tokenizer::Tokenizer::from_gguf(&g).map_err(|e| anyhow::anyhow!("{e}"))?;
    let arch = g
        .get_str("general.architecture")
        .context("no architecture")?
        .to_string();
    let name = path.file_name().unwrap().to_string_lossy().to_string();

    #[allow(unused_mut)]
    let mut opts = LoadOptions::cpu();
    // with CUDA, both engines on the GPU: every layer offloaded
    #[cfg(feature = "cuda")]
    {
        opts.settings.n_gpu_layers = 999;
    }
    // one engine at a time, so only one copy of the model is resident:
    // llama.cpp runs every prompt first and is dropped before candle loads
    // --warm long warms with the long prompt, so candle's lazily repacked
    // expert matrices are mostly built before anything is timed
    let warm_text = if warm_long {
        prompts()
            .into_iter()
            .find(|(label, _)| *label == "long")
            .context("no long prompt")?
            .1
    } else {
        "warm up".to_string()
    };
    let warm = tok
        .tokenize(&warm_text, true)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut prompt_set = prompts();
    if short_only {
        prompt_set.retain(|(label, _)| *label != "long");
    }
    let mut tokenized = Vec::new();
    for (label, text) in prompt_set {
        let prompt = tok
            .tokenize(&text, true)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        tokenized.push((label, prompt));
    }
    // per prompt: llama.cpp's run and its decode pass count
    let mut lls: Vec<(Run, usize)> = Vec::new();
    {
        let model = Arc::new(aie_llama::Model::load(path, &opts)?);
        {
            let t = Instant::now();
            let mut ctx = aie_llama::Context::new(
                model.clone(),
                ContextParams {
                    n_ctx: 2048,
                    ..ContextParams::default()
                },
            )?;
            ctx.generate(&warm, 4, &Sampling::greedy(), |_| true)?;
            eprintln!("{name}: llama.cpp warm-up took {:.2?}", t.elapsed());
        }
        for (_, prompt) in &tokenized {
            let mut ctx = aie_llama::Context::new(
                model.clone(),
                ContextParams {
                    n_ctx: 2048,
                    ..ContextParams::default()
                },
            )?;
            let out = prof_llama
                .time(|| Ok(ctx.generate(prompt, n, &Sampling::greedy(), |_| true)?))?;
            // llama.cpp's forward passes after the prompt: one per token but
            // the last, plus one more when it went on to sample an end token
            let ll_passes = out.tokens.len().saturating_sub(1)
                + usize::from(out.stop == aie_backend::Stop::EndOfText);
            lls.push((
                Run {
                    tokens: out.tokens.clone(),
                    prefill: out.prefill,
                    decode: out.decode,
                },
                ll_passes,
            ));
            // ctx drops here, before the next one
        }
        // model drops here (the contexts are gone, so this is the last Arc)
    }
    let mut cand = Candle::load(path, &arch)?;
    let t = Instant::now();
    cand.greedy(&warm, 4)?;
    eprintln!("{name}: candle warm-up took {:.2?}", t.elapsed());
    for ((label, prompt), (ll, ll_passes)) in tokenized.iter().zip(lls) {
        let (label, prompt, ll_passes) = (*label, prompt.as_slice(), ll_passes);
        // candle generates as many as llama.cpp did (it stops at end of
        // generation), so the decode numbers cover the same work
        let cd = prof_candle.time(|| cand.greedy(prompt, ll.tokens.len().max(1)))?;
        let agree = ll
            .tokens
            .iter()
            .zip(&cd.tokens)
            .take_while(|(a, b)| a == b)
            .count();
        let agree = if agree == ll.tokens.len() && agree == cd.tokens.len() {
            format!("all {agree}")
        } else {
            format!(
                "{agree} (then {:?} vs {:?})",
                ll.tokens.get(agree),
                cd.tokens.get(agree)
            )
        };
        let forced = cand.forced(prompt, &ll.tokens)?;
        let hits = forced.iter().filter(|f| f.0).count();
        let worst = forced
            .iter()
            .filter(|f| !f.0)
            .map(|f| f.1)
            .fold(0f32, f32::max);
        let forced = if hits == forced.len() {
            format!("all {hits}")
        } else {
            format!("{hits} (widest miss gap {worst:.3})")
        };
        let tps = |n: usize, d: Duration| n as f64 / d.as_secs_f64().max(1e-9);

        println!(
            "| {name} | {label} | {} | {agree} | {forced} | {:.1} | {:.1} | {:.1} | {:.1} |",
            prompt.len(),
            tps(prompt.len(), ll.prefill),
            tps(prompt.len(), cd.prefill),
            tps(ll_passes, ll.decode),
            tps(cd.tokens.len().saturating_sub(1), cd.decode),
        );
        if std::env::var_os("SPIKE_SHOW").is_some() {
            let text = |ts: &[i32]| {
                String::from_utf8_lossy(
                    &ts.iter()
                        .flat_map(|&t| tok.piece(t, false))
                        .collect::<Vec<_>>(),
                )
                .into_owned()
            };
            eprintln!("  llama.cpp: {:?}", text(&ll.tokens));
            eprintln!("  candle:    {:?}", text(&cd.tokens));
        }
    }
    eprintln!("{name}: {}", qwen3_moe_cpu::dispatch_report());
    if let Some(prefix) = profile {
        prof_llama.write(prefix, "llama")?;
        prof_candle.write(prefix, "candle")?;
    }
    Ok(())
}

/// candle-transformers' quantized model for an architecture.
enum Arch {
    Qwen3(candle_transformers::models::quantized_qwen3::ModelWeights),
    Qwen3Moe(qwen3_moe_cpu::GGUFQWenMoE),
    Llama(candle_transformers::models::quantized_llama::ModelWeights),
    Gemma3(candle_transformers::models::quantized_gemma3::ModelWeights),
    Gemma3Fixed(gemma3_fixed::ModelWeights),
}

struct Candle {
    model: Arch,
    device: Device,
}

impl Candle {
    fn load(path: &Path, arch: &str) -> Result<Candle> {
        #[cfg(feature = "cuda")]
        let device = Device::new_cuda(0)?;
        #[cfg(not(feature = "cuda"))]
        let device = Device::Cpu;
        let mut f = std::fs::File::open(path)?;
        let ct = gguf_file::Content::read(&mut f)?;
        use candle_transformers::models as m;
        // activation dtype of the MoE blocks: candle 0.11.1's moe_gemm_gguf
        // prefill path (CUDA) accepts only F16/BF16 and a V100 has no BF16, so
        // F16 there; F32 on the CPU
        let moe_dtype = if device.is_cuda() {
            DType::F16
        } else {
            DType::F32
        };
        let model = match arch {
            "qwen3" => Arch::Qwen3(m::quantized_qwen3::ModelWeights::from_gguf(
                ct, &mut f, &device,
            )?),
            "qwen3moe" => Arch::Qwen3Moe(qwen3_moe_cpu::GGUFQWenMoE::from_gguf(
                ct, &mut f, &device, moe_dtype,
            )?),
            "llama" => Arch::Llama(m::quantized_llama::ModelWeights::from_gguf(
                ct, &mut f, &device,
            )?),
            // SPIKE_GEMMA_FIX: the copy with GELU instead of SiLU
            "gemma3" if std::env::var_os("SPIKE_GEMMA_FIX").is_some() => {
                Arch::Gemma3Fixed(gemma3_fixed::ModelWeights::from_gguf(ct, &mut f, &device)?)
            }
            "gemma3" => Arch::Gemma3(m::quantized_gemma3::ModelWeights::from_gguf(
                ct, &mut f, &device,
            )?),
            _ => bail!("no candle model for architecture {arch:?} in this spike"),
        };
        Ok(Candle { model, device })
    }

    fn forward(&mut self, tokens: &[i32], pos: usize) -> Result<Vec<f32>> {
        let ids: Vec<u32> = tokens.iter().map(|&t| t as u32).collect();
        let x = Tensor::new(ids.as_slice(), &self.device)?.unsqueeze(0)?;
        let logits = match &mut self.model {
            Arch::Qwen3(m) => m.forward(&x, pos)?,
            Arch::Qwen3Moe(m) => m.forward(&x, pos)?,
            Arch::Llama(m) => m.forward(&x, pos)?,
            Arch::Gemma3(m) => m.forward(&x, pos)?,
            Arch::Gemma3Fixed(m) => m.forward(&x, pos)?,
        };
        Ok(logits.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?)
    }

    fn clear(&mut self) -> Result<()> {
        match &mut self.model {
            Arch::Qwen3(m) => m.clear_kv_cache(),
            Arch::Llama(m) => m.clear_kv_cache(),
            // starts a new cache at position 0 by itself
            Arch::Gemma3(_) | Arch::Gemma3Fixed(_) => {}
            Arch::Qwen3Moe(m) => m.clear_kv_cache(),
        }
        Ok(())
    }

    /// Teacher-forced: the prompt, then llama.cpp's own tokens one at a
    /// time; at each step, whether candle's top token is llama.cpp's next
    /// one, and how far below candle's top logit candle puts llama.cpp's
    /// token. A miss with a tiny gap is a near tie that rounding can flip; a
    /// miss with a wide one is a real difference.
    fn forced(&mut self, prompt: &[i32], theirs: &[i32]) -> Result<Vec<(bool, f32)>> {
        self.clear()?;
        let mut logits = self.forward(prompt, 0)?;
        let mut out = Vec::new();
        for (k, &t) in theirs.iter().enumerate() {
            let top = argmax(&logits);
            // how far below candle's top token llama.cpp's choice is
            let gap = logits[top as usize] - logits.get(t as usize).copied().unwrap_or(f32::MIN);
            out.push((top == t, gap));
            if k + 1 < theirs.len() {
                logits = self.forward(&[t], prompt.len() + k)?;
            }
        }
        Ok(out)
    }

    /// Greedy: the prompt in one forward pass, then one token at a time.
    fn greedy(&mut self, prompt: &[i32], n: usize) -> Result<Run> {
        self.clear()?;
        let t0 = Instant::now();
        let logits = self.forward(prompt, 0)?;
        let mut next = argmax(&logits);
        let prefill = t0.elapsed();
        let mut tokens = vec![next];
        let t1 = Instant::now();
        while tokens.len() < n {
            let logits = self.forward(&[next], prompt.len() + tokens.len() - 1)?;
            next = argmax(&logits);
            tokens.push(next);
        }
        Ok(Run {
            tokens,
            prefill,
            decode: t1.elapsed(),
        })
    }
}

/// The top token of the logits. Every model here returns the last
/// position's logits only.
fn argmax(logits: &[f32]) -> i32 {
    let mut best = 0;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best as i32
}

/// The shape of a random Qwen 3 MoE.
#[derive(Clone, Copy)]
struct Shape {
    embd: u64,
    heads: u64,
    kv_heads: u64,
    head_dim: u64,
    experts: u64,
    used: u64,
    ff: u64,
    layers: u64,
    quant: Quant,
}

/// How `tiny-moe` stores matrices (norms and the router stay F32).
#[derive(Clone, Copy, PartialEq)]
enum Quant {
    F32,
    Q8_0,
    /// Q4_K everywhere, by candle's own quantizer.
    Q4K,
    /// Like Q4_K_M: Q6_K for attn_v, ffn_down(_exps) and token_embd (which
    /// is also the output matrix here), Q4_K for the rest.
    Q4KM,
}

impl Shape {
    /// Small, F32: for checking agreement.
    const TINY: Shape = Shape {
        embd: 64,
        heads: 4,
        kv_heads: 2,
        head_dim: 32,
        experts: 8,
        used: 2,
        ff: 96,
        layers: 2,
        quant: Quant::F32,
    };

    /// Qwen3-30B-A3B's layer shape (128 experts, 8 used), Q8_0, with fewer
    /// layers: for CPU speed at the real matrix sizes.
    fn a3b(layers: u64) -> Shape {
        Shape {
            embd: 2048,
            heads: 32,
            kv_heads: 4,
            head_dim: 128,
            experts: 128,
            used: 8,
            ff: 768,
            layers,
            quant: Quant::Q8_0,
        }
    }
}

/// `values` as Q8_0 blocks: per 32 values, an f16 scale and 32 int8s.
fn q8_0(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 32 * 34);
    for block in values.chunks(32) {
        let amax = block.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        out.extend(block.iter().map(|v| (v * inv).round() as i8 as u8));
    }
    out
}

/// `values` quantized by candle's own quantizer, as GGUF bytes.
fn candle_quant(values: &[f32], dtype: GgmlDType) -> Vec<u8> {
    let t = Tensor::from_slice(values, values.len(), &Device::Cpu).expect("tensor");
    let q = QTensor::quantize(&t, dtype).expect("quantize");
    q.data().expect("data").to_vec()
}

/// A Qwen 3 MoE with random weights and the vocabulary of llama.cpp's
/// `ggml-vocab-qwen2.gguf`.
fn tiny_moe(out: &Path, sh: &Shape) -> Result<()> {
    use aie_gguf::{GgmlType, Value, write::Writer};
    let vocab = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../vendor/llama.cpp/models/ggml-vocab-qwen2.gguf");
    let v = aie_gguf::Gguf::open_header(&vocab)?;
    let n_vocab = v
        .get("tokenizer.ggml.tokens")
        .and_then(Value::as_array)
        .context("the vocabulary file has no tokenizer.ggml.tokens")?
        .len() as u64;
    let Shape {
        embd,
        heads,
        kv_heads,
        head_dim,
        experts,
        used,
        ff,
        layers,
        quant,
    } = *sh;
    let a = "qwen3moe";
    let k = |s: &str| format!("{a}.{s}");
    let mut w = Writer::new()
        .str("general.architecture", a)
        .str("general.name", "tiny random qwen3moe")
        .u32(k("block_count"), layers as u32)
        .u32(k("context_length"), 4096)
        .u32(k("embedding_length"), embd as u32)
        .u32(k("feed_forward_length"), ff as u32)
        .u32(k("expert_feed_forward_length"), ff as u32)
        .u32(k("expert_count"), experts as u32)
        .u32(k("expert_used_count"), used as u32)
        .u32(k("attention.head_count"), heads as u32)
        .u32(k("attention.head_count_kv"), kv_heads as u32)
        .u32(k("attention.key_length"), head_dim as u32)
        .u32(k("attention.value_length"), head_dim as u32)
        .kv(k("rope.freq_base"), Value::F32(1_000_000.0))
        .kv(k("attention.layer_norm_rms_epsilon"), Value::F32(1e-6));
    for (key, val) in &v.metadata {
        if key.starts_with("tokenizer.") {
            w = w.kv(key.clone(), val.clone());
        }
    }
    // xorshift: the same model every run
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut random = |dims: &[u64], scale: f32| -> Vec<f32> {
        let n: u64 = dims.iter().product();
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let u = (state >> 40) as f32 / (1u64 << 24) as f32; // [0, 1)
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    };
    let ones = |n: u64| -> Vec<f32> { vec![1.0; n as usize] };
    let s = |fan_in: u64| (3.0 / fan_in as f32).sqrt();
    let (q, kv) = (heads * head_dim, kv_heads * head_dim);
    let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = vec![
        (
            "token_embd.weight".into(),
            vec![embd, n_vocab],
            random(&[embd, n_vocab], 1.0),
        ),
        ("output_norm.weight".into(), vec![embd], ones(embd)),
    ];
    // encoded as they're made, so a big model never sits in memory as f32
    let add = |w: Writer, tensors: &mut Vec<(String, Vec<u64>, Vec<f32>)>| -> Writer {
        let mut w = w;
        for (name, dims, data) in tensors.drain(..) {
            // matrices (not norms, not the router) quantized when asked
            if quant != Quant::F32 && dims.len() > 1 && !name.contains("gate_inp") {
                let six = quant == Quant::Q4KM
                    && (name.contains("attn_v")
                        || name.contains("ffn_down")
                        || name.contains("token_embd"));
                let (id, bytes) = match (quant, six) {
                    (Quant::Q8_0, _) => (8, q8_0(&data)),
                    (_, true) => (14, candle_quant(&data, GgmlDType::Q6K)),
                    _ => (12, candle_quant(&data, GgmlDType::Q4K)),
                };
                w = w.tensor_data(name, GgmlType(id), &dims, bytes);
            } else {
                let bytes = data.iter().flat_map(|v| v.to_le_bytes()).collect();
                w = w.tensor_data(name, GgmlType::F32, &dims, bytes);
            }
        }
        w
    };
    w = add(w, &mut tensors);
    for l in 0..layers {
        let p = |n: &str| format!("blk.{l}.{n}");
        tensors.extend([
            (p("attn_norm.weight"), vec![embd], ones(embd)),
            (
                p("attn_q.weight"),
                vec![embd, q],
                random(&[embd, q], s(embd)),
            ),
            (
                p("attn_k.weight"),
                vec![embd, kv],
                random(&[embd, kv], s(embd)),
            ),
            (
                p("attn_v.weight"),
                vec![embd, kv],
                random(&[embd, kv], s(embd)),
            ),
            (
                p("attn_output.weight"),
                vec![q, embd],
                random(&[q, embd], s(q)),
            ),
            (p("attn_q_norm.weight"), vec![head_dim], ones(head_dim)),
            (p("attn_k_norm.weight"), vec![head_dim], ones(head_dim)),
            (p("ffn_norm.weight"), vec![embd], ones(embd)),
            (
                p("ffn_gate_inp.weight"),
                vec![embd, experts],
                random(&[embd, experts], s(embd)),
            ),
            (
                p("ffn_gate_exps.weight"),
                vec![embd, ff, experts],
                random(&[embd, ff, experts], s(embd)),
            ),
            (
                p("ffn_up_exps.weight"),
                vec![embd, ff, experts],
                random(&[embd, ff, experts], s(embd)),
            ),
            (
                p("ffn_down_exps.weight"),
                vec![ff, embd, experts],
                random(&[ff, embd, experts], s(ff)),
            ),
        ]);
        w = add(w, &mut tensors);
    }

    w.write_file(out)?;
    eprintln!("wrote {}", out.display());
    Ok(())
}
