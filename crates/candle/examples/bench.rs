//! Prefill and decode speed of a GGUF model on the CPU, for comparing the two
//! MoE paths (`--moe one-job` and `--moe per-expert`) in one binary.
//!
//! ```text
//! cargo run --release -p aie-candle --example bench -- model.gguf \
//!     [--prompt-tokens 64] [--gen 32] [--threads N] [--moe one-job|per-expert] [--rounds 2]
//! ```
//!
//! Always build with `--release`. One warm-up round runs first, untimed. The
//! `AIE_CANDLE_MOE` environment variable (`one-job` or `per-expert`) sets
//! `--moe` when the flag is absent. Candle fixes its thread pool at process
//! start from `CANDLE_NUM_THREADS` / `RAYON_NUM_THREADS`: to change the pool
//! set those in the environment (this program cannot, without unsafe code).
//! The count in effect is printed.

use aie_backend::{Model as _, Token};
use aie_candle::{LoadOptions, Model, MoeMode};
use std::path::PathBuf;
use std::time::Instant;

struct Args {
    path: PathBuf,
    prompt_tokens: usize,
    gen_tokens: usize,
    threads: Option<usize>,
    moe: MoeMode,
    rounds: usize,
}

fn parse_moe(s: &str) -> Result<MoeMode, String> {
    match s {
        "one-job" => Ok(MoeMode::OneJob),
        "per-expert" => Ok(MoeMode::PerExpert),
        _ => Err(format!("--moe takes one-job or per-expert, not {s:?}")),
    }
}

fn parse_args() -> Result<Args, String> {
    let mut path = None;
    let mut a = Args {
        path: PathBuf::new(),
        prompt_tokens: 64,
        gen_tokens: 32,
        threads: None,
        moe: MoeMode::OneJob,
        rounds: 2,
    };
    if let Ok(v) = std::env::var("AIE_CANDLE_MOE") {
        a.moe = parse_moe(&v)?;
    }
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = |name: &str| it.next().ok_or(format!("{name} needs a value"));
        let num = |s: String| s.parse::<usize>().map_err(|e| format!("{arg}: {e}"));
        match arg.as_str() {
            "--prompt-tokens" => a.prompt_tokens = num(value(&arg)?)?,
            "--gen" => a.gen_tokens = num(value(&arg)?)?,
            "--threads" => a.threads = Some(num(value(&arg)?)?),
            "--rounds" => a.rounds = num(value(&arg)?)?,
            "--moe" => a.moe = parse_moe(&value(&arg)?)?,
            _ if arg.starts_with("--") => return Err(format!("unknown option {arg}")),
            _ => path = Some(PathBuf::from(arg)),
        }
    }
    a.path = path.ok_or("usage: bench <gguf> [--prompt-tokens N] [--gen N] [--threads N] [--moe one-job|per-expert] [--rounds N]")?;
    Ok(a)
}

fn argmax(logits: &[f32]) -> Token {
    let mut best = 0;
    for (i, v) in logits.iter().enumerate() {
        if *v > logits[best] {
            best = i;
        }
    }
    best as Token
}

/// A fixed prompt of `n` tokens: one sentence, repeated.
fn prompt(model: &Model, n: usize) -> Vec<Token> {
    let sentence = "The quick brown fox jumps over the lazy dog while the river runs past the old stone mill. ";
    let mut text = String::new();
    loop {
        text.push_str(sentence);
        let t = model.tokenize(&text, true).expect("tokenize");
        if t.len() >= n {
            return t[..n].to_vec();
        }
    }
}

/// (prefill tokens/s, decode tokens/s) of one round.
fn round(model: &std::sync::Arc<Model>, prompt: &[Token], gen_n: usize) -> (f64, f64) {
    let mut session = model.new_session((prompt.len() + gen_n + 8) as u32);
    let t = Instant::now();
    let mut logits = model.forward_logits(&mut session, prompt).expect("prefill");
    let prefill = prompt.len() as f64 / t.elapsed().as_secs_f64();
    let t = Instant::now();
    for _ in 0..gen_n {
        let next = argmax(&logits);
        logits = model.forward_logits(&mut session, &[next]).expect("decode");
    }
    (prefill, gen_n as f64 / t.elapsed().as_secs_f64())
}

fn main() {
    let a = parse_args().unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2);
    });
    let opts = LoadOptions {
        threads: a.threads,
        moe: a.moe,
        ..Default::default()
    };
    let t = Instant::now();
    let model = Model::load(&a.path, &opts).expect("load");
    println!(
        "loaded in {:.1}s; moe {:?}; candle threads {}; prompt {} tokens, generate {}",
        t.elapsed().as_secs_f64(),
        a.moe,
        candle_core::utils::get_num_threads(),
        a.prompt_tokens,
        a.gen_tokens
    );
    let p = prompt(&model, a.prompt_tokens);
    round(&model, &p, a.gen_tokens.min(4)); // warm-up
    println!("round  prefill tok/s  decode tok/s");
    let (mut sp, mut sd) = (0.0, 0.0);
    for r in 1..=a.rounds {
        let (pf, dc) = round(&model, &p, a.gen_tokens);
        println!("{r:>5}  {pf:>13.1}  {dc:>12.2}");
        sp += pf;
        sd += dc;
    }
    let n = a.rounds.max(1) as f64;
    println!(" mean  {:>13.1}  {:>12.2}", sp / n, sd / n);
}
