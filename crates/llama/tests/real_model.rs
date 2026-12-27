//! End-to-end on a real model, CPU only: anatomy -> intent -> plan -> compile
//! -> load -> verify -> generate.
//!
//! Uses `AIE_TEST_MODEL` (a GGUF path), defaulting to Qwen3-0.6B Q8_0 pulled
//! into ~/aie-store by `cargo run -p aie-store --example pull -- ~/aie-store
//! hf.co/Qwen/Qwen3-0.6B-GGUF`. Skips if the file isn't there.

use aie_anatomy::{Anatomy, Subsystem};
use aie_gguf::Gguf;
use aie_llama::context::{Stop, Utf8Stream};
use aie_llama::pinned::PinOptions;
use aie_llama::verify::{self, Where};
use aie_llama::{Context, ContextParams, LoadOptions, Model, Sampling};
use aie_plan::llama::compile;
use aie_plan::{Amount, Engine, Intent, Share, Tier, plan};
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn model_path() -> Option<PathBuf> {
    let p = std::env::var_os("AIE_TEST_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var("HOME").unwrap())
                .join("aie-store/models/hf.co/Qwen/Qwen3-0.6B-GGUF/Q8_0/Qwen3-0.6B-Q8_0.gguf")
        });
    if p.exists() {
        Some(p)
    } else {
        eprintln!(
            "skipping: no test model at {} (set AIE_TEST_MODEL)",
            p.display()
        );
        None
    }
}

fn params() -> ContextParams {
    ContextParams {
        n_ctx: 1024,
        n_batch: 256,
        threads: 4,
        ..ContextParams::default()
    }
}

/// Load with a plan, check every weight is where the plan put it, return the model.
fn load_verified(path: &Path, a: &Anatomy, intent: &Intent) -> Arc<Model> {
    let p = plan(a, intent, 0).unwrap();
    let settings = compile(a, &p, 0).unwrap();
    let opts = LoadOptions {
        settings,
        pin: PinOptions {
            mlock: false,
            hugepages: true,
            ..Default::default()
        },
    };
    let m = Arc::new(Model::load(path, &opts).unwrap());
    let prompt = m
        .tokenize(
            "The quick brown fox jumps over the lazy dog. "
                .repeat(8)
                .as_str(),
            true,
        )
        .unwrap();
    let r = verify::check(
        &m,
        &params(),
        &prompt,
        a.parts.iter().map(|p| p.name.clone()),
    )
    .unwrap();
    let mismatches = r.compare(&p);
    assert!(
        mismatches.is_empty(),
        "{} tensors misplaced, e.g. {:?}",
        mismatches.len(),
        &mismatches[..mismatches.len().min(3)]
    );
    assert!(r.weights.len() + r.unseen.len() == a.parts.len());
    assert!(r.unseen.len() <= 2, "unverified: {:?}", r.unseen);
    m
}

fn greedy(m: &Arc<Model>, text: &str, n: usize) -> (String, Vec<i32>) {
    let mut ctx = Context::new(m.clone(), params()).unwrap();
    let prompt = m.tokenize(text, true).unwrap();
    let mut out = Utf8Stream::default();
    let mut s = String::new();
    let g = ctx
        .generate(&prompt, n, &Sampling::greedy(), |t| {
            s.push_str(&out.push(&m.piece(t)));
            true
        })
        .unwrap();
    s.push_str(&out.finish());
    assert!(matches!(g.stop, Stop::Length | Stop::EndOfText));
    (s, g.tokens)
}

#[test]
fn placements_are_honoured_and_output_is_identical() {
    let Some(path) = model_path() else { return };
    let a = Anatomy::from_gguf(&Gguf::open(&path).unwrap()).unwrap();
    assert!(a.is_supported());

    // 1. Everything in the mapped file except layers, which must be in RAM:
    //    the layers' tensors go to the Rust pinned buffer.
    let all_ram = Intent::all_on(Tier::Ram, 1024).resolved(Engine::Llama);
    // 2. Half the FFN stays in the mapped file (disk tier).
    let mut half = all_ram.clone();
    half.subsystems.insert(
        Subsystem::DenseFfn,
        vec![
            Share::new(Tier::Ram, Amount::Fraction(0.5)),
            Share::all(Tier::Disk),
        ],
    );
    // 3. Embeddings pinned too.
    let mut emb = half.clone();
    emb.embeddings = Some(Tier::Ram);

    let chat = "<|im_start|>user\nName three primary colours.<|im_end|>\n<|im_start|>assistant\n";
    let mut outputs = Vec::new();
    for intent in [&all_ram, &half, &emb] {
        let m = load_verified(&path, &a, intent);
        outputs.push(greedy(&m, chat, 24));
    }
    // CPU kernels are the same wherever the bytes live: identical tokens.
    assert_eq!(outputs[0].1, outputs[1].1);
    assert_eq!(outputs[0].1, outputs[2].1);
    assert!(!outputs[0].0.trim().is_empty());
    eprintln!("generated: {:?}", outputs[0].0);
}

#[test]
fn verify_catches_a_wrong_plan() {
    let Some(path) = model_path() else { return };
    let a = Anatomy::from_gguf(&Gguf::open(&path).unwrap()).unwrap();
    // Load everything in the mapped file, then compare against a plan that
    // claims the layers are pinned: every layer tensor must be reported.
    let m = Arc::new(Model::load(&path, &LoadOptions::cpu()).unwrap());
    let intent = Intent::all_on(Tier::Ram, 1024).resolved(Engine::Llama);
    let claimed = plan(&a, &intent, 0).unwrap();
    let prompt = m.tokenize("hello world", true).unwrap();
    let r = verify::check(
        &m,
        &params(),
        &prompt,
        a.parts.iter().map(|p| p.name.clone()),
    )
    .unwrap();
    let mm = r.compare(&claimed);
    let layer_tensors = a.parts.iter().filter(|p| p.layer.is_some()).count();
    assert!(
        mm.len() >= layer_tensors - 2,
        "{} of {layer_tensors}",
        mm.len()
    );
    assert!(
        mm.iter()
            .all(|x| x.planned == Tier::Ram && x.actual == Where::Tier(Tier::Disk))
    );
}

#[test]
fn tokens() {
    let Some(path) = model_path() else { return };
    let m = Model::load(&path, &LoadOptions::cpu()).unwrap();
    // chat templates are rendered by the worker (crates/worker/src/chat.rs)
    let text = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n";
    let toks = m.tokenize(text, true).unwrap();
    // each chat marker is one special token (Qwen3's <|im_start|> is
    // 151644, <|im_end|> 151645), not spelled out in ordinary ones
    let count = |id: i32| toks.iter().filter(|&&t| t == id).count();
    assert_eq!((count(151644), count(151645)), (2, 1), "{toks:?}");
    assert!(toks.len() < 16, "{toks:?}");
    let mut u = Utf8Stream::default();
    let round: String = toks.iter().map(|&t| u.push(&m.piece(t))).collect();
    assert!(round.contains("hi"));
    assert!(m.description().contains("qwen3"));
    // Ids outside the vocabulary: llama.cpp would throw; we return nothing.
    assert!(m.piece(-1).is_empty());
    assert!(m.piece(m.n_vocab() as i32).is_empty());
    assert!(m.piece(i32::MAX).is_empty());
}

#[test]
fn context_full_and_errors() {
    let Some(path) = model_path() else { return };
    let m = Arc::new(Model::load(&path, &LoadOptions::cpu()).unwrap());
    let mut ctx = Context::new(
        m.clone(),
        ContextParams {
            n_ctx: 64,
            n_batch: 64,
            threads: 4,
            ..Default::default()
        },
    )
    .unwrap();
    let prompt = m.tokenize("one two three", true).unwrap();
    let g = ctx
        .generate(&prompt, 1000, &Sampling::greedy(), |_| true)
        .unwrap();
    assert!(
        matches!(g.stop, Stop::ContextFull | Stop::EndOfText),
        "{:?}",
        g.stop
    );
    assert!(ctx.generate(&[], 4, &Sampling::greedy(), |_| true).is_err());
    // llama.cpp rounds n_ctx up (64 asked, more given); use what it gave
    let long = vec![prompt[0]; ctx.n_ctx() as usize + 1];
    assert!(
        ctx.generate(&long, 4, &Sampling::greedy(), |_| true)
            .is_err()
    );
    // a stop from the caller
    let g = ctx
        .generate(&prompt, 50, &Sampling::default(), |_| false)
        .unwrap();
    assert_eq!((g.stop, g.tokens.len()), (Stop::Caller, 1));
}

#[test]
fn dry_run_measures_without_allocating() {
    let Some(path) = model_path() else { return };
    let rows = aie_llama::fit::measure(&path, &LoadOptions::cpu(), &params()).unwrap();
    // no GPU here: weights and context are host memory
    let host: u64 = rows
        .iter()
        .filter(|r| r.kind != "device")
        .map(|r| r.model + r.context)
        .sum();
    let all: u64 = rows.iter().map(|r| r.model).sum();
    assert!(all > 500 << 20, "{rows:?}");
    assert!(host > 0, "{rows:?}");
}

#[test]
fn llama_cpp_fit_runs_and_resolves_to_a_plan() {
    let Some(path) = model_path() else { return };
    // No GPUs here: the fit has nothing to offload, but must run cleanly and
    // produce settings our resolver can read.
    let f = aie_llama::fit::fit(&path, 2048, 512, 512 << 20).unwrap();
    let a = Anatomy::from_gguf(&Gguf::open(&path).unwrap()).unwrap();
    let tiers = aie_plan::llama::resolve(&a, &f.settings).unwrap();
    assert_eq!(tiers.len(), a.parts.len());
    assert!(f.settings.n_ctx >= 512);
}

/// A hybrid model's KV estimate against what llama.cpp allocates (issue #9).
/// LFM2-350M has attention K/V in 6 of its 16 layers and a short-convolution
/// state in the other 10. Uses `AIE_TEST_HYBRID_MODEL`, defaulting to
/// LFM2-350M Q8_0 pulled into ~/aie-store; skips if the file isn't there.
#[test]
fn hybrid_kv_estimate_matches_llama_cpp() {
    let path = std::env::var_os("AIE_TEST_HYBRID_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var("HOME").unwrap())
                .join("aie-store/models/hf.co/LiquidAI/LFM2-350M-GGUF/Q8_0/LFM2-350M-Q8_0.gguf")
        });
    if !path.exists() {
        eprintln!("skipping: no hybrid test model at {}", path.display());
        return;
    }
    let a = Anatomy::from_gguf(&Gguf::open(&path).unwrap()).unwrap();
    let kv = a.kv.unwrap();
    assert!(kv.layers < a.layers, "{kv:?}");
    let ctx = params();
    let estimate: u64 = (0..a.layers)
        .map(|l| a.kv_bytes(l, u64::from(ctx.n_ctx), 2) + a.recurrent_bytes(l))
        .sum();
    let measured: u64 = aie_llama::fit::measure(&path, &LoadOptions::cpu(), &ctx)
        .unwrap()
        .iter()
        .map(|m| m.context)
        .sum();
    assert_eq!(estimate, measured);
}

#[test]
fn a_prompt_that_continues_the_last_reuses_its_cache() {
    let Some(path) = model_path() else { return };
    let m = Arc::new(Model::load(&path, &LoadOptions::cpu()).unwrap());
    let first = m
        .tokenize(
            "The capital of France is Paris. The capital of Spain is",
            true,
        )
        .unwrap();
    let longer = m
        .tokenize(
            "The capital of France is Paris. The capital of Spain is Madrid. The capital of Italy is",
            true,
        )
        .unwrap();
    let run = |ctx: &mut Context, prompt: &[i32]| {
        ctx.generate(prompt, 8, &Sampling::greedy(), |_| true)
            .unwrap()
    };
    // a fresh context: nothing to reuse
    let mut fresh = Context::new(m.clone(), params()).unwrap();
    let alone = run(&mut fresh, &longer);
    assert_eq!(alone.reused_tokens, 0);

    let mut ctx = Context::new(m.clone(), params()).unwrap();
    let g = run(&mut ctx, &first);
    let again = run(&mut ctx, &longer);
    // the cache holds the prompt and what was generated, bar the last
    // token (sampled but never decoded); the model may well have answered
    // "Madrid." itself, so that can be reused too
    let cached: Vec<i32> = first
        .iter()
        .chain(&g.tokens[..g.tokens.len() - 1])
        .copied()
        .collect();
    let shared = cached
        .iter()
        .zip(&longer)
        .take_while(|(a, b)| a == b)
        .count();
    assert!(shared >= first.len() - 1, "{shared}");
    // (all but the last prompt token, whose logits are needed)
    assert_eq!(again.reused_tokens, shared.min(longer.len() - 1));
    // and the answer is the one it gives on its own
    assert_eq!(again.tokens, alone.tokens);
    // a prompt that starts differently starts over
    let other = m.tokenize("Once upon a time", true).unwrap();
    let o = run(&mut ctx, &other);
    assert!(o.reused_tokens <= 1, "{}", o.reused_tokens);
    // the same prompt twice reuses all but its last token
    let twice = run(&mut ctx, &other);
    assert_eq!(twice.reused_tokens, other.len() - 1);
    assert_eq!(twice.tokens, o.tokens);
}
