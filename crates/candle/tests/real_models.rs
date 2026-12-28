//! The candle engine against llama.cpp on real models.
//!
//! Set `AIE_CANDLE_TEST_MODELS` to a list of GGUF paths (`:` between them on
//! Linux) to run this; without it the test does nothing. Run it with
//! `--release` and `-- --nocapture` to see the numbers: the models are real
//! sizes.
//!
//! Each model runs with its default model code (see the crate docs).
//!
//! For each model and prompt: llama.cpp generates 64 tokens greedily on the
//! CPU; candle is then fed the prompt and llama.cpp's tokens one at a time
//! ("teacher forced"), and at each step we check that its own top token is
//! the one llama.cpp chose. Quantized models are not bit-identical between
//! engines (the sums run in a different order), so a near tie can go either
//! way. What tells a near tie from a real difference is the gap: how far
//! below candle's top logit candle puts llama.cpp's token. (The Gemma 3 bug
//! the spike found gave misses of 3 to 12 logits.)
//!
//! Some models (the hybrid Qwen 4, with recurrent state) amplify rounding so
//! much that llama.cpp disagrees with itself by more than a near tie when
//! only the order of its sums changes. So llama.cpp is also teacher forced
//! with other settings (`VARIANTS`: a small batch, no flash attention,
//! repacked weights), which gives the noise baseline that `verdict` judges
//! candle against.

mod common;
#[path = "common/dump.rs"]
mod dump;
#[path = "common/llama_logits.rs"]
mod llama_logits;

use aie_backend::{Model as _, Token};
use common::{Kind, LlamaCpp, Remove, argmax, candle_greedy, serial, tiny};
use llama_logits::{Llama, Settings};
use std::path::Path;

const PROMPTS: &[&str] = &[
    "The capital of France is",
    "fn fibonacci(n: u64) -> u64 {\n    // returns the n-th Fibonacci number\n",
    "Three things to check before a long hike:\n1.",
];

/// llama.cpp's other runs: name, repacked weights, context settings.
const VARIANTS: &[(&str, bool, Settings)] = &[
    (
        "batch 4",
        false,
        Settings {
            n_batch: 4,
            flash_attn: true,
            f32_cache: false,
        },
    ),
    (
        "flash attention off",
        false,
        Settings {
            n_batch: 512,
            flash_attn: false,
            f32_cache: false,
        },
    ),
    (
        "repacked",
        true,
        Settings {
            n_batch: 512,
            flash_attn: true,
            f32_cache: false,
        },
    ),
];

const TOKENS: usize = 64;
const REQUIRED: usize = 56;
/// A miss wider than this, in logits, is more than a near tie (unless
/// llama.cpp's own misses on this model are wider).
const MAX_GAP: f32 = 0.5;
/// However noisy llama.cpp is, a wider miss than this fails.
const MAX_NOISY_GAP: f32 = 3.0;
/// A step where llama.cpp's top token leads by more than this is decided.
const DECIDED: f32 = 2.0;

/// Where a run's own top token isn't the reference's.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Misses {
    count: usize,
    /// The widest gap: the run's top logit less its logit for the
    /// reference's token.
    widest: f32,
}

fn misses(logits: &[Vec<f32>], tokens: &[Token]) -> Misses {
    let mut m = Misses::default();
    for (step, (l, &t)) in logits.iter().zip(tokens).enumerate() {
        common::assert_finite(&format!("step {step}"), l);
        let top = argmax(l);
        if top != t as usize {
            let gap = l[top] - l[t as usize];
            m.count += 1;
            m.widest = m.widest.max(gap);
        }
    }
    m
}

/// How far the top logit leads the second.
fn margin(logits: &[f32]) -> f32 {
    let top = argmax(logits);
    let second = logits
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != top)
        .map(|(_, &v)| v)
        .fold(f32::NEG_INFINITY, f32::max);
    logits[top] - second
}

/// The steps llama.cpp has decided (its top token leads by more than
/// `DECIDED`, and every variant agrees), and those of them `ours` misses.
fn decided(
    reference: &[Vec<f32>],
    variants: &[Vec<Vec<f32>>],
    ours: &[Vec<f32>],
    tokens: &[Token],
) -> (usize, Vec<usize>) {
    let (mut count, mut missed) = (0, Vec::new());
    for (i, &t) in tokens.iter().enumerate() {
        let t = t as usize;
        if margin(&reference[i]) > DECIDED && variants.iter().all(|v| argmax(&v[i]) == t) {
            count += 1;
            if argmax(&ours[i]) != t {
                missed.push(i);
            }
        }
    }
    (count, missed)
}

/// llama.cpp's disagreement with itself.
#[derive(Clone, Copy, Debug)]
struct Noise {
    /// Most misses of any variant on this prompt.
    prompt_misses: usize,
    /// Misses and widest miss over all prompts and variants of the model: a
    /// widest miss is a rare event, and 64 steps are too few to see it.
    model: Misses,
}

/// The rule, for one prompt of `n` steps, `ours` against the reference run:
///
/// - every decided step (see `decided`) must agree;
/// - at least `REQUIRED` of `TOKENS` steps must agree;
/// - every miss must be a near tie (gap under `MAX_GAP`). Only if llama.cpp
///   also misses on this model may candle's misses be wider: then up to 2
///   more misses per 64 steps than llama.cpp's worst variant on this prompt,
///   none wider than twice llama.cpp's widest (at least `MAX_GAP`, at most
///   `MAX_NOISY_GAP`).
///
/// Returns what broke it.
fn verdict(ours: Misses, noise: Noise, decided_missed: &[usize], n: usize) -> Vec<String> {
    let mut broken = Vec::new();
    if !decided_missed.is_empty() {
        broken.push(format!(
            "misses at steps {decided_missed:?}, where llama.cpp is more than {DECIDED} logits sure"
        ));
    }
    if ours.count > TOKENS - REQUIRED {
        broken.push(format!(
            "only {} of {n} tokens agree",
            n.saturating_sub(ours.count)
        ));
    }
    if ours.widest < MAX_GAP {
        return broken;
    }
    if noise.model.count == 0 {
        broken.push(format!(
            "a miss {:.3} logits wide is more than a near tie, and llama.cpp never misses",
            ours.widest
        ));
        return broken;
    }
    let count = noise.prompt_misses + 2 * n.div_ceil(64);
    let gap = (2.0 * noise.model.widest).clamp(MAX_GAP, MAX_NOISY_GAP);
    if ours.count > count {
        broken.push(format!(
            "{} misses, one a {:.3} gap; llama.cpp's noise allows {count} with such a gap",
            ours.count, ours.widest
        ));
    }
    if ours.widest > gap {
        broken.push(format!(
            "a miss {:.3} logits wide; llama.cpp's noise allows {gap:.3}",
            ours.widest
        ));
    }
    broken
}

#[test]
fn teacher_forced_agreement_on_real_models() {
    let Some(list) = std::env::var_os("AIE_CANDLE_TEST_MODELS") else {
        eprintln!("AIE_CANDLE_TEST_MODELS isn't set: no real models tried");
        return;
    };
    let _serial = serial();
    aie_candle::set_ggml_rounding(rounding_from_env());
    let mut failures = Vec::new();
    let steps = std::env::var("AIE_CANDLE_DUMP").ok();
    for path in std::env::split_paths(&list).filter(|p| !p.as_os_str().is_empty()) {
        match &steps {
            Some(n) => dump::dump(&path, n.parse().expect("AIE_CANDLE_DUMP is a step count")),
            None => compare(&path, &mut failures),
        }
    }
    // every prompt is reported before the test fails
    assert!(failures.is_empty(), "disagreements: {failures:#?}");
}

/// `AIE_CANDLE_GGML_ROUNDING` is a list of `gelu`, `rms` and `q` (see
/// `aie_candle::ggml`): our engine then does those sums as llama.cpp does.
fn rounding_from_env() -> u8 {
    use aie_candle::ggml;
    let list = std::env::var("AIE_CANDLE_GGML_ROUNDING").unwrap_or_default();
    list.split(',')
        .filter(|s| !s.is_empty())
        .fold(0, |flags, s| {
            flags
                | match s {
                    "gelu" => ggml::GELU,
                    "rms" => ggml::RMS,
                    "q" => ggml::F32_QUERIES,
                    other => panic!("AIE_CANDLE_GGML_ROUNDING: unknown {other:?}"),
                }
        })
}

/// `AIE_CANDLE_TEST_CODE=own` or `upstream` forces the model code (to compare
/// the two); unset, every model runs its default.
fn forced_code() -> Option<aie_candle::ModelCode> {
    match std::env::var("AIE_CANDLE_TEST_CODE").as_deref() {
        Ok("own") => Some(aie_candle::ModelCode::Own),
        Ok("upstream") => Some(aie_candle::ModelCode::Upstream),
        _ => None,
    }
}

/// llama.cpp's runs on one prompt.
struct Reference {
    prompt: Vec<Token>,
    tokens: Vec<Token>,
    logits: Vec<Vec<f32>>,
    /// The logits of each of `VARIANTS`, fed `tokens`.
    variants: Vec<Vec<Vec<f32>>>,
}

/// Runs llama.cpp on every prompt. One model is loaded at a time.
fn references(path: &Path, prompts: Vec<Vec<Token>>) -> Vec<Reference> {
    let llama = Llama::load(path, false);
    let mut refs: Vec<Reference> = prompts
        .into_iter()
        .map(|prompt| {
            let (tokens, logits) = llama.run(Settings::default(), &prompt, None, TOKENS);
            Reference {
                prompt,
                tokens,
                logits,
                variants: Vec::new(),
            }
        })
        .collect();
    let mut loaded = (false, llama);
    for &(_, repack, settings) in VARIANTS {
        if loaded.0 != repack {
            drop(loaded);
            loaded = (repack, Llama::load(path, repack));
        }
        for r in &mut refs {
            let (_, logits) = loaded.1.run(settings, &r.prompt, Some(&r.tokens), TOKENS);
            r.variants.push(logits);
        }
    }
    refs
}

fn compare(path: &Path, failures: &mut Vec<String>) {
    let name = path.file_name().unwrap().to_string_lossy().to_string();
    let opts = aie_candle::LoadOptions {
        model_code: forced_code(),
        ..Default::default()
    };
    // the tokenizer alone first, so both engines' weights aren't loaded while
    // llama.cpp runs
    let tokenizer = aie_tokenizer::Tokenizer::from_gguf(
        &aie_gguf::Gguf::open_header(path).expect("a GGUF file"),
    )
    .expect("the tokenizer loads");
    let prompts = PROMPTS
        .iter()
        .map(|text| tokenizer.tokenize(text, true).unwrap())
        .collect();
    let refs = references(path, prompts);

    let mut model_noise = Misses::default();
    for r in &refs {
        for v in &r.variants {
            let m = misses(v, &r.tokens);
            model_noise.count += m.count;
            model_noise.widest = model_noise.widest.max(m.widest);
        }
    }

    let model = aie_candle::Model::load(path, &opts).expect("candle loads the model");
    for (text, r) in PROMPTS.iter().zip(&refs) {
        assert_eq!(model.tokenize(text, true).unwrap(), r.prompt);
        let n = r.tokens.len();

        // teacher forced: after the prompt and each of llama.cpp's tokens
        // so far, is candle's top token llama.cpp's next one?
        let mut session = model.new_session(1024);
        let mut logits = vec![model.forward_logits(&mut session, &r.prompt).unwrap()];
        for &t in r.tokens.iter().take(n.saturating_sub(1)) {
            logits.push(model.forward_logits(&mut session, &[t]).unwrap());
        }
        let ours = misses(&logits, &r.tokens);
        let (sure, sure_missed) = decided(&r.logits, &r.variants, &logits, &r.tokens);
        let noise = Noise {
            prompt_misses: r
                .variants
                .iter()
                .map(|v| misses(v, &r.tokens).count)
                .max()
                .unwrap_or(0),
            model: model_noise,
        };

        // free running, for information: how far the two stay together
        let free = candle_greedy(&model, &r.prompt, TOKENS);
        let together = free
            .tokens
            .iter()
            .zip(&r.tokens)
            .take_while(|(a, b)| a == b)
            .count();
        eprintln!(
            "{name} ({:?} code) | {text:?} | teacher-forced {}/{n} (widest miss gap {:.3}) | \
             decided steps {}/{sure} | free-running identical for {together}/{n}",
            model.model_code(),
            n - ours.count,
            ours.widest,
            sure - sure_missed.len(),
        );
        for (&(variant, ..), v) in VARIANTS.iter().zip(&r.variants) {
            let m = misses(v, &r.tokens);
            eprintln!(
                "  llama.cpp, {variant}: {}/{n} (widest miss gap {:.3})",
                n - m.count,
                m.widest
            );
        }
        eprintln!(
            "  llama.cpp over all prompts: {} misses, widest {:.3}",
            model_noise.count, model_noise.widest
        );
        for why in verdict(ours, noise, &sure_missed, n) {
            failures.push(format!("{name}, {text:?}: {why}"));
        }
    }
}

#[test]
fn the_rule_allows_no_more_than_llama_cpps_noise() {
    let quiet = Noise {
        prompt_misses: 0,
        model: Misses::default(),
    };
    let noisy = |widest| Noise {
        prompt_misses: 1,
        model: Misses { count: 3, widest },
    };
    let ours = |count, widest| Misses { count, widest };
    let passes = |m, noise| verdict(m, noise, &[], 64).is_empty();
    // near ties, as before
    assert!(passes(ours(8, 0.49), quiet));
    assert!(!passes(ours(9, 0.1), quiet));
    assert!(!passes(ours(9, 0.1), noisy(2.0)));
    assert!(!passes(ours(1, 0.6), quiet));
    // wider misses, only as far as llama.cpp's noise goes
    assert!(passes(ours(1, 1.486), noisy(0.8)));
    assert!(!passes(ours(1, 1.486), noisy(0.353)));
    assert!(passes(ours(3, 1.0), noisy(0.8)));
    assert!(!passes(ours(4, 1.0), noisy(0.8)));
    assert!(!passes(ours(1, 3.1), noisy(2.3)));
    assert!(!passes(ours(1, f32::INFINITY), noisy(2.3)));
    // a decided step fails whatever the noise
    assert!(!verdict(ours(1, 0.1), noisy(2.0), &[5], 64).is_empty());

    // step 0 is decided; step 1 is close; on step 2 a variant disagrees
    let reference = [vec![5.0, 1.0], vec![2.0, 1.0], vec![5.0, 1.0]];
    let variant = vec![vec![5.0, 1.0], vec![2.0, 1.0], vec![1.0, 2.0]];
    let wrong = [vec![0.0, 1.0], vec![0.0, 1.0], vec![0.0, 1.0]];
    assert_eq!(
        decided(&reference, &[variant], &wrong, &[0, 0, 0]),
        (1, vec![0])
    );
}

/// The bindings-level runs against `aie_llama`'s greedy, on a tiny model (so
/// this runs without real models).
#[test]
fn llama_cpp_logits_give_its_greedy_tokens() {
    let _serial = serial();
    let Some(path) = tiny(Kind::Qwen3, Kind::Qwen3.default_vocab()) else {
        return;
    };
    let _remove = Remove(path.clone());
    let prompt: Vec<Token> = (10..30).collect();
    let want = LlamaCpp::load(&path).greedy(&prompt, 16);
    for &(variant, repack, settings) in VARIANTS {
        let llama = Llama::load(&path, repack);
        let (tokens, logits) = llama.run(settings, &prompt, None, 16);
        assert_eq!(tokens, want.tokens, "{variant}");
        assert_eq!(logits.len(), tokens.len());
        let (_, again) = llama.run(settings, &prompt, Some(&tokens), 16);
        assert_eq!(misses(&again, &tokens), Misses::default(), "{variant}");
    }
}
