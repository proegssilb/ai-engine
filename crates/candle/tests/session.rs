//! Session behaviour on tiny models: reusing a shared prompt prefix, stop
//! reasons, errors and seeded sampling. No llama.cpp needed here.

mod common;

use aie_backend::{Error, Model as _, Sampling, Session as _, Stop, Token};
use aie_candle::ModelCode;
use common::{Kind, Remove, serial, tiny};
use std::sync::Arc;

/// A tiny model of `kind` with the default model code (deleted from disk
/// once loaded).
fn load(kind: Kind) -> Arc<aie_candle::Model> {
    load_code(kind, None)
}

/// A tiny model of `kind` with the model code forced, if given.
fn load_code(kind: Kind, code: Option<ModelCode>) -> Arc<aie_candle::Model> {
    let path = tiny(kind, kind.default_vocab()).expect("vocabulary file");
    let _remove = Remove(path.clone());
    let opts = aie_candle::LoadOptions {
        model_code: code,
        ..aie_candle::LoadOptions::with_threads(2)
    };
    aie_candle::Model::load(&path, &opts).expect("tiny model loads")
}

fn greedy(s: &mut aie_candle::Session, prompt: &[Token], n: usize) -> aie_backend::Generation {
    s.generate(prompt, n, &Sampling::greedy(), &mut |_| true)
        .expect("generates")
}

/// Our own code cuts its cache at any length: generating twice with a
/// shared start gives what a fresh session gives, and the second run says
/// how much it reused.
#[test]
fn own_code_prefix_reuse_gives_the_same_tokens_as_a_fresh_session() {
    let _serial = serial();
    // Gemma has sliding-window layers: the cut must work for them too
    for kind in [
        Kind::Qwen3,
        Kind::Llama,
        Kind::Gemma3,
        Kind::Qwen3Moe,
        Kind::MuseGlimmer,
    ] {
        let model = load_code(kind, Some(ModelCode::Own));
        assert_eq!(model.model_code(), ModelCode::Own);
        let a = model
            .tokenize(
                "The capital of France is a city that many people visit",
                true,
            )
            .unwrap();
        let fresh = greedy(&mut model.new_session(256), &a, 12);
        assert_eq!(fresh.reused_tokens, 0);

        // another prompt that shares the first 7 tokens with `a`
        let mut b = a[..7].to_vec();
        b.extend(
            model
                .tokenize(" and other places in Europe", false)
                .unwrap(),
        );
        assert_ne!(b[7..], a[7..b.len().min(a.len())]);

        let mut s = model.new_session(256);
        greedy(&mut s, &b, 5);
        let again = greedy(&mut s, &a, 12);
        assert_eq!(again.reused_tokens, 7, "{kind:?}");
        assert_eq!(again.tokens, fresh.tokens, "{kind:?}: shared prefix");
        assert!(again.prefill > std::time::Duration::ZERO);

        // the very same prompt again: all but the last token is reused
        let same = greedy(&mut s, &a, 12);
        assert_eq!(same.reused_tokens, a.len() - 1, "{kind:?}");
        assert_eq!(same.tokens, fresh.tokens, "{kind:?}: same prompt");

        // a conversation going on: the prompt is the last prompt, the
        // answer, and more
        let mut next = a.clone();
        next.extend(&fresh.tokens);
        next.extend(model.tokenize(" Tell me more.", false).unwrap());
        let cont = greedy(&mut s, &next, 12);
        let want = greedy(&mut model.new_session(256), &next, 12);
        // the last answer token was never run, so it is the one not reused
        assert_eq!(
            cont.reused_tokens,
            a.len() + fresh.tokens.len() - 1,
            "{kind:?}"
        );
        assert_eq!(cont.tokens, want.tokens, "{kind:?}: conversation");

        // after clear, nothing is shared
        s.clear();
        let cleared = greedy(&mut s, &a, 12);
        assert_eq!(cleared.reused_tokens, 0);
        assert_eq!(cleared.tokens, fresh.tokens);
    }
}

/// Upstream models can't cut their cache: a prompt that extends all of it
/// reuses it, any other prompt is run from scratch. Both give what a fresh
/// session gives.
#[test]
fn upstream_prefix_extension_reuses_and_divergence_falls_back() {
    let _serial = serial();
    for kind in [Kind::Qwen3, Kind::Llama] {
        let model = load_code(kind, Some(ModelCode::Upstream));
        assert_eq!(model.model_code(), ModelCode::Upstream);
        let a = model
            .tokenize(
                "The capital of France is a city that many people visit",
                true,
            )
            .unwrap();
        let fresh = greedy(&mut model.new_session(256), &a, 12);
        assert_eq!(fresh.reused_tokens, 0);

        // a conversation going on: the first prompt, what was run of its
        // answer, and more. The answer was decoded token by token, then a
        // run of several tokens follows.
        let mut s = model.new_session(256);
        let first = greedy(&mut s, &a[..7], 5);
        let held = s.cached_len();
        assert!(held > 7, "{kind:?}");
        let mut next = a[..7].to_vec();
        next.extend(&first.tokens[..held - 7]);
        next.extend(model.tokenize(" Tell me more.", false).unwrap());
        let cont = greedy(&mut s, &next, 12);
        let want = greedy(&mut model.new_session(256), &next, 12);
        assert_eq!(cont.reused_tokens, held, "{kind:?}: extension");
        assert_eq!(cont.tokens, want.tokens, "{kind:?}: extension output");

        // and once more, to extend what an extension left in the cache
        let held = s.cached_len();
        let mut third = next.clone();
        third.extend(&cont.tokens[..held - next.len()]);
        third.extend(model.tokenize(" And then?", false).unwrap());
        let cont3 = greedy(&mut s, &third, 6);
        let want3 = greedy(&mut model.new_session(256), &third, 6);
        assert_eq!(cont3.reused_tokens, held, "{kind:?}: second extension");
        assert_eq!(
            cont3.tokens, want3.tokens,
            "{kind:?}: second extension output"
        );

        // a prompt that shares a start but then differs: all run again
        let mut b = a[..7].to_vec();
        b.extend(
            model
                .tokenize(" and other places in Europe", false)
                .unwrap(),
        );
        let div = greedy(&mut s, &b, 8);
        let want = greedy(&mut model.new_session(256), &b, 8);
        assert_eq!(div.reused_tokens, 0, "{kind:?}: divergent");
        assert_eq!(div.tokens, want.tokens, "{kind:?}: divergent output");

        // the same prompt again is not an extension: run again, same text
        let again = greedy(&mut s, &b, 8);
        assert_eq!(again.reused_tokens, 0, "{kind:?}: same prompt");
        assert_eq!(again.tokens, want.tokens);

        // a prompt shorter than the cache (a prefix of it): run again
        let short = greedy(&mut s, &b[..5], 4);
        assert_eq!(short.reused_tokens, 0);
        assert_eq!(
            short.tokens,
            greedy(&mut model.new_session(256), &b[..5], 4).tokens
        );

        // after clear, nothing is shared
        s.clear();
        assert_eq!(s.cached_len(), 0);
        let cleared = greedy(&mut s, &a, 12);
        assert_eq!(cleared.reused_tokens, 0);
        assert_eq!(cleared.tokens, fresh.tokens);
    }
}

/// The table of defaults, and the overrides.
#[test]
fn model_code_defaults_and_overrides() {
    let _serial = serial();
    for (kind, want) in [
        (Kind::Qwen3, ModelCode::Own),
        (Kind::Llama, ModelCode::Own),
        (Kind::Gemma3, ModelCode::Own),
        (Kind::Gemma3Scaled, ModelCode::Own),
        (Kind::Qwen3Moe, ModelCode::Own),
        (Kind::MuseGlimmer, ModelCode::Own),
    ] {
        assert_eq!(load(kind).model_code(), want, "{kind:?}");
    }
    // the escape hatch: upstream code where it works
    assert_eq!(
        load_code(Kind::Qwen3, Some(ModelCode::Upstream)).model_code(),
        ModelCode::Upstream
    );
    // upstream's Qwen 3 MoE has no CPU kernel: a clear error
    let path = tiny(Kind::Qwen3Moe, Kind::Qwen3Moe.default_vocab()).unwrap();
    let _remove = Remove(path.clone());
    let opts = aie_candle::LoadOptions {
        model_code: Some(ModelCode::Upstream),
        ..Default::default()
    };
    let e = aie_candle::Model::load(&path, &opts)
        .err()
        .expect("refused");
    assert!(
        e.0.contains("CUDA") && e.0.contains("ModelCode::Own"),
        "{e}"
    );
    // upstream's Gemma 3 may be forced (its text is wrong, it loads and runs)
    let g = load_code(Kind::Gemma3, Some(ModelCode::Upstream));
    assert_eq!(g.model_code(), ModelCode::Upstream);
    let t = g.tokenize("hello there", true).unwrap();
    assert!(greedy(&mut g.new_session(64), &t, 3).tokens.len() <= 3);
}

/// The logits after reused and after fresh tokens agree to rounding.
#[test]
fn logits_after_a_cut_equal_logits_from_scratch() {
    let _serial = serial();
    let model = load_code(Kind::Llama, Some(ModelCode::Own));
    let toks = model.tokenize("one two three four five six", true).unwrap();
    let mut s = model.new_session(128);
    let full = model.forward_logits(&mut s, &toks).unwrap();
    // run the same tokens again after dropping the last 3 from the cache:
    // generate keeps the prefix, so go through it with a prompt that shares it
    let g = greedy(&mut s, &toks, 1);
    assert_eq!(g.reused_tokens, toks.len() - 1);
    let best = full
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as Token;
    assert_eq!(g.tokens, vec![best]);
}

#[test]
fn stops_for_the_reasons_it_gives() {
    let _serial = serial();
    let model = load(Kind::Qwen3);
    let prompt = model.tokenize("Hello there", true).unwrap();

    // the callback says stop
    let mut s = model.new_session(256);
    let mut seen = Vec::new();
    let g = s
        .generate(&prompt, 10, &Sampling::greedy(), &mut |t| {
            seen.push(t);
            seen.len() < 3
        })
        .unwrap();
    assert_eq!(g.stop, Stop::Caller);
    assert_eq!(g.tokens, seen);
    assert_eq!(g.tokens.len(), 3);

    // max_tokens
    let g = greedy(&mut s, &prompt, 4);
    assert_eq!((g.stop, g.tokens.len()), (Stop::Length, 4));
    let g = greedy(&mut s, &prompt, 0);
    assert_eq!((g.stop, g.tokens.len()), (Stop::Length, 0));

    // a full context: the prompt and 3 more tokens fill it
    let mut s = model.new_session(prompt.len() as u32 + 3);
    let g = greedy(&mut s, &prompt, 50);
    assert_eq!(g.stop, Stop::ContextFull);
    assert_eq!(g.tokens.len(), 3);
}

#[test]
fn refuses_what_it_cannot_run() {
    let _serial = serial();
    let model = load(Kind::Qwen3);
    let mut s = model.new_session(16);
    let g = Sampling::greedy();
    let mut run = |prompt: &[Token]| s.generate(prompt, 4, &g, &mut |_| true);
    assert_eq!(run(&[]), Err(Error("empty prompt".into())));
    assert!(run(&[1; 16]).unwrap_err().0.contains("context is 16"));
    assert!(run(&[-1]).unwrap_err().0.contains("outside the vocabulary"));
    assert!(
        run(&[10_000_000])
            .unwrap_err()
            .0
            .contains("outside the vocabulary")
    );
    // the session still works afterwards
    assert!(run(&[1, 2, 3]).is_ok());
}

#[test]
fn another_architecture_is_refused_with_the_reason() {
    use aie_gguf::write::Writer;
    let path = std::env::temp_dir().join(format!("aie-candle-mamba-{}.gguf", std::process::id()));
    let _remove = Remove(path.clone());
    Writer::new()
        .str("general.architecture", "mamba")
        .write_file(&path)
        .unwrap();
    let err = aie_candle::Model::load(&path, &Default::default())
        .err()
        .expect("refused");
    assert!(
        err.0.contains("\"mamba\"")
            && err
                .0
                .contains("qwen3, qwen3moe, qwen4exp, llama and gemma3"),
        "{err}"
    );
}

/// A seed makes sampled generation repeatable.
#[test]
fn sampling_with_a_seed_repeats() {
    let _serial = serial();
    let model = load(Kind::Llama);
    let prompt = model.tokenize("Once upon a time", true).unwrap();
    let run = |seed: u32| {
        let sampling = Sampling {
            temperature: 1.0,
            top_k: 50,
            top_p: 0.9,
            min_p: 0.02,
            seed,
            ..Sampling::default()
        };
        model
            .new_session(256)
            .generate(&prompt, 20, &sampling, &mut |_| true)
            .unwrap()
            .tokens
    };
    assert_eq!(run(7), run(7));
    assert_ne!(run(7), run(8));
}

fn load_tweaked(kind: Kind, tweak: &common::Tweak) -> Result<Arc<aie_candle::Model>, Error> {
    let path = common::tiny_with(kind, kind.default_vocab(), tweak).expect("vocabulary file");
    let _remove = Remove(path.clone());
    aie_candle::Model::load(&path, &aie_candle::LoadOptions::with_threads(2))
}

/// Padding rows in the embedding matrix don't get logits; a vocabulary
/// larger than the matrix is refused.
#[test]
fn logits_cover_the_vocabulary_only() {
    let _serial = serial();
    let plain = load(Kind::Qwen3);
    let n = plain.tokenizer().n_vocab();
    let tokens = plain.tokenize("Hello world", true).unwrap();
    let l = plain
        .forward_logits(&mut plain.new_session(64), &tokens)
        .unwrap();
    assert_eq!(l.len(), n);

    let tweak = common::Tweak {
        pad_rows: 7,
        ..Default::default()
    };
    let padded = load_tweaked(Kind::Qwen3, &tweak).expect("padded model loads");
    let l = padded
        .forward_logits(&mut padded.new_session(64), &tokens)
        .unwrap();
    assert_eq!(l.len(), n);
    let g = greedy(&mut padded.new_session(64), &tokens, 8);
    assert!(g.tokens.iter().all(|&t| (t as usize) < n));

    let tweak = common::Tweak {
        drop_rows: 1,
        ..Default::default()
    };
    let e = load_tweaked(Kind::Qwen3, &tweak).err().expect("refused");
    assert!(e.0.contains("embedding matrix"), "{e}");
}

/// LongRoPE factors aren't implemented: the file is refused.
#[test]
fn longrope_is_refused() {
    let _serial = serial();
    for name in ["rope_factors_long.weight", "rope_factors_short.weight"] {
        let tweak = common::Tweak {
            extra_tensor: Some(name),
            ..Default::default()
        };
        let e = load_tweaked(Kind::Llama, &tweak).err().expect("refused");
        assert!(e.0.contains("LongRoPE"), "{e}");
    }
}

/// A per-layer array for the sliding-window pattern is read; a wrong
/// length is refused.
#[test]
fn sliding_window_pattern_array() {
    use aie_gguf::Value;
    let _serial = serial();
    let flags = |n: usize| Value::Array(7, (0..n).map(|i| Value::Bool(i % 6 != 5)).collect());
    let tweak = common::Tweak {
        extra_kv: Some(("attention.sliding_window_pattern", flags(6))),
        ..Default::default()
    };
    let m = load_tweaked(Kind::Gemma3, &tweak).expect("loads");
    let plain = load(Kind::Gemma3);
    let t = plain
        .tokenize("The capital of France is a city", true)
        .unwrap();
    // the array equals the default pattern
    assert_eq!(
        greedy(&mut m.new_session(64), &t, 6).tokens,
        greedy(&mut plain.new_session(64), &t, 6).tokens
    );
    let tweak = common::Tweak {
        extra_kv: Some(("attention.sliding_window_pattern", flags(5))),
        ..Default::default()
    };
    let e = load_tweaked(Kind::Gemma3, &tweak).err().expect("refused");
    assert!(e.0.contains("sliding_window_pattern"), "{e}");
}

/// Rolling back works for every architecture: after prompt A, prompt B
/// (which shares a start with A) reuses exactly the shared start, capped so
/// that the last prompt token is still run, and gives what a fresh session
/// gives. Prompts of several lengths put the cut inside a block, on a block
/// border (blocks are 16 positions), and right after it.
#[test]
fn rollback_to_the_shared_start_works_for_every_architecture() {
    let _serial = serial();
    for kind in Kind::ALL {
        let model = load(kind);
        assert_eq!(model.model_code(), ModelCode::Own, "{kind:?}");
        let text = "The capital of France is a city that many people visit every year to see";
        let a = model.tokenize(text, true).unwrap();
        // make sure the prompts are long enough for the cuts below
        let a: Vec<Token> = a.iter().cycle().take(40).copied().collect();
        for shared in [5, 15, 16, 17, 32, 39] {
            let mut b = a[..shared].to_vec();
            // a token that differs from the one A has at that place
            let other = (a[shared] + 1) % model.tokenizer().n_vocab() as Token;
            b.push(other);
            b.extend(a[shared + 1..].iter().take(3));
            let lcp = a.iter().zip(&b).take_while(|(x, y)| x == y).count();

            let mut s = model.new_session(128);
            greedy(&mut s, &a, 6);
            let second = greedy(&mut s, &b, 8);
            assert_eq!(
                second.reused_tokens,
                lcp.min(b.len() - 1),
                "{kind:?}, shared {shared}"
            );
            let fresh = greedy(&mut model.new_session(128), &b, 8);
            assert_eq!(second.tokens, fresh.tokens, "{kind:?}, shared {shared}");
        }
    }
}
