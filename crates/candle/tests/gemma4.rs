//! Gemma 4 on the tiny model of `fixtures/goldens/` (see
//! `tools/goldens/gemma4_goldens.py`): sliding layers with a window of 8 and
//! narrow heads, full layers with wider heads, one KV head, values from the
//! key projection and proportional RoPE.

mod common;
#[path = "common/goldens.rs"]
mod goldens;
#[path = "common/llama_logits.rs"]
mod llama_logits;

use aie_backend::{Sampling, Session as _, Token};
use aie_candle::{BatchSeq, Devices, LoadOptions, Model, Place, Placement, predict};
use common::{argmax, serial};
use goldens::{Goldens, Tol, compare, compare_logits};
use std::path::PathBuf;
use std::sync::Arc;

/// As for the other architectures: keys and values are rounded to f16.
const TOL: Tol = Tol::new(5e-4, 5e-3);

fn path() -> PathBuf {
    goldens::dir().join("tiny-gemma4.gguf")
}

fn golden() -> Goldens {
    Goldens::load(&goldens::dir().join("tiny-gemma4.goldens.safetensors"))
}

fn tokens(g: &Goldens, name: &str) -> Vec<Token> {
    g.i64(name).iter().map(|&t| t as Token).collect()
}

fn load(placement: Option<Placement>) -> Arc<Model> {
    let opts = LoadOptions {
        placement,
        devices: Devices::all_cpu(),
        ..LoadOptions::with_threads(2)
    };
    Model::load(&path(), &opts).expect("candle loads tiny-gemma4")
}

#[test]
fn logits_match_transformers() {
    let _serial = serial();
    let (g, model) = (golden(), load(None));
    let vocab = g.config("vocab");
    let prefill = tokens(&g, "input_ids.prefill");
    let decode = tokens(&g, "input_ids.decode");
    let all = g.f32("prefill.logits");
    let last = &all[(prefill.len() - 1) * vocab..];

    let mut session = model.new_session(256);
    let ours = model.forward_logits(&mut session, &prefill).unwrap();
    compare_logits("tiny-gemma4 prefill", &ours, last, vocab, TOL);
    for (step, &t) in decode.iter().enumerate() {
        let ours = model.forward_logits(&mut session, &[t]).unwrap();
        let want = g.f32(&format!("decode.{step}.logits"));
        compare_logits(
            &format!("tiny-gemma4 decode {step}"),
            &ours,
            &want,
            vocab,
            TOL,
        );
    }

    // every position, one token at a time: far past the window
    let mut session = model.new_session(256);
    let mut ours = Vec::new();
    for &t in &prefill {
        ours.extend(model.forward_logits(&mut session, &[t]).unwrap());
    }
    compare_logits("tiny-gemma4 token by token", &ours, &all, vocab, TOL);
}

#[test]
fn every_block_matches_transformers() {
    let _serial = serial();
    let (g, model) = (golden(), load(None));
    let mut session = model.block_session(64).unwrap();
    let prefill = tokens(&g, "input_ids.prefill");
    let decode = tokens(&g, "input_ids.decode");
    let steps: Vec<(String, &[Token])> = std::iter::once(("prefill.".into(), &prefill[..]))
        .chain((0..decode.len()).map(|s| (format!("decode.{s}."), &decode[s..=s])))
        .collect();
    for layer in 0..model.layer_kinds().len() {
        for (prefix, toks) in &steps {
            for (sub, input, output) in [(0, "in", "mixer.out"), (1, "mlp.in", "mlp.out")] {
                let name = format!("{prefix}layer.{layer}.{input}");
                let mut x = g.rows(&name, 0, toks.len());
                // the attention golden is the layer's input, before its norm
                if sub == 0 {
                    x = model.sublayer_pre_norm(layer, sub, &x).unwrap();
                }
                let y = session.run(layer, sub, &x, toks).unwrap();
                let ours: Vec<f32> = y.flatten_all().unwrap().to_vec1().unwrap();
                let want = format!("{prefix}layer.{layer}.{output}");
                compare(&want, &ours, &g.f32(&want), TOL);
            }
        }
    }
}

#[test]
fn logits_match_llama_cpp() {
    let _serial = serial();
    let (g, model) = (golden(), load(None));
    let vocab = g.config("vocab");
    let prefill = tokens(&g, "input_ids.prefill");
    let decode = tokens(&g, "input_ids.decode");
    let llama = llama_logits::Llama::load(&path(), false);
    let (_, theirs) = llama.run(Default::default(), &prefill, Some(&decode), 0);
    let mut session = model.new_session(256);
    let mut feed = prefill.clone();
    for (step, want) in theirs.iter().enumerate() {
        let ours = model.forward_logits(&mut session, &feed).unwrap();
        compare_logits(&format!("llama.cpp, step {step}"), &ours, want, vocab, TOL);
        feed = vec![decode[step]];
    }
}

/// Prompts of different lengths, around the window and the cache's blocks,
/// decoded together give what each gives alone.
#[test]
fn batched_sequences_give_what_each_gives_alone() {
    let _serial = serial();
    let (g, model) = (golden(), load(None));
    let ids = tokens(&g, "input_ids.prefill");
    let prompts = [&ids[..5], &ids[3..20], &ids[..40]];
    let mut pool = model.new_batch_pool(3 * 256).unwrap();
    let mut seqs: Vec<BatchSeq> = prompts.iter().map(|_| BatchSeq::new()).collect();
    let mut feed: Vec<Vec<Token>> = prompts.iter().map(|p| p.to_vec()).collect();
    let mut got = vec![Vec::new(); prompts.len()];
    for _ in 0..10 {
        let mut work: Vec<_> = seqs
            .iter_mut()
            .zip(&feed)
            .map(|(s, t)| (s, t.as_slice(), true))
            .collect();
        let out = model.forward_batch_logits(&mut pool, &mut work).unwrap();
        for (i, l) in out.into_iter().enumerate() {
            let l = l.expect("logits");
            feed[i] = vec![argmax(&l) as Token];
            got[i].push(l);
        }
    }
    for (i, p) in prompts.iter().enumerate() {
        let mut session = model.new_session(256);
        let mut feed = p.to_vec();
        for (step, together) in got[i].iter().enumerate() {
            let alone = model.forward_logits(&mut session, &feed).unwrap();
            let what = format!("sequence {i}, step {step}");
            compare(&what, together, &alone, Tol::new(1e-4, 1e-3));
            feed = vec![argmax(together) as Token];
        }
    }
}

/// A second prompt that shares the start of the first rolls the cache back,
/// into the middle of a window, and gives what a fresh session gives.
#[test]
fn a_cached_prefix_gives_the_same_tokens() {
    let _serial = serial();
    let (g, model) = (golden(), load(None));
    let ids = tokens(&g, "input_ids.prefill");
    let second: Vec<Token> = [&ids[..19], &ids[30..40]].concat();
    let run = |s: &mut aie_candle::Session, p: &[Token]| {
        s.generate(p, 12, &Sampling::greedy(), &mut |_| true)
            .unwrap()
    };
    let mut warm = model.new_session(256);
    run(&mut warm, &ids);
    let (got, want) = (
        run(&mut warm, &second),
        run(&mut model.new_session(256), &second),
    );
    assert_eq!(got.reused_tokens, 19);
    assert_eq!(got.tokens, want.tokens);
}

#[test]
fn split_placement_and_the_estimate() {
    let _serial = serial();
    let g = golden();
    let prefill = tokens(&g, "input_ids.prefill");
    let logits = |m: &Arc<Model>| {
        let mut s = m.new_session(256);
        let mut out = m.forward_logits(&mut s, &prefill).unwrap();
        out.extend(m.forward_logits(&mut s, &prefill[..1]).unwrap());
        out
    };
    let whole = load(None);
    let want = logits(&whole);
    let shards = aie_gguf::open_shards(&path(), false).unwrap();
    let cpu = Placement::single(Place::Cpu);
    let mut split = cpu.clone();
    split.layer_home = vec![Place::Cpu, Place::Cuda(0), Place::Cuda(1), Place::Cuda(1)];
    split
        .by_tensor
        .insert("output_norm.weight".into(), Place::Cuda(1));
    for p in [cpu, split] {
        let model = load(Some(p.clone()));
        assert_eq!(logits(&model), want);
        assert_eq!(&predict(model.config(), &shards, &p), model.allocated());
    }
}
