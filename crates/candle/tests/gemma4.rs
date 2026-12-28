//! Gemma 4 on the tiny model of `fixtures/goldens/` (see
//! `tools/goldens/gemma4_goldens.py`): sliding layers with a window of 8 and
//! narrow heads, full layers with wider heads, one KV head, values from the
//! key projection and proportional RoPE.

mod common;
#[path = "common/goldens.rs"]
mod goldens;
#[path = "common/llama_logits.rs"]
mod llama_logits;

use aie_backend::{EmbedSpan, Engine as _, Request, Sampling, Session as _, SpanKind, Token};
use aie_candle::audio::Embedder;
use aie_candle::{BatchOptions, BatchSeq, Devices, LoadOptions, Model, Place, Placement, predict};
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

fn audio_file(name: &str) -> PathBuf {
    goldens::dir().join(format!("tiny-gemma4-audio{name}"))
}

fn mmproj() -> PathBuf {
    audio_file("-mmproj.gguf")
}

/// The golden recording's span, embedded by us, in the golden prompt.
fn recording(g: &Goldens, embedder: &Embedder, samples: &[f32]) -> EmbedSpan {
    let ids = tokens(g, "audio.input_ids");
    let tokens = embedder.tokens(samples.len());
    // the first of its run of placeholders: after `<|audio>`
    let placeholder = (g.config("vocab") - 2) as Token;
    let start = ids.iter().position(|&t| t == placeholder).unwrap();
    EmbedSpan {
        start,
        kind: SpanKind::Audio { tokens },
        id: [samples[0].to_bits() as u8; 32],
        embeddings: embedder.embed(samples).unwrap().into(),
    }
}

#[test]
fn a_recording_matches_transformers() {
    let _serial = serial();
    let g = Goldens::load(&audio_file(".goldens.safetensors"));
    let opts = LoadOptions {
        devices: Devices::all_cpu(),
        ..LoadOptions::with_threads(2)
    };
    let model = Model::load(&audio_file(".gguf"), &opts).unwrap();
    let embedder = Embedder::load(&mmproj(), &model).unwrap();
    let header = aie_gguf::Gguf::open_header(mmproj()).unwrap();
    assert!(aie_candle::audio::in_file(&header));
    assert_eq!(
        aie_candle::audio::weight_bytes(&header),
        Some(embedder.host_bytes())
    );

    // the reference's extractor pads the last frame with zeros
    let samples = g.f32("audio.samples");
    let n = embedder.tokens(samples.len());
    assert_eq!(n, 7);
    assert_eq!(g.f32("audio.frames").len(), embedder.frames(&samples).len());
    let span = recording(&g, &embedder, &samples);
    compare(
        "audio embeddings",
        &span.embeddings,
        &g.f32("audio.embeddings"),
        Tol::new(1e-5, 1e-4),
    );

    let vocab = g.config("vocab");
    let ids = tokens(&g, "audio.input_ids");
    let mut pool = model.new_batch_pool(256).unwrap();
    let mut seq = BatchSeq::new();
    seq.set_images(vec![span.clone()]);
    let mut work = [(&mut seq, &ids[..], true)];
    let logits = model.forward_batch_logits(&mut pool, &mut work).unwrap();
    compare_logits(
        "audio prompt",
        logits[0].as_ref().unwrap(),
        &g.f32("audio.logits"),
        vocab,
        TOL,
    );

    // and served, where the same clip is reused and another one of the same
    // length is not
    let engine = model
        .batcher(BatchOptions {
            n_ctx: 256,
            ..BatchOptions::default()
        })
        .unwrap();
    let reply = tokens(&g, "audio.reply");
    let run = |span: &EmbedSpan| {
        let (tx, rx) = std::sync::mpsc::channel();
        engine
            .submit(Request {
                prompt: ids.clone(),
                spans: vec![span.clone()],
                max_tokens: reply.len(),
                sampling: Sampling::greedy(),
                constraint: None,
                cache_key: Some(1),
                retain: true,
                cancel: Arc::default(),
                on_token: Box::new(|_| true),
                done: Box::new(move |r| {
                    let _ = tx.send(r);
                }),
            })
            .unwrap();
        rx.recv().unwrap().unwrap()
    };
    assert_eq!(run(&span).tokens, reply);
    let again = run(&span);
    assert_eq!(again.tokens, reply);
    assert_eq!(again.reused_tokens, ids.len() - 1);

    let quieter: Vec<f32> = samples.iter().rev().copied().collect();
    let other = recording(&g, &embedder, &quieter);
    assert_eq!(other.kind, span.kind);
    assert_ne!(other.id, span.id);
    assert_eq!(run(&other).reused_tokens, span.start);
}
