//! Models with sliding layers, whose cache gives back what left the window:
//! tiny Gemma 3 and Gemma 4 models with a window of 8, on texts many times
//! that. The reference is one pass over the whole text, which reads every
//! key and masks what is outside the window.

mod common;

use aie_backend::{Engine as _, Request, Sampling, Session as _, Token};
use aie_candle::{BatchOptions, BatchSeq, Batcher, LoadOptions, Model, ModelCode};
use common::{Kind, Remove, argmax, serial, tiny};
use std::sync::Arc;
use std::sync::mpsc;
use std::time::Duration;

fn options() -> LoadOptions {
    LoadOptions {
        model_code: Some(ModelCode::Own),
        ..LoadOptions::with_threads(2)
    }
}

fn models() -> [(&'static str, Arc<Model>); 3] {
    let path = tiny(Kind::Gemma3, "llama-spm").expect("vocabulary file");
    let _remove = Remove(path.clone());
    let gemma3 = Model::load(&path, &options()).expect("tiny gemma3");
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/goldens/tiny-gemma4.gguf");
    let gemma4 = Model::load(&path, &options()).expect("tiny gemma4");
    let path = tiny(Kind::MuseGlimmer, Kind::MuseGlimmer.default_vocab()).expect("vocabulary file");
    let _remove = Remove(path.clone());
    let muse_glimmer = Model::load(&path, &options()).expect("tiny muse-glimmer");
    [
        ("gemma3", gemma3),
        ("gemma4", gemma4),
        ("muse-glimmer", muse_glimmer),
    ]
}

fn prompt(model: &Model, n: usize, salt: usize) -> Vec<Token> {
    let v = model.tokenizer().n_vocab().min(200);
    (0..n)
        .map(|i| (3 + (i * 37 + i / 7 + salt * 11) % (v - 3)) as Token)
        .collect()
}

/// The logits after `tokens` in one pass, in which nothing is given back.
fn whole(model: &Arc<Model>, tokens: &[Token]) -> Vec<f32> {
    let mut s = model.new_session(1024);
    model.forward_logits(&mut s, tokens).unwrap()
}

/// The widest relative logit difference two computations of the same logits
/// may have: the rounding these random models take (the f16 KV cache above
/// all). Muse-Glimmer's post-norms run at eps 1e-8, which makes its logits
/// more sensitive to that rounding; greedy agreement with llama.cpp
/// (`tiny_parity`) is what covers its math.
fn tol(name: &str) -> f32 {
    if name == "muse-glimmer" { 1e-3 } else { 3e-4 }
}

/// Two computations of the same logits: the same choice, and no further
/// apart than rounding takes these random models. `name` picks the
/// tolerance ([`tol`]); `what` names the case in the message.
fn same(got: &[f32], want: &[f32], name: &str, what: &str) {
    let scale = want.iter().fold(1.0f32, |m, x| m.max(x.abs()));
    let diff = got
        .iter()
        .zip(want)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(diff <= tol(name) * scale, "{what}: {diff} of {scale}");
    assert_eq!(argmax(got), argmax(want), "{what}");
}

fn greedy(s: &mut aie_candle::Session, p: &[Token]) -> (usize, Vec<Token>) {
    let g = s
        .generate(p, 40, &Sampling::greedy(), &mut |_| true)
        .unwrap();
    (g.reused_tokens, g.tokens)
}

#[test]
fn a_long_decode_reads_what_one_pass_does() {
    let _serial = serial();
    for (name, model) in models() {
        let ids = prompt(&model, 400, 0);
        let mut s = model.new_session(1024);
        let mut at = 70;
        model.forward_logits(&mut s, &ids[..at]).unwrap();
        while at < ids.len() {
            let got = model.forward_logits(&mut s, &ids[at..=at]).unwrap();
            at += 1;
            if at % 23 == 0 || at == ids.len() {
                same(
                    &got,
                    &whole(&model, &ids[..at]),
                    name,
                    &format!("{name} {at}"),
                );
            }
        }
    }
}

#[test]
fn batched_prompts_in_pieces_match_and_the_space_stays_flat() {
    let _serial = serial();
    for (name, model) in models() {
        let prompts: Vec<_> = [1, 17, 33, 100, 250]
            .iter()
            .enumerate()
            .map(|(i, &n)| prompt(&model, n, i))
            .collect();
        let mut pool = model.new_batch_pool(5 * 512).unwrap();
        let mut seqs: Vec<BatchSeq> = prompts.iter().map(|_| BatchSeq::new()).collect();
        let mut tokens = prompts.clone();
        let mut fed = vec![0; prompts.len()];
        let (total, _) = pool.sliding_blocks().expect("sliding layers");
        let mut most = 0;
        for step in 0..300 {
            // prompts in pieces of 11, one reply token once they are read
            let feed: Vec<Vec<Token>> = tokens
                .iter()
                .zip(&fed)
                .map(|(t, &f)| t[f..t.len().min(f + 11)].to_vec())
                .collect();
            let mut work: Vec<_> = seqs
                .iter_mut()
                .zip(&feed)
                .map(|(s, t)| (s, t.as_slice(), true))
                .collect();
            let out = model.forward_batch_logits(&mut pool, &mut work).unwrap();
            for (i, l) in out.into_iter().enumerate() {
                fed[i] += feed[i].len();
                if fed[i] == tokens[i].len() {
                    let l = l.expect("logits");
                    if step % 41 == 0 || step == 299 {
                        let what = format!("{name} sequence {i}, step {step}");
                        same(&l, &whole(&model, &tokens[i]), name, &what);
                    }
                    tokens[i].push(argmax(&l) as Token);
                }
            }
            let (_, free) = pool.sliding_blocks().unwrap();
            most = most.max(total - free);
        }
        // one or two blocks each, for more than 300 positions
        assert!(seqs.iter().all(|s| s.len() >= 300));
        assert!(most <= 2 * seqs.len(), "{name}: {most} blocks");
    }
}

#[test]
fn a_second_turn_goes_back_to_near_the_end_of_the_prompt() {
    let _serial = serial();
    for (name, model) in models() {
        let first = prompt(&model, 200, 0);
        let mut s = model.new_session(1024);
        greedy(&mut s, &first);
        // the reply is gone and the prompt's end changed
        let second = [&first[..196], &prompt(&model, 30, 3)].concat();
        let (reused, got) = greedy(&mut s, &second);
        assert_eq!(reused, 196, "{name}");
        let want = greedy(&mut model.new_session(1024), &second);
        assert_eq!(got, want.1, "{name}");
        // the reply and more: everything is still in the window
        let third = [&second[..], &got[..39], &prompt(&model, 9, 4)].concat();
        let (reused, got) = greedy(&mut s, &third);
        assert_eq!(reused, second.len() + 39, "{name}");
        let want = greedy(&mut model.new_session(1024), &third);
        assert_eq!(got, want.1, "{name}");
        // far back: that window is gone, so the whole prompt is read again
        let fourth = [&third[..40], &prompt(&model, 30, 5)].concat();
        let (reused, got) = greedy(&mut s, &fourth);
        assert_eq!(reused, 0, "{name}");
        let want = greedy(&mut model.new_session(1024), &fourth);
        assert_eq!(got, want.1, "{name}");
    }
}

#[test]
fn the_estimate_counts_the_smaller_space() {
    let _serial = serial();
    for (name, model) in models() {
        let a = model.allocated();
        let all: u64 = a.kv_per_token.values().sum();
        let sliding: u64 = a.sliding_per_token.values().sum();
        assert!(0 < sliding && sliding < all, "{name}");
        // one sequence: 8 blocks for its two windows, 2 for a piece of 16
        let tokens = aie_candle::sliding_pool_tokens(model.config(), 4096, 4096, 16, 1);
        assert_eq!(tokens, 10 * 16);
        let bytes: u64 = a.pool_bytes(4096, tokens).values().sum();
        assert_eq!(bytes, (all - sliding) * 4096 + sliding * tokens, "{name}");
    }
}

fn submit(engine: &Batcher, key: u64, p: &[Token]) -> mpsc::Receiver<aie_backend::Generation> {
    let (tx, rx) = mpsc::channel();
    engine
        .submit(Request {
            prompt: p.to_vec(),
            spans: Vec::new(),
            max_tokens: 40,
            sampling: Sampling::greedy(),
            constraint: None,
            cache_key: Some(key),
            retain: true,
            cancel: Default::default(),
            on_token: Box::new(|_| true),
            done: Box::new(move |r| {
                let _ = tx.send(r.expect("generates"));
            }),
        })
        .unwrap();
    rx
}

/// Conversations taking turns in a scheduler whose sliding space holds two
/// of them at a time, with a step running out of memory on the way.
#[test]
fn the_scheduler_makes_room_and_keeps_what_it_can() {
    let _serial = serial();
    for (name, model) in models() {
        let engine = model
            .batcher(BatchOptions {
                max_batch: 2,
                kv_tokens: 4096,
                step_tokens: 16,
                n_ctx: 512,
                ..BatchOptions::default()
            })
            .unwrap();
        let mut talks: Vec<Vec<Token>> = (0..5).map(|i| prompt(&model, 150 + i, i)).collect();
        for turn in 0..3 {
            if turn == 1 {
                engine.inject_oom(2);
            }
            let replies: Vec<_> = (talks.iter().enumerate())
                .map(|(i, p)| submit(&engine, i as u64, p))
                .collect();
            for (i, (rx, talk)) in replies.into_iter().zip(&mut talks).enumerate() {
                let got = rx.recv_timeout(Duration::from_secs(120)).expect("finished");
                let want = greedy(&mut model.new_session(512), talk);
                assert_eq!(got.tokens, want.1, "{name} turn {turn} talk {i}");
                talk.extend(&got.tokens[..30]);
                talk.extend(prompt(&model, 5, turn + i));
            }
        }
        // one conversation on its own finds its cache again
        let p = prompt(&model, 180, 9);
        let first = submit(&engine, 9, &p).recv().unwrap();
        let next = [&p[..178], &first.tokens[..3]].concat();
        let again = submit(&engine, 9, &next).recv().unwrap();
        assert_eq!(again.reused_tokens, 178, "{name}");
    }
}

/// A pool much larger than `max_batch` contexts has room to keep that many
/// conversations, in the sliding layers' space too.
#[test]
fn a_large_pool_keeps_more_conversations_than_run_at_once() {
    let _serial = serial();
    for (name, model) in models() {
        let engine = model
            .batcher(BatchOptions {
                max_batch: 1,
                kv_tokens: 8 * 512,
                step_tokens: 16,
                n_ctx: 512,
                ..BatchOptions::default()
            })
            .unwrap();
        let talks = [prompt(&model, 200, 0), prompt(&model, 200, 1)];
        for turn in 0..2 {
            for (i, p) in talks.iter().enumerate() {
                let got = submit(&engine, i as u64, p).recv().unwrap();
                let reused = if turn == 0 { 0 } else { p.len() - 1 };
                assert_eq!(got.reused_tokens, reused, "{name} turn {turn} talk {i}");
            }
        }
        let st = engine.stats();
        assert_eq!(st.retained, 2, "{name}");
        assert!(st.sliding_blocks_free < st.sliding_blocks_total, "{name}");
    }
}
