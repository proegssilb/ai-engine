//! Recurrent state, end to end, on tiny random models with the test probe
//! block (`LoadOptions::state_probe`): a block that keeps a little state per
//! sequence and changes no logit. Covers where the snapshot is taken (so that
//! a prompt sent again reuses all but its last token) and how many sequences'
//! state the scheduler lets live.

mod common;

use aie_backend::{Engine, Generation, Request, Sampling, Session as _, Token};
use aie_candle::{BatchOptions, Batcher, LoadOptions, Model, ModelCode, max_state_seqs};
use common::{Kind, Remove, serial, tiny};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, mpsc};
use std::time::Duration;

const B: usize = 16;

fn load(kind: Kind, probe: bool) -> Arc<Model> {
    let path = tiny(kind, kind.default_vocab()).expect("vocabulary file");
    let _remove = Remove(path.clone());
    let opts = LoadOptions {
        model_code: Some(ModelCode::Own),
        state_probe: probe,
        ..LoadOptions::with_threads(2)
    };
    Model::load(&path, &opts).expect("tiny model loads")
}

fn prompt(model: &Model, n: usize, salt: usize) -> Vec<Token> {
    let v = model.tokenizer().n_vocab();
    (0..n)
        .map(|i| ((i * 7 + salt * 13 + 3) % v) as Token)
        .collect()
}

fn run(model: &Arc<Model>, s: &mut aie_candle::Session, p: &[Token]) -> Generation {
    let _ = model;
    s.generate(p, 6, &Sampling::greedy(), &mut |_| true)
        .unwrap()
}

fn ask(engine: &Batcher, p: Vec<Token>, key: u64) -> Generation {
    let (tx, rx) = mpsc::channel();
    engine
        .submit(Request {
            prompt: p,
            max_tokens: 4,
            sampling: Sampling::greedy(),
            constraint: None,
            cache_key: Some(key),
            retain: true,
            cancel: Arc::new(AtomicBool::new(false)),
            on_token: Box::new(|_| true),
            done: Box::new(move |r| {
                let _ = tx.send(r);
            }),
        })
        .unwrap();
    rx.recv_timeout(Duration::from_secs(60))
        .expect("finished in time")
        .unwrap()
}

#[test]
fn the_probe_adds_state_and_not_kv_and_changes_no_token() {
    let _serial = serial();
    let plain = load(Kind::Qwen3, false);
    let probed = load(Kind::Qwen3, true);
    assert!(plain.allocated().recurrent_per_seq.is_empty());
    let n_layer = probed.config().n_layer as u64;
    let per_seq: u64 = probed.allocated().recurrent_per_seq.values().sum();
    assert_eq!(per_seq, n_layer * 4 * 4, "4 f32 per layer");
    assert_eq!(
        plain.allocated().kv_per_token,
        probed.allocated().kv_per_token
    );
    let p = prompt(&plain, 20, 1);
    let a = run(&plain, &mut plain.new_session(256), &p);
    let b = run(&probed, &mut probed.new_session(256), &p);
    assert_eq!(a.tokens, b.tokens);
}

#[test]
fn a_session_reuses_all_but_the_last_token_of_a_prompt_sent_again() {
    let _serial = serial();
    for kind in [Kind::Qwen3, Kind::Gemma3] {
        let model = load(kind, true);
        let p = prompt(&model, 40, 2);
        let mut s = model.new_session(256);
        let first = run(&model, &mut s, &p);
        assert_eq!(first.reused_tokens, 0);
        let again = run(&model, &mut s, &p);
        assert_eq!(again.reused_tokens, 39, "{kind:?}: all but the last");
        assert_eq!(again.tokens, first.tokens, "{kind:?}");
        // and once more: the snapshot is taken again each time
        let third = run(&model, &mut s, &p);
        assert_eq!(third.reused_tokens, 39, "{kind:?}");
        // a longer prompt that starts with it goes back to the snapshot
        let mut longer = p.clone();
        longer.extend(prompt(&model, 9, 5));
        let more = run(&model, &mut s, &longer);
        assert_eq!(more.reused_tokens, 39, "{kind:?}");
        let fresh = run(&model, &mut model.new_session(256), &longer);
        assert_eq!(more.tokens, fresh.tokens, "{kind:?}");
    }
}

#[test]
fn a_model_without_state_still_reuses_all_but_the_last_token() {
    let _serial = serial();
    let model = load(Kind::Qwen3, false);
    let p = prompt(&model, 40, 2);
    let mut s = model.new_session(256);
    run(&model, &mut s, &p);
    assert_eq!(run(&model, &mut s, &p).reused_tokens, 39);
}

#[test]
fn a_one_token_prompt_works_with_state() {
    let _serial = serial();
    let model = load(Kind::Qwen3, true);
    let mut s = model.new_session(256);
    let one = prompt(&model, 1, 3);
    let a = run(&model, &mut s, &one);
    let b = run(&model, &mut s, &one);
    assert_eq!(a.tokens, b.tokens);
}

#[test]
fn the_batcher_reuses_all_but_the_last_token_of_a_prompt_sent_again() {
    let _serial = serial();
    for probe in [true, false] {
        let model = load(Kind::Qwen3, probe);
        let engine = model
            .batcher(BatchOptions {
                max_batch: 2,
                kv_tokens: 64 * B,
                step_tokens: 8, // the prompt takes several steps
                n_ctx: 256,
            })
            .unwrap();
        let p = prompt(&model, 40, 4);
        let first = ask(&engine, p.clone(), 1);
        assert_eq!(first.reused_tokens, 0);
        let again = ask(&engine, p.clone(), 1);
        assert_eq!(again.reused_tokens, 39, "probe {probe}");
        assert_eq!(again.tokens, first.tokens, "probe {probe}");
        let third = ask(&engine, p.clone(), 1);
        assert_eq!(third.reused_tokens, 39, "probe {probe}");
        let mut longer = p.clone();
        longer.extend(prompt(&model, 5, 6));
        let more = ask(&engine, longer.clone(), 1);
        // a model with state goes back to its snapshot, the other keeps it all
        let want = if probe { 39 } else { 40 };
        assert_eq!(more.reused_tokens, want, "probe {probe}");
        let alone = run(&model, &mut model.new_session(256), &longer);
        assert_eq!(more.tokens[..4], alone.tokens[..4], "probe {probe}");
    }
}

/// Wait until the engine's free blocks are `want`.
fn free_blocks_settle(engine: &Batcher, want: usize) -> usize {
    let start = std::time::Instant::now();
    loop {
        let free = engine.stats().kv_blocks_free;
        if free == want || start.elapsed() > Duration::from_secs(10) {
            return free;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn only_a_bounded_number_of_sequences_keep_state() {
    let _serial = serial();
    let max_batch = 2;
    let kept = max_state_seqs(max_batch) - max_batch;
    assert_eq!(kept, max_batch);
    let total = 64;
    let opts = BatchOptions {
        max_batch,
        kv_tokens: total * B,
        step_tokens: 512,
        n_ctx: 256,
    };
    // each short request retains one block under its own key
    let (state_model, plain_model) = (load(Kind::Qwen3, true), load(Kind::Qwen3, false));
    let state = state_model.batcher(opts.clone()).unwrap();
    let plain = plain_model.batcher(opts).unwrap();
    for key in 0..6u64 {
        ask(&state, prompt(&state_model, 5, key as usize), key);
        ask(&plain, prompt(&plain_model, 5, key as usize), key);
    }
    // with state: the two newest are retained; without: all six, as before
    assert_eq!(free_blocks_settle(&state, total - kept), total - kept);
    assert_eq!(free_blocks_settle(&plain, total - 6), total - 6);
}
