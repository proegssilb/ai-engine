//! Recurrent state, end to end, on tiny random models with the test probe
//! block (`LoadOptions::state_probe`): a block that keeps a little state per
//! sequence and changes no logit. Covers where the snapshots are taken (so that
//! a prompt sent again reuses all but its last token, and one sent after a
//! cancelled reply reuses most of it, also on tiny-qwen4) and how many
//! sequences' state the scheduler lets live.

mod common;

use aie_backend::{Engine, Generation, Request, Sampling, Session as _, Token};
use aie_candle::{BatchOptions, Batcher, LoadOptions, Model, ModelCode, max_state_seqs};
use common::{Kind, Remove, serial, tiny};
use std::sync::atomic::{AtomicBool, Ordering};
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
            images: Vec::new(),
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
    for kind in [Kind::Qwen3, Kind::Gemma3, Kind::MuseGlimmer] {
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
                ..BatchOptions::default()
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
        ..BatchOptions::default()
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

// ---- cancelled replies ----

/// The most tokens in one step of the tests below: the smallest prefill
/// chunk a worker can set.
const STEP: usize = 64;

/// How far before the end of a prompt its last snapshot is, when the prompt
/// takes several steps: the reuse of the next one.
fn before_end(p: &[Token]) -> usize {
    p.len() - 1 - STEP
}

/// The models the cancel tests run on: the probe (state that changes no
/// logit) and tiny-qwen4 (whose logits depend on its state).
fn stateful_models() -> Vec<(&'static str, Arc<Model>)> {
    let opts = LoadOptions {
        prefill_chunk_tokens: STEP,
        ..LoadOptions::with_threads(2)
    };
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/goldens/tiny-qwen4.gguf"
    );
    let qwen4 = Model::load(std::path::Path::new(path), &opts).expect("tiny-qwen4 loads");
    let probe = tiny(Kind::Qwen3, Kind::Qwen3.default_vocab()).expect("vocabulary file");
    let _remove = Remove(probe.clone());
    let probe_opts = LoadOptions {
        model_code: Some(ModelCode::Own),
        state_probe: true,
        ..opts
    };
    let probe = Model::load(&probe, &probe_opts).expect("tiny model loads");
    vec![("probe", probe), ("tiny-qwen4", qwen4)]
}

fn engine(model: &Arc<Model>) -> Arc<Batcher> {
    model
        .batcher(BatchOptions {
            max_batch: 2,
            kv_tokens: 96 * B,
            step_tokens: STEP,
            n_ctx: 640,
            ..BatchOptions::default()
        })
        .unwrap()
}

/// A request for `p` under `key`; `on_token` sees the number of tokens so far.
fn request(
    p: &[Token],
    key: u64,
    cancel: Arc<AtomicBool>,
    mut on_token: impl FnMut(usize) + Send + 'static,
) -> (Request, mpsc::Receiver<aie_backend::Result<Generation>>) {
    let (tx, rx) = mpsc::channel();
    let mut n = 0;
    let r = Request {
        prompt: p.to_vec(),
        images: Vec::new(),
        max_tokens: 6,
        sampling: Sampling::greedy(),
        constraint: None,
        cache_key: Some(key),
        retain: true,
        cancel,
        on_token: Box::new(move |_| {
            n += 1;
            on_token(n);
            true
        }),
        done: Box::new(move |r| {
            let _ = tx.send(r);
        }),
    };
    (r, rx)
}

fn wait(rx: &mpsc::Receiver<aie_backend::Result<Generation>>) -> Generation {
    rx.recv_timeout(Duration::from_secs(60))
        .expect("finished in time")
        .unwrap()
}

/// Send `p` under key 1; with `cancel_after`, cancel it at that many tokens.
fn turn(engine: &Batcher, p: &[Token], cancel_after: Option<usize>) -> Generation {
    let cancel = Arc::new(AtomicBool::new(false));
    let flag = cancel.clone();
    let (r, rx) = request(p, 1, cancel, move |n| {
        if cancel_after == Some(n) {
            flag.store(true, Ordering::SeqCst);
        }
    });
    engine.submit(r).unwrap();
    wait(&rx)
}

/// What a session that never saw the conversation generates.
fn fresh(model: &Arc<Model>, p: &[Token], n: usize) -> Vec<Token> {
    model
        .new_session(640)
        .generate(p, n, &Sampling::greedy(), &mut |_| true)
        .unwrap()
        .tokens
}

/// `p` without its last 5 tokens (a chat template's assistant opening), then
/// a new user message and opening.
fn next_message(model: &Model, p: &[Token], salt: usize) -> Vec<Token> {
    let mut q = p[..p.len() - 5].to_vec();
    q.extend(prompt(model, 15, salt));
    q
}

/// The request reused `reused` tokens and answers as a fresh run does.
fn check(name: &str, model: &Arc<Model>, p: &[Token], got: &Generation, reused: usize) {
    assert_eq!(got.reused_tokens, reused, "{name}");
    assert_eq!(got.tokens, fresh(model, p, got.tokens.len()), "{name}");
}

#[test]
fn a_cancelled_reply_then_another_message_reuses_the_prompt() {
    let _serial = serial();
    for (name, model) in stateful_models() {
        let engine = engine(&model);
        let first = prompt(&model, 200, 2);
        let got = turn(&engine, &first, Some(3));
        assert_eq!(got.tokens.len(), 3, "{name}: cancelled during decode");
        let second = next_message(&model, &first, 7);
        let got = turn(&engine, &second, Some(3));
        check(name, &model, &second, &got, before_end(&first));
        // and cancelled again
        let third = next_message(&model, &second, 11);
        let got = turn(&engine, &third, Some(3));
        check(name, &model, &third, &got, before_end(&second));
        // the same prompt again: all but the last token
        let again = turn(&engine, &third, None);
        check(name, &model, &third, &again, third.len() - 1);
    }
}

#[test]
fn a_cancelled_follow_up_turn_then_another_message_reuses_the_prompt() {
    let _serial = serial();
    for (name, model) in stateful_models() {
        let engine = engine(&model);
        let first = prompt(&model, 200, 3);
        let reply = turn(&engine, &first, None);
        let mut second = first.clone();
        second.extend(&reply.tokens);
        second.extend(prompt(&model, 15, 5));
        // where the finished reply's state ends
        let n = reply.tokens.len();
        let held = first.len() + n - usize::from(reply.stop == aie_backend::Stop::Length);
        let got = turn(&engine, &second, Some(3));
        check(name, &model, &second, &got, held);
        let third = next_message(&model, &second, 9);
        let got = turn(&engine, &third, None);
        check(name, &model, &third, &got, held);
    }
}

#[test]
fn a_prefill_cancelled_then_another_prompt_goes_back_to_a_snapshot() {
    let _serial = serial();
    for (name, model) in stateful_models() {
        let engine = engine(&model);
        let first = prompt(&model, 200, 2);
        turn(&engine, &first, None);
        // another conversation that decodes cancels the long request while
        // its prompt goes in
        let mut long = first.clone();
        long.extend(prompt(&model, 300, 6));
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = cancel.clone();
        let (talker, talker_rx) = request(
            &prompt(&model, 4, 1),
            2,
            Arc::new(AtomicBool::new(false)),
            move |n| {
                if n == 3 {
                    flag.store(true, Ordering::SeqCst);
                }
            },
        );
        let (victim, victim_rx) = request(&long, 1, cancel, |_| {});
        engine.submit(talker).unwrap();
        engine.submit(victim).unwrap();
        let got = wait(&victim_rx);
        assert!(got.tokens.is_empty(), "{name}: cancelled in its prefill");
        wait(&talker_rx);
        let other = next_message(&model, &first, 9);
        let got = turn(&engine, &other, None);
        check(name, &model, &other, &got, before_end(&first));
    }
}

#[test]
fn a_session_cancelled_then_sent_another_message_reuses_the_prompt() {
    let _serial = serial();
    for (name, model) in stateful_models() {
        let mut s = model.new_session(640);
        let first = prompt(&model, 200, 2);
        let mut n = 0;
        s.generate(&first, 6, &Sampling::greedy(), &mut |_| {
            n += 1;
            n < 3
        })
        .unwrap();
        let second = next_message(&model, &first, 7);
        let got = run(&model, &mut s, &second);
        check(name, &model, &second, &got, before_end(&first));
        let third = next_message(&model, &second, 9);
        let got = run(&model, &mut s, &third);
        check(name, &model, &third, &got, before_end(&second));
    }
}

#[test]
fn a_cancelled_reply_is_reused_also_when_another_request_was_decoding() {
    let _serial = serial();
    for (name, model) in stateful_models() {
        let engine = engine(&model);
        // the other request leaves less room in a step than the tail before
        // the last snapshot, and is slow enough to outlast the prefill
        let slow = |_| std::thread::sleep(Duration::from_millis(30));
        let (mut other, other_rx) = request(&prompt(&model, 9, 8), 2, Default::default(), slow);
        other.max_tokens = 60;
        engine.submit(other).unwrap();
        let p = prompt(&model, 400, 3);
        assert_eq!(turn(&engine, &p, Some(2)).stop, aie_backend::Stop::Caller);
        let mut next = p[..p.len() - 5].to_vec();
        next.extend(prompt(&model, 20, 4));
        let got = turn(&engine, &next, None);
        assert_eq!(got.reused_tokens, before_end(&p), "{name}");
        assert_eq!(got.tokens, fresh(&model, &next, 6), "{name}");
        wait(&other_rx);
    }
}
