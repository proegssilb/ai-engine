//! The continuous-batching scheduler on tiny random models (CPU, no
//! llama.cpp). Every wait has a timeout, so a scheduler that hangs fails a
//! test instead of blocking CI.

mod common;

use aie_backend::{
    Engine, Generation, PenaltyScope, Request, Result, Sampling, Session as _, Stop, Token,
};
use aie_candle::scratch::Turn;
use aie_candle::{BatchOptions, Batcher, LoadOptions, Model, ModelCode};
use common::{Kind, Remove, serial, tiny};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

const WAIT: Duration = Duration::from_secs(60);
/// Positions in one KV block.
const B: usize = 16;

fn load(kind: Kind) -> Arc<Model> {
    let path = tiny(kind, kind.default_vocab()).expect("vocabulary file");
    let _remove = Remove(path.clone());
    let opts = LoadOptions {
        model_code: Some(ModelCode::Own),
        ..LoadOptions::with_threads(2)
    };
    Model::load(&path, &opts).expect("tiny model loads")
}

fn options(max_batch: usize, kv_blocks: usize) -> BatchOptions {
    BatchOptions {
        max_batch,
        kv_tokens: kv_blocks * B,
        step_tokens: 512,
        n_ctx: 256,
        ..BatchOptions::default()
    }
}

/// A prompt of `n` tokens, different for each `salt`.
fn prompt(model: &Model, n: usize, salt: usize) -> Vec<Token> {
    let v = model.tokenizer().n_vocab();
    (0..n)
        .map(|i| ((i * 7 + salt * 13 + 3) % v) as Token)
        .collect()
}

/// A submitted request: what its callbacks saw, and how to wait for it.
struct Handle {
    cancel: Arc<AtomicBool>,
    seen: Arc<Mutex<Vec<Token>>>,
    result: mpsc::Receiver<Result<Generation>>,
}

impl Handle {
    fn wait(&self) -> Result<Generation> {
        self.result
            .recv_timeout(WAIT)
            .expect("the request was not finished in time")
    }
}

/// A request for `prompt` with greedy sampling. `stop_after`: `on_token`
/// returns false from that many tokens on. `hook` runs in `on_token`, with
/// the number of tokens so far.
struct Spec {
    prompt: Vec<Token>,
    max_tokens: usize,
    key: Option<u64>,
    stop_after: Option<usize>,
    hook: Option<Box<dyn FnMut(usize) + Send>>,
    /// The cancel flag to use, if the test made one (to flip it from a hook).
    cancel: Option<Arc<AtomicBool>>,
}

fn spec(prompt: Vec<Token>, max_tokens: usize) -> Spec {
    Spec {
        prompt,
        max_tokens,
        key: None,
        stop_after: None,
        hook: None,
        cancel: None,
    }
}

fn try_submit(engine: &Batcher, s: Spec) -> aie_backend::Result<Handle> {
    let cancel = s.cancel.unwrap_or_default();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let (tx, rx) = mpsc::channel();
    let (seen2, mut hook, stop_after) = (seen.clone(), s.hook, s.stop_after);
    engine.submit(Request {
        prompt: s.prompt,
        images: Vec::new(),
        max_tokens: s.max_tokens,
        sampling: Sampling::greedy(),
        constraint: None,
        cache_key: s.key,
        retain: true,
        cancel: cancel.clone(),
        on_token: Box::new(move |t| {
            let mut v = seen2.lock().unwrap();
            v.push(t);
            let n = v.len();
            drop(v);
            if let Some(h) = &mut hook {
                h(n);
            }
            stop_after.is_none_or(|k| n < k)
        }),
        done: Box::new(move |r| {
            let _ = tx.send(r);
        }),
    })?;
    Ok(Handle {
        cancel,
        seen,
        result: rx,
    })
}

fn submit(engine: &Batcher, s: Spec) -> Handle {
    try_submit(engine, s).expect("accepted")
}

/// What `Session::generate` gives for the same request.
fn alone(model: &Arc<Model>, prompt: &[Token], max_tokens: usize, n_ctx: u32) -> Generation {
    model
        .new_session(n_ctx)
        .generate(prompt, max_tokens, &Sampling::greedy(), &mut |_| true)
        .unwrap()
}

/// Wait until `cond` holds (polling), or fail.
fn eventually(what: &str, mut cond: impl FnMut() -> bool) {
    let start = std::time::Instant::now();
    while !cond() {
        assert!(start.elapsed() < WAIT, "timed out waiting for: {what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn concurrent_requests_give_what_sessions_give() {
    let _serial = serial();
    for kind in Kind::ALL {
        let model = load(kind);
        // max_batch 3 for 5 requests: two of them queue first
        let engine = model.batcher(options(3, 64)).unwrap();
        let cases = [(3, 4), (17, 12), (40, 20), (9, 1), (33, 8)];
        let handles: Vec<_> = cases
            .iter()
            .enumerate()
            .map(|(i, &(n, max))| submit(&engine, spec(prompt(&model, n, i), max)))
            .collect();
        for (i, (h, &(n, max))) in handles.iter().zip(&cases).enumerate() {
            let got = h.wait().unwrap();
            let want = alone(&model, &prompt(&model, n, i), max, 256);
            assert_eq!(got.tokens, want.tokens, "{kind:?} request {i}");
            assert_eq!(got.stop, want.stop, "{kind:?} request {i}");
            assert_eq!(got.prompt_tokens, n);
            assert_eq!(got.reused_tokens, 0);
            // what on_token saw is what the result says
            assert_eq!(*h.seen.lock().unwrap(), got.tokens);
        }
    }
}

#[test]
fn chunked_prefill_gives_the_same_tokens() {
    let _serial = serial();
    let model = load(Kind::Qwen3);
    let mut o = options(4, 64);
    o.step_tokens = 7; // a 40-token prompt takes six steps
    let engine = model.batcher(o).unwrap();
    let hs: Vec<_> = [(40, 6), (25, 10), (5, 12)]
        .iter()
        .enumerate()
        .map(|(i, &(n, max))| submit(&engine, spec(prompt(&model, n, i), max)))
        .collect();
    for (i, (h, n)) in hs.iter().zip([40, 25, 5]).enumerate() {
        let want = alone(&model, &prompt(&model, n, i), [6, 10, 12][i], 256);
        assert_eq!(h.wait().unwrap().tokens, want.tokens, "request {i}");
    }
}

#[test]
fn a_reply_gets_steps_of_its_own_while_a_prompt_is_read() {
    let _serial = serial();
    let model = load(Kind::Qwen3);
    let mut o = options(2, 64);
    o.shared_chunk = 8;
    let engine = model.batcher(o).unwrap();
    let (first, second) = (prompt(&model, 10, 1), prompt(&model, 200, 2));
    let reply = submit(&engine, spec(first.clone(), 200));
    eventually("the reply starts", || {
        !reply.seen.lock().unwrap().is_empty()
    });
    let before = reply.seen.lock().unwrap().len();
    let other = submit(&engine, spec(second.clone(), 1));
    let got = other.wait().unwrap();
    let during = reply.seen.lock().unwrap().len() - before;
    assert_eq!(got.tokens, alone(&model, &second, 1, 256).tokens);
    // 25 pieces: a token with each, and one or more between each two
    assert!(during >= 48, "{during} tokens while the prompt was read");
    let want = alone(&model, &first, 200, 256).tokens;
    assert!(want.len() == 200, "the test needs a long reply");
    assert_eq!(reply.wait().unwrap().tokens, want);
}

#[test]
fn a_prompt_waits_for_its_turn_at_scratch_memory_and_replies_go_on() {
    let _serial = serial();
    let model = load(Kind::Qwen3);
    let mut o = options(2, 64);
    o.shared_chunk = 8;
    let engine = model.batcher(o).unwrap();
    engine.take_scratch_turns();
    let (first, second) = (prompt(&model, 10, 1), prompt(&model, 60, 2));

    let reply = submit(&engine, spec(first.clone(), 40));
    eventually("the reply starts", || {
        !reply.seen.lock().unwrap().is_empty()
    });
    // as if a picture were encoded
    let busy = Turn::ask();
    busy.wait();
    let other = submit(&engine, spec(second.clone(), 5));
    // the reply ends, and then the prompt is all there is
    let want = alone(&model, &first, 40, 256).tokens;
    assert!(want.len() == 40, "the test needs a long reply");
    assert_eq!(reply.wait().unwrap().tokens, want);
    std::thread::sleep(Duration::from_millis(50));
    assert!(other.seen.lock().unwrap().is_empty());
    drop(busy);
    let got = other.wait().unwrap();
    assert_eq!(got.tokens, alone(&model, &second, 5, 256).tokens);

    // a prompt cancelled while it waits gives up its place
    let mut slow = spec(first, 40);
    slow.hook = Some(Box::new(|_| std::thread::sleep(Duration::from_millis(5))));
    let reply = submit(&engine, slow);
    eventually("the reply starts", || {
        !reply.seen.lock().unwrap().is_empty()
    });
    let busy = Turn::ask();
    busy.wait();
    let other = submit(&engine, spec(second, 5));
    eventually("the prompt is admitted", || engine.stats().active == 2);
    other.cancel.store(true, Ordering::SeqCst);
    let _ = other.wait();
    drop(busy);
    let next = Turn::ask();
    eventually("the queue is free", || next.has_come());
    let _ = reply.wait();
}

#[test]
fn each_request_stops_for_its_own_reason() {
    let _serial = serial();
    let model = load(Kind::Llama);
    let engine = model.batcher(options(4, 64)).unwrap();
    let p = |salt| prompt(&model, 10 + salt, salt);

    let mut by_caller = spec(p(0), 30);
    by_caller.stop_after = Some(3);
    let a = submit(&engine, by_caller);
    let b = submit(&engine, spec(p(1), 5));
    let zero = submit(&engine, spec(p(2), 0));
    // prompt 20 in a context of 256: fill it
    let c = submit(&engine, spec(p(3), 1000));

    let a = a.wait().unwrap();
    assert_eq!((a.stop, a.tokens.len()), (Stop::Caller, 3));
    let want = alone(&model, &p(0), 3, 256);
    assert_eq!(a.tokens, want.tokens);

    let b = b.wait().unwrap();
    let want_b = alone(&model, &p(1), 5, 256);
    assert_eq!((b.stop, b.tokens), (want_b.stop, want_b.tokens));

    let zero = zero.wait().unwrap();
    assert_eq!((zero.stop, zero.tokens.len()), (Stop::Length, 0));

    let c = c.wait().unwrap();
    let want_c = alone(&model, &p(3), 1000, 256);
    assert_eq!(c.stop, want_c.stop);
    assert_eq!(c.tokens, want_c.tokens);
}

#[test]
fn a_full_context_stops_with_context_full() {
    let _serial = serial();
    let model = load(Kind::Qwen3);
    let mut o = options(2, 8);
    o.n_ctx = 24;
    let engine = model.batcher(o).unwrap();
    let p = prompt(&model, 20, 0);
    let got = submit(&engine, spec(p.clone(), 100)).wait().unwrap();
    let want = alone(&model, &p, 100, 24);
    assert_eq!(got.tokens, want.tokens);
    assert_eq!(got.stop, want.stop);
    if want.stop == Stop::ContextFull {
        assert_eq!(got.tokens.len(), 4);
    }
}

#[test]
fn bad_requests_are_refused_at_submit() {
    let _serial = serial();
    let model = load(Kind::Qwen3);
    let mut o = options(2, 4);
    o.n_ctx = 128;
    let engine = model.batcher(o).unwrap();
    assert!(try_submit(&engine, spec(vec![], 4)).is_err());
    assert!(try_submit(&engine, spec(prompt(&model, 128, 0), 4)).is_err());
    let big = model.tokenizer().n_vocab() as Token;
    assert!(try_submit(&engine, spec(vec![1, big], 4)).is_err());
    assert!(try_submit(&engine, spec(vec![1, -1], 4)).is_err());
    // 100 + 100 positions are more than the 4 blocks of the pool (and
    // the context cuts it to 128 = 8 blocks)
    assert!(try_submit(&engine, spec(prompt(&model, 100, 0), 100)).is_err());
    // none of that was queued
    assert_eq!(engine.stats().queued, 0);
    // and a fitting one still works
    submit(&engine, spec(prompt(&model, 10, 0), 3))
        .wait()
        .unwrap();
}

#[test]
fn upstream_models_cannot_batch() {
    let _serial = serial();
    let path = tiny(Kind::Qwen3, "qwen2").expect("vocabulary file");
    let _remove = Remove(path.clone());
    let opts = LoadOptions {
        model_code: Some(ModelCode::Upstream),
        ..LoadOptions::with_threads(2)
    };
    let model = Model::load(&path, &opts).unwrap();
    assert!(model.batcher(BatchOptions::default()).is_err());
}

#[test]
fn cancelling_a_queued_request_ends_it_and_the_others_go_on() {
    let _serial = serial();
    let model = load(Kind::Qwen3);
    let engine = model.batcher(options(1, 64)).unwrap();
    // the first request holds the only place until its first token has been
    // seen by the test and released
    let (gate_tx, gate_rx) = mpsc::channel::<()>();
    let (seen_tx, seen_rx) = mpsc::channel::<()>();
    let gate_rx = Mutex::new(gate_rx);
    let mut first = spec(prompt(&model, 12, 0), 8);
    first.hook = Some(Box::new(move |n| {
        if n == 1 {
            seen_tx.send(()).unwrap();
            let _ = gate_rx.lock().unwrap().recv_timeout(WAIT);
        }
    }));
    let first = submit(&engine, first);
    seen_rx.recv_timeout(WAIT).expect("first token");
    let second = submit(&engine, spec(prompt(&model, 12, 1), 8));
    let third = submit(&engine, spec(prompt(&model, 12, 2), 8));
    assert_eq!(engine.stats().queued, 2);
    second.cancel.store(true, Ordering::SeqCst);
    gate_tx.send(()).unwrap();

    let second = second.wait().unwrap();
    assert_eq!((second.stop, second.tokens.len()), (Stop::Caller, 0));
    let first = first.wait().unwrap();
    assert_eq!(
        first.tokens,
        alone(&model, &prompt(&model, 12, 0), 8, 256).tokens
    );
    let third = third.wait().unwrap();
    assert_eq!(
        third.tokens,
        alone(&model, &prompt(&model, 12, 2), 8, 256).tokens
    );
}

#[test]
fn cancelling_while_prefilling_or_decoding_frees_the_blocks() {
    let _serial = serial();
    let model = load(Kind::Llama);
    // a pool of 12 blocks; max_batch 2; prompts are fed 8 tokens a step
    let mut o = options(2, 12);
    o.step_tokens = 8;
    let engine = model.batcher(o).unwrap();

    // `victim` has a long prompt and is cancelled by the talker's second
    // token, while it is still being prefilled. The talker is submitted
    // first: only the oldest prefilling request gets a chunk, so it is
    // through its prompt and decoding while the victim's prompt goes in.
    let victim_flag = Arc::new(AtomicBool::new(false));
    let flag = victim_flag.clone();
    let mut talker = spec(prompt(&model, 4, 0), 40);
    talker.hook = Some(Box::new(move |n| {
        if n == 2 {
            flag.store(true, Ordering::SeqCst);
        }
    }));
    let talker_h = submit(&engine, talker);
    let mut victim = spec(prompt(&model, 150, 1), 5);
    victim.cancel = Some(victim_flag);
    let victim = submit(&engine, victim);

    let v = victim.wait().unwrap();
    assert_eq!(v.stop, Stop::Caller);
    assert!(v.tokens.is_empty(), "cancelled before its prompt was done");
    let t = talker_h.wait().unwrap();
    assert_eq!(
        t.tokens,
        alone(&model, &prompt(&model, 4, 0), 40, 256).tokens
    );

    // a decoding request cancelled by its own on_token (after 2 tokens)
    let my_flag = Arc::new(AtomicBool::new(false));
    let f2 = my_flag.clone();
    let mut me = spec(prompt(&model, 6, 2), 40);
    me.cancel = Some(my_flag);
    me.hook = Some(Box::new(move |n| {
        if n == 2 {
            f2.store(true, Ordering::SeqCst);
        }
    }));
    let me = submit(&engine, me);
    let me = me.wait().unwrap();
    assert_eq!(me.stop, Stop::Caller);
    assert_eq!(me.tokens.len(), 2);

    // nothing is running, and a request for the whole pool still fits: what
    // the cancelled ones held was given back (as retained, evictable caches)
    eventually("idle", || engine.stats().active == 0);
    let big = submit(&engine, spec(prompt(&model, 100, 3), 92)); // 192 = 12 blocks
    let big = big.wait().unwrap();
    assert_eq!(
        big.tokens,
        alone(&model, &prompt(&model, 100, 3), 92, 256).tokens
    );
}

#[test]
fn an_exhausted_pool_queues_requests_until_blocks_are_free() {
    let _serial = serial();
    let model = load(Kind::Qwen3);
    // 8 blocks; each request needs 20 + 20 = 40 positions = 3 blocks: two fit
    let engine = model.batcher(options(5, 8)).unwrap();
    let (gate_tx, gate_rx) = mpsc::channel::<()>();
    let (seen_tx, seen_rx) = mpsc::channel::<()>();
    let gate_rx = Mutex::new(gate_rx);
    let mut first = spec(prompt(&model, 20, 0), 20);
    first.hook = Some(Box::new(move |n| {
        if n == 1 {
            seen_tx.send(()).unwrap();
            let _ = gate_rx.lock().unwrap().recv_timeout(WAIT);
        }
    }));
    let mut hs = vec![submit(&engine, first)];
    seen_rx.recv_timeout(WAIT).expect("first token");
    // the scheduler thread is held in the callback: the rest wait in the inbox
    for i in 1..5 {
        hs.push(submit(&engine, spec(prompt(&model, 20, i), 20)));
    }
    let s = engine.stats();
    assert_eq!((s.active, s.queued), (1, 4));
    assert_eq!(s.kv_blocks_total, 8);
    gate_tx.send(()).unwrap();

    // while they run, never more than two at once
    let mut most = 0;
    let mut pending: Vec<usize> = (0..5).collect();
    let mut results: Vec<Option<Generation>> = vec![None; 5];
    let start = std::time::Instant::now();
    while !pending.is_empty() {
        assert!(start.elapsed() < WAIT, "timed out");
        most = most.max(engine.stats().active);
        pending.retain(|&i| match hs[i].result.try_recv() {
            Ok(r) => {
                results[i] = Some(r.expect("served, not failed"));
                false
            }
            Err(mpsc::TryRecvError::Empty) => true,
            Err(e) => panic!("{e}"),
        });
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(most <= 2, "{most} requests ran at once in a pool for two");
    for (i, r) in results.into_iter().enumerate() {
        let want = alone(&model, &prompt(&model, 20, i), 20, 256);
        assert_eq!(r.unwrap().tokens, want.tokens, "request {i}");
    }
}

#[test]
fn retained_caches_are_evicted_oldest_first_when_blocks_are_needed() {
    let _serial = serial();
    let model = load(Kind::Qwen3);
    // 4 blocks. Each request holds 2 blocks (a prompt of 20 and 4 tokens: 24
    // positions) and keeps them under its key when it ends.
    let engine = model.batcher(options(2, 4)).unwrap();
    let run = |key: u64, salt: usize| {
        let mut s = spec(prompt(&model, 20, salt), 4);
        s.key = Some(key);
        submit(&engine, s).wait().unwrap()
    };
    run(1, 1);
    run(2, 2);
    assert_eq!(engine.stats().kv_blocks_free, 0, "both caches are retained");
    // key 3 needs 2 blocks: key 1's cache, the oldest, goes
    run(3, 3);
    // key 2 still has its cache
    let again = run(2, 2);
    assert_eq!(again.reused_tokens, 19, "all but the last prompt token");
    assert_eq!(
        again.tokens,
        alone(&model, &prompt(&model, 20, 2), 4, 256).tokens
    );
    // key 1's was evicted (key 3's was the oldest left to take)
    let again = run(1, 1);
    assert_eq!(again.reused_tokens, 0);
    assert_eq!(
        again.tokens,
        alone(&model, &prompt(&model, 20, 1), 4, 256).tokens
    );
}

#[test]
fn a_key_reuses_its_own_cache_and_no_one_else_s() {
    let _serial = serial();
    let model = load(Kind::Gemma3);
    let engine = model.batcher(options(2, 32)).unwrap();
    let run = |key: Option<u64>, p: &[Token], max: usize| {
        let mut s = spec(p.to_vec(), max);
        s.key = key;
        submit(&engine, s).wait().unwrap()
    };
    let p = prompt(&model, 20, 0);
    let first = run(Some(7), &p, 5);
    assert_eq!(first.reused_tokens, 0);

    // The cache holds the prompt and the first 4 tokens (the 5th was never
    // fed). A prompt that goes on from there reuses all 24 positions.
    let mut longer = p.clone();
    longer.extend(&first.tokens[..4]);
    longer.extend(prompt(&model, 6, 9));
    let second = run(Some(7), &longer, 5);
    assert_eq!(second.reused_tokens, 24);
    assert_eq!(second.tokens, alone(&model, &longer, 5, 256).tokens);

    // another key shares nothing, whatever the prompt
    let other = run(Some(8), &longer, 5);
    assert_eq!(other.reused_tokens, 0);
    assert_eq!(other.tokens, second.tokens);

    // a prompt that forks: the shared start is kept, no more
    let mut fork = longer[..10].to_vec();
    fork.extend(prompt(&model, 8, 5));
    let third = run(Some(7), &fork, 5);
    assert_eq!(third.reused_tokens, common_len(&longer, &fork));
    assert_eq!(third.tokens, alone(&model, &fork, 5, 256).tokens);

    // the same prompt again reuses all but its last token
    let again = run(Some(7), &fork, 5);
    assert_eq!(again.reused_tokens, fork.len() - 1);

    // None is a key of its own, shared by whoever sends it
    assert_eq!(run(None, &p, 3).reused_tokens, 0);
    assert_eq!(run(None, &p, 3).reused_tokens, p.len() - 1);
}

fn common_len(a: &[Token], b: &[Token]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// A failing step fails everything, frees the pool and stops the engine.
fn fault_test(panic: bool) {
    let _serial = serial();
    let model = load(Kind::Qwen3);
    let engine = model.batcher(options(1, 16)).unwrap();
    // a healthy request first, so that a cache is retained
    submit(&engine, spec(prompt(&model, 20, 0), 3))
        .wait()
        .unwrap();
    assert!(engine.stats().kv_blocks_free < 16);

    // Hold the thread in the first request's callback; queue two more; fail
    // the step after the callback returns.
    let (gate_tx, gate_rx) = mpsc::channel::<()>();
    let (seen_tx, seen_rx) = mpsc::channel::<()>();
    let gate_rx = Mutex::new(gate_rx);
    let mut first = spec(prompt(&model, 10, 1), 10);
    first.hook = Some(Box::new(move |n| {
        if n == 1 {
            seen_tx.send(()).unwrap();
            let _ = gate_rx.lock().unwrap().recv_timeout(WAIT);
        }
    }));
    let first = submit(&engine, first);
    seen_rx.recv_timeout(WAIT).expect("first token");
    let queued = submit(&engine, spec(prompt(&model, 10, 2), 10));
    engine.inject_fault(panic);
    gate_tx.send(()).unwrap();

    for h in [&first, &queued] {
        let e = h.wait().expect_err("failed with the engine");
        assert!(e.0.contains("engine failed"), "{e}");
    }
    let s = engine.stats();
    assert_eq!((s.active, s.queued, s.kv_blocks_free), (0, 0, 16));
    let e = try_submit(&engine, spec(prompt(&model, 5, 3), 2)).err();
    assert!(e.expect("dead engine refuses").0.contains("stopped"));
}

#[test]
fn a_failing_step_fails_every_request_and_kills_the_engine() {
    fault_test(false);
}

#[test]
fn a_panicking_step_is_the_same_as_a_failing_one() {
    fault_test(true);
}

#[test]
fn dropping_the_engine_lets_running_requests_finish() {
    let _serial = serial();
    let model = load(Kind::Qwen3);
    let engine = model.batcher(options(2, 16)).unwrap();
    let h = submit(&engine, spec(prompt(&model, 10, 0), 6));
    drop(engine);
    assert_eq!(
        h.wait().unwrap().tokens,
        alone(&model, &prompt(&model, 10, 0), 6, 256).tokens
    );
}

/// A request whose `done` panics (a broken caller), and one that reports.
fn raw(
    model: &Model,
    salt: usize,
    max_tokens: usize,
    cancel: Arc<AtomicBool>,
    on_token: Box<dyn FnMut(Token) -> bool + Send>,
    done: Box<dyn FnOnce(Result<Generation>) + Send>,
) -> Request {
    Request {
        prompt: prompt(model, 10, salt),
        images: Vec::new(),
        max_tokens,
        sampling: Sampling::greedy(),
        constraint: None,
        cache_key: Some(salt as u64),
        retain: true,
        cancel,
        on_token,
        done,
    }
}

fn reporting(tx: mpsc::Sender<Result<Generation>>) -> Box<dyn FnOnce(Result<Generation>) + Send> {
    Box::new(move |r| {
        let _ = tx.send(r);
    })
}

/// Which stage the panicking `done` is called in.
#[derive(Clone, Copy, Debug)]
enum Stage {
    CancelRunning,
    CancelWaiting,
    Die,
}

/// A `done` that panics must not cost the others theirs: every accepted
/// request gets exactly one `done`.
fn panicking_done(stage: Stage) {
    let _serial = serial();
    let model = load(Kind::Qwen3);
    let engine = model.batcher(options(2, 16)).unwrap();
    let (gate_tx, gate_rx) = mpsc::channel::<()>();
    let (seen_tx, seen_rx) = mpsc::channel::<()>();
    let gate_rx = Mutex::new(gate_rx);
    let cancels: Vec<Arc<AtomicBool>> = (0..4).map(|_| Arc::default()).collect();
    let (tx, rx) = mpsc::channel();
    // `gate` runs first and holds the thread in its callback
    let gate = raw(
        &model,
        0,
        50,
        cancels[0].clone(),
        Box::new(move |_| {
            if let Ok(g) = gate_rx.lock()
                && seen_tx.send(()).is_ok()
            {
                let _ = g.recv_timeout(WAIT);
            }
            true
        }),
        reporting(tx.clone()),
    );
    engine.submit(gate).unwrap();
    seen_rx.recv_timeout(WAIT).expect("gate running");
    let boom = |_| panic!("done panics");
    let mut expect = 1; // the gate
    match stage {
        Stage::CancelRunning | Stage::Die => {
            // second slot: panics in done; behind it nothing runs, so queue
            // another one after it for the others to be lost
            engine
                .submit(raw(
                    &model,
                    1,
                    50,
                    cancels[1].clone(),
                    Box::new(|_| true),
                    Box::new(boom),
                ))
                .unwrap();
        }
        Stage::CancelWaiting => {
            engine
                .submit(raw(
                    &model,
                    1,
                    50,
                    cancels[1].clone(),
                    Box::new(|_| true),
                    reporting(tx.clone()),
                ))
                .unwrap();
            expect += 1;
            for (i, c) in cancels.iter().enumerate().skip(2) {
                engine
                    .submit(raw(
                        &model,
                        i,
                        5,
                        c.clone(),
                        Box::new(|_| true),
                        if i == 2 {
                            Box::new(boom)
                        } else {
                            reporting(tx.clone())
                        },
                    ))
                    .unwrap();
            }
            expect += 1;
        }
    }
    // let the second request be admitted before the gate opens
    std::thread::sleep(Duration::from_millis(200));
    match stage {
        Stage::CancelRunning => {
            for c in &cancels[..2] {
                c.store(true, Ordering::SeqCst);
            }
            // a third, behind: reports
            engine
                .submit(raw(
                    &model,
                    5,
                    3,
                    Arc::default(),
                    Box::new(|_| true),
                    reporting(tx.clone()),
                ))
                .unwrap();
            expect += 1;
        }
        Stage::CancelWaiting => {
            for c in &cancels[2..] {
                c.store(true, Ordering::SeqCst);
            }
        }
        Stage::Die => {
            engine
                .submit(raw(
                    &model,
                    5,
                    3,
                    Arc::default(),
                    Box::new(|_| true),
                    reporting(tx.clone()),
                ))
                .unwrap();
            expect += 1;
            engine.inject_fault(false);
        }
    }
    gate_tx.send(()).unwrap();
    for n in 0..expect {
        let _ = rx
            .recv_timeout(Duration::from_secs(20))
            .unwrap_or_else(|e| panic!("{stage:?}: done {n} of {expect} never came: {e}"));
    }
    // a callback that panics kills the engine, like any panic in the loop
    let e = try_submit(&engine, spec(prompt(&model, 5, 3), 2)).err();
    assert!(e.expect("dead engine refuses").0.contains("stopped"));
    let s = engine.stats();
    assert_eq!((s.active, s.queued, s.kv_blocks_free), (0, 0, 16));
}

#[test]
fn a_panicking_done_while_cancelling_running_requests_loses_no_other_done() {
    panicking_done(Stage::CancelRunning);
}

#[test]
fn a_panicking_done_while_cancelling_queued_requests_loses_no_other_done() {
    panicking_done(Stage::CancelWaiting);
}

#[test]
fn a_panicking_done_while_failing_requests_loses_no_other_done() {
    panicking_done(Stage::Die);
}

/// Allows nothing: a grammar at a dead end.
struct DeadEnd;

impl aie_backend::Constraint for DeadEnd {
    fn active(&self) -> bool {
        true
    }
    fn finished(&self) -> bool {
        false
    }
    fn allows(&mut self, _: Token) -> bool {
        false
    }
    fn allowed(&mut self) -> Vec<Token> {
        Vec::new()
    }
    fn accept(&mut self, _: Token) {}
}

#[test]
fn a_dead_end_ends_the_answer_as_cut_off() {
    let _serial = serial();
    let model = load(Kind::Qwen3);
    let p = prompt(&model, 8, 0);

    let g = model
        .new_session(256)
        .generate_constrained(
            &p,
            8,
            &Sampling::greedy(),
            Some(Box::new(DeadEnd)),
            &mut |_| true,
        )
        .unwrap();
    assert_eq!((g.stop, g.tokens.len()), (Stop::Length, 0));

    let engine = model.batcher(options(2, 16)).unwrap();
    let (tx, rx) = mpsc::channel();
    engine
        .submit(Request {
            prompt: p,
            images: Vec::new(),
            max_tokens: 8,
            sampling: Sampling::greedy(),
            constraint: Some(Box::new(DeadEnd)),
            cache_key: None,
            retain: false,
            cancel: Arc::default(),
            on_token: Box::new(|_| true),
            done: Box::new(move |r| {
                let _ = tx.send(r);
            }),
        })
        .unwrap();
    let g = rx.recv_timeout(WAIT).unwrap().unwrap();
    assert_eq!((g.stop, g.tokens.len()), (Stop::Length, 0));
}

/// Penalties count the same tokens batched as alone, the whole prompt
/// included when its start is already cached.
#[test]
fn penalties_are_the_same_batched_and_alone() {
    let _serial = serial();
    let strong = Sampling {
        presence_penalty: 1e6,
        count_scope: PenaltyScope::All,
        ..Sampling::greedy()
    };
    let mild = Sampling {
        presence_penalty: 0.3,
        frequency_penalty: 0.4,
        repetition_penalty: 1.3,
        repetition_scope: PenaltyScope::Last(8),
        ..Sampling::greedy()
    };
    let mut changed = false;
    for kind in [Kind::Qwen3, Kind::Llama] {
        let model = load(kind);
        let engine = model.batcher(options(2, 64)).unwrap();
        for sampling in [&mild, &strong] {
            let batched = |prompt: &[Token]| {
                let (tx, rx) = mpsc::channel();
                let request = Request {
                    prompt: prompt.to_vec(),
                    images: Vec::new(),
                    max_tokens: 12,
                    sampling: sampling.clone(),
                    constraint: None,
                    cache_key: Some(1),
                    retain: true,
                    cancel: Default::default(),
                    on_token: Box::new(|_| true),
                    done: reporting(tx),
                };
                engine.submit(request).unwrap();
                rx.recv_timeout(WAIT).expect("finished").unwrap()
            };
            let mut session = model.new_session(256);
            let generate = |s: &mut aie_candle::Session, prompt: &[Token], cfg: &Sampling| {
                s.generate(prompt, 12, cfg, &mut |_| true).unwrap()
            };
            let mut p = prompt(&model, 9, 2);
            for turn in 0..2 {
                let alone = generate(&mut session, &p, sampling);
                let got = batched(&p);
                assert_eq!(got.tokens, alone.tokens, "{kind:?} turn {turn}");
                let fresh = generate(&mut model.new_session(256), &p, sampling);
                assert_eq!(fresh.tokens, alone.tokens, "{kind:?} turn {turn}");
                if turn == 1 {
                    assert!(got.reused_tokens > 0 && alone.reused_tokens > 0);
                }
                if sampling.presence_penalty > 1.0 {
                    let repeats = got
                        .tokens
                        .iter()
                        .any(|t| p.contains(t) && !model.tokenizer().is_special(*t));
                    assert!(!repeats, "{kind:?}: {p:?} {:?}", got.tokens);
                }
                let plain = generate(&mut model.new_session(256), &p, &Sampling::greedy());
                changed |= plain.tokens != got.tokens;
                // the next turn's prompt starts with all of this one
                p.extend(&got.tokens);
                p.extend(prompt(&model, 3, 5));
            }
        }
    }
    assert!(changed, "the penalties never changed a choice");
}

/// A request's banned tokens are its own: the others in the batch, and a
/// session, choose as ever.
#[test]
fn banned_tokens_are_left_out_batched_and_alone() {
    let _serial = serial();
    let model = load(Kind::Qwen3);
    let engine = model.batcher(options(2, 64)).unwrap();
    let p = prompt(&model, 9, 2);
    let plain = alone(&model, &p, 8, 256).tokens;
    let banned = Sampling {
        banned: plain[..1].to_vec(),
        ..Sampling::greedy()
    };
    let submit = |sampling: Sampling, key| {
        let (tx, rx) = mpsc::channel();
        let request = Request {
            prompt: p.clone(),
            images: Vec::new(),
            max_tokens: 8,
            sampling,
            constraint: None,
            cache_key: Some(key),
            retain: true,
            cancel: Default::default(),
            on_token: Box::new(|_| true),
            done: reporting(tx),
        };
        engine.submit(request).unwrap();
        rx
    };
    let (without, with) = (submit(banned.clone(), 1), submit(Sampling::greedy(), 2));
    let without = without
        .recv_timeout(WAIT)
        .expect("finished")
        .unwrap()
        .tokens;
    assert!(!without.contains(&plain[0]), "{without:?}");
    assert_eq!(
        with.recv_timeout(WAIT).expect("finished").unwrap().tokens,
        plain
    );
    let mut session = model.new_session(256);
    let got = session.generate(&p, 8, &banned, &mut |_| true).unwrap();
    assert_eq!(got.tokens, without);
}

// Running out of GPU memory: faked, after the model has done the step's work
// (`Batcher::inject_oom`), on the CPU.

/// A model with KV caches only, and one whose recurrent state changes what it
/// says (so state left over from a failed step would show).
fn oom_models() -> [(&'static str, Arc<Model>); 2] {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/goldens/tiny-qwen4.gguf");
    let qwen4 = Model::load(&path, &LoadOptions::with_threads(2)).expect("tiny-qwen4 loads");
    [("qwen3", load(Kind::Qwen3)), ("qwen4", qwen4)]
}

/// A constraint that depends on how many tokens it has accepted, so that
/// advancing it twice for one token would change the output.
#[derive(Default)]
struct Counting(usize);

impl aie_backend::Constraint for Counting {
    fn active(&self) -> bool {
        true
    }
    fn finished(&self) -> bool {
        self.0 >= 20
    }
    fn allows(&mut self, t: Token) -> bool {
        t as usize % 3 == self.0 % 3
    }
    fn allowed(&mut self) -> Vec<Token> {
        (0..200).filter(|&t| self.allows(t)).collect()
    }
    fn accept(&mut self, _: Token) {
        self.0 += 1;
    }
}

/// What a session gives for `prompt`, with a [`Counting`] constraint if asked.
fn undisturbed(model: &Arc<Model>, prompt: &[Token], max: usize, constrained: bool) -> Vec<Token> {
    let c = constrained.then(|| Box::<Counting>::default() as Box<dyn aie_backend::Constraint>);
    model
        .new_session(256)
        .generate_constrained(prompt, max, &Sampling::greedy(), c, &mut |_| true)
        .unwrap()
        .tokens
}

/// Request `a` is decoding when `b` arrives; the step that decodes `a` and
/// prefills `b` runs out of memory, `n` times in a row. Both must finish as
/// if nothing had happened.
fn oom_between(n: u32, constrained: bool) {
    for (name, model) in oom_models() {
        let what = format!("{name}, {n} in a row, constrained {constrained}");
        let engine = model.batcher(options(2, 32)).unwrap();
        let (pa, pb) = (prompt(&model, 21, 1), prompt(&model, 90, 2));
        let (gate_tx, gate_rx) = mpsc::channel::<()>();
        let (seen_tx, seen_rx) = mpsc::channel::<()>();
        let gate_rx = Mutex::new(gate_rx);
        let request = |p: &[Token], max, hook: Option<Box<dyn FnMut(usize) + Send>>| {
            let (tx, rx) = mpsc::channel();
            let (seen, mut hook) = (Arc::new(Mutex::new(Vec::new())), hook);
            let seen2 = seen.clone();
            engine
                .submit(Request {
                    prompt: p.to_vec(),
                    images: Vec::new(),
                    max_tokens: max,
                    sampling: Sampling::greedy(),
                    constraint: constrained
                        .then(|| Box::<Counting>::default() as Box<dyn aie_backend::Constraint>),
                    cache_key: None,
                    retain: false,
                    cancel: Arc::default(),
                    on_token: Box::new(move |t| {
                        seen2.lock().unwrap().push(t);
                        if let Some(h) = &mut hook {
                            h(seen2.lock().unwrap().len());
                        }
                        true
                    }),
                    done: Box::new(move |r| {
                        let _ = tx.send(r);
                    }),
                })
                .unwrap();
            (seen, rx)
        };
        let a = request(
            &pa,
            24,
            Some(Box::new(move |k| {
                if k == 3 {
                    seen_tx.send(()).unwrap();
                    let _ = gate_rx.lock().unwrap().recv_timeout(WAIT);
                }
            })),
        );
        seen_rx.recv_timeout(WAIT).expect("three tokens");
        let b = request(&pb, 9, None);
        engine.inject_oom(n);
        gate_tx.send(()).unwrap();

        for ((seen, rx), p, max) in [(a, &pa, 24), (b, &pb, 9)] {
            let got = rx.recv_timeout(WAIT).expect("done").expect(&what);
            let want = undisturbed(&model, p, max, constrained);
            assert_eq!(got.tokens, want, "{what}");
            assert_eq!(*seen.lock().unwrap(), want, "{what}: each token once");
            assert_eq!((got.prompt_tokens, got.reused_tokens), (p.len(), 0));
        }
        assert!(engine.failed().is_none(), "{what}");
        eventually("all blocks free", || engine.stats().kv_blocks_free == 32);
    }
}

#[test]
fn running_out_of_memory_loses_and_repeats_no_token() {
    let _serial = serial();
    oom_between(1, false);
    oom_between(1, true);
}

#[test]
fn three_steps_out_of_memory_in_a_row_are_survived() {
    let _serial = serial();
    oom_between(3, false);
}

#[test]
fn running_out_of_memory_during_prefill_recovers() {
    let _serial = serial();
    for (name, model) in oom_models() {
        for step_tokens in [16, 512] {
            let mut o = options(2, 32);
            o.step_tokens = step_tokens;
            let engine = model.batcher(o).unwrap();
            let p = prompt(&model, 150, 3);
            // the first step, and again once some of the prompt is in
            for round in 0..2 {
                engine.inject_oom(2);
                let mut s = spec(p.clone(), 6);
                s.key = Some(round);
                let h = submit(&engine, s);
                let got = h.wait().unwrap();
                let want = undisturbed(&model, &p, 6, false);
                assert_eq!(got.tokens, want, "{name}, chunks of {step_tokens}");
                assert_eq!(*h.seen.lock().unwrap(), want);
            }
            // and the engine serves the next ones as usual
            let q = prompt(&model, 30, 4);
            let got = submit(&engine, spec(q.clone(), 8)).wait().unwrap();
            assert_eq!(got.tokens, undisturbed(&model, &q, 8, false), "{name}");
            assert!(engine.failed().is_none());
        }
    }
}

#[test]
fn running_out_of_memory_again_and_again_kills_the_engine() {
    let _serial = serial();
    for (name, model) in oom_models() {
        let engine = model.batcher(options(2, 32)).unwrap();
        engine.inject_oom(100);
        let (tx, rx) = mpsc::channel();
        for i in 0..3 {
            let r = raw(
                &model,
                i,
                5,
                Arc::default(),
                Box::new(|_| true),
                reporting(tx.clone()),
            );
            engine.submit(r).unwrap();
        }
        drop(tx);
        for _ in 0..3 {
            let e = rx.recv_timeout(WAIT).expect("done").expect_err("failed");
            assert!(e.0.contains("engine failed"), "{name}: {e}");
            assert!(e.is_out_of_memory(), "{name}: {e}");
        }
        // each had its one call: the senders are all gone
        assert!(rx.recv_timeout(WAIT).is_err());
        let why = engine.failed().expect("dead");
        assert!(why.contains("CUDA_ERROR_OUT_OF_MEMORY"), "{why}");
        assert_eq!(engine.stats().kv_blocks_free, 32);
    }
}

#[test]
fn a_request_can_be_cancelled_while_recovering() {
    let _serial = serial();
    for (name, model) in oom_models() {
        let engine = model.batcher(options(2, 32)).unwrap();
        let pa = prompt(&model, 20, 1);
        // `a` decodes and `b` prefills when memory runs out; `a` goes on
        // alone, and cancels `b` while that waits to feed again
        let b_cancel = Arc::new(AtomicBool::new(false));
        let (gate_tx, gate_rx) = mpsc::channel::<()>();
        let (seen_tx, seen_rx) = mpsc::channel::<()>();
        let gate_rx = Mutex::new(gate_rx);
        let flag = b_cancel.clone();
        let mut a = spec(pa.clone(), 12);
        a.hook = Some(Box::new(move |k| {
            if k == 2 {
                seen_tx.send(()).unwrap();
                let _ = gate_rx.lock().unwrap().recv_timeout(WAIT);
            } else if k == 4 {
                flag.store(true, Ordering::SeqCst);
            }
        }));
        let a = submit(&engine, a);
        seen_rx.recv_timeout(WAIT).expect("two tokens");
        let mut b = spec(prompt(&model, 100, 2), 12);
        b.key = Some(1);
        b.cancel = Some(b_cancel);
        let b = submit(&engine, b);
        engine.inject_oom(1);
        gate_tx.send(()).unwrap();

        let b = b.wait().unwrap();
        assert_eq!((b.stop, b.tokens.len()), (Stop::Caller, 0), "{name}");
        let a = a.wait().unwrap();
        assert_eq!(a.tokens, undisturbed(&model, &pa, 12, false), "{name}");
        assert!(engine.failed().is_none());
    }
}

#[test]
fn a_failed_snapshot_costs_nothing_but_reuse() {
    let _serial = serial();
    let (_, model) = oom_models()[1].clone();
    let engine = model.batcher(options(2, 32)).unwrap();
    let p = prompt(&model, 40, 5);
    engine.inject_snapshot_fault();
    let mut s = spec(p.clone(), 6);
    s.key = Some(7);
    let first = submit(&engine, s).wait().unwrap();
    assert_eq!(first.tokens, undisturbed(&model, &p, 6, false));
    let mut s = spec(p.clone(), 6);
    s.key = Some(7);
    let again = submit(&engine, s).wait().unwrap();
    assert_eq!((again.reused_tokens, again.tokens), (0, first.tokens));
}

/// Every size of step from the largest down gets its try, also in the default
/// setup (1024, 512, 256, 128, and 64 tokens).
#[test]
fn the_smallest_step_is_tried_before_giving_up() {
    let _serial = serial();
    for (name, model) in oom_models() {
        let engine = model
            .batcher(BatchOptions {
                max_batch: 1,
                kv_tokens: 1600,
                step_tokens: 1024,
                n_ctx: 1600,
                ..BatchOptions::default()
            })
            .unwrap();
        let p = prompt(&model, 1400, 5);
        engine.inject_oom(4);
        let got = submit(&engine, spec(p, 6)).wait();
        assert_eq!(got.expect(name).tokens.len(), 6, "{name}");
        assert_eq!(engine.oom_left(), 0, "{name}");
    }
}

/// A long prompt that runs out of memory at one length: it goes on from where
/// it was once there is memory, and is given up soon if there never is.
#[test]
fn a_prefill_stuck_for_memory_keeps_its_progress_and_is_given_up_soon() {
    let _serial = serial();
    for (name, model) in oom_models() {
        let opts = || BatchOptions {
            max_batch: 1,
            kv_tokens: 1600,
            step_tokens: 128,
            n_ctx: 1600,
            ..BatchOptions::default()
        };
        let p = prompt(&model, 1400, 5);
        let engine = model.batcher(opts()).unwrap();
        engine.inject_oom_past(1100, 3);
        let got = submit(&engine, spec(p.clone(), 6)).wait().unwrap();
        assert_eq!(engine.oom_left(), 0, "{name}");
        let calm = model.batcher(opts()).unwrap();
        let want = submit(&calm, spec(p.clone(), 6)).wait().unwrap();
        assert_eq!(got.tokens, want.tokens, "{name}");

        engine.inject_oom_past(1100, 100);
        let mut s = spec(prompt(&model, 1400, 6), 6);
        s.key = Some(9);
        assert!(submit(&engine, s).wait().is_err(), "{name}");
        assert!(engine.failed().is_some(), "{name}");
        // once at 128, then at 64: the first, and three no further
        assert_eq!(engine.oom_left(), 95, "{name}");
    }
}
