//! tiny-qwen4 end to end through the normal `Model` API: logits against the
//! transformers goldens (prefill, decode), then the other ways to the same
//! logits: token by token, in chunks, a prompt sent again (the recurrent
//! state snapshot of the state store), and two sequences in one batch.

mod common;
#[path = "common/goldens.rs"]
mod goldens;

use aie_backend::{Sampling, Session as _, Token};
use aie_candle::{BatchPool, BatchSeq, LoadOptions, Model};
use common::serial;
use goldens::{Goldens, Tol, compare_logits};
use std::sync::Arc;

/// Exact f32 math on both sides; the layers' sums are in another order.
const TOL: Tol = Tol::new(1e-4, 1e-3);

fn ids(g: &Goldens, name: &str) -> Vec<Token> {
    g.i64(name).iter().map(|&t| t as Token).collect()
}

fn setup() -> (Goldens, Arc<Model>, usize) {
    let dir = goldens::dir();
    let g = Goldens::load(&dir.join("tiny-qwen4.goldens.safetensors"));
    let model = Model::load(&dir.join("tiny-qwen4.gguf"), &LoadOptions::with_threads(2))
        .expect("candle loads tiny-qwen4");
    let vocab = g.config("vocab");
    (g, model, vocab)
}

fn argmax(l: &[f32]) -> usize {
    (0..l.len()).fold(0, |b, i| if l[i] > l[b] { i } else { b })
}

#[test]
fn tiny_qwen4_prefill_and_decode_match_transformers() {
    let _serial = serial();
    let (g, model, vocab) = setup();
    let prefill = ids(&g, "input_ids.prefill");
    let decode = ids(&g, "input_ids.decode");
    assert_eq!(prefill.len(), 44);
    let all = g.f32("prefill.logits");
    let mut s = model.new_session(256);
    let ours = model.forward_logits(&mut s, &prefill).unwrap();
    compare_logits(
        "qwen4 prefill, last position",
        &ours,
        &all[(prefill.len() - 1) * vocab..],
        vocab,
        TOL,
    );
    for (i, &t) in decode.iter().enumerate() {
        let ours = model.forward_logits(&mut s, &[t]).unwrap();
        compare_logits(
            &format!("qwen4 decode step {i}"),
            &ours,
            &g.f32(&format!("decode.{i}.logits")),
            vocab,
            TOL,
        );
    }
}

#[test]
fn tiny_qwen4_token_by_token_prefill_matches_every_position() {
    let _serial = serial();
    let (g, model, vocab) = setup();
    let prefill = ids(&g, "input_ids.prefill");
    let mut s = model.new_session(256);
    let mut ours = Vec::new();
    for &t in &prefill {
        ours.extend(model.forward_logits(&mut s, &[t]).unwrap());
    }
    compare_logits(
        "qwen4 token by token",
        &ours,
        &g.f32("prefill.logits"),
        vocab,
        TOL,
    );
}

#[test]
fn tiny_qwen4_chunked_prefill_matches() {
    let _serial = serial();
    let (g, model, vocab) = setup();
    let prefill = ids(&g, "input_ids.prefill");
    let decode = ids(&g, "input_ids.decode");
    let all = g.f32("prefill.logits");
    for cuts in [vec![22], vec![1, 17, 30], vec![7, 8, 9, 10, 11]] {
        let mut s = model.new_session(256);
        let mut from = 0;
        let mut last = Vec::new();
        for to in cuts.iter().copied().chain([prefill.len()]) {
            last = model.forward_logits(&mut s, &prefill[from..to]).unwrap();
            from = to;
        }
        compare_logits(
            &format!("qwen4 chunks {cuts:?}"),
            &last,
            &all[(prefill.len() - 1) * vocab..],
            vocab,
            TOL,
        );
        let ours = model.forward_logits(&mut s, &decode[..1]).unwrap();
        compare_logits(
            &format!("qwen4 chunks {cuts:?}, decode 0"),
            &ours,
            &g.f32("decode.0.logits"),
            vocab,
            TOL,
        );
    }
}

/// The same prompt sent again reuses all but its last token from the cache
/// and the recurrent snapshot, and generates the same tokens.
#[test]
fn tiny_qwen4_resending_a_prompt_reuses_the_state() {
    let _serial = serial();
    let (g, model, vocab) = setup();
    let prefill = ids(&g, "input_ids.prefill");
    let mut s = model.new_session(256);
    let run = |s: &mut aie_candle::Session| {
        s.generate(&prefill, 4, &Sampling::greedy(), &mut |_| true)
            .unwrap()
    };
    let first = run(&mut s);
    assert_eq!(first.reused_tokens, 0);
    let again = run(&mut s);
    assert_eq!(again.reused_tokens, prefill.len() - 1);
    assert_eq!(again.tokens, first.tokens);
    let third = run(&mut s);
    assert_eq!(third.reused_tokens, prefill.len() - 1);
    assert_eq!(third.tokens, first.tokens);
    // and it is what the goldens say for the first token
    let all = g.f32("prefill.logits");
    assert_eq!(
        first.tokens[0] as usize,
        argmax(&all[(prefill.len() - 1) * vocab..])
    );
}

/// Two sequences in one batch give what each gives alone (and the first is
/// still the golden).
#[test]
fn tiny_qwen4_batched_sequences_equal_alone() {
    let _serial = serial();
    let (g, model, vocab) = setup();
    let a = ids(&g, "input_ids.prefill");
    let decode = ids(&g, "input_ids.decode");
    let b: Vec<Token> = (0..23).map(|i| ((i * 7 + 5) % vocab) as Token).collect();
    let alone = |p: &[Token], steps: &[Token]| {
        let mut s = model.new_session(256);
        let mut out = vec![model.forward_logits(&mut s, p).unwrap()];
        for &t in steps {
            out.push(model.forward_logits(&mut s, &[t]).unwrap());
        }
        out
    };
    let step = |pool: &mut BatchPool, seqs: &mut [BatchSeq], feed: [&[Token]; 2]| {
        let mut work: Vec<_> = seqs
            .iter_mut()
            .zip(feed)
            .map(|(s, t)| (s, t, true))
            .collect();
        model
            .forward_batch_logits(pool, &mut work)
            .unwrap()
            .into_iter()
            .map(|l| l.expect("logits"))
            .collect::<Vec<_>>()
    };
    let want_a = alone(&a, &decode);
    let want_b = alone(&b, &decode);
    let mut pool = model.new_batch_pool(2 * 256).unwrap();
    let mut seqs = [BatchSeq::new(), BatchSeq::new()];
    let mut got = vec![step(&mut pool, &mut seqs, [&a, &b])];
    for t in &decode {
        got.push(step(&mut pool, &mut seqs, [&[*t], &[*t]]));
    }
    let mut worst = 0f32;
    for (i, row) in got.iter().enumerate() {
        for (who, want) in [(0, &want_a), (1, &want_b)] {
            compare_logits(
                &format!("qwen4 batched step {i} seq {who} vs alone"),
                &row[who],
                &want[i],
                vocab,
                TOL,
            );
            worst = worst.max(
                row[who]
                    .iter()
                    .zip(&want[i])
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0, f32::max),
            );
        }
    }
    eprintln!("qwen4 batched vs alone: largest abs diff {worst:.3e}");
    // sequence 0 against the goldens too
    compare_logits(
        "qwen4 batched seq 0 prefill vs golden",
        &got[0][0],
        &g.f32("prefill.logits")[(a.len() - 1) * vocab..],
        vocab,
        TOL,
    );
}
