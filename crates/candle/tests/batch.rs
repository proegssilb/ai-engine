//! Batched forward passes: several sequences in one step must give what each
//! gives alone. Tiny random models on the CPU; no llama.cpp is run.
//!
//! The comparison is on the greedy tokens and on the logits of every step.
//! The logits are not bit for bit the same, and are checked to `TOLERANCE`:
//! the tiny models are F32, a matrix product of many rows may add up in
//! another order than one of a single row, and the keys, values and queries
//! are rounded to f16 afterwards, which turns a difference of one unit in
//! the last place of an f32 into one of 2^-11 of the value. (A wrong
//! position or mask would be off by far more, and change the tokens.)

mod common;

use aie_backend::Token;
use aie_candle::{BatchPool, BatchSeq, Devices, LoadOptions, Model, ModelCode, Place, Placement};
use common::{Kind, Remove, Tweak, serial, tiny_with};
use std::path::Path;
use std::sync::Arc;

/// The largest difference of two logits that still counts as equal.
const TOLERANCE: f32 = 5e-3;
/// Tokens generated per sequence.
const STEPS: usize = 16;

fn make(kind: Kind, split: Option<u32>) -> Option<Remove> {
    let tweak = Tweak {
        split,
        ..Default::default()
    };
    tiny_with(kind, kind.default_vocab(), &tweak).map(Remove)
}

fn load(path: &Path, placement: Option<Placement>) -> Arc<Model> {
    let opts = LoadOptions {
        model_code: Some(ModelCode::Own),
        placement,
        devices: Devices::all_cpu(),
        ..LoadOptions::with_threads(2)
    };
    Model::load(path, &opts).expect("tiny model loads")
}

/// A prompt of `n` tokens, different for each `salt`.
fn prompt(model: &Model, n: usize, salt: usize) -> Vec<Token> {
    let v = model.tokenizer().n_vocab();
    (0..n)
        .map(|i| ((i * 7 + salt * 13 + 3) % v) as Token)
        .collect()
}

fn argmax(l: &[f32]) -> Token {
    let mut best = 0;
    for (i, v) in l.iter().enumerate() {
        if *v > l[best] {
            best = i;
        }
    }
    best as Token
}

/// What one sequence gives: its greedy tokens and the logits that chose them
/// (the one after the prompt, then one per generated token but the last).
struct Trace {
    tokens: Vec<Token>,
    logits: Vec<Vec<f32>>,
}

/// The sequence alone, through the ordinary session path.
fn alone(model: &Arc<Model>, prompt: &[Token]) -> Trace {
    let mut session = model.new_session(512);
    let mut l = model.forward_logits(&mut session, prompt).unwrap();
    let mut t = Trace {
        tokens: vec![],
        logits: vec![],
    };
    for _ in 0..STEPS {
        let next = argmax(&l);
        t.logits.push(l);
        t.tokens.push(next);
        l = model.forward_logits(&mut session, &[next]).unwrap();
    }
    t
}

fn assert_same(got: &Trace, want: &Trace, what: &str) {
    assert_eq!(got.tokens, want.tokens, "{what}: tokens");
    for (i, (g, w)) in got.logits.iter().zip(&want.logits).enumerate() {
        let worst = g
            .iter()
            .zip(w)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(
            worst <= TOLERANCE,
            "{what}: step {i}: logits differ by {worst}"
        );
    }
}

/// One step of `seqs`: each gets `tokens[i]` (none: it sits this step out).
fn step(
    model: &Model,
    pool: &mut BatchPool,
    seqs: &mut [BatchSeq],
    tokens: &[Option<Vec<Token>>],
) -> Vec<Option<Vec<f32>>> {
    let mut work: Vec<_> = seqs
        .iter_mut()
        .zip(tokens)
        .filter_map(|(s, t)| t.as_ref().map(|t| (s, t.as_slice(), true)))
        .collect();
    let mut out = model
        .forward_batch_logits(pool, &mut work)
        .unwrap()
        .into_iter();
    tokens
        .iter()
        .map(|t| t.as_ref().map(|_| out.next().unwrap().expect("logits")))
        .collect()
}

/// Prefill all the prompts in one step, then decode all together. Sequence
/// `i` starts `delay[i]` steps late: until then it takes no part, so some
/// sequences prefill while the others decode.
fn together(model: &Arc<Model>, prompts: &[Vec<Token>], delay: &[usize]) -> Vec<Trace> {
    let n = prompts.len();
    let mut pool = model.new_batch_pool(n * 512).unwrap();
    let mut seqs: Vec<BatchSeq> = (0..n).map(|_| BatchSeq::new()).collect();
    let mut traces: Vec<Trace> = (0..n)
        .map(|_| Trace {
            tokens: vec![],
            logits: vec![],
        })
        .collect();
    // the logits each sequence will choose from next
    let mut pending: Vec<Option<Vec<f32>>> = vec![None; n];
    for round in 0.. {
        let mut feed: Vec<Option<Vec<Token>>> = vec![None; n];
        for i in 0..n {
            if round < delay[i] || traces[i].tokens.len() == STEPS {
                continue;
            }
            feed[i] = Some(match pending[i].take() {
                None => prompts[i].clone(),
                Some(l) => {
                    let next = argmax(&l);
                    traces[i].logits.push(l);
                    traces[i].tokens.push(next);
                    if traces[i].tokens.len() == STEPS {
                        continue;
                    }
                    vec![next]
                }
            });
        }
        if feed.iter().all(Option::is_none) {
            break;
        }
        for (i, l) in step(model, &mut pool, &mut seqs, &feed)
            .into_iter()
            .enumerate()
        {
            if l.is_some() {
                pending[i] = l;
            }
        }
    }
    traces
}

/// Lengths that cross the 16-position blocks at different steps, and the
/// window of 8 of the Gemma stand-in.
const LENGTHS: [usize; 3] = [5, 17, 40];

fn check(model: &Arc<Model>, what: &str, delay: &[usize]) {
    check_lengths(model, what, &LENGTHS, delay);
}

fn check_lengths(model: &Arc<Model>, what: &str, lengths: &[usize], delay: &[usize]) {
    let prompts: Vec<Vec<Token>> = lengths
        .iter()
        .enumerate()
        .map(|(i, &n)| prompt(model, n, i))
        .collect();
    let got = together(model, &prompts, delay);
    for (i, p) in prompts.iter().enumerate() {
        assert_same(&got[i], &alone(model, p), &format!("{what}, sequence {i}"));
    }
}

#[test]
fn batched_sequences_give_what_each_gives_alone() {
    let _serial = serial();
    for kind in Kind::ALL {
        let Some(file) = make(kind, None) else { return };
        let model = load(&file.0, None);
        check(&model, &format!("{kind:?}"), &[0, 0, 0]);
    }
}

#[test]
fn a_sequence_can_prefill_while_the_others_decode() {
    let _serial = serial();
    for kind in [Kind::Qwen3, Kind::Gemma3, Kind::Qwen3Moe, Kind::MuseGlimmer] {
        let Some(file) = make(kind, None) else { return };
        let model = load(&file.0, None);
        check(&model, &format!("{kind:?}"), &[0, 3, 7]);
    }
}

/// Many decoding rows of different lengths are attended in one operation:
/// the lengths sit just before, on and after the border of a 16-position
/// block (15 and 16 cross it on the first generated tokens), and the late
/// ones prefill (a chunk beside several decoding rows) while the others decode.
#[test]
fn decoding_rows_of_different_lengths_are_attended_together() {
    let _serial = serial();
    for kind in [Kind::Qwen3, Kind::Gemma3, Kind::Qwen3Moe, Kind::MuseGlimmer] {
        let Some(file) = make(kind, None) else { return };
        let model = load(&file.0, None);
        let what = format!("{kind:?}");
        let lengths = [1, 5, 15, 16, 17, 31, 33, 40];
        check_lengths(&model, &what, &lengths, &[0; 8]);
        // 3 and 5 prefill while the rest decode
        check_lengths(&model, &what, &lengths, &[0, 0, 0, 0, 4, 0, 6, 0]);
    }
}

#[test]
fn prompts_cut_in_pieces_and_mixed_with_decoding_give_the_same() {
    let _serial = serial();
    let Some(file) = make(Kind::Llama, None) else {
        return;
    };
    let model = load(&file.0, None);
    let p0 = prompt(&model, 40, 1);
    let want = alone(&model, &p0);
    // sequence 1 only decodes (after a short prompt); sequence 0 prefills in
    // pieces of 7 and then decodes
    let mut pool = model.new_batch_pool(1024).unwrap();
    let mut seqs = [BatchSeq::new(), BatchSeq::new()];
    let other = prompt(&model, 3, 9);
    let mut other_next = argmax(
        &step(&model, &mut pool, &mut seqs[1..], &[Some(other)])[0]
            .clone()
            .unwrap(),
    );
    let mut l0 = None;
    for piece in p0.chunks(7) {
        let feed = [Some(piece.to_vec()), Some(vec![other_next])];
        let out = step(&model, &mut pool, &mut seqs, &feed);
        other_next = argmax(out[1].as_ref().unwrap());
        l0 = out[0].clone();
    }
    let mut got = Trace {
        tokens: vec![],
        logits: vec![],
    };
    for _ in 0..STEPS {
        let l = l0.take().unwrap();
        let next = argmax(&l);
        got.logits.push(l);
        got.tokens.push(next);
        let out = step(
            &model,
            &mut pool,
            &mut seqs,
            &[Some(vec![next]), Some(vec![other_next])],
        );
        other_next = argmax(out[1].as_ref().unwrap());
        l0 = out[0].clone();
    }
    assert_same(&got, &want, "chunked prefill beside a decoding sequence");
}

#[test]
fn batches_work_over_places_and_split_files() {
    let _serial = serial();
    for kind in [Kind::Qwen3, Kind::Gemma3, Kind::Qwen3Moe, Kind::MuseGlimmer] {
        let Some(file) = make(kind, None) else { return };
        let base = load(&file.0, None);
        let cfg = base.config().clone();
        // layers alternate between two "GPUs" (both the CPU's device here)
        let mut p = Placement::single(Place::Cpu);
        p.layer_home = (0..cfg.n_layer).map(|i| Place::Cuda(i % 2)).collect();
        let last = p.layer_home[cfg.n_layer - 1];
        p.by_tensor.insert("output_norm.weight".into(), last);
        p.by_tensor.insert("output.weight".into(), last);
        check(
            &load(&file.0, Some(p)),
            &format!("{kind:?} on two places"),
            &[0, 2, 0],
        );

        let Some(split) = make(kind, Some(3)) else {
            return;
        };
        check(
            &load(&split.0, None),
            &format!("{kind:?} split"),
            &[0, 0, 0],
        );
    }
}

#[test]
fn a_batch_that_does_not_fit_changes_nothing() {
    let _serial = serial();
    let Some(file) = make(Kind::Qwen3, None) else {
        return;
    };
    let model = load(&file.0, None);
    // 3 blocks of 16: the first sequence takes 2, the second needs 2
    let mut pool = model.new_batch_pool(48).unwrap();
    let mut seqs = [BatchSeq::new(), BatchSeq::new()];
    let feed = [Some(prompt(&model, 20, 0)), Some(prompt(&model, 20, 1))];
    let mut work: Vec<_> = seqs
        .iter_mut()
        .zip(&feed)
        .map(|(s, t)| (s, t.as_deref().unwrap(), true))
        .collect();
    assert!(model.forward_batch_logits(&mut pool, &mut work).is_err());
    assert_eq!((seqs[0].len(), seqs[1].len()), (0, 0));
    // the blocks the first one had reserved are free again
    let out = step(&model, &mut pool, &mut seqs[1..], &feed[1..]);
    assert!(out[0].is_some());
}

#[test]
fn only_the_sequences_that_ask_get_logits_and_empty_ones_are_refused() {
    let _serial = serial();
    let Some(file) = make(Kind::Qwen3, None) else {
        return;
    };
    let model = load(&file.0, None);
    let (p0, p1, p2) = (
        prompt(&model, 6, 0),
        prompt(&model, 1, 1),
        prompt(&model, 9, 2),
    );
    let mut pool = model.new_batch_pool(256).unwrap();
    let mut seqs = [BatchSeq::new(), BatchSeq::new(), BatchSeq::new()];
    let mut work: Vec<_> = seqs
        .iter_mut()
        .zip([&p0, &p1, &p2])
        .zip([false, true, true])
        .map(|((s, p), w)| (s, p.as_slice(), w))
        .collect();
    let out = model.forward_batch_logits(&mut pool, &mut work).unwrap();
    drop(work);
    assert!(out[0].is_none() && out[1].is_some() && out[2].is_some());
    for (i, p) in [(1, &p1), (2, &p2)] {
        let mut s = model.new_session(64);
        let want = model.forward_logits(&mut s, p).unwrap();
        let worst = out[i]
            .as_ref()
            .unwrap()
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(worst <= TOLERANCE, "sequence {i}: {worst}");
    }
    assert_eq!((seqs[0].len(), seqs[1].len(), seqs[2].len()), (6, 1, 9));
    // an empty list of tokens is refused, and nothing changes
    let mut work: Vec<_> = seqs
        .iter_mut()
        .zip([&p0[..1], &[][..], &p2[..1]])
        .map(|(s, t)| (s, t, true))
        .collect();
    assert!(model.forward_batch_logits(&mut pool, &mut work).is_err());
    drop(work);
    assert_eq!((seqs[0].len(), seqs[1].len(), seqs[2].len()), (6, 1, 9));
}

/// One very long sequence beside short ones: they are attended in groups of
/// similar length (the longest at most twice the shortest), and the outputs
/// come back in the order of the sequences. The lengths cross that limit on
/// the way as the short ones grow.
#[test]
fn one_long_sequence_beside_short_ones_gives_the_same() {
    let _serial = serial();
    for kind in [Kind::Qwen3, Kind::Gemma3, Kind::MuseGlimmer] {
        let Some(file) = make(kind, None) else { return };
        let model = load(&file.0, None);
        let what = format!("{kind:?}");
        check_lengths(&model, &what, &[3, 150, 5, 6, 40, 7], &[0; 6]);
        check_lengths(&model, &what, &[150, 3, 5, 6, 7], &[0, 0, 2, 0, 5]);
    }
}

/// A sequence rolled back and then decoding with others in one batch.
#[test]
fn a_rolled_back_sequence_decodes_in_a_batch_as_it_does_alone() {
    let _serial = serial();
    for kind in [Kind::Qwen3, Kind::Gemma3, Kind::MuseGlimmer] {
        let Some(file) = make(kind, None) else { return };
        let model = load(&file.0, None);
        let prompts = [
            prompt(&model, 12, 0),
            prompt(&model, 20, 1),
            prompt(&model, 30, 2),
        ];
        let mut pool = model.new_batch_pool(3 * 128).unwrap();
        let mut seqs = [BatchSeq::new(), BatchSeq::new(), BatchSeq::new()];
        let feed: Vec<_> = prompts.iter().cloned().map(Some).collect();
        step(&model, &mut pool, &mut seqs, &feed);
        // the second goes back to 10 positions (and into the blocks it keeps)
        pool.truncate(&mut seqs[1], 10);
        assert_eq!(seqs[1].len(), 10);
        let next = |i: usize| (7 + 5 * i) as Token;
        let feed: Vec<_> = (0..3).map(|i| Some(vec![next(i)])).collect();
        let got = step(&model, &mut pool, &mut seqs, &feed);
        let kept = [12, 10, 30];
        for i in 0..3 {
            let mut s = model.new_session(128);
            model
                .forward_logits(&mut s, &prompts[i][..kept[i]])
                .unwrap();
            let want = model.forward_logits(&mut s, &[next(i)]).unwrap();
            let worst = got[i]
                .as_ref()
                .unwrap()
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(worst <= TOLERANCE, "{kind:?} sequence {i}: {worst}");
        }
    }
}
