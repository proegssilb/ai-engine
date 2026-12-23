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

/// Our engine against itself (batched or after a failure, against alone):
/// only the order of sums differs.
const TOL: Tol = Tol::new(1e-4, 1e-3);
/// Against the transformers goldens, which are computed in f32: we round q,
/// k, v and the indexer keys to f16 as llama.cpp does (as `TOL_OWN` of
/// `goldens.rs` allows for Qwen 3).
const TOL_GOLDEN: Tol = Tol::new(5e-4, 5e-3);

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
        TOL_GOLDEN,
    );
    for (i, &t) in decode.iter().enumerate() {
        let ours = model.forward_logits(&mut s, &[t]).unwrap();
        compare_logits(
            &format!("qwen4 decode step {i}"),
            &ours,
            &g.f32(&format!("decode.{i}.logits")),
            vocab,
            TOL_GOLDEN,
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
        TOL_GOLDEN,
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
            TOL_GOLDEN,
        );
        let ours = model.forward_logits(&mut s, &decode[..1]).unwrap();
        compare_logits(
            &format!("qwen4 chunks {cuts:?}, decode 0"),
            &ours,
            &g.f32("decode.0.logits"),
            vocab,
            TOL_GOLDEN,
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
        TOL_GOLDEN,
    );
}

/// A model whose PLE table (read from the file at every step, in layer 1,
/// after layer 0 has stored its recurrent state) can be made unreadable and
/// readable again: a copy of the tiny file that is cut short and restored.
struct Breakable {
    path: std::path::PathBuf,
    whole: Vec<u8>,
    /// Where the PLE table starts: the file cut here has no rows of it.
    cut: u64,
}

impl Breakable {
    fn new(name: &str) -> Breakable {
        let src = goldens::dir().join("tiny-qwen4.gguf");
        let whole = std::fs::read(&src).unwrap();
        let g = aie_gguf::Gguf::open(&src).unwrap();
        let t = g.tensor("per_layer_token_embd.weight").expect("PLE table");
        let path = std::env::temp_dir().join(format!("aie-q4-{}-{name}.gguf", std::process::id()));
        std::fs::write(&path, &whole).unwrap();
        Breakable {
            cut: g.file_offset(t),
            path,
            whole,
        }
    }

    /// Reads fail from now on.
    fn break_it(&self) {
        let f = std::fs::OpenOptions::new()
            .write(true)
            .open(&self.path)
            .unwrap();
        f.set_len(self.cut).unwrap();
    }

    /// Reads work again (the same file, so the loaded model sees it).
    fn mend(&self) {
        use std::os::unix::fs::FileExt;
        let f = std::fs::OpenOptions::new()
            .write(true)
            .open(&self.path)
            .unwrap();
        f.write_all_at(&self.whole[self.cut as usize..], self.cut)
            .unwrap();
    }
}

impl Drop for Breakable {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// A step that fails in layer 1, after layer 0 stored its new recurrent
/// state, leaves a session usable: the next run gives what a fresh one gives.
#[test]
fn tiny_qwen4_a_failed_step_leaves_the_session_usable() {
    let _serial = serial();
    let (g, model, _) = setup();
    let prefill = ids(&g, "input_ids.prefill");
    let decode = ids(&g, "input_ids.decode");
    let want = model
        .forward_logits(&mut model.new_session(256), &prefill)
        .unwrap();

    let b = Breakable::new("session");
    let m = Model::load(&b.path, &LoadOptions::with_threads(2)).unwrap();
    // fails at once, then in the middle of a conversation
    let mut s = m.new_session(256);
    b.break_it();
    let e = m.forward_logits(&mut s, &prefill).unwrap_err().to_string();
    assert!(e.contains("per_layer_token_embd"), "{e}");
    b.mend();
    assert_eq!(m.forward_logits(&mut s, &prefill).unwrap(), want);
    b.break_it();
    assert!(m.forward_logits(&mut s, &decode[..1]).is_err());
    b.mend();
    assert_eq!(s.cached_len(), 0);
    let mut all = prefill.clone();
    all.push(decode[0]);
    let mut fresh = model.new_session(256);
    assert_eq!(
        m.forward_logits(&mut s, &all).unwrap(),
        model.forward_logits(&mut fresh, &all).unwrap()
    );
}

/// The same for the batch API: both sequences come out of a failed step
/// empty, and fed again give what fresh ones give.
#[test]
fn tiny_qwen4_a_failed_batch_step_leaves_the_sequences_usable() {
    let _serial = serial();
    let (g, model, vocab) = setup();
    let a = ids(&g, "input_ids.prefill");
    let b_tokens: Vec<Token> = (0..23).map(|i| ((i * 7 + 5) % vocab) as Token).collect();
    let alone = |p: &[Token]| {
        model
            .forward_logits(&mut model.new_session(256), p)
            .unwrap()
    };
    let (want_a, want_b) = (alone(&a), alone(&b_tokens));
    common::assert_finite("alone", &want_a);
    common::assert_finite("alone", &want_b);

    let br = Breakable::new("batch");
    let m = Model::load(&br.path, &LoadOptions::with_threads(2)).unwrap();
    let mut pool = m.new_batch_pool(2 * 256).unwrap();
    let mut seqs = [BatchSeq::new(), BatchSeq::new()];
    let check = |got: &[Option<Vec<f32>>], what: &str| {
        for (i, want) in [&want_a, &want_b].into_iter().enumerate() {
            let l = got[i].as_ref().expect("logits");
            compare_logits(&format!("{what} seq {i}"), l, want, vocab, TOL);
        }
    };
    let step = |pool: &mut BatchPool, seqs: &mut [BatchSeq; 2]| {
        let [sa, sb] = seqs;
        let mut work = vec![(sa, &a[..], true), (sb, &b_tokens[..], true)];
        m.forward_batch_logits(pool, &mut work)
    };
    // fails on the first step
    br.break_it();
    assert!(step(&mut pool, &mut seqs).is_err());
    assert!(seqs.iter().all(BatchSeq::is_empty));
    br.mend();
    let got = step(&mut pool, &mut seqs).unwrap();
    check(&got, "after a failed step");
    // and on a later one: a decode step that fails leaves them empty too
    br.break_it();
    {
        let [sa, sb] = &mut seqs;
        let mut work = vec![(sa, &a[..1], true), (sb, &b_tokens[..1], true)];
        assert!(m.forward_batch_logits(&mut pool, &mut work).is_err());
    }
    assert!(seqs.iter().all(BatchSeq::is_empty));
    br.mend();
    let got = step(&mut pool, &mut seqs).unwrap();
    check(&got, "after a failed step");
}
