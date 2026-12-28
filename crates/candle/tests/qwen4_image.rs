//! Images in a Qwen 4 prompt: tiny-qwen4 against transformers with two
//! pictures of different grids (`tools/goldens/dump_image_goldens.py`; the
//! pictures' embeddings are made-up rows), and the engine against itself:
//! chunked prefill, the prompt cache, batches, running out of memory, and
//! what `submit` refuses.

mod common;
#[path = "common/goldens.rs"]
mod goldens;

use aie_backend::{EmbedSpan, Engine as _, Generation, Request, Sampling, SpanKind, Token};
use aie_candle::{BatchOptions, BatchSeq, Batcher, LoadOptions, Model};
use common::serial;
use goldens::{Goldens, Tol, compare, compare_logits};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, mpsc};
use std::time::Duration;

/// Our engine against itself: only the order of sums differs.
const TOL: Tol = Tol::new(1e-4, 1e-3);
/// Against transformers, which computes in f32: as `qwen4_e2e.rs`.
const TOL_GOLDEN: Tol = Tol::new(5e-4, 5e-3);
const WAIT: Duration = Duration::from_secs(60);

struct Setup {
    g: Goldens,
    model: Arc<Model>,
    vocab: usize,
    prompt: Vec<Token>,
    decode: Vec<Token>,
    images: Vec<EmbedSpan>,
}

fn ids(g: &Goldens, name: &str) -> Vec<Token> {
    g.i64(name).iter().map(|&t| t as Token).collect()
}

fn setup() -> Setup {
    let dir = goldens::dir();
    let g = Goldens::load(&dir.join("tiny-qwen4-image.goldens.safetensors"));
    let model = Model::load(&dir.join("tiny-qwen4.gguf"), &LoadOptions::with_threads(2))
        .expect("candle loads tiny-qwen4");
    let images = (0..2)
        .map(|i| {
            let span = g.i64(&format!("image.{i}.span"));
            EmbedSpan {
                start: span[0] as usize,
                kind: SpanKind::Image {
                    rows: span[1] as usize,
                    cols: span[2] as usize,
                },
                id: [i + 1; 32],
                embeddings: g.f32(&format!("image.{i}.embeddings")).into(),
            }
        })
        .collect();
    Setup {
        vocab: g.config("vocab"),
        prompt: ids(&g, "input_ids.prefill"),
        decode: ids(&g, "input_ids.decode"),
        images,
        model,
        g,
    }
}

/// Another picture in the same place: other values, another id.
fn other(image: &EmbedSpan) -> EmbedSpan {
    EmbedSpan {
        id: [99; 32],
        embeddings: image.embeddings.iter().map(|x| -x).collect(),
        ..image.clone()
    }
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// The logits after each chunk of `tokens`, cut at `ends`, fed to a fresh
/// sequence that has `images`.
fn feed(s: &Setup, images: &[EmbedSpan], tokens: &[Token], ends: &[usize]) -> Vec<Vec<f32>> {
    let mut pool = s.model.new_batch_pool(256).unwrap();
    let mut seq = BatchSeq::new();
    seq.set_images(images.to_vec());
    let mut from = 0;
    ends.iter()
        .map(|&to| {
            let mut work = [(&mut seq, &tokens[from..to], true)];
            from = to;
            let mut out = s.model.forward_batch_logits(&mut pool, &mut work).unwrap();
            out.pop().flatten().expect("logits")
        })
        .collect()
}

#[test]
fn every_position_and_decode_step_matches_transformers() {
    let _serial = serial();
    let s = setup();
    let all: Vec<Token> = s.prompt.iter().chain(&s.decode).copied().collect();
    let n = s.prompt.len();
    // one token at a time: every position, inside the images too
    let ends: Vec<usize> = (1..=all.len()).collect();
    let ours = feed(&s, &s.images, &all, &ends);
    compare_logits(
        "image, every prompt position token by token",
        &ours[..n].concat(),
        &s.g.f32("prefill.logits"),
        s.vocab,
        TOL_GOLDEN,
    );
    // the prompt in one piece, then the decode steps
    let ends: Vec<usize> = (n..=all.len()).collect();
    let ours = feed(&s, &s.images, &all, &ends);
    let golden = s.g.f32("prefill.logits");
    compare_logits(
        "image, prompt in one chunk",
        &ours[0],
        &golden[(n - 1) * s.vocab..],
        s.vocab,
        TOL_GOLDEN,
    );
    for (step, logits) in ours[1..].iter().enumerate() {
        compare_logits(
            &format!("image, decode step {step}"),
            logits,
            &s.g.f32(&format!("decode.{step}.logits")),
            s.vocab,
            TOL_GOLDEN,
        );
    }
}

/// Each kind of block alone on its golden input. QSA is the one that rotates:
/// its output and its choice of keys follow the images' positions.
#[test]
fn every_block_matches_transformers() {
    let _serial = serial();
    let s = setup();
    for (layer, sub, input, output, tol) in [
        (1, 0, "in", "ple.out", Tol::new(1e-5, 1e-4)),
        (0, 0, "attn_hc.pre", "mixer.out", Tol::new(1e-5, 1e-4)),
        (3, 0, "attn_hc.pre", "mixer.out", Tol::new(3e-4, 1e-3)),
    ] {
        let kind = s.model.layer_kinds()[layer][sub];
        let mut session = s.model.block_session(128).unwrap();
        session.set_images(layer, sub, s.images.clone());
        if kind == "qsa" {
            session.record_selection(layer, sub, true).unwrap();
        }
        let mut step = |prefix: &str, toks: &[Token]| {
            let x =
                s.g.rows(&format!("{prefix}layer.{layer}.{input}"), 0, toks.len());
            let y = session.run(layer, sub, &x, toks).unwrap();
            let ours: Vec<f32> = y.flatten_all().unwrap().to_vec1().unwrap();
            compare(
                &format!("image {prefix}layer {layer} {kind}"),
                &ours,
                &s.g.f32(&format!("{prefix}layer.{layer}.{output}")),
                tol,
            );
            if kind == "qsa" {
                let (_, chosen) = session.last_selection(layer, sub).unwrap().unwrap();
                let want = s.g.i64(&format!("{prefix}layer.{layer}.indexer.topk"));
                assert_eq!(chosen, want, "{prefix}indexer.topk");
            }
        };
        step("prefill.", &s.prompt);
        for (i, &t) in s.decode.iter().enumerate() {
            step(&format!("decode.{i}."), &[t]);
        }
    }
}

#[test]
fn every_chunk_size_gives_what_one_chunk_gives() {
    let _serial = serial();
    let s = setup();
    let all: Vec<Token> = s.prompt.iter().chain(&s.decode[..1]).copied().collect();
    let n = s.prompt.len();
    let whole = feed(&s, &s.images, &all, &[n, n + 1]);
    let mut largest = 0f32;
    for size in 1..n {
        let ends: Vec<usize> = (size..n).step_by(size).chain([n, n + 1]).collect();
        let got = feed(&s, &s.images, &all, &ends);
        for (got, want) in got[got.len() - 2..].iter().zip(&whole) {
            compare_logits(&format!("chunks of {size}"), got, want, s.vocab, TOL);
            largest = largest.max(worst(got, want));
        }
    }
    eprintln!("chunked against whole: largest abs diff {largest:.3e}");
}

// ---- through the batcher ----

fn batcher(model: &Arc<Model>, step_tokens: usize) -> Arc<Batcher> {
    let engine = model
        .batcher(BatchOptions {
            max_batch: 4,
            kv_tokens: 4096,
            step_tokens,
            n_ctx: 256,
            ..BatchOptions::default()
        })
        .unwrap();
    engine.record_logits();
    engine
}

struct Ask {
    prompt: Vec<Token>,
    images: Vec<EmbedSpan>,
    key: u64,
    max_tokens: usize,
    /// Stop from the token callback after this many tokens.
    stop_after: usize,
}

impl Ask {
    fn new(prompt: &[Token], images: &[EmbedSpan]) -> Ask {
        Ask {
            prompt: prompt.to_vec(),
            images: images.to_vec(),
            key: 1,
            max_tokens: 8,
            stop_after: usize::MAX,
        }
    }
}

type Answer = mpsc::Receiver<aie_backend::Result<Generation>>;

fn submit(engine: &Batcher, ask: Ask) -> aie_backend::Result<Answer> {
    let (tx, rx) = mpsc::channel();
    let (stop_after, mut seen) = (ask.stop_after, 0);
    engine.submit(Request {
        prompt: ask.prompt,
        spans: ask.images,
        max_tokens: ask.max_tokens,
        sampling: Sampling::greedy(),
        constraint: None,
        cache_key: Some(ask.key),
        retain: true,
        cancel: Arc::new(AtomicBool::new(false)),
        on_token: Box::new(move |_| {
            seen += 1;
            seen < stop_after
        }),
        done: Box::new(move |r| {
            let _ = tx.send(r);
        }),
    })?;
    Ok(rx)
}

/// What one request gave, and the logits each of its tokens came from.
struct Got {
    reused: usize,
    tokens: Vec<Token>,
    logits: Vec<Vec<f32>>,
}

fn logits_of(all: &[(Option<u64>, Vec<f32>)], key: u64) -> Vec<Vec<f32>> {
    let own = all.iter().filter(|(k, _)| *k == Some(key));
    own.map(|(_, l)| l.clone()).collect()
}

fn run(engine: &Batcher, ask: Ask) -> Got {
    let key = ask.key;
    let answer = submit(engine, ask).expect("accepted");
    let g = answer.recv_timeout(WAIT).expect("finished").unwrap();
    Got {
        reused: g.reused_tokens,
        tokens: g.tokens,
        logits: logits_of(&engine.take_logits(), key),
    }
}

/// `ask` on an engine of its own, with nothing cached.
fn fresh(s: &Setup, ask: Ask) -> Got {
    run(&batcher(&s.model, 512), ask)
}

fn assert_close(got: &Got, want: &Got, what: &str) {
    assert_eq!(got.tokens, want.tokens, "{what}: tokens");
    assert_eq!(got.logits.len(), want.logits.len(), "{what}");
    for (i, (g, w)) in got.logits.iter().zip(&want.logits).enumerate() {
        compare_logits(&format!("{what}, token {i}"), g, w, w.len(), TOL);
    }
}

#[test]
fn the_prompt_cache_tells_pictures_apart() {
    let _serial = serial();
    let s = setup();
    let engine = batcher(&s.model, 512);
    let second = s.images[1].start;
    // up to the second picture: leaves a snapshot just before it
    run(&engine, Ask::new(&s.prompt[..second], &s.images[..1]));

    let both = run(&engine, Ask::new(&s.prompt, &s.images));
    assert_eq!(both.reused, second - 1);
    compare_logits(
        "batcher, first token",
        &both.logits[0],
        &s.g.f32("prefill.logits")[(s.prompt.len() - 1) * s.vocab..],
        s.vocab,
        TOL_GOLDEN,
    );

    // the same pictures again: all but the last token, and the same bits as
    // a fresh run, when the cache is from one (a prefill in other chunks
    // adds up in another order)
    let new = batcher(&s.model, 512);
    let alone = run(&new, Ask::new(&s.prompt, &s.images));
    let again = run(&new, Ask::new(&s.prompt, &s.images));
    assert_eq!((alone.reused, again.reused), (0, s.prompt.len() - 1));
    assert_eq!(again.tokens, alone.tokens);
    assert_eq!(again.logits, alone.logits);
    assert_close(&both, &alone, "after a shorter prompt");

    // the same tokens with another second picture: nothing past its start
    let changed = [s.images[0].clone(), other(&s.images[1])];
    let got = run(&engine, Ask::new(&s.prompt, &changed));
    assert_eq!(got.reused, second - 1);
    let want = fresh(&s, Ask::new(&s.prompt, &changed));
    assert_close(&got, &want, "another second picture");
    assert_ne!(got.logits[0], alone.logits[0]);

    // only the id differs, or only the grid: the same
    for image in [
        EmbedSpan {
            id: [7; 32],
            ..changed[1].clone()
        },
        EmbedSpan {
            kind: match changed[1].kind {
                SpanKind::Image { rows, cols } => SpanKind::Image {
                    rows: cols,
                    cols: rows,
                },
                other => other,
            },
            ..changed[1].clone()
        },
    ] {
        run(&engine, Ask::new(&s.prompt, &changed));
        let got = run(&engine, Ask::new(&s.prompt, &[changed[0].clone(), image]));
        assert!(got.reused <= second, "reused {}", got.reused);
    }

    // another first picture: nothing at all to go back to
    let changed = [other(&s.images[0]), s.images[1].clone()];
    let got = run(&engine, Ask::new(&s.prompt, &changed));
    assert!(got.reused <= s.images[0].start, "reused {}", got.reused);
    assert_close(
        &got,
        &fresh(&s, Ask::new(&s.prompt, &changed)),
        "first picture",
    );

    // a span on one side only: the same tokens sent as text
    let got = run(&engine, Ask::new(&s.prompt, &[]));
    assert!(got.reused <= s.images[0].start, "reused {}", got.reused);
    assert_close(&got, &fresh(&s, Ask::new(&s.prompt, &[])), "no pictures");
}

#[test]
fn a_conversation_goes_on_after_an_image() {
    let _serial = serial();
    let s = setup();
    let engine = batcher(&s.model, 512);
    let mut ask = Ask::new(&s.prompt, &s.images);
    ask.stop_after = 3;
    let first = run(&engine, ask);
    assert_eq!(first.tokens.len(), 3);

    // the reply was cut short; the next message keeps the pictures
    let mut next = s.prompt.clone();
    next.extend(&first.tokens);
    next.extend(&s.decode);
    let got = run(&engine, Ask::new(&next, &s.images));
    // all the cache held: the prompt and the fed part of the reply
    assert_eq!(got.reused, s.prompt.len() + first.tokens.len() - 1);
    assert_close(&got, &fresh(&s, Ask::new(&next, &s.images)), "follow-up");

    // and then a new message that no longer has them
    let mut text = s.prompt[..s.images[0].start].to_vec();
    text.extend(&s.decode);
    let got = run(&engine, Ask::new(&text, &[]));
    assert!(got.reused <= s.images[0].start, "reused {}", got.reused);
    assert_close(&got, &fresh(&s, Ask::new(&text, &[])), "without pictures");
}

#[test]
fn requests_with_and_without_pictures_share_steps() {
    let _serial = serial();
    let s = setup();
    let text: Vec<Token> = (0..23).map(|i| ((i * 7 + 5) % s.vocab) as Token).collect();
    let changed = [other(&s.images[0]), other(&s.images[1])];
    let asks = || {
        let mut asks = [
            Ask::new(&s.prompt, &s.images),
            Ask::new(&text, &[]),
            Ask::new(&s.prompt, &changed),
        ];
        for (key, ask) in asks.iter_mut().enumerate() {
            ask.key = key as u64;
        }
        asks
    };
    // small steps, so that the prompts are taken in pieces beside decoding
    let engine = batcher(&s.model, 12);
    let answers: Vec<Answer> = asks()
        .into_iter()
        .map(|a| submit(&engine, a).expect("accepted"))
        .collect();
    let done: Vec<Generation> = answers
        .iter()
        .map(|a| a.recv_timeout(WAIT).expect("finished").unwrap())
        .collect();
    let logits = engine.take_logits();
    for ((key, g), ask) in (0..).zip(done).zip(asks()) {
        let got = Got {
            reused: 0,
            tokens: g.tokens,
            logits: logits_of(&logits, key),
        };
        assert_close(&got, &fresh(&s, ask), &format!("request {key} of a batch"));
    }
}

#[test]
fn running_out_of_memory_inside_an_image_recovers() {
    let _serial = serial();
    let s = setup();
    let want = fresh(&s, Ask::new(&s.prompt, &s.images));
    // inside the first picture, inside the second, and while decoding
    for past in [s.images[0].start + 3, s.images[1].start + 3, s.prompt.len()] {
        let engine = batcher(&s.model, 8);
        engine.inject_oom_past(past, 2);
        let got = run(&engine, Ask::new(&s.prompt, &s.images));
        assert_eq!(engine.oom_left(), 0, "past {past}");
        assert_close(&got, &want, &format!("out of memory past {past} positions"));
    }
}

#[test]
fn submit_refuses_images_that_do_not_fit_the_prompt() {
    let _serial = serial();
    let s = setup();
    let engine = batcher(&s.model, 512);
    let width = s.images[0].embeddings.len() / s.images[0].tokens();
    let n = s.prompt.len();
    let span = |start: usize, rows: usize, cols: usize| {
        let values = rows.saturating_mul(cols).min(1000) * width;
        EmbedSpan {
            start,
            kind: SpanKind::Image { rows, cols },
            id: [0; 32],
            embeddings: vec![0.0; values].into(),
        }
    };
    let refused = |images: Vec<EmbedSpan>, why: &str| {
        let kept: Vec<_> = images.iter().map(|i| i.embeddings.clone()).collect();
        let e = submit(&engine, Ask::new(&s.prompt, &images))
            .err()
            .unwrap_or_else(|| panic!("{why}: accepted"))
            .to_string();
        assert!(e.contains(why), "{e:?} does not say {why:?}");
        drop(images);
        assert!(kept.iter().all(|k| Arc::strong_count(k) == 1));
    };
    refused(vec![span(1, 0, 3)], "grid");
    refused(vec![span(1, 3, 0)], "grid");
    refused(vec![span(1, usize::MAX, 2)], "grid");
    refused(vec![span(10, 2, 3), span(15, 1, 1)], "overlaps");
    refused(vec![span(20, 2, 3), span(5, 1, 1)], "out of order");
    refused(vec![span(n, 1, 1)], "end of the prompt");
    refused(vec![span(n - 1, 1, 1)], "end of the prompt");
    refused(vec![span(n - 4, 2, 3)], "end of the prompt");
    refused(vec![span(usize::MAX, 1, 1)], "end of the prompt");
    let mut short = span(1, 2, 3);
    short.embeddings = vec![0.0; 5 * width].into();
    refused(vec![short], "embeddings");
    // the last place a picture can be, and pictures side by side
    let fits = vec![span(3, 2, 2), span(7, 1, 3), span(n - 2, 1, 1)];
    let answer = submit(&engine, Ask::new(&s.prompt, &fits)).expect("accepted");
    answer.recv_timeout(WAIT).expect("finished").unwrap();

    // a model without M-RoPE takes none
    let other = Model::load(
        &goldens::dir().join("tiny-qwen3.gguf"),
        &LoadOptions::with_threads(2),
    )
    .unwrap();
    let engine = batcher(&other, 512);
    let e = submit(&engine, Ask::new(&s.prompt, &s.images)).err();
    assert!(e.unwrap().to_string().contains("takes no images"));
}

/// The embeddings are let go when their request ends, though the cache stays.
#[test]
fn a_finished_request_holds_no_embeddings() {
    let _serial = serial();
    let s = setup();
    let engine = batcher(&s.model, 512);
    for stop_after in [2, usize::MAX] {
        let mut ask = Ask::new(&s.prompt, &s.images);
        ask.stop_after = stop_after;
        run(&engine, ask);
        assert!(engine.stats().retained > 0);
        for image in &s.images {
            assert_eq!(Arc::strong_count(&image.embeddings), 1);
        }
    }
}
