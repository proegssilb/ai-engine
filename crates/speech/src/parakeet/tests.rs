//! Against `fixtures/goldens/parakeet` (tools/goldens/parakeet_goldens.py):
//! a tiny random model and what transformers computes with it.

use super::*;
use crate::Word;
use candle_core::{IndexOp, Tensor};
use serde_json::Value;
use std::cell::Cell;
use std::collections::HashMap;
use std::path::PathBuf;

thread_local! {
    /// Windows encoded on this thread.
    pub(super) static ENCODES: Cell<usize> = const { Cell::new(0) };
}

/// Samples of the golden audio: 512 mel frames, 64 encoder frames.
const SAMPLES: usize = 81_920;
/// Samples in an encoder frame.
const FRAME: usize = 1280;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/goldens/parakeet")
}

fn goldens(dir: &Path) -> HashMap<String, Tensor> {
    candle_core::safetensors::load(dir.join("model.goldens.safetensors"), &Device::Cpu).unwrap()
}

fn decoded() -> Value {
    serde_json::from_slice(&std::fs::read(fixtures().join("decoded.json")).unwrap()).unwrap()
}

fn tiny() -> Parakeet {
    Parakeet::load(&fixtures(), &Device::Cpu).unwrap()
}

/// The same formula as the Python side's `signal`.
fn signal(n: usize) -> Vec<f32> {
    (0..n as i64)
        .map(|i| {
            let loud = 1 + (i / 8000) % 3;
            ((loud * ((i * 37) % 200 - 100)) as f64 / 800.0
                + ((i * i * 7) % 1009 - 504) as f64 / 4096.0) as f32
        })
        .collect()
}

fn floats(t: &Tensor) -> Vec<f32> {
    t.to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap()
}

/// The first `rows` rows of a golden: transformers' extra, masked frame is
/// left off.
fn rows(t: &Tensor, rows: usize) -> Vec<f32> {
    floats(&t.narrow(0, 0, rows).unwrap())
}

/// Largest |a - b| over max(1, |b|).
fn difference(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
        .fold(0.0, |m, d| if d.is_nan() { f32::NAN } else { m.max(d) })
}

#[track_caller]
fn close(what: &str, got: &[f32], want: &[f32], tolerance: f32) {
    let worst = difference(got, want);
    println!("{what}: {worst:e} (tolerance {tolerance:e})");
    assert!(worst <= tolerance, "{what}: {worst} > {tolerance}");
}

fn transcribe(p: &Parakeet, audio: &[f32], options: &Options) -> Result<Transcript> {
    let mut seen = Vec::new();
    let got = p.transcribe(audio, options, &|| false, &mut |s| seen.push(s.clone()))?;
    assert_eq!(seen, got.segments);
    let joined: String = got.segments.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(joined, got.text);
    Ok(got)
}

fn words() -> Options {
    Options {
        word_times: true,
        ..Options::default()
    }
}

fn ids(t: &Transcript) -> Vec<u32> {
    t.segments.iter().flat_map(|s| s.tokens.clone()).collect()
}

/// A copy of the tiny model with `edit` applied to one of its JSON files.
fn edited(name: &str, file: &str, edit: impl FnOnce(&mut Value)) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("aie-parakeet-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for f in [
        "config.json",
        "tokenizer.json",
        "processor_config.json",
        "model.safetensors",
    ] {
        std::fs::copy(fixtures().join(f), dir.join(f)).unwrap();
    }
    let mut json: Value = serde_json::from_slice(&std::fs::read(dir.join(file)).unwrap()).unwrap();
    edit(&mut json);
    std::fs::write(dir.join(file), json.to_string()).unwrap();
    dir
}

/// transformers computes the features in F32, which alone puts them 2.5e-5 from
/// the same sums in F64 (`features64`, from the goldens script). Ours are
/// those sums.
#[test]
fn features_match_transformers() {
    let golden = goldens(&fixtures());
    let got = features::features(&signal(SAMPLES), 16, &|| false).unwrap();
    close(
        "features, exact",
        &got,
        &floats(&golden["features64"]),
        1e-6,
    );
    close("features", &got, &rows(&golden["features"], 512), 3e-5);
    // the frame left out is the one transformers zeroes
    assert_eq!(golden["features"].dims(), [513, 16]);
    assert!(
        floats(&golden["features"].i(512).unwrap())
            .iter()
            .all(|&v| v == 0.0)
    );
}

/// Every stage on the reference's own features, so that each tolerance is the
/// network's alone.
#[test]
fn encoder_and_joint_match_transformers() {
    let golden = goldens(&fixtures());
    let p = tiny();
    let mel = rows(&golden["features"], 512);
    let encoder = &p.model.encoder;
    let x = encoder.subsample(&mel, 16, SLICE, &|| false).unwrap();
    close(
        "subsampling",
        &floats(&x),
        &rows(&golden["subsampling"], 64),
        1e-5,
    );
    let mut layer = 0;
    let x = encoder
        .layers(x, &|| false, &mut |x| {
            let want = rows(&golden[&format!("layer{layer}")], 64);
            close(&format!("layer {layer}"), &floats(x), &want, 1e-5);
            layer += 1;
            Ok(())
        })
        .unwrap();
    assert_eq!(layer, 2);
    let projected = p.model.decoder.project(&x).unwrap();
    close(
        "projected",
        &floats(&projected),
        &rows(&golden["projected"], 64),
        1e-5,
    );

    let mut logits = Vec::new();
    let mut tokens = Vec::new();
    let mut state = p.model.decoder.start().unwrap();
    p.model
        .decoder
        .decode(
            &projected,
            (0, 64),
            &mut state,
            &|| false,
            &mut |t| {
                tokens.push(t);
                Ok(())
            },
            &mut |l| logits.extend_from_slice(l),
        )
        .unwrap();
    close("step logits", &logits, &floats(&golden["logits"]), 2e-5);

    // the reference's sequence has the blanks too, and a first one of no
    // length; frames are the running sum of the durations
    let sequence = golden["sequences"].to_vec1::<i64>().unwrap();
    let durations = golden["durations"].to_vec1::<i64>().unwrap();
    let mut frame = 0;
    let want: Vec<(u32, usize, usize)> = sequence
        .iter()
        .zip(&durations)
        .filter_map(|(&id, &d)| {
            let at = frame;
            frame += d as usize;
            (id as u32 != p.config.blank).then_some((id as u32, at, d as usize))
        })
        .collect();
    let got: Vec<(u32, usize, usize)> =
        tokens.iter().map(|t| (t.id, t.frame, t.duration)).collect();
    assert_eq!(got, want);
    assert_eq!(logits.len() / 36, sequence.len() - 1);
    assert!(state.frame >= 64);
}

/// Biases, input scaling and a head_dim that isn't hidden / heads.
#[test]
fn a_biased_encoder_matches_transformers() {
    let dir = fixtures().join("biased");
    let p = Parakeet::load(&dir, &Device::Cpu).unwrap();
    assert!(p.config.attention_bias && p.config.convolution_bias && p.config.scale_input);
    let mel = rows(&goldens(&fixtures())["features"], 512);
    let projected = p.encode(&mel, &|| false).unwrap();
    close(
        "biased projected",
        &floats(&projected),
        &rows(&goldens(&dir)["projected"], 64),
        1e-5,
    );
}

fn same_pieces(got: &[text::Piece], want: &Value) {
    let want = want.as_array().unwrap();
    assert_eq!(got.len(), want.len(), "{got:?}\n{want:?}");
    for (g, w) in got.iter().zip(want) {
        assert_eq!(g.text, w[0].as_str().unwrap());
        for (frames, seconds) in [(g.start, &w[1]), (g.end, &w[2])] {
            let seconds = seconds.as_f64().unwrap();
            assert!((frames as f64 * 0.08 - seconds).abs() < 1e-9, "{g:?} {w}");
        }
    }
}

#[test]
fn text_and_timestamps_match_the_processor() {
    let p = tiny();
    let golden = decoded();
    let mut cases = vec![];
    for case in golden["scripted"].as_array().unwrap() {
        cases.push(case.clone());
    }
    let tensors = goldens(&fixtures());
    let mut main = golden.clone();
    main["ids"] = tensors["sequences"].to_vec1::<i64>().unwrap().into();
    main["durations"] = tensors["durations"].to_vec1::<i64>().unwrap().into();
    cases.push(main);
    for case in cases {
        let mut seen = |_: &Segment| {};
        let mut a = Assembler::new(&p.tokenizer, &p.skip, 0.08, 1e9, true, &mut seen);
        let mut frame = 0;
        for (id, d) in case["ids"]
            .as_array()
            .unwrap()
            .iter()
            .zip(case["durations"].as_array().unwrap())
        {
            let duration = d.as_u64().unwrap() as usize;
            let token = Token {
                id: id.as_u64().unwrap() as u32,
                frame,
                duration,
                logprob: -0.5,
            };
            a.push(token, 0);
            frame += duration;
        }
        a.finish();
        same_pieces(&a.pieces, &case["timestamps"]);
        let text: String = a.segments.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(text, case["text"].as_str().unwrap());
        let in_words: String = a
            .segments
            .iter()
            .flat_map(|s| s.words.iter().map(|w| w.word.as_str()))
            .collect();
        assert_eq!(in_words, text);
    }
}

#[test]
fn a_transcription_matches_transformers() {
    let p = tiny();
    let golden = decoded();
    let got = transcribe(&p, &signal(SAMPLES), &words()).unwrap();
    assert_eq!(got.text, golden["text"].as_str().unwrap());
    assert_eq!(got.language, None);
    let want: Vec<u32> = goldens(&fixtures())["sequences"]
        .to_vec1::<i64>()
        .unwrap()
        .into_iter()
        .map(|i| i as u32)
        .filter(|&i| i != p.config.blank)
        .collect();
    assert_eq!(ids(&got), want);
    assert!(got.segments.len() >= 3, "{:?}", got.segments);
    for (i, s) in got.segments.iter().enumerate() {
        assert_eq!((s.id, s.seek, s.temperature), (i, 0, 0.0));
        assert!(s.avg_logprob < 0.0 && s.start <= s.end && s.end <= got.duration);
        assert_eq!(s.words.first().unwrap().start, s.start);
        assert_eq!(s.words.last().unwrap().end, s.end);
        assert!(
            s.words
                .iter()
                .all(|w| w.probability > 0.0 && w.probability <= 1.0)
        );
    }
    // words: a space starts one, and the reference's pieces give their ends
    let pieces = golden["timestamps"].as_array().unwrap();
    let all: Vec<&Word> = got.segments.iter().flat_map(|s| &s.words).collect();
    assert!((all[0].start - pieces[0][1].as_f64().unwrap()).abs() < 1e-9);
    // the random model's last durations run past the audio, where times stop
    let last = pieces[pieces.len() - 1][2].as_f64().unwrap();
    assert!(last > got.duration);
    assert_eq!(all[all.len() - 1].end, got.duration);
    // without word times, the same segments without words
    let plain = transcribe(&p, &signal(SAMPLES), &Options::default()).unwrap();
    assert_eq!(plain.text, got.text);
    assert!(plain.segments.iter().all(|s| s.words.is_empty()));
}

#[test]
fn segments_end_at_sentences_pauses_and_thirty_seconds() {
    let p = tiny();
    let id = |t: &str| p.tokenizer.token_to_id(t).unwrap();
    let run = |tokens: &[(&str, usize)]| {
        let mut segments = Vec::new();
        let mut see = |s: &Segment| segments.push((s.text.clone(), s.start, s.end));
        let mut a = Assembler::new(&p.tokenizer, &p.skip, 1.0, 1e9, false, &mut see);
        for &(t, frame) in tokens {
            let token = Token {
                id: id(t),
                frame,
                duration: 1,
                logprob: 0.0,
            };
            a.push(token, 7);
        }
        a.finish();
        drop(a);
        segments
    };
    let texts = |s: Vec<(String, f64, f64)>| s.into_iter().map(|s| s.0).collect::<Vec<_>>();
    assert_eq!(
        texts(run(&[
            ("▁the", 0),
            (".", 1),
            ("▁a", 2),
            ("。", 3),
            ("▁on", 4),
            ("?", 5)
        ])),
        ["the.", " a。", " on?"]
    );
    // a gap of 2 s ends one, a gap under it does not
    assert_eq!(
        texts(run(&[("▁the", 0), ("▁a", 2), ("▁on", 5)])),
        ["the a", " on"]
    );
    // 30 s is allowed, more is not
    let dense: Vec<(&str, usize)> = (0..62).map(|i| ("▁a", i)).collect();
    let got = run(&dense);
    assert_eq!(
        (got[0].1, got[0].2, got[1].1, got[1].2),
        (0.0, 30.0, 30.0, 60.0)
    );
    assert_eq!(got.len(), 3);
}

#[test]
fn broken_bytes_cost_no_word_and_a_segment_has_length() {
    let p = tiny();
    let run = |tokens: &[(&str, usize, usize)]| {
        let mut see = |_: &Segment| {};
        let mut a = Assembler::new(&p.tokenizer, &p.skip, 0.08, 1e9, true, &mut see);
        for &(t, frame, duration) in tokens {
            let id = p.tokenizer.token_to_id(t).unwrap();
            let logprob = 0.0;
            a.push(
                Token {
                    id,
                    frame,
                    duration,
                    logprob,
                },
                0,
            );
        }
        a.finish();
        std::mem::take(&mut a.segments)
    };
    let got = run(&[
        ("▁a", 0, 1),
        ("<0xC3>", 1, 0),
        ("<0xBC>", 1, 1),
        ("<0xE2>", 2, 1),
        ("▁the", 3, 1),
        ("▁word", 4, 1),
        (".", 5, 1),
    ]);
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].text, "aü the word.");
    assert_eq!(got[0].words[1].start, 0.24);

    // both tokens on one frame, the word lasting none
    let got = run(&[("▁the", 100, 0), (".", 100, 4)]);
    assert_eq!((got[0].start, got[0].end), (8.0, 8.08));
}

#[test]
fn sliced_subsampling_equals_unsliced() {
    let p = tiny();
    let encoder = &p.model.encoder;
    for samples in [SAMPLES, 81_920 + 160 * 5, 160 * 7, 160 * 2] {
        let mel = features::features(&signal(samples), 16, &|| false).unwrap();
        let whole = floats(&encoder.subsample(&mel, 16, 1 << 20, &|| false).unwrap());
        assert_eq!(whole.len(), features::frames(samples).div_ceil(8) * 16);
        for slice in [8, 16, 24, 128] {
            let sliced = floats(&encoder.subsample(&mel, 16, slice, &|| false).unwrap());
            close(&format!("{samples} by {slice}"), &sliced, &whole, 1e-6);
        }
    }
}

#[test]
fn windows_cover_every_frame_once() {
    let second = SAMPLE_RATE;
    // real sizes: two minutes are one window, a sample more is two
    let one = windows(120 * second, FRAME, WINDOWS);
    assert_eq!(
        one,
        [Window {
            start: 0,
            end: 120 * second,
            from: 0,
            to: 1500
        }]
    );
    for n in [
        120 * second + 1,
        200 * second,
        200 * second + 1,
        3601 * second + 77,
    ] {
        let got = windows(n, FRAME, WINDOWS);
        assert!(got.len() >= 2);
        assert_eq!(got[0].from, 0);
        assert_eq!(got.last().unwrap().to, (n / 160).div_ceil(8));
        assert!(got.windows(2).all(|w| w[0].to == w[1].from));
        for w in &got {
            assert!(w.start.is_multiple_of(FRAME) && w.end <= n && w.end - w.start <= 120 * second);
            // what is read lies in the window, with its context
            assert!(
                w.from * FRAME >= w.start
                    && w.to <= w.start / FRAME + ((w.end - w.start) / 160).div_ceil(8)
            );
            assert!(w.start == 0 || w.from * FRAME - w.start == 10 * second);
        }
    }
}

/// With context as long as the audio every window encodes all of it, so
/// anything but the single pass's tokens means state or frames were lost
/// between windows.
#[test]
fn state_and_frames_carry_over_windows() {
    let mut p = tiny();
    let audio = signal(SAMPLES);
    let single = transcribe(&p, &audio, &words()).unwrap();
    for core in [1, 3, 7, 30, 64] {
        p.windows = Windows {
            single: 0,
            core: core * FRAME,
            context: SAMPLES,
        };
        ENCODES.with(|n| n.set(0));
        let got = transcribe(&p, &audio, &words()).unwrap();
        assert!(ENCODES.with(Cell::get) <= 64usize.div_ceil(core));
        assert_eq!(got.segments.len(), single.segments.len());
        for (a, b) in got.segments.iter().zip(&single.segments) {
            assert_eq!((&a.tokens, &a.words.len()), (&b.tokens, &b.words.len()));
            assert_eq!((a.start, a.end, &a.text), (b.start, b.end, &b.text));
        }
    }
    // short context: still in order, within the audio, and every window's
    // start is recorded
    p.windows = Windows {
        single: 0,
        core: 16 * FRAME,
        context: 4 * FRAME,
    };
    let got = transcribe(&p, &audio, &words()).unwrap();
    let all: Vec<&Word> = got.segments.iter().flat_map(|s| &s.words).collect();
    assert!(all.windows(2).all(|w| w[0].start <= w[1].start));
    assert!(
        all.iter()
            .all(|w| w.start <= w.end && w.end <= got.duration)
    );
    assert!(
        got.segments
            .iter()
            .all(|s| [0, 96, 224, 352].contains(&s.seek))
    );
    assert!(got.segments.iter().any(|s| s.seek > 0));
}

#[test]
fn silence_is_not_run() {
    let mut p = tiny();
    ENCODES.with(|n| n.set(0));
    let got = transcribe(&p, &vec![0.0; 3 * SAMPLES], &words()).unwrap();
    assert!(got.segments.is_empty() && got.text.is_empty());
    assert_eq!(ENCODES.with(Cell::get), 0);

    // speech, silence, speech: the silent windows are stepped over
    p.windows = Windows {
        single: 0,
        core: 16 * FRAME,
        context: 2 * FRAME,
    };
    let mut audio = signal(16 * FRAME);
    audio.resize(96 * FRAME, 0.0);
    audio.extend(signal(16 * FRAME));
    let got = transcribe(&p, &audio, &words()).unwrap();
    // of the seven windows, the three in the middle of the silence are skipped
    assert_eq!(ENCODES.with(Cell::get), 4);
    let late = 90.0 * 0.08;
    assert!(
        got.segments
            .iter()
            .flat_map(|s| &s.words)
            .any(|w| w.start >= late)
    );
}

#[test]
fn short_and_broken_audio() {
    let p = tiny();
    for n in [0, 1, 159, 319, 320, 400, 480, 1279, 1280, 1281, 2560 + 7] {
        let got = transcribe(&p, &signal(n), &words()).unwrap();
        assert!(got.segments.iter().all(|s| s.end <= got.duration), "{n}");
    }
    for bad in [f32::NAN, f32::INFINITY] {
        let mut audio = signal(4000);
        audio[17] = bad;
        assert!(matches!(
            transcribe(&p, &audio, &words()),
            Err(Error::Request(_))
        ));
    }
}

#[test]
fn a_frame_takes_no_more_than_the_symbol_limit() {
    let dir = edited("limit", "config.json", |c| {
        c["max_symbols_per_step"] = 1.into();
    });
    let limited = Parakeet::load(&dir, &Device::Cpu).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    let run = |p: &Parakeet| {
        let projected = p
            .encode(&rows(&goldens(&fixtures())["features"], 512), &|| false)
            .unwrap();
        let mut tokens = Vec::new();
        let mut state = p.model.decoder.start().unwrap();
        p.model
            .decoder
            .decode(
                &projected,
                (0, 64),
                &mut state,
                &|| false,
                &mut |t| {
                    tokens.push(t);
                    Ok(())
                },
                &mut |_| {},
            )
            .unwrap();
        tokens
    };
    let most = |t: &[Token]| {
        t.chunk_by(|a, b| a.frame == b.frame)
            .map(<[Token]>::len)
            .max()
            .unwrap()
    };
    let free = run(&tiny());
    assert!(most(&free) > 1);
    let got = run(&limited);
    assert_eq!(most(&got), 1);
    // and it goes on: the frame moved on although the model said to stay
    assert!(
        got.windows(2)
            .any(|w| w[0].duration == 0 && w[1].frame == w[0].frame + 1)
    );
}

#[test]
fn requests_a_model_cannot_serve_are_refused() {
    fn shared<T: Send + Sync>() {}
    shared::<Parakeet>();
    let p = tiny();
    let with = |edit: fn(&mut Options)| {
        let mut o = Options::default();
        edit(&mut o);
        transcribe(&p, &signal(16_000), &o)
    };
    for bad in [
        (|o| o.task = Task::Translate) as fn(&mut Options),
        |o| o.prompt = Some("a name".into()),
        |o| o.temperature = Some(0.2),
        |o| o.temperature = Some(-1.0),
        |o| o.temperature = Some(f32::NAN),
        |o| o.language = Some("ja".into()),
        |o| o.language = Some("xx".into()),
    ] {
        let mut o = Options::default();
        bad(&mut o);
        assert!(matches!(p.check(&o), Err(Error::Request(_))), "{o:?}");
        assert!(matches!(with(bad), Err(Error::Request(_))), "{o:?}");
    }
    assert_eq!(with(|o| o.temperature = Some(0.0)).unwrap().language, None);
    assert_eq!(
        with(|o| o.language = Some("German".into()))
            .unwrap()
            .language,
        Some("de")
    );
    for code in LANGUAGES {
        assert_eq!(language_code(code), Some(code));
    }
}

#[test]
fn cancel_stops_between_layers_and_steps() {
    let p = tiny();
    let calls = Cell::new(0);
    let limit = |n: usize| {
        calls.set(0);
        let cancelled = || {
            calls.set(calls.get() + 1);
            calls.get() > n
        };
        p.transcribe(&signal(SAMPLES), &words(), &cancelled, &mut |_| {})
    };
    limit(usize::MAX).unwrap();
    let all = calls.get();
    // each decoder step asks
    assert!(all > 38, "{all}");
    for n in [0, 1, 2, 3, 4, 5, 6, all / 2, all - 1] {
        assert!(matches!(limit(n), Err(Error::Cancelled)), "after {n}");
    }
}

#[test]
fn memory_counts_the_loaded_weights() {
    for dir in [fixtures(), fixtures().join("biased")] {
        let config = configs(&dir).unwrap();
        let weights = Weights::open(&dir).unwrap();
        for on_gpu in [false, true] {
            let dtype = compute_dtype(on_gpu);
            let mut s = Source::new(&weights, &Device::Cpu, dtype, false);
            Model::build(&mut s, &config).unwrap();
            let held: u64 = s
                .held
                .iter()
                .map(|t| (t.elem_count() * t.dtype().size_in_bytes()) as u64)
                .sum();
            let memory = Parakeet::memory(&dir, on_gpu).unwrap();
            assert_eq!(memory.weights_bytes, held);
            assert_eq!(s.bytes, held);
            assert!(memory.working_bytes > 0);
        }
    }
}

/// The GPU's mix of types, run here on the CPU: an F16 encoder and an F32
/// decoder.
#[test]
fn an_f16_encoder_says_the_same() {
    let mut p = tiny();
    let weights = Weights::open(&fixtures()).unwrap();
    let mut s = Source::new(&weights, &Device::Cpu, DType::F16, false);
    p.model = Model::build(&mut s, &p.config).unwrap();
    let golden = goldens(&fixtures());
    let projected = p
        .encode(&rows(&golden["features"], 512), &|| false)
        .unwrap();
    assert_eq!(projected.dtype(), DType::F32);
    close(
        "F16 projected",
        &floats(&projected),
        &rows(&golden["projected"], 64),
        2e-2,
    );
    // no text to compare: the tiny model's closest choices are nearer than
    // F16's rounding
    assert!(
        !transcribe(&p, &signal(SAMPLES), &words())
            .unwrap()
            .text
            .is_empty()
    );
}

#[test]
fn files_this_crate_cannot_run_are_refused() {
    let refused = |name: &str, file: &str, edit: fn(&mut Value)| {
        let dir = edited(name, file, edit);
        let got = Parakeet::memory(&dir, false);
        let loaded = Parakeet::load(&dir, &Device::Cpu);
        std::fs::remove_dir_all(dir).unwrap();
        assert!(matches!(got, Err(Error::Model(_))), "{name}");
        assert!(matches!(loaded, Err(Error::Model(_))), "{name}");
    };
    let c = "config.json";
    refused("type", c, |j| j["model_type"] = "parakeet_ctc".into());
    refused("act", c, |j| {
        j["encoder_config"]["hidden_act"] = "gelu".into()
    });
    refused("sub-act", c, |j| {
        j["encoder_config"]["subsampler_hidden_act"] = "silu".into()
    });
    refused("joint", c, |j| j["hidden_act"] = "tanh".into());
    refused("stride", c, |j| {
        j["encoder_config"]["subsampling_conv_stride"] = 4.into()
    });
    refused("factor", c, |j| {
        j["encoder_config"]["subsampling_factor"] = 6.into()
    });
    refused("kernel", c, |j| {
        j["encoder_config"]["conv_kernel_size"] = 4.into()
    });
    refused("conv-bias", c, |j| {
        j["encoder_config"]["convolution_bias"] = true.into()
    });
    refused("att-bias", c, |j| {
        j["encoder_config"]["attention_bias"] = true.into()
    });
    refused("mel", c, |j| {
        j["encoder_config"]["num_mel_bins"] = 20.into()
    });
    refused("durations", c, |j| {
        j["durations"] = serde_json::json!([0, 1, 2, 4, 8])
    });
    refused("vocab", c, |j| j["vocab_size"] = 12.into());
    // the shapes must fit what the file holds
    refused("size", c, |j| {
        j["encoder_config"]["hidden_size"] = 32.into()
    });
    let f = "processor_config.json";
    refused("hop", f, |j| {
        j["feature_extractor"]["hop_length"] = 320.into()
    });
    refused("bins", f, |j| {
        j["feature_extractor"]["feature_size"] = 80.into()
    });
    refused("pre", f, |j| {
        j["feature_extractor"]["preemphasis"] = Value::Null
    });
    refused("ctc", f, |j| j["decoder_type"] = "ctc".into());
}

/// Where the time goes at the real model's size, on weights of the caller's:
/// `AIE_PARAKEET_PROBE=<model dir> cargo test --release -p aie-speech --lib
/// parakeet::tests::speed -- --ignored --nocapture`
#[test]
#[ignore = "needs a full-size model directory"]
fn speed() {
    let dir = PathBuf::from(std::env::var("AIE_PARAKEET_PROBE").expect("AIE_PARAKEET_PROBE"));
    let started = Instant::now();
    let p = Parakeet::load(&dir, &Device::Cpu).unwrap();
    println!("load {:?}", started.elapsed());
    let audio = signal(11 * SAMPLE_RATE);
    let bins = p.config.mel_bins;
    for _ in 0..2 {
        let mut at = Instant::now();
        let mut lap = |what: &str| {
            println!("{what} {:?}", at.elapsed());
            at = Instant::now();
        };
        let mel = features::features(&audio, bins, &|| false).unwrap();
        lap("features");
        let x = p
            .model
            .encoder
            .subsample(&mel, bins, SLICE, &|| false)
            .unwrap();
        lap("subsampling");
        let x = p
            .model
            .encoder
            .layers(x, &|| false, &mut |_| Ok(()))
            .unwrap();
        lap("layers");
        let projected = p.model.decoder.project(&x).unwrap();
        lap("projection");
        let mut state = p.model.decoder.start().unwrap();
        let mut steps = 0;
        let frames = projected.dim(0).unwrap();
        p.model
            .decoder
            .decode(
                &projected,
                (0, frames),
                &mut state,
                &|| false,
                &mut |_| Ok(()),
                &mut |_| steps += 1,
            )
            .unwrap();
        lap(&format!("decode, {steps} steps"));
    }
    let started = Instant::now();
    let got = transcribe(&p, &audio, &words()).unwrap();
    println!("whole {:?} {:?}", started.elapsed(), got.timings);
}
