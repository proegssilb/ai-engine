//! Against `fixtures/goldens/whisper` (tools/goldens/whisper_goldens.py):
//! tensors from transformers, behaviour from openai-whisper.

use super::config::Config;
use super::decode::{Rules, apply_rules, pick};
use super::engine::working_bytes;
use super::mel::{HOP, Mel, filters};
use super::model::{ENCODES, SelfCache};
use super::timing::{self, Timing};
use super::tokenizer::Tokenizer;
use super::transcribe::{self, Decoded, Engine, FALLBACK, Plan, Window};
use crate::rng::Rng;
use crate::*;
use candle_core::{DType, Device, Tensor};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/goldens/whisper")
}

fn logic() -> Value {
    serde_json::from_slice(&std::fs::read(fixtures().join("logic.json")).unwrap()).unwrap()
}

fn tensors(file: &str) -> HashMap<String, Tensor> {
    candle_core::safetensors::load(fixtures().join(file), &Device::Cpu).unwrap()
}

fn tiny() -> Transcriber {
    Transcriber::load(&fixtures(), &Device::Cpu).unwrap()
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
    t.flatten_all().unwrap().to_vec1().unwrap()
}

/// Largest |a - b| over max(1, |b|).
#[track_caller]
fn close(what: &str, got: &[f32], want: &[f32], tolerance: f32) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let worst = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
        .fold(0.0, f32::max);
    println!("{what}: worst {worst:e}");
    assert!(worst <= tolerance, "{what}: {worst:e} > {tolerance:e}");
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

fn number(v: &Value) -> f64 {
    v.as_f64().unwrap()
}

fn timings(v: &Value) -> Vec<Timing> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|t| Timing {
            word: t["word"].as_str().unwrap().into(),
            tokens: ids(&t["tokens"]),
            start: number(&t["start"]),
            end: number(&t["end"]),
            probability: number(&t["probability"]) as f32,
        })
        .collect()
}

#[track_caller]
fn same_words(got: &[Word], want: &Value, probability: f32) {
    let want = want.as_array().unwrap();
    let texts: Vec<&str> = want.iter().map(|w| w["word"].as_str().unwrap()).collect();
    assert_eq!(got.iter().map(|w| &w.word).collect::<Vec<_>>(), texts);
    for (g, w) in got.iter().zip(want) {
        assert!((g.start - number(&w["start"])).abs() < 1e-9, "{g:?} {w}");
        assert!((g.end - number(&w["end"])).abs() < 1e-9, "{g:?} {w}");
        assert!(
            (g.probability - number(&w["probability"]) as f32).abs() <= probability,
            "{g:?} {w}"
        );
    }
}

/// openai-whisper's segments as we report them: those without text left out,
/// the ids consecutive and no time past the audio's end.
fn ours(want: &Value, samples: usize) -> Value {
    let duration = samples as f64 / 16000.0;
    let clamp = |v: &mut Value| {
        for key in ["start", "end"] {
            v[key] = number(&v[key]).min(duration).into();
        }
    };
    let mut kept: Vec<Value> = want.as_array().unwrap().clone();
    kept.retain(|s| !s["text"].as_str().unwrap().trim().is_empty());
    for (id, s) in kept.iter_mut().enumerate() {
        s["id"] = id.into();
        clamp(s);
        s["words"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .for_each(clamp);
    }
    kept.into()
}

/// `tolerance` covers the model's own numbers (average log probability, word
/// probabilities).
#[track_caller]
fn same_segments(got: &[Segment], want: &Value, tolerance: f32) {
    let want = want.as_array().unwrap();
    assert_eq!(got.len(), want.len(), "segments: {got:#?}\n{want:#?}");
    for (g, w) in got.iter().zip(want) {
        assert_eq!(g.id as u64, w["id"].as_u64().unwrap());
        assert_eq!(g.seek as u64, w["seek"].as_u64().unwrap(), "{g:?} {w}");
        assert!((g.start - number(&w["start"])).abs() < 1e-9, "{g:?} {w}");
        assert!((g.end - number(&w["end"])).abs() < 1e-9, "{g:?} {w}");
        assert_eq!(g.text, w["text"].as_str().unwrap());
        assert_eq!(g.tokens, ids(&w["tokens"]));
        assert!((g.temperature - number(&w["temperature"]) as f32).abs() < 1e-6);
        assert!(
            (g.avg_logprob - number(&w["avg_logprob"]) as f32).abs() <= tolerance,
            "{g:?} {w}"
        );
        assert!(
            (g.no_speech_prob.unwrap() - number(&w["no_speech_prob"]) as f32).abs() <= tolerance
        );
        same_words(&g.words, &w["words"], tolerance);
    }
}

#[test]
fn mel_matches_openai() {
    let golden = tensors("model.goldens.safetensors");
    // librosa builds the filters in f32; ours are f64 rounded once: a few
    // units in the last place of values below 0.05
    close("filters", &filters(80), &floats(&golden["filters80"]), 1e-7);
    let audio = signal(24000);
    for bins in [80, 128] {
        let mel = Mel::new(&audio, 0, bins, &|| false).unwrap();
        assert_eq!(mel.frames, 150);
        // torch transforms in f32: about 1e-7 of the spectrum's peak, which
        // is a few 1e-5 after log10 in the quiet bins
        close(
            &format!("mel{bins}"),
            mel.data(),
            &floats(&golden[&format!("mel{bins}")]),
            5e-5,
        );
    }
}

#[test]
fn encoder_decoder_and_cross_attention_match_transformers() {
    let t = tiny();
    let (model, _) = t.parts();
    let golden = tensors("model.goldens.safetensors");
    let mel = golden["mel80"].to_vec2::<f32>().unwrap();
    let mut window = vec![0f32; 80 * 200];
    for (row, m) in window.chunks_mut(200).zip(&mel) {
        row[..150].copy_from_slice(m);
    }
    // all f32: sums are taken in a different order, so a few units in the
    // last place, growing with depth
    let audio = model.encode(window, &|| false).unwrap();
    close(
        "encoder",
        &floats(&audio),
        &floats(&golden["encoder"]),
        2e-5,
    );

    let tokens: Vec<u32> = golden["ids"]
        .to_dtype(DType::U32)
        .unwrap()
        .to_vec1()
        .unwrap();
    let cross = model.cross(&audio).unwrap();
    let mut cache = SelfCache::default();
    let mut logits = Vec::new();
    let mut attention: Vec<Vec<Tensor>> = vec![Vec::new(), Vec::new()];
    let mut steps = vec![tokens[..3].to_vec()];
    steps.extend(tokens[3..].iter().map(|&t| vec![t]));
    for step in steps {
        let mut scores = Vec::new();
        let hidden = model
            .decode(&step, &mut cache, &cross, Some(&mut scores), &|| false)
            .unwrap();
        logits.extend(floats(&model.logits(&hidden).unwrap()));
        for (all, s) in attention.iter_mut().zip(scores) {
            let weights = candle_nn::ops::softmax_last_dim(&s.contiguous().unwrap()).unwrap();
            all.push(weights.squeeze(0).unwrap());
        }
    }
    assert_eq!(cache.len(), tokens.len());
    close("logits", &logits, &floats(&golden["logits"]), 2e-5);
    let attention: Vec<f32> = attention
        .iter()
        .flat_map(|layer| floats(&Tensor::cat(layer, 1).unwrap()))
        .collect();
    close(
        "cross attention",
        &attention,
        &floats(&golden["cross"]),
        2e-5,
    );
}

/// openai-whisper's own greedy transcriptions of the tiny model: windows,
/// seeking, prompts, language detection, word times.
#[test]
fn transcriptions_match_openai() {
    let t = tiny();
    for case in logic()["transcribe"].as_array().unwrap() {
        let audio = signal(case["samples"].as_u64().unwrap() as usize);
        let detected = case["detected"].as_str().unwrap();
        if case["language"].is_null() {
            // the reference's detection, on its silence-padded window; ours
            // hears a short clip zero-padded (`detect_language`), where a
            // random model may well pick another language
            let frames = 2 * t.model.cfg.audio_ctx;
            let n_mel = t.model.cfg.mel_bins;
            let mel = Mel::new(&audio, frames * HOP, n_mel, &|| false).unwrap();
            let heard = t
                .model
                .encode(mel.window(0, mel.frames, frames), &|| false)
                .unwrap();
            assert_eq!(t.detect(&heard, &|| false).unwrap(), detected);
        }
        let options = Options {
            task: if case["task"] == "translate" {
                Task::Translate
            } else {
                Task::Transcribe
            },
            language: Some(detected.to_string()),
            prompt: case["prompt"].as_str().map(str::to_string),
            word_times: case["word_times"].as_bool().unwrap(),
            ..Options::default()
        };
        let mut seen = Vec::new();
        let got = t
            .transcribe_at(&audio, &options, &[0.0], &|| false, &mut |s| {
                seen.push(s.clone())
            })
            .unwrap();
        assert_eq!(got.language, Some(detected));
        let want = ours(&case["segments"], audio.len());
        same_segments(&got.segments, &want, 1e-4);
        assert_eq!(got.text, case["text"].as_str().unwrap());
        assert_eq!(seen, got.segments);
    }
}

#[test]
fn sampling_repeats_with_the_seed_and_cancel_stops() {
    let t = tiny();
    let audio = signal(48000);
    let run = |temperature, seed| {
        let options = Options {
            temperature: Some(temperature),
            seed,
            word_times: true,
            ..Options::default()
        };
        let got = t
            .transcribe(&audio, &options, &|| false, &mut |_| {})
            .unwrap();
        got.segments
    };
    let a = run(0.8, 1);
    assert_eq!(a, run(0.8, 1));
    assert_ne!(a, run(0.8, 2));
    assert!(a.iter().all(|s| s.temperature == 0.8));
    // the fallback ladder runs end to end on a model that satisfies nothing
    let ladder = run(0.0, 1);
    assert_eq!(ladder, run(0.0, 1));

    let calls = std::cell::Cell::new(0);
    let limit = |n: u32| {
        calls.set(0);
        let cancelled = || {
            calls.set(calls.get() + 1);
            calls.get() > n
        };
        t.transcribe(&audio, &Options::default(), &cancelled, &mut |_| {})
    };
    // before the spectrogram, between encoder layers, between decoder steps
    for n in [0, 3, 6, 20] {
        assert!(matches!(limit(n), Err(Error::Cancelled)), "after {n}");
    }
}

#[test]
fn requests_a_model_cannot_serve_are_refused() {
    fn shared<T: Send + Sync>() {}
    shared::<Transcriber>();
    let t = tiny();
    let go = |t: &Transcriber, options: Options| {
        t.transcribe(&signal(16000), &options, &|| false, &mut |_| {})
    };
    let language = |l: &str| Options {
        language: Some(l.into()),
        temperature: Some(1.0),
        ..Options::default()
    };
    assert!(t.is_multilingual() && t.supports_word_times());
    assert_eq!(t.languages().len(), 99);
    assert_eq!(go(&t, language("German")).unwrap().language, Some("de"));
    assert!(matches!(go(&t, language("xx")), Err(Error::Request(_))));
    // this vocabulary stops before Cantonese
    assert!(matches!(go(&t, language("yue")), Err(Error::Request(_))));
    let special = Options {
        prompt: Some("a <|startoftranscript|>".into()),
        ..Options::default()
    };
    assert!(matches!(go(&t, special), Err(Error::Request(_))));
    let negative = Options {
        temperature: Some(-1.0),
        ..Options::default()
    };
    assert!(matches!(go(&t, negative), Err(Error::Request(_))));
    assert!(matches!(
        t.transcribe(&[f32::NAN], &Options::default(), &|| false, &mut |_| {}),
        Err(Error::Request(_))
    ));
    let empty = t
        .transcribe(&[], &Options::default(), &|| false, &mut |_| {})
        .unwrap();
    assert!(empty.segments.is_empty() && empty.text.is_empty());

    let dir = copy("english-only");
    edit_json(&dir, "generation_config.json", |g| {
        g["is_multilingual"] = false.into();
        g.as_object_mut().unwrap().remove("lang_to_id");
    });
    let en = Transcriber::load(&dir, &Device::Cpu).unwrap();
    assert!(!en.is_multilingual());
    assert_eq!(en.languages(), [("en", "english")]);
    assert_eq!(go(&en, language("en")).unwrap().language, Some("en"));
    assert!(matches!(go(&en, language("de")), Err(Error::Request(_))));
    let translate = Options {
        task: Task::Translate,
        ..Options::default()
    };
    assert!(matches!(go(&en, translate), Err(Error::Request(_))));
    // no language or task tokens at all, and an old config that says so only
    // by what it forces
    edit_json(&dir, "generation_config.json", |g| {
        let o = g.as_object_mut().unwrap();
        o.remove("is_multilingual");
        o.insert("forced_decoder_ids".into(), serde_json::json!([[1, 0]]));
    });
    edit_json(&dir, "tokenizer.json", |t| {
        let id = t["added_tokens"]
            .as_array()
            .unwrap()
            .iter()
            .find(|a| a["content"] == "<|notimestamps|>")
            .unwrap()["id"]
            .clone();
        let config = dir.join("generation_config.json");
        let mut g: Value = serde_json::from_slice(&std::fs::read(&config).unwrap()).unwrap();
        g["forced_decoder_ids"] = serde_json::json!([[1, id]]);
        std::fs::write(config, g.to_string()).unwrap();
    });
    let en = Transcriber::load(&dir, &Device::Cpu).unwrap();
    assert!(!en.is_multilingual());
    assert_eq!(go(&en, Options::default()).unwrap().language, Some("en"));
}

#[test]
fn filters_match_openai() {
    let logic = logic();
    let golden = tensors("rules.safetensors");
    let vectors = golden["vectors"].to_vec2::<f32>().unwrap();
    let suppressed = golden["suppressed"].to_vec2::<u8>().unwrap();
    let t = tiny();
    let (_, tok) = t.parts();
    let mut suppress = ids(&logic["non_speech"]);
    suppress.extend(
        [
            tok.transcribe,
            tok.translate,
            tok.sot_prev,
            tok.sot_lm,
            tok.no_speech,
        ]
        .into_iter()
        .flatten(),
    );
    suppress.push(tok.sot);
    let mut begin = tok.encode(" ").unwrap();
    begin.push(tok.eot);
    let rules = Rules {
        eot: tok.eot,
        no_timestamps: tok.no_timestamps,
        timestamp_begin: tok.timestamp_begin,
        suppress,
        begin_suppress: begin,
        max_initial_timestamp: Some(50),
    };
    for (case, want) in logic["rules"].as_array().unwrap().iter().zip(suppressed) {
        let mut logits = vectors[case["logits"].as_u64().unwrap() as usize].clone();
        let sampled = ids(&case["sampled"]);
        apply_rules(&rules, &sampled, &mut logits);
        let got: Vec<u8> = logits.iter().map(|&v| u8::from(v.is_infinite())).collect();
        let differ: Vec<usize> = (0..got.len()).filter(|&i| got[i] != want[i]).collect();
        assert!(differ.is_empty(), "{case}: tokens {differ:?}");
    }
}

#[test]
fn greedy_and_temperature_picks() {
    let inf = f32::NEG_INFINITY;
    let mut rng = Rng::new(5);
    assert_eq!(pick(&[1.0, 3.0, 3.0, inf], 0.0, &mut rng), Some(1));
    assert_eq!(pick(&[inf, inf], 0.0, &mut rng), None);
    assert_eq!(pick(&[inf, inf], 1.0, &mut rng), None);
    let mut counts = [0u32; 3];
    for _ in 0..20000 {
        counts[pick(&[0.0, 3f32.ln(), inf], 1.0, &mut rng).unwrap() as usize] += 1;
    }
    assert_eq!(counts[2], 0);
    assert!(
        (counts[1] as f32 / 20000.0 - 0.75).abs() < 0.02,
        "{counts:?}"
    );
}

#[test]
fn median_filter_and_dtw_match_openai() {
    let logic = logic();
    let row = |v: &Value| -> Vec<f32> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| number(x) as f32)
            .collect()
    };
    for case in logic["median"].as_array().unwrap() {
        assert_eq!(timing::median_filter(&row(&case[0])), row(&case[1]));
    }
    for case in logic["dtw"].as_array().unwrap() {
        let x = case["x"].as_array().unwrap();
        let cols = x[0].as_array().unwrap().len();
        let flat: Vec<f64> = x.iter().flat_map(row).map(f64::from).collect();
        let index = |v: &Value| v.as_i64().unwrap() as isize;
        let want: Vec<(isize, isize)> = case["path"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| (index(&p[0]), index(&p[1])))
            .collect();
        assert_eq!(timing::dtw(&flat, x.len(), cols), want, "{case}");
    }
}

#[test]
fn tokenizer_and_word_splitting_match_openai() {
    let logic = logic();
    let t = tiny();
    let (_, tok) = t.parts();
    for case in logic["encode"].as_array().unwrap() {
        let text = case[0].as_str().unwrap();
        assert_eq!(tok.encode(text).unwrap(), ids(&case[1]), "{text:?}");
        assert_eq!(tok.decode(&ids(&case[1])), text);
    }
    assert_eq!(tok.non_speech_tokens().unwrap(), ids(&logic["non_speech"]));
    for case in logic["split"].as_array().unwrap() {
        let got = timing::split_words(
            tok,
            case["language"].as_str().unwrap(),
            &ids(&case["tokens"]),
        );
        let words: Vec<&str> = case["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| w.as_str().unwrap())
            .collect();
        let groups: Vec<Vec<u32>> = case["groups"].as_array().unwrap().iter().map(ids).collect();
        assert_eq!(
            got.iter().map(|w| w.0.as_str()).collect::<Vec<_>>(),
            words,
            "{case}"
        );
        assert_eq!(got.into_iter().map(|w| w.1).collect::<Vec<_>>(), groups);
    }
}

#[test]
fn language_table() {
    let logic = logic();
    for (got, want) in LANGUAGES.iter().zip(logic["languages"].as_array().unwrap()) {
        assert_eq!(
            (got.0, got.1),
            (want[0].as_str().unwrap(), want[1].as_str().unwrap())
        );
    }
    assert_eq!(
        LANGUAGES.len(),
        logic["languages"].as_array().unwrap().len()
    );
    for (name, code) in logic["aliases"].as_object().unwrap() {
        assert_eq!(language_code(name), code.as_str(), "{name}");
    }
    assert_eq!(language_code("EN"), Some("en"));
    assert_eq!(language_code("Haitian Creole"), Some("ht"));
    assert_eq!(language_code("klingon"), None);
}

#[test]
fn word_times_match_openai() {
    let logic = logic();
    let t = tiny();
    let (_, tok) = t.parts();
    for case in logic["words"].as_array().unwrap() {
        let mut segments: Vec<Segment> = case["segments"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| Segment {
                id: 0,
                seek: s["seek"].as_u64().unwrap() as usize,
                start: number(&s["start"]),
                end: number(&s["end"]),
                text: String::new(),
                tokens: ids(&s["tokens"]),
                temperature: 0.0,
                avg_logprob: 0.0,
                compression_ratio: 0.0,
                no_speech_prob: Some(0.0),
                words: Vec::new(),
            })
            .collect();
        let offset = segments[0].seek as f64 / 100.0;
        timing::add_words(
            &mut segments,
            tok.eot,
            timings(&case["alignment"]),
            offset,
            number(&case["last_speech"]),
        );
        for (got, want) in segments.iter().zip(case["out"].as_array().unwrap()) {
            assert!((got.start - number(&want["start"])).abs() < 1e-9, "{case}");
            assert!((got.end - number(&want["end"])).abs() < 1e-9, "{case}");
            same_words(&got.words, &want["words"], 1e-6);
        }
    }
}

/// openai-whisper's `transcribe` with its decoder replaced by a script:
/// fallback, silence, slicing, seeking and the prompt.
#[test]
fn window_loop_matches_openai() {
    struct Script<'a> {
        calls: std::slice::Iter<'a, Value>,
        alignments: std::slice::Iter<'a, Value>,
    }
    impl Engine for Script<'_> {
        fn decode(&mut self, _: Window, temperature: f32, prompt: &[u32]) -> Result<Decoded> {
            let call = self.calls.next().expect("one decoding too many");
            assert!((temperature - number(&call["temperature"]) as f32).abs() < 1e-6);
            assert_eq!(prompt, ids(&call["prompt"]), "prompt");
            Ok(Decoded {
                tokens: ids(&call["tokens"]),
                avg_logprob: number(&call["avg_logprob"]) as f32,
                no_speech_prob: number(&call["no_speech_prob"]) as f32,
            })
        }
        fn align(&mut self, _: Window, _: &[u32]) -> Result<Vec<Timing>> {
            Ok(timings(self.alignments.next().expect("alignment")))
        }
    }
    let t = tiny();
    let (_, tok) = t.parts();
    for (n, case) in logic()["loop"].as_array().unwrap().iter().enumerate() {
        println!("case {n}");
        // openai-whisper skips `find_alignment` for no tokens; so do we
        let alignments: Vec<Value> = case["alignments"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|a| !a.as_array().unwrap().is_empty())
            .cloned()
            .collect();
        let mut script = Script {
            calls: case["calls"].as_array().unwrap().iter(),
            alignments: alignments.iter(),
        };
        let prompt = case["prompt"].as_str();
        let samples = case["samples"].as_u64().unwrap() as usize;
        let plan = Plan {
            tokenizer: tok,
            duration: samples as f64 / 16000.0,
            content_frames: samples / 160,
            window_frames: 200,
            temperatures: &FALLBACK,
            initial_prompt: prompt.map_or_else(Vec::new, |p| tok.encode(&format!(" {p}")).unwrap()),
            word_times: case["word_times"].as_bool().unwrap(),
        };
        let got = transcribe::run(&plan, &mut script, &|| false, &mut |_| {}).unwrap();
        same_segments(&got.segments, &ours(&case["segments"], samples), 1e-6);
        assert!(got.dropped_windows.is_empty());
        assert_eq!(got.text, case["text"].as_str().unwrap());
        assert!(script.calls.next().is_none(), "a decoding is missing");
    }
}

// ---- files ---------------------------------------------------------------

/// A writable copy of the tiny model.
fn copy(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("aie-speech-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for file in [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "model.safetensors",
    ] {
        std::fs::write(
            dir.join(file),
            std::fs::read(fixtures().join(file)).unwrap(),
        )
        .unwrap();
    }
    dir
}

fn edit_json(dir: &Path, file: &str, edit: impl FnOnce(&mut Value)) {
    let path = dir.join(file);
    let mut v: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    edit(&mut v);
    std::fs::write(path, v.to_string()).unwrap();
}

fn save(path: PathBuf, tensors: &HashMap<String, Tensor>) {
    candle_core::safetensors::save(tensors, path).unwrap();
}

fn text_of(dir: &Path) -> (String, Vec<f32>) {
    let t = Transcriber::load(dir, &Device::Cpu).unwrap();
    let got = t
        .transcribe_at(
            &signal(48000),
            &Options::default(),
            &[0.0],
            &|| false,
            &mut |_| {},
        )
        .unwrap();
    let (model, _) = t.parts();
    let cross = model
        .cross(&model.encode(vec![0.5; 80 * 200], &|| false).unwrap())
        .unwrap();
    let hidden = model
        .decode(&[1, 2], &mut SelfCache::default(), &cross, None, &|| false)
        .unwrap();
    (got.text, floats(&model.logits(&hidden).unwrap()))
}

#[test]
fn checkpoint_layouts() {
    let original = tensors("model.safetensors");
    let (text, logits) = text_of(&fixtures());

    // f16 and bf16 files load as f32 and round the weights
    for (dtype, tolerance) in [(DType::F16, 2e-2), (DType::BF16, 2e-1)] {
        let dir = copy(&format!("{dtype:?}"));
        let cast: HashMap<String, Tensor> = original
            .iter()
            .map(|(k, v)| (k.clone(), v.to_dtype(dtype).unwrap()))
            .collect();
        save(dir.join("model.safetensors"), &cast);
        // what that rounding gives in f32 is what the loader gives
        let back: HashMap<String, Tensor> = cast
            .iter()
            .map(|(k, v)| (k.clone(), v.to_dtype(DType::F32).unwrap()))
            .collect();
        let widened = copy(&format!("{dtype:?}-widened"));
        save(widened.join("model.safetensors"), &back);
        let (_, a) = text_of(&dir);
        close("cast", &a, &text_of(&widened).1, 0.0);
        close("rounded", &a, &logits, tolerance);
    }

    // shards with an index
    let dir = copy("sharded");
    let (a, b): (Vec<_>, Vec<_>) = original
        .clone()
        .into_iter()
        .partition(|(k, _)| k.contains("encoder."));
    let mut weight_map = serde_json::Map::new();
    for (file, part) in [("one.safetensors", a), ("two.safetensors", b)] {
        for (k, _) in &part {
            weight_map.insert(k.clone(), file.into());
        }
        save(dir.join(file), &part.into_iter().collect());
    }
    let index = dir.join("model.safetensors.index.json");
    let write = |map: &serde_json::Map<String, Value>| {
        std::fs::write(&index, serde_json::json!({ "weight_map": map }).to_string()).unwrap()
    };
    write(&weight_map);
    std::fs::remove_file(dir.join("model.safetensors")).unwrap();
    assert_eq!(text_of(&dir), (text.clone(), logits.clone()));
    for bad in [
        "../one.safetensors",
        "/etc/passwd",
        "a/b.safetensors",
        "..",
        "one.bin",
    ] {
        let mut map = weight_map.clone();
        map.insert("model.encoder.conv1.weight".into(), bad.into());
        write(&map);
        assert!(matches!(
            Transcriber::load(&dir, &Device::Cpu),
            Err(Error::Model(_))
        ));
    }

    // a stored proj_out: a copy changes nothing, another head is used
    let dir = copy("proj-out");
    let mut with = original.clone();
    let embed = original["model.decoder.embed_tokens.weight"].clone();
    with.insert("proj_out.weight".into(), embed.clone());
    save(dir.join("model.safetensors"), &with);
    assert_eq!(text_of(&dir), (text, logits.clone()));
    with.insert("proj_out.weight".into(), (embed * 2.0).unwrap());
    save(dir.join("model.safetensors"), &with);
    let doubled: Vec<f32> = logits.iter().map(|v| v * 2.0).collect();
    close("untied", &text_of(&dir).1, &doubled, 1e-6);
}

#[test]
fn bad_files_are_errors() {
    let refused = |dir: &Path, what: &str| {
        for result in [
            Transcriber::load(dir, &Device::Cpu).map(|_| ()),
            Transcriber::memory(dir, false).map(|_| ()),
        ] {
            let e = result.expect_err(what).to_string();
            println!("{what}: {e}");
        }
    };
    let original = tensors("model.safetensors");
    let dir = copy("bad");
    let file = dir.join("model.safetensors");
    let good = std::fs::read(&file).unwrap();

    let mut wrong = original.clone();
    let shape = Tensor::zeros((3, 3), DType::F32, &Device::Cpu).unwrap();
    wrong.insert("model.decoder.layers.1.fc1.weight".into(), shape);
    save(file.clone(), &wrong);
    refused(&dir, "shape");
    wrong = original.clone();
    wrong.remove("model.encoder.layer_norm.bias");
    save(file.clone(), &wrong);
    refused(&dir, "missing");
    wrong = original.clone();
    let ints = Tensor::zeros(16, DType::U32, &Device::Cpu).unwrap();
    wrong.insert("model.encoder.layer_norm.bias".into(), ints);
    save(file.clone(), &wrong);
    refused(&dir, "dtype");

    for (what, bytes) in [
        ("empty", Vec::new()),
        ("truncated", good[..good.len() - 100].to_vec()),
        ("huge header", [&u64::MAX.to_le_bytes()[..], b"{}"].concat()),
        ("not json", [&4u64.to_le_bytes()[..], b"nope"].concat()),
    ] {
        std::fs::write(&file, bytes).unwrap();
        refused(&dir, what);
    }
    std::fs::write(&file, &good).unwrap();

    type Edit = fn(&mut Value);
    let edits: [(&str, Edit); 7] = [
        ("config.json", |c| c["d_model"] = 0.into()),
        ("config.json", |c| c["d_model"] = 17.into()),
        ("config.json", |c| c["encoder_layers"] = u64::MAX.into()),
        ("config.json", |c| c["vocab_size"] = 10.into()),
        ("config.json", |c| c["model_type"] = "llama".into()),
        ("generation_config.json", |g| {
            g["alignment_heads"] = serde_json::json!([[9, 9]])
        }),
        ("generation_config.json", |g| {
            g["suppress_tokens"] = "x".into()
        }),
    ];
    for (name, edit) in edits {
        let before = std::fs::read(dir.join(name)).unwrap();
        edit_json(&dir, name, edit);
        let e = Transcriber::load(&dir, &Device::Cpu).map(|_| ());
        assert!(matches!(e, Err(Error::Model(_))), "{name}: {e:?}");
        std::fs::write(dir.join(name), before).unwrap();
    }
    std::fs::write(dir.join("tokenizer.json"), "{}").unwrap();
    assert!(Transcriber::load(&dir, &Device::Cpu).is_err());
}

#[test]
fn memory_is_read_from_headers() {
    let m = Transcriber::memory(&fixtures(), false).unwrap();
    // every stored tensor, as f32
    let stored: usize = tensors("model.safetensors")
        .values()
        .map(|t| t.elem_count() * 4)
        .sum();
    assert_eq!(m.weights_bytes, stored as u64);
    let half = Transcriber::memory(&fixtures(), true).unwrap();
    assert!(half.weights_bytes < m.weights_bytes);
}

/// Peaks seen with nvidia-smi, which also counts the CUDA context (about
/// 300 MiB on a V100): the estimate covers the rest.
#[test]
fn memory_covers_measured_peaks() {
    const MIB: u64 = 1 << 20;
    // d_model, layers, heads; vocabulary, mel bins; weights as F16 and the
    // measured peak, both in MiB
    for (name, d, enc, dec, heads, vocab, bins, weights, measured) in [
        ("turbo", 1280, 32, 4, 20, 51866, 128, 1542, 2460),
        ("small", 768, 12, 12, 12, 51865, 80, 460, 1148),
        ("base.en", 512, 6, 6, 8, 51864, 80, 137, 700),
    ] {
        let config = Config {
            d_model: d,
            encoder_layers: enc,
            decoder_layers: dec,
            encoder_heads: heads,
            decoder_heads: heads,
            encoder_ffn: 4 * d,
            decoder_ffn: 4 * d,
            mel_bins: bins,
            audio_ctx: 1500,
            text_ctx: 448,
            vocab,
        };
        let need = weights * MIB + working_bytes(&config, DType::F16) + 300 * MIB;
        assert!(need >= measured * MIB, "{name}: {} MiB", need / MIB);
    }
}

// ---- where we differ from openai-whisper ----------------------------------

/// Answers each decoding with the next of `answers`: its average log
/// probability and tokens. Records the temperatures and prompts asked for.
#[derive(Default)]
struct Answers {
    answers: std::collections::VecDeque<(f32, Vec<u32>)>,
    asked: Vec<(usize, f32, Vec<u32>)>,
}

impl Engine for Answers {
    fn decode(&mut self, window: Window, temperature: f32, prompt: &[u32]) -> Result<Decoded> {
        self.asked.push((window.seek, temperature, prompt.to_vec()));
        let (avg_logprob, tokens) = self.answers.pop_front().expect("one decoding too many");
        Ok(Decoded {
            tokens,
            avg_logprob,
            no_speech_prob: 0.1,
        })
    }

    fn align(&mut self, _: Window, _: &[u32]) -> Result<Vec<Timing>> {
        Ok(Vec::new())
    }
}

/// `text` said from `from` to `to`, in steps of 0.02 s.
fn said(tok: &Tokenizer, from: u32, text: &str, to: u32) -> Vec<u32> {
    let mut out = vec![tok.timestamp_begin + from];
    out.extend(tok.encode(text).unwrap());
    out.push(tok.timestamp_begin + to);
    out
}

/// Runs the window loop over windows of 2 s.
fn scripted(
    engine: &mut Answers,
    tok: &Tokenizer,
    samples: usize,
    temperatures: &[f32],
    prompt: &str,
) -> transcribe::Output {
    let plan = Plan {
        tokenizer: tok,
        content_frames: samples / 160,
        window_frames: 200,
        temperatures,
        initial_prompt: tok.encode(prompt).unwrap(),
        word_times: false,
        duration: samples as f64 / 16000.0,
    };
    let out = transcribe::run(&plan, engine, &|| false, &mut |_| {}).unwrap();
    assert!(engine.answers.is_empty(), "a decoding is missing");
    out
}

#[test]
fn an_exhausted_ladder_drops_the_window() {
    let t = tiny();
    let (_, tok) = t.parts();
    let bad = said(tok, 0, " on", 50);
    // likely enough, but repetitive
    let looping = said(tok, 0, &" on".repeat(20), 50);
    let good = said(tok, 0, " the word", 50);
    for (logprob, tokens) in [(-4.0, &bad), (-0.2, &looping)] {
        let mut engine = Answers::default();
        for _ in FALLBACK {
            engine.answers.push_back((logprob, tokens.clone()));
        }
        engine.answers.push_back((-0.2, good.clone()));
        let out = scripted(&mut engine, tok, 64000, &FALLBACK, " the word");
        assert_eq!(out.text, " the word");
        assert_eq!(out.segments.len(), 1);
        assert_eq!((out.segments[0].id, out.segments[0].seek), (0, 200));
        let [dropped] = &out.dropped_windows[..] else {
            panic!("{:?}", out.dropped_windows);
        };
        assert_eq!((dropped.start, dropped.end), (0.0, 2.0));
        let temperatures: Vec<f32> = dropped.attempts.iter().map(|a| a.temperature).collect();
        assert_eq!(temperatures, FALLBACK);
        assert!(dropped.attempts.iter().all(|a| a.avg_logprob == logprob));
        // the next window gets no prompt
        assert!(!engine.asked[0].2.is_empty());
        assert_eq!(engine.asked[6], (200, 0.0, Vec::new()));
    }
    // a temperature asked for alone is no ladder
    let mut engine = Answers::default();
    engine.answers.push_back((-4.0, bad));
    let out = scripted(&mut engine, tok, 32000, &[0.7], "");
    assert_eq!(out.text, " on");
    assert!(out.dropped_windows.is_empty());
}

#[test]
fn times_stay_inside_the_audio_and_empty_segments_are_left_out() {
    let t = tiny();
    let (_, tok) = t.parts();
    let mut tokens = said(tok, 0, " on", 10);
    tokens.extend(said(tok, 10, " ", 20));
    tokens.extend(said(tok, 20, " the word", 90));
    tokens.extend(said(tok, 95, " on", 99));
    let mut engine = Answers::default();
    engine.answers.push_back((-0.2, tokens));
    // 1 s of audio
    let out = scripted(&mut engine, tok, 16000, &FALLBACK, "");
    let got: Vec<(usize, f64, f64, &str)> = out
        .segments
        .iter()
        .map(|s| (s.id, s.start, s.end, s.text.as_str()))
        .collect();
    assert_eq!(
        got,
        [
            (0, 0.0, 0.2, " on"),
            (1, 0.4, 1.0, " the word"),
            (2, 1.0, 1.0, " on"),
        ]
    );
    assert_eq!(out.text, " on the word on");
}

/// The result, and the windows encoded for it.
fn counted(samples: &[f32], language: Option<&str>) -> (Transcript, usize) {
    let t = tiny();
    let options = Options {
        language: language.map(str::to_string),
        ..Options::default()
    };
    ENCODES.with(|n| n.set(0));
    let out = t
        .transcribe_at(samples, &options, &[0.0], &|| false, &mut |_| {})
        .unwrap();
    (out, ENCODES.with(std::cell::Cell::get))
}

#[test]
fn silence_is_not_given_to_the_model() {
    // -80 dBFS
    for quiet in [0.0, 1e-4] {
        let (out, encodes) = counted(&[quiet; 80000], None);
        assert_eq!(encodes, 0);
        assert_eq!(out.language, Some("en"));
        assert!(out.segments.is_empty() && out.dropped_windows.is_empty());
    }
    // a silent window, then sound: the language is heard in the second
    let mut audio = vec![0.0; 32000];
    audio.extend(signal(32000));
    let (auto, encodes) = counted(&audio, None);
    let (given, with_language) = counted(&audio, auto.language);
    assert_eq!(encodes, with_language);
    assert_eq!(auto.segments, given.segments);
    assert!(auto.segments.iter().all(|s| s.seek >= 200));
}

#[test]
fn detection_shares_the_first_windows_encoding() {
    // a full window, and a shorter one
    for samples in [32000, 16000] {
        let audio = signal(samples);
        let (auto, encodes) = counted(&audio, None);
        let (given, with_language) = counted(&audio, auto.language);
        assert_eq!(encodes, with_language, "{samples} samples");
        assert_eq!(auto.segments, given.segments);
    }
}
