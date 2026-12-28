//! Against `fixtures/goldens/phonon` (tools/goldens/phonon_goldens.py): a tiny
//! random checkpoint, with outputs from transformers (the flow model), from
//! pocket-tts' modules (the Mimi decoder) and from `tokenizers`.

use super::*;
use candle_core::safetensors::load;
use serde_json::{Value, json};
use std::collections::HashMap;

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/goldens/phonon")
}

fn json_file(name: &str) -> Value {
    serde_json::from_slice(&std::fs::read(fixture().join(name)).unwrap()).unwrap()
}

fn goldens() -> HashMap<String, Tensor> {
    load(fixture().join("goldens.safetensors"), &Device::Cpu).unwrap()
}

fn speaker() -> Speaker {
    Speaker::load(&fixture(), &Device::Cpu).unwrap()
}

/// The values here and the reference's are F32, computed in different orders:
/// a few units in the last place (1.2e-7 of the value) through some dozens of
/// operations. Differences are relative to the largest value compared.
const TOLERANCE: f32 = 4e-6;

#[track_caller]
fn close(got: &[f32], want: &Tensor, what: &str) {
    let want = want.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    let worst = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        worst <= TOLERANCE * scale,
        "{what}: off by {worst:e} (largest value {scale})"
    );
}

fn flat(t: &Tensor) -> Vec<f32> {
    t.flatten_all().unwrap().to_vec1().unwrap()
}

#[test]
fn the_flow_model_matches_transformers() {
    let s = speaker();
    let g = goldens();
    let never = || false;
    let tokens: Vec<u32> = g["flow.tokens"]
        .to_vec1::<i32>()
        .unwrap()
        .iter()
        .map(|&t| t as u32)
        .collect();
    assert_eq!(s.tokenizer.encode("Hello there."), tokens);

    let voice = s.voice(None).unwrap();
    let weights = Weights::open_file(&voice.path).unwrap();
    let wavs = weights
        .load(
            "speaker_wavs",
            &[1, s.speaker_dim, voice.frames],
            DType::F32,
            &Device::Cpu,
        )
        .unwrap();
    let prompt = s.flow.voice_prompt(&wavs).unwrap();
    close(&flat(&prompt), &g["flow.voice_prompt"], "voice prompt");

    let normed = |x: &Tensor| flat(&s.flow.normed(x).unwrap());
    let transformer = &s.flow.transformer;
    let mut cache = transformer.cache(64, &Device::Cpu).unwrap();
    let states = transformer.forward(&prompt, &mut cache, &never).unwrap();
    close(&normed(&states), &g["flow.voice_states"], "voice states");

    // through the cached prefill, as a request starts
    let prefill = s.prefill(voice, &never).unwrap();
    let mut cache = transformer.cache_from(&prefill, 64, &Device::Cpu).unwrap();
    let ids = Tensor::from_slice(&tokens, tokens.len(), &Device::Cpu).unwrap();
    let text = s.flow.text.index_select(&ids, 0).unwrap();
    let states = transformer.forward(&text, &mut cache, &never).unwrap();
    close(&normed(&states), &g["flow.text_states"], "text states");

    let noise = &g["flow.noise"];
    let mut previous = s.flow.bos.clone();
    let (mut states, mut logits, mut latents) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..noise.dim(0).unwrap() {
        let x = s.flow.audio_input(&previous).unwrap();
        let state = transformer.forward(&x, &mut cache, &never).unwrap();
        let (eos, latent) = s
            .flow
            .output(&state, &noise.narrow(0, i, 1).unwrap())
            .unwrap();
        states.extend(normed(&state));
        logits.push(eos);
        latents.extend(flat(&latent));
        previous = latent;
    }
    close(&states, &g["flow.states"], "states");
    close(&logits, &g["flow.eos"], "end-of-speech logits");
    close(&latents, &g["flow.latents"], "latents");
}

#[test]
fn the_decoder_matches_pocket_tts_streaming_and_whole() {
    let s = speaker();
    let g = goldens();
    let latents = &g["mimi.latents"];
    let frames = latents.dim(0).unwrap();
    for (groups, want) in [
        (vec![1, 8, 2], "mimi.streamed"),
        (vec![frames], "mimi.whole"),
        (vec![1; frames], "mimi.whole"),
        // more than the window holds before it is moved back
        (vec![8, 3], "mimi.whole"),
    ] {
        let mut state = s.mimi.state(&Device::Cpu).unwrap();
        let mut got = Vec::new();
        let mut at = 0;
        for n in groups.iter().copied() {
            let part = latents.narrow(0, at, n).unwrap();
            got.extend(s.mimi.decode(&part, &mut state, &|| false).unwrap());
            at += n;
        }
        close(&got, &g[want], &format!("{want} in {groups:?}"));
    }
}

/// A stream many times the window long decodes the same frame by frame and in
/// groups, across the moves of the cache.
#[test]
fn a_long_stream_keeps_its_window() {
    let s = speaker();
    let part = &goldens()["mimi.latents"];
    let latents = Tensor::cat(&[part; 9], 0).unwrap();
    let decode = |group: usize| {
        let mut state = s.mimi.state(&Device::Cpu).unwrap();
        let mut got = Vec::new();
        let frames = latents.dim(0).unwrap();
        for at in (0..frames).step_by(group) {
            let part = latents.narrow(0, at, group.min(frames - at)).unwrap();
            got.extend(s.mimi.decode(&part, &mut state, &|| false).unwrap());
        }
        Tensor::new(got, &Device::Cpu).unwrap()
    };
    close(
        &flat(&decode(1)),
        &decode(8),
        "frame by frame and in groups",
    );
}

#[test]
fn speaking_at_temperature_zero_matches_the_reference_loop() {
    let mut s = speaker();
    s.cfg.temperature = 0.0;
    let g = goldens();
    let request = json_file("e2e.json");
    let text = request["text"].as_str().unwrap();
    let options = SpeakOptions {
        voice: request["voice"].as_str().map(str::to_string),
        seed: 1,
    };
    let mut parts = Vec::new();
    let spoken = s
        .speak(text, &options, &|| false, &mut |a| parts.push(a.to_vec()))
        .unwrap();
    let frames = g["e2e.frames"].to_vec1::<i32>().unwrap()[0] as usize;
    assert_eq!(spoken.output_tokens, frames);
    assert_eq!((spoken.parts, spoken.capped), (1, 0));
    assert_eq!(spoken.input_tokens, g["e2e.tokens"].dim(0).unwrap());
    // one frame first, then eight
    assert_eq!(parts[0].len(), 1920);
    assert_eq!(parts[1].len(), 8 * 1920);
    let audio: Vec<f32> = parts.concat();
    assert_eq!(audio.len(), spoken.samples);
    close(&audio, &g["e2e.audio"], "audio");
}

#[test]
fn the_tokenizer_matches_the_tokenizers_library() {
    let s = speaker();
    for case in json_file("tokenizer_cases.json").as_array().unwrap() {
        let text = case["text"].as_str().unwrap();
        // this vocabulary has no piece for "ï", which this tokenizer folds
        // and `tokenizers` spells in bytes
        if text.contains('ï') {
            continue;
        }
        let want: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
        assert_eq!(s.tokenizer.encode(text), want, "{text:?}");
    }
}

fn say(s: &Speaker, text: &str, voice: Option<&str>, seed: u64) -> (Spoken, Vec<f32>) {
    let options = SpeakOptions {
        voice: voice.map(str::to_string),
        seed,
    };
    let mut audio = Vec::new();
    let spoken = s
        .speak(text, &options, &|| false, &mut |a| {
            audio.extend_from_slice(a)
        })
        .unwrap();
    (spoken, audio)
}

#[test]
fn voices_are_found_in_any_case_and_without_accents() {
    let s = speaker();
    assert_eq!(s.voices(), ["Zoë", "default"]);
    assert_eq!(s.default_voice(), "default");
    assert_eq!(s.sample_rate(), 24000);
    let (_, zoe) = say(&s, "a test", Some("Zoë"), 3);
    for name in ["zoë", "ZOE", "zoe", "Zoe\u{308}"] {
        assert_eq!(say(&s, "a test", Some(name), 3).1, zoe, "{name}");
    }
    let (_, default) = say(&s, "a test", None, 3);
    assert_ne!(default, zoe);
    for name in ["", "DEFAULT"] {
        assert_eq!(say(&s, "a test", Some(name), 3).1, default);
    }
    let options = SpeakOptions {
        voice: Some("alloy".into()),
        seed: 0,
    };
    let Err(Error::Request(message)) = s.check("hello", &options) else {
        panic!("an unknown voice must be refused");
    };
    assert!(
        message.contains("alloy") && message.contains("Zoë, default"),
        "{message}"
    );
}

#[test]
fn the_seed_decides_the_audio_and_speakers_are_shared() {
    fn shared<T: Send + Sync>(_: &T) {}
    let s = speaker();
    shared(&s);
    let (_, first) = say(&s, "hello there", None, 7);
    std::thread::scope(|scope| {
        let again = scope.spawn(|| say(&s, "hello there", None, 7).1);
        assert_ne!(say(&s, "hello there", None, 8).1, first);
        assert_eq!(again.join().unwrap(), first);
    });
}

#[test]
fn long_texts_are_spoken_in_groups_that_stand_alone() {
    let mut s = speaker();
    s.cfg.temperature = 0.0;
    let text = "This is a test, the one and the two. ".repeat(6);
    let chunks = s.tokenizer.chunks(&text).unwrap();
    assert!(chunks.len() > 1, "{chunks:?}");
    let (spoken, audio) = say(&s, &text, None, 0);
    assert_eq!(spoken.parts, chunks.len());
    assert_eq!(spoken.samples, spoken.output_tokens * 1920);
    let parts: Vec<f32> = chunks.iter().flat_map(|c| say(&s, c, None, 0).1).collect();
    assert_eq!(audio, parts);
}

#[test]
fn the_frame_budget_ends_what_the_model_does_not() {
    let mut s = speaker();
    s.cfg.eos_threshold = f32::MAX;
    let (spoken, audio) = say(&s, "hello", None, 0);
    assert_eq!(spoken.capped, 1);
    assert_eq!(
        spoken.output_tokens,
        frame_budget(spoken.input_tokens, 12.5)
    );
    assert_eq!(audio.len(), spoken.output_tokens * 1920);
    // an end signalled at once still has its tail: four words or fewer get
    // three more frames, longer texts one
    s.cfg.eos_threshold = f32::MIN;
    assert_eq!(say(&s, "hello", None, 0).0.output_tokens, 4);
    assert_eq!(say(&s, "this is a test there", None, 0).0.output_tokens, 2);
}

#[test]
fn cancelling_stops_a_request() {
    let s = speaker();
    let calls = std::cell::Cell::new(0);
    let chunks = std::cell::Cell::new(0);
    for limit in [0, 1, 5, 40] {
        calls.set(0);
        let got = s.speak(
            &"this is a test. ".repeat(20),
            &SpeakOptions::default(),
            &|| {
                calls.set(calls.get() + 1);
                calls.get() > limit
            },
            &mut |_| chunks.set(chunks.get() + 1),
        );
        assert!(matches!(got, Err(Error::Cancelled)), "{limit}: {got:?}");
    }
    assert!(chunks.get() <= 1);
}

#[test]
fn odd_texts_are_spoken_or_refused() {
    let s = speaker();
    for text in ["", "   ", "👋👋", "\u{0}\u{7}\u{1b}", "\n"] {
        let got = s.check(text, &SpeakOptions::default());
        assert!(matches!(got, Err(Error::Request(_))), "{text:?}: {got:?}");
    }
    let long = "a".repeat(MAX_INPUT_CHARS + 1);
    assert!(s.check(&long, &SpeakOptions::default()).is_err());
    let word = "a".repeat(4096);
    s.check(&word, &SpeakOptions::default()).unwrap();
    for text in ["...", "?!", "日本語 🎉", "a\u{0}b", "$", &"x".repeat(300)] {
        let (spoken, audio) = say(&s, text, None, 0);
        assert!(
            spoken.samples > 0 && audio.len() == spoken.samples,
            "{text:?}"
        );
    }
}

#[test]
fn memory_is_planned_from_the_headers() {
    let memory = Speaker::memory(&fixture(), false).unwrap();
    let file = std::fs::metadata(fixture().join("model.safetensors")).unwrap();
    assert!(memory.weights_bytes > 0 && memory.weights_bytes < 2 * file.len());
    assert!(memory.working_bytes > 0);
}

/// A copy of the fixture with `change` made to it.
fn changed(name: &str, change: impl FnOnce(&Path)) -> (Result<Speaker>, Result<Memory>) {
    let dir = std::env::temp_dir().join(format!("aie-phonon-{}-{name}", std::process::id()));
    std::fs::create_dir_all(dir.join("voices")).unwrap();
    for file in [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "model.safetensors",
        "default-voice.safetensors",
        "voices/Zoë.safetensors",
    ] {
        std::fs::copy(fixture().join(file), dir.join(file)).unwrap();
    }
    change(&dir);
    let got = (
        Speaker::load(&dir, &Device::Cpu),
        Speaker::memory(&dir, false),
    );
    std::fs::remove_dir_all(&dir).unwrap();
    got
}

fn edit_config(dir: &Path, edit: impl FnOnce(&mut Value)) {
    let path = dir.join("config.json");
    let mut config: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    edit(&mut config);
    std::fs::write(path, config.to_string()).unwrap();
}

#[track_caller]
fn refused(got: (Result<Speaker>, Result<Memory>), why: &str) {
    for got in [got.0.map(|_| ()), got.1.map(|_| ())] {
        match got {
            Err(Error::Model(m)) => assert!(m.contains(why), "{m:?} does not say {why:?}"),
            other => panic!("expected a model error about {why:?}, got {other:?}"),
        }
    }
}

#[test]
fn unsupported_and_broken_models_are_refused() {
    type Edit = fn(&mut Value);
    let configs: [(Edit, &str); 14] = [
        (|c| c["model_type"] = json!("vits"), "model_type"),
        (|c| c["flow_lm"]["d_model"] = json!(0), "d_model"),
        (|c| c["flow_lm"]["d_model"] = json!(u64::MAX), "d_model"),
        (|c| c["flow_lm"]["num_heads"] = json!(3), "heads"),
        (|c| c["flow_lm"]["gelu"] = json!("relu"), "gelu"),
        (
            |c| c["flow_lm"]["time_rms_norm"] = json!("rms_var"),
            "time_rms_norm",
        ),
        (
            |c| c["flow_lm"]["flow_type"] = json!("drifting"),
            "flow_type",
        ),
        (|c| c["lsd_decode_steps"] = json!(4), "lsd_decode_steps"),
        (|c| c["mimi"]["frame_rate"] = json!(13.0), "do not agree"),
        (|c| c["mimi"]["ratios"] = json!([0]), "ratios"),
        (|c| c["mimi"]["n_filters"] = json!(1 << 14), "n_filters"),
        (|c| c["temp"] = json!("warm"), "config.json"),
        (|c| c["fuser"]["sum"] = json!([]), "conditioning"),
        (|c| c["flow_lm"]["dim_feedforward"] = json!(64), "shape"),
    ];
    for (i, (edit, why)) in configs.into_iter().enumerate() {
        // a temperature that is no number is only used without the other file
        let got = changed(&format!("config-{i}"), |dir| {
            if why == "config.json" {
                std::fs::write(dir.join("generation_config.json"), r#"{"temperature":-1}"#)
                    .unwrap();
            }
            edit_config(dir, edit);
        });
        let why = if why == "config.json" {
            "temperature"
        } else {
            why
        };
        refused(got, why);
    }

    let voice = |dir: &Path| dir.join("voices/Zoë.safetensors");
    refused(
        changed("voice-short", |d| {
            std::fs::write(voice(d), b"nonsense").unwrap()
        }),
        "voice",
    );
    refused(
        changed("voice-model", |d| {
            std::fs::copy(d.join("model.safetensors"), voice(d)).unwrap();
        }),
        "speaker_wavs",
    );
    refused(
        changed("voice-default", |d| {
            std::fs::remove_file(d.join("default-voice.safetensors")).unwrap();
        }),
        "default",
    );
    refused(
        changed("weights", |d| {
            std::fs::copy(
                d.join("default-voice.safetensors"),
                d.join("model.safetensors"),
            )
            .unwrap();
        }),
        "tensor",
    );
    let (load, _) = changed("tokenizer", |d| {
        std::fs::write(d.join("tokenizer.json"), r#"{"model":{"type":"BPE"}}"#).unwrap();
    });
    assert!(matches!(load, Err(Error::Model(_))));
}

#[test]
fn a_text_that_reads_out_too_long_is_refused() {
    let s = speaker();
    let options = SpeakOptions::default();
    let Err(Error::Request(message)) = s.check(&"≤ ".repeat(2048), &options) else {
        panic!("symbols read out for hours must be refused");
    };
    assert!(message.contains("15 minutes"), "{message}");
}
