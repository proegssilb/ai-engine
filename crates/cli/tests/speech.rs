//! Speech to text end to end: the real binary serves the checked-in tiny
//! Whisper and Parakeet, added to its store as model folders. The models are
//! random, so the words mean nothing; what is checked is everything around
//! them. Needs no pulled model.

#![forbid(unsafe_code)]

use reqwest::multipart::{Form, Part};
use serde_json::{Value, json};
use std::path::Path;
use std::time::Instant;

mod common;
use common::{Server, intent, parsed, refused};

const MODEL: &str = "local/tiny-whisper:latest";

/// A 16-bit mono WAV of `seconds` at 16 kHz: a signal that isn't silence.
fn wav(seconds: u32) -> Vec<u8> {
    let data: Vec<u8> = (0..i64::from(seconds) * 16_000)
        .flat_map(|i| {
            let loud = 1 + (i / 8000) % 3;
            let v = loud * ((i * 37) % 200 - 100) * 40 + ((i * i * 7) % 1009 - 504) * 8;
            (v as i16).to_le_bytes()
        })
        .collect();
    let len = data.len() as u32;
    let mut out = b"RIFF".to_vec();
    out.extend((36 + len).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend([1u16, 1].iter().flat_map(|v| v.to_le_bytes()));
    out.extend([16_000u32, 32_000].iter().flat_map(|v| v.to_le_bytes()));
    out.extend([2u16, 16].iter().flat_map(|v| v.to_le_bytes()));
    out.extend(b"data");
    out.extend(len.to_le_bytes());
    out.extend(data);
    out
}

/// [`wav`] with nothing in it.
fn silence(seconds: u32) -> Vec<u8> {
    let mut out = wav(seconds);
    out[44..].fill(0);
    out
}

trait Audio {
    fn form(audio: &[u8], fields: &[(&str, &str)]) -> Form;
    async fn audio(&self, route: &str, form: Form) -> (u16, String, String);
    async fn transcribe(&self, audio: &[u8], fields: &[(&str, &str)]) -> (u16, String);
}

impl Audio for Server {
    fn form(audio: &[u8], fields: &[(&str, &str)]) -> Form {
        let mut form = Form::new().part("file", Part::bytes(audio.to_vec()).file_name("audio.wav"));
        for (k, v) in fields {
            form = form.text(k.to_string(), v.to_string());
        }
        form
    }

    async fn audio(&self, route: &str, form: Form) -> (u16, String, String) {
        let r = self
            .c
            .post(self.url(&format!("/v1/audio/{route}")))
            .multipart(form)
            .send()
            .await
            .unwrap();
        let code = r.status().as_u16();
        let kind = r
            .headers()
            .get("content-type")
            .map_or("", |v| v.to_str().unwrap())
            .to_string();
        (code, kind, r.text().await.unwrap())
    }

    async fn transcribe(&self, audio: &[u8], fields: &[(&str, &str)]) -> (u16, String) {
        let (code, _, body) = self
            .audio("transcriptions", Self::form(audio, fields))
            .await;
        (code, body)
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn serve_speech_to_text() {
    let home = std::env::temp_dir().join(format!("aie-e2e-speech-{}", std::process::id()));
    let folder = home.join("folder");
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(
        home.join("config.toml"),
        format!("stores = [{:?}]\nthreads = 2\n", home.join("store")),
    )
    .unwrap();
    let goldens = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/goldens/whisper");
    for f in [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "model.safetensors",
    ] {
        std::fs::copy(goldens.join(f), folder.join(f)).unwrap();
    }
    let (s, _d) = Server::start(&home).await;
    let cli = |args: &[&str]| s.cli(args);
    let (ok, out) = cli(&["add", folder.to_str().unwrap(), "--name", "tiny-whisper"]);
    assert!(ok, "{out}");

    listing(&s).await;
    formats(&s).await;
    refusals(&s).await;
    wrong_kinds(&s).await;
    load_and_unload(&s).await;
    placement(&s, &cli).await;
    turns_and_hang_ups(&s).await;
}

async fn listing(s: &Server) {
    let tags = s.get("/api/tags").await;
    let m = &tags["models"][0];
    assert_eq!(m["name"], MODEL, "{tags}");
    assert_eq!(m["details"]["format"], "safetensors");
    assert_eq!(m["details"]["family"], "whisper");
    assert_eq!(m["details"]["quantization_level"], "F32");
    let (code, v) = s.post("/api/show", json!({ "model": MODEL })).await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(v["capabilities"], json!(["audio"]));
    assert_eq!(v["model_info"]["general.architecture"], "whisper");
    assert!(v["model_info"]["general.parameter_count"].as_u64().unwrap() > 1000);
    assert_eq!(s.get("/v1/models").await["data"][0]["id"], MODEL);
}

async fn formats(s: &Server) {
    let audio = wav(5);
    let ask = |fields: &[(&str, &str)]| Server::form(&audio, fields);
    let model = ("model", MODEL);
    // the random model's decodings are all poor, so the default ladder of
    // temperatures leaves every window out; one temperature keeps its result
    let kept = ("temperature", "0.2");

    let (code, body) = s
        .transcribe(&audio, &[model, ("response_format", "verbose_json")])
        .await;
    assert_eq!(code, 200, "{body}");
    assert!(parsed(&body)["segments"].is_array(), "{body}");
    // silence never reaches the model, whatever the temperature
    let (code, body) = s.transcribe(&silence(2), &[model, kept]).await;
    assert_eq!((code, parsed(&body)), (200, json!({ "text": "" })));
    // recordings in other formats than WAV
    let recordings = Path::new(env!("CARGO_MANIFEST_DIR")).join("../audio/tests/fixtures");
    for name in [
        "tone.mp3",
        "tone.flac",
        "tone.m4a",
        "tone.webm",
        "tone-opus.ogg",
    ] {
        let recording = std::fs::read(recordings.join(name)).unwrap();
        let verbose = ("response_format", "verbose_json");
        let (code, body) = s.transcribe(&recording, &[model, kept, verbose]).await;
        assert_eq!(code, 200, "{name}: {body}");
        assert!(
            parsed(&body)["duration"].as_f64().unwrap() > 0.5,
            "{name}: {body}"
        );
    }

    let (code, kind, body) = s.audio("transcriptions", ask(&[model, kept])).await;
    assert_eq!((code, kind.as_str()), (200, "application/json"), "{body}");
    let text = parsed(&body)["text"].as_str().unwrap().to_string();
    assert!(!text.is_empty());
    assert_eq!(parsed(&body).as_object().unwrap().len(), 1);

    let (code, kind, body) = s
        .audio(
            "transcriptions",
            ask(&[model, kept, ("response_format", "text")]),
        )
        .await;
    assert_eq!((code, kind.as_str()), (200, "text/plain; charset=utf-8"));
    assert_eq!(body, text);

    let (code, kind, body) = s
        .audio(
            "transcriptions",
            ask(&[model, kept, ("response_format", "srt")]),
        )
        .await;
    assert_eq!(code, 200, "{body}");
    assert!(kind.starts_with("application/x-subrip"), "{kind}");
    assert!(body.starts_with("1\n00:00:"), "{body}");
    assert!(body.contains(" --> ") && body.ends_with("\n\n"), "{body}");

    let (code, kind, body) = s
        .audio(
            "transcriptions",
            ask(&[model, kept, ("response_format", "vtt")]),
        )
        .await;
    assert_eq!(code, 200, "{body}");
    assert!(kind.starts_with("text/vtt"), "{kind}");
    assert!(body.starts_with("WEBVTT\n\n00:00:"), "{body}");

    let verbose = ("response_format", "verbose_json");
    let (code, _, body) = s
        .audio("transcriptions", ask(&[model, kept, verbose]))
        .await;
    assert_eq!(code, 200, "{body}");
    let v = parsed(&body);
    assert_eq!(v["task"], "transcribe");
    assert_eq!(v["text"], text);
    assert_eq!(v["duration"], 5.0);
    assert!(v["language"].as_str().unwrap().len() > 2, "{v}");
    assert_eq!(v["usage"], json!({ "type": "duration", "seconds": 5 }));
    assert!(v.get("words").is_none());
    for (i, segment) in v["segments"].as_array().unwrap().iter().enumerate() {
        assert_eq!(segment["id"], i);
        for key in [
            "seek",
            "start",
            "end",
            "temperature",
            "avg_logprob",
            "compression_ratio",
            "no_speech_prob",
        ] {
            assert!(segment[key].is_number(), "{key}: {segment}");
        }
        assert!(segment["text"].is_string() && segment["tokens"].is_array());
    }

    // words, alone and with segments, in both spellings of the list's name
    let granularity = "timestamp_granularities[]";
    let (code, _, body) = s
        .audio(
            "transcriptions",
            ask(&[model, kept, verbose, (granularity, "word")]),
        )
        .await;
    assert_eq!(code, 200, "{body}");
    let v = parsed(&body);
    assert!(v.get("segments").is_none(), "{v}");
    for w in v["words"].as_array().unwrap() {
        assert!(w["word"].is_string() && w["start"].is_number() && w["end"].is_number());
    }
    assert!(!v["words"].as_array().unwrap().is_empty());
    let (code, _, body) = s
        .audio(
            "transcriptions",
            ask(&[
                model,
                kept,
                verbose,
                ("timestamp_granularities", "word"),
                (granularity, "segment"),
            ]),
        )
        .await;
    assert_eq!(code, 200, "{body}");
    let v = parsed(&body);
    assert!(v["words"].is_array() && v["segments"].is_array(), "{v}");

    // everything that may be said and changes nothing
    let (code, body) = s
        .transcribe(
            &audio,
            &[
                model,
                ("language", "en-US"),
                ("prompt", "word"),
                ("temperature", "0"),
                ("stream", "false"),
                ("chunking_strategy", "auto"),
            ],
        )
        .await;
    assert_eq!(code, 200, "{body}");
    let (code, body) = s
        .transcribe(&audio, &[model, kept, verbose, ("languages[]", "German")])
        .await;
    assert_eq!(code, 200, "{body}");
    assert_eq!(parsed(&body)["language"], "german");

    // the stream: the deltas add up to the whole, which is the plain answer
    for format in ["json", "text"] {
        let (code, kind, body) = s
            .audio(
                "transcriptions",
                ask(&[model, kept, ("stream", "true"), ("response_format", format)]),
            )
            .await;
        assert_eq!(code, 200, "{body}");
        assert!(kind.starts_with("text/event-stream"), "{kind}");
        let events: Vec<Value> = body
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .map(parsed)
            .collect();
        let (done, deltas) = events.split_last().unwrap();
        assert_eq!(done["type"], "transcript.text.done", "{body}");
        assert_eq!(done["text"], text);
        let joined: String = deltas
            .iter()
            .map(|d| {
                assert_eq!(d["type"], "transcript.text.delta", "{body}");
                d["delta"].as_str().unwrap()
            })
            .collect();
        assert_eq!(joined.trim(), text);
    }

    let (code, _, body) = s.audio("translations", ask(&[model, kept, verbose])).await;
    assert_eq!(code, 200, "{body}");
    let v = parsed(&body);
    assert_eq!(v["task"], "translate");
    assert_eq!(v["language"], "english");
    let (code, _, body) = s.audio("translations", ask(&[model, kept])).await;
    assert_eq!(code, 200, "{body}");
    assert!(parsed(&body)["text"].is_string());
}

async fn refusals(s: &Server) {
    let audio = wav(1);
    let model = ("model", MODEL);
    let verbose = ("response_format", "verbose_json");
    for (fields, param) in [
        (vec![("include[]", "logprobs")], "include"),
        (vec![("include", "logprobs")], "include"),
        (vec![("keywords[]", "x")], "keywords"),
        (vec![("keywords", "x")], "keywords"),
        (vec![("known_speaker_names[]", "x")], "known_speaker_names"),
        (
            vec![("known_speaker_references[]", "x")],
            "known_speaker_references",
        ),
        (
            vec![("chunking_strategy[type]", "server_vad")],
            "chunking_strategy",
        ),
        (vec![("chunking_strategy", "{}")], "chunking_strategy"),
        (vec![("to_language", "de")], "to_language"),
        (vec![("langauge", "de")], "langauge"),
        (
            vec![("response_format", "diarized_json")],
            "response_format",
        ),
        (vec![("response_format", "xml")], "response_format"),
        (vec![("language", "xx")], "language"),
        (
            vec![("languages[]", "de"), ("languages[]", "fr")],
            "languages",
        ),
        (vec![("languages[]", "de"), ("language", "de")], "languages"),
        (vec![("temperature", "2")], "temperature"),
        (vec![("temperature", "NaN")], "temperature"),
        (vec![("stream", "maybe")], "stream"),
        (vec![("stream", "true"), verbose], "stream"),
        (
            vec![("stream", "true"), ("response_format", "srt")],
            "stream",
        ),
        (
            vec![("timestamp_granularities[]", "word")],
            "timestamp_granularities",
        ),
        (
            vec![verbose, ("timestamp_granularities[]", "letter")],
            "timestamp_granularities",
        ),
        (vec![("prompt", "a"), ("prompt", "b")], "prompt"),
        (vec![("model", MODEL)], "model"),
        (vec![("prompt[]", "a")], "prompt"),
    ] {
        let mut all = vec![model];
        all.extend(fields.iter().copied());
        refused(s.transcribe(&audio, &all).await, 400, param);
    }
    for (field, value, param) in [
        ("stream", "true", "stream"),
        ("to_language", "en", "to_language"),
        (
            "timestamp_granularities[]",
            "segment",
            "timestamp_granularities",
        ),
        ("chunking_strategy", "auto", "chunking_strategy"),
        ("languages[]", "de", "languages"),
    ] {
        let form = Server::form(&audio, &[model, (field, value)]);
        let (code, _, body) = s.audio("translations", form).await;
        refused((code, body), 400, param);
    }
    refused(s.transcribe(&audio, &[]).await, 400, "model");
    refused(
        s.transcribe(&audio, &[("model", "local/nope")]).await,
        404,
        "model",
    );
    refused(s.transcribe(b"", &[model]).await, 400, "file");
    let why = refused(s.transcribe(b"not audio", &[model]).await, 400, "file");
    assert!(!why.is_empty());
    let form = Form::new().text("model", MODEL);
    let (code, _, body) = s.audio("transcriptions", form).await;
    refused((code, body), 400, "file");
    let big = vec![0u8; (128 << 20) + 1];
    refused(s.transcribe(&big, &[model]).await, 413, "file");
    let (code, v) = s
        .post("/v1/audio/transcriptions", json!({ "model": MODEL }))
        .await;
    assert_eq!(code, 400, "{v}");
    assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
}

/// A speech model writes no text, and no other model transcribes.
async fn wrong_kinds(s: &Server) {
    let chat = json!([{ "role": "user", "content": "hi" }]);
    for (path, body) in [
        ("/api/generate", json!({ "model": MODEL, "prompt": "hi" })),
        ("/api/chat", json!({ "model": MODEL, "messages": chat })),
        (
            "/v1/chat/completions",
            json!({ "model": MODEL, "messages": chat }),
        ),
        ("/v1/completions", json!({ "model": MODEL, "prompt": "hi" })),
        (
            "/v1/messages",
            json!({ "model": MODEL, "max_tokens": 4, "messages": chat }),
        ),
        (
            "/v1/messages/count_tokens",
            json!({ "model": MODEL, "messages": chat }),
        ),
        ("/api/embed", json!({ "model": MODEL, "input": "hi" })),
        ("/api/embeddings", json!({ "model": MODEL, "prompt": "hi" })),
        ("/v1/embeddings", json!({ "model": MODEL, "input": "hi" })),
    ] {
        let (code, v) = s.post(path, body).await;
        assert_eq!(code, 400, "{path}: {v}");
        let message = v["error"]["message"].as_str().or(v["error"].as_str());
        assert!(message.unwrap().contains("speech-to-text"), "{path}: {v}");
        // each API's own shape
        match path {
            "/v1/messages" | "/v1/messages/count_tokens" => assert_eq!(v["type"], "error"),
            p if p.starts_with("/v1") => assert_eq!(v["error"]["type"], "invalid_request_error"),
            _ => assert!(v["error"].is_string(), "{v}"),
        }
    }
    let llm = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/goldens/tiny-qwen3.gguf");
    let llm = llm.display().to_string();
    let why = refused(
        s.transcribe(&wav(1), &[("model", &llm)]).await,
        400,
        "model",
    );
    assert!(why.contains("isn't a speech-to-text model"), "{why}");
}

async fn load_and_unload(s: &Server) {
    assert_eq!(s.loaded().await, 1);
    let ps = s.get("/api/ps").await;
    let m = &ps["models"][0];
    assert!(m["size"].as_u64().unwrap() > 0, "{ps}");
    assert_eq!(m["size_vram"], 0);
    // what its process holds in RAM, with its weights named
    assert_eq!(m["size"], m["usage"]["ram"], "{ps}");
    assert_eq!(m["usage"]["host"]["source"], "measured", "{ps}");
    assert!(m["usage"]["host"]["weights"].as_u64() > Some(0), "{ps}");
    assert_eq!(m["details"]["family"], "whisper");
    let (code, v) = s
        .post("/api/generate", json!({ "model": MODEL, "keep_alive": 0 }))
        .await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(s.loaded().await, 0);
    let (code, v) = s
        .post("/api/chat", json!({ "model": MODEL, "messages": [] }))
        .await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(s.loaded().await, 1);

    // its memory shows in the machine view while it is loaded
    let machine = s.get("/api/aie/machine").await;
    let m = &machine["models"][0];
    assert_eq!(m["model"], MODEL, "{machine}");
    assert!(m["bytes_by_tier"]["ram"].as_u64().unwrap() > 0, "{m}");
    assert_eq!(
        m["planned"]["speech model"]["ram"],
        m["bytes_by_tier"]["ram"]
    );
    assert!(m["memory"][0]["model"].as_u64().unwrap() > 0, "{m}");
}

async fn placement(s: &Server, cli: &dyn Fn(&[&str]) -> (bool, String)) {
    let url = format!("/api/aie/placement?model={MODEL}");
    let v = s.get(&url).await;
    assert_eq!(v["anatomy"]["speech"], true, "{v}");
    assert_eq!(v["anatomy"]["architecture"], "whisper");
    assert!(v["anatomy"]["bytes"].as_u64().unwrap() > 0);
    assert!(
        v["loaded"]["planned"]["speech model"]["ram"].is_number(),
        "{v}"
    );

    s.refused_placements(MODEL).await;

    let edits = json!({ "edits": [{ "model": MODEL, "intent": intent(json!("Ram"), "candle") }] });
    let (code, v) = s.post("/api/aie/placement/apply", edits).await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(v["check"]["fits"], true, "{v}");
    assert!(
        v["check"]["models"][MODEL]["need"]["RAM"].as_u64().unwrap() > 0,
        "{v}"
    );
    assert_eq!(v["results"][0]["ok"], true, "{v}");
    let (ok, out) = cli(&["place", MODEL]);
    assert!(
        ok && out.contains("speech to text") && out.contains("saved intent"),
        "{out}"
    );
    for command in ["ps", "ls"] {
        let (ok, out) = cli(&[command]);
        assert!(ok && out.contains(MODEL), "{command}: {out}");
    }
    let (ok, out) = cli(&["place", MODEL, "--auto", "--reload"]);
    assert!(ok, "{out}");
}

async fn turns_and_hang_ups(s: &Server) {
    // long enough that computing it takes a good while
    let long = wav(20 * 60);
    let short = wav(3);
    let model = ("model", MODEL);
    // one temperature: segments are kept, and arrive as they are made
    let kept = ("temperature", "0.2");
    let (code, expected) = s.transcribe(&short, &[model, kept]).await;
    assert_eq!(code, 200, "{expected}");

    // two at once: both answered, each as on its own
    let medium = wav(120);
    let fields = [model, kept];
    let (a, b) = tokio::join!(
        s.transcribe(&medium, &fields),
        s.transcribe(&medium, &fields)
    );
    assert_eq!((a.0, b.0), (200, 200), "{a:?} {b:?}");
    assert_eq!(a.1, b.1);

    let started = Instant::now();
    let (code, _) = s.transcribe(&long, &[model, kept]).await;
    assert_eq!(code, 200);
    let whole = started.elapsed();

    for stream in ["true", "false"] {
        let form = Server::form(&long, &[model, kept, ("stream", stream)]);
        let request = s.c.post(s.url("/v1/audio/transcriptions")).multipart(form);
        if stream == "true" {
            let mut r = request.send().await.unwrap();
            assert_eq!(r.status().as_u16(), 200);
            assert!(r.chunk().await.unwrap().is_some());
            drop(r);
        } else {
            // gives up well before the answer
            let gone = request.timeout(whole / 4).send().await;
            assert!(gone.is_err());
        }
        // had the long one gone on, this would wait for it
        let started = Instant::now();
        let (code, got) = s.transcribe(&short, &[model, kept]).await;
        assert_eq!((code, &got), (200, &expected));
        assert!(
            started.elapsed() < whole / 3,
            "{stream}: {:?} after a hang-up, the whole takes {whole:?}",
            started.elapsed()
        );
    }
}

const PARAKEET: &str = "local/tiny-parakeet:latest";

/// What differs from Whisper: no translation, prompt or temperature, fewer
/// languages, and none it says it heard.
#[tokio::test(flavor = "multi_thread")]
async fn serve_parakeet() {
    let home = std::env::temp_dir().join(format!("aie-e2e-parakeet-{}", std::process::id()));
    let folder = home.join("folder");
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(
        home.join("config.toml"),
        format!("stores = [{:?}]\nthreads = 2\n", home.join("store")),
    )
    .unwrap();
    let goldens = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/goldens/parakeet");
    for f in [
        "config.json",
        "processor_config.json",
        "tokenizer.json",
        "model.safetensors",
    ] {
        std::fs::copy(goldens.join(f), folder.join(f)).unwrap();
    }
    let (s, _d) = Server::start(&home).await;
    let (ok, out) = s.cli(&["add", folder.to_str().unwrap(), "--name", "tiny-parakeet"]);
    assert!(ok, "{out}");

    let audio = wav(5);
    let model = ("model", PARAKEET);
    let verbose = ("response_format", "verbose_json");

    // refused by name, before the model is loaded
    for (field, value, param) in [
        ("prompt", "word", "prompt"),
        ("temperature", "0.5", "temperature"),
        ("language", "ja", "language"),
        ("languages[]", "ja", "languages"),
    ] {
        refused(
            s.transcribe(&audio, &[model, (field, value)]).await,
            400,
            param,
        );
    }
    let (code, _, body) = s
        .audio("translations", Server::form(&audio, &[model]))
        .await;
    refused((code, body), 400, "model");
    assert_eq!(s.loaded().await, 0);

    let (code, body) = s.transcribe(&audio, &[model, ("temperature", "0")]).await;
    assert_eq!(code, 200, "{body}");
    let text = parsed(&body)["text"].as_str().unwrap().to_string();
    assert!(!text.is_empty());

    let srt = ("response_format", "srt");
    let (code, body) = s.transcribe(&audio, &[model, srt]).await;
    assert_eq!(code, 200, "{body}");
    assert!(body.starts_with("1\n00:00:"), "{body}");
    assert!(body.contains(" --> ") && body.ends_with("\n\n"), "{body}");

    let words = ("timestamp_granularities[]", "word");
    let segments = ("timestamp_granularities[]", "segment");
    let (code, body) = s
        .transcribe(&audio, &[model, verbose, words, segments])
        .await;
    assert_eq!(code, 200, "{body}");
    let v = parsed(&body);
    assert_eq!(v["language"], "unknown");
    assert_eq!(v["text"], text);
    assert_eq!(v["duration"], 5.0);
    let words = v["words"].as_array().unwrap();
    assert!(!words.is_empty(), "{v}");
    for w in words {
        assert!(w["word"].is_string(), "{w}");
        assert!(w["start"].as_f64() <= w["end"].as_f64(), "{w}");
        assert!(w["end"].as_f64().unwrap() <= 5.0, "{w}");
    }
    let segments = v["segments"].as_array().unwrap();
    assert!(!segments.is_empty(), "{v}");
    for segment in segments {
        assert!(segment["start"].as_f64() <= segment["end"].as_f64(), "{v}");
        assert_eq!(segment["no_speech_prob"], 0.0);
        assert_eq!(segment["temperature"], 0.0);
    }

    let (code, body) = s
        .transcribe(&audio, &[model, verbose, ("language", "fr")])
        .await;
    assert_eq!(code, 200, "{body}");
    assert_eq!(parsed(&body)["language"], "french");

    let (code, body) = s.transcribe(&audio, &[model, ("stream", "true")]).await;
    assert_eq!(code, 200, "{body}");
    let events: Vec<Value> = body
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .map(parsed)
        .collect();
    let (done, deltas) = events.split_last().unwrap();
    assert_eq!(done["type"], "transcript.text.done", "{body}");
    assert_eq!(done["text"], text);
    let joined: String = deltas
        .iter()
        .map(|d| d["delta"].as_str().unwrap())
        .collect();
    assert_eq!(joined.trim(), text);

    let ps = s.get("/api/ps").await;
    assert_eq!(ps["models"][0]["details"]["family"], "parakeet_tdt", "{ps}");
    let (code, v) = s.post("/api/show", json!({ "model": PARAKEET })).await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(v["capabilities"], json!(["audio"]));
    assert_eq!(v["model_info"]["general.architecture"], "parakeet_tdt");
}
