//! Text to speech end to end: the real binary serves the checked-in tiny
//! Phonon, added to its store as a model folder. The model is random, so the
//! audio is noise of an uncertain length; what is checked is everything
//! around it. Needs no pulled model.

#![forbid(unsafe_code)]

use aie_audio::decode;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};
use std::path::Path;
use std::time::{Duration, Instant};

mod common;
use common::{Server, intent, parsed, refused};

const MODEL: &str = "local/tiny-phonon:latest";
const WHISPER: &str = "local/tiny-whisper:latest";
/// Samples in one latent frame: 80 ms at 24 kHz.
const FRAME: usize = 1920;
const TEXT: &str = "Hello there, this is a test. It has two sentences.";

struct Said {
    code: u16,
    kind: String,
    body: Vec<u8>,
}

async fn speech(s: &Server, request: Value) -> Said {
    let r =
        s.c.post(s.url("/v1/audio/speech"))
            .json(&request)
            .send()
            .await
            .unwrap();
    let code = r.status().as_u16();
    let kind = r
        .headers()
        .get("content-type")
        .map_or("", |v| v.to_str().unwrap())
        .to_string();
    let body = r.bytes().await.unwrap().to_vec();
    Said { code, kind, body }
}

/// [`TEXT`] with `extra` fields.
fn ask(extra: Value) -> Value {
    let mut request = json!({ "model": MODEL, "input": TEXT });
    for (k, v) in extra.as_object().unwrap() {
        request[k] = v.clone();
    }
    request
}

/// The samples of audio in `format`, at 24 kHz.
fn samples(format: &str, body: &[u8]) -> Vec<f32> {
    if format == "pcm" {
        assert_eq!(body.len() % 2, 0);
        return body
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from(i16::from_le_bytes(*b)) / 32768.0)
            .collect();
    }
    decode(body.to_vec(), 24_000, 3600.0).unwrap_or_else(|e| panic!("{format}: {e}"))
}

#[tokio::test(flavor = "multi_thread")]
async fn serve_text_to_speech() {
    let home = std::env::temp_dir().join(format!("aie-e2e-tts-{}", std::process::id()));
    let folder = home.join("folder");
    let whisper = home.join("whisper");
    std::fs::create_dir_all(folder.join("voices")).unwrap();
    std::fs::create_dir_all(&whisper).unwrap();
    std::fs::write(
        home.join("config.toml"),
        format!("stores = [{:?}]\nthreads = 2\n", home.join("store")),
    )
    .unwrap();
    let goldens = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/goldens");
    for f in [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "model.safetensors",
        "default-voice.safetensors",
        "voices/Zoë.safetensors",
    ] {
        std::fs::copy(goldens.join("phonon").join(f), folder.join(f)).unwrap();
    }
    for f in [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "model.safetensors",
    ] {
        std::fs::copy(goldens.join("whisper").join(f), whisper.join(f)).unwrap();
    }
    let (s, _d) = Server::start(&home).await;
    for (dir, name) in [(&folder, "tiny-phonon"), (&whisper, "tiny-whisper")] {
        let (ok, out) = s.cli(&["add", dir.to_str().unwrap(), "--name", name]);
        assert!(ok, "{out}");
    }

    listing(&s).await;
    formats(&s).await;
    events(&s).await;
    refusals(&s).await;
    wrong_kinds(&s).await;
    load_and_unload(&s).await;
    placement(&s).await;
    turns_and_hang_ups(&s).await;
    a_dead_worker_breaks_the_audio(&s).await;
}

async fn listing(s: &Server) {
    let tags = s.get("/api/tags").await;
    let m = tags["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["name"] == MODEL)
        .unwrap();
    assert_eq!(m["details"]["format"], "safetensors");
    assert_eq!(m["details"]["family"], "gradium_phonon_tts");
    let (code, v) = s.post("/api/show", json!({ "model": MODEL })).await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(v["capabilities"], json!(["speech"]));
    assert_eq!(v["voices"], json!(["Zoë", "default"]));
    let models = s.get("/v1/models").await;
    assert!(
        models["data"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["id"] == MODEL)
    );
    let v = s.get(&format!("/v1/audio/voices?model={MODEL}")).await;
    let listed = json!([{ "id": "Zoë", "name": "Zoë" }, { "id": "default", "name": "default" }]);
    assert_eq!(v, json!({ "voices": listed, "default_voice": "default" }));
    let v = s.get("/v1/audio/voices").await;
    assert_eq!(v["default_voice"], "default", "{v}");
    let all = v["voices"].as_array().unwrap();
    assert_eq!(all.len(), 2, "{v}");
    assert!(all.iter().all(|v| v["model"] == MODEL), "{v}");
    for (model, code) in [(WHISPER, 400), ("local/nope", 404)] {
        let r =
            s.c.get(s.url(&format!("/v1/audio/voices?model={model}")))
                .send()
                .await
                .unwrap();
        let got = (r.status().as_u16(), r.text().await.unwrap());
        refused(got, code, "model");
    }
    // none of that loads a model
    assert_eq!(s.loaded().await, 0);
}

async fn formats(s: &Server) {
    for (format, kind) in [
        (None, "audio/mpeg"),
        (Some("mp3"), "audio/mpeg"),
        (Some("opus"), "audio/opus"),
        (Some("flac"), "audio/flac"),
        (Some("wav"), "audio/wav"),
        (Some("pcm"), "audio/pcm"),
    ] {
        let said = speech(s, ask(json!({ "response_format": format }))).await;
        assert_eq!(said.code, 200, "{}", String::from_utf8_lossy(&said.body));
        assert_eq!(said.kind, kind);
        let samples = samples(format.unwrap_or("mp3"), &said.body);
        assert!(samples.len() >= FRAME, "{format:?}: {}", samples.len());
        match format {
            // a stream's header can't know its length
            Some("wav") => {
                assert_eq!(&said.body[..8], b"RIFF\xff\xff\xff\xff");
                assert_eq!(said.body[22..28], [1, 0, 0xc0, 0x5d, 0, 0]);
                assert_eq!(&said.body[36..44], b"data\xff\xff\xff\xff");
            }
            Some("pcm") => assert_eq!(samples.len() % FRAME, 0),
            _ => {}
        }
    }
    // the body comes as it is made
    let r =
        s.c.post(s.url("/v1/audio/speech"))
            .json(&ask(json!({})))
            .send()
            .await
            .unwrap();
    assert_eq!(r.headers()["transfer-encoding"], "chunked");
    // everything that may be said and changes nothing
    let said = speech(
        s,
        ask(json!({
            "voice": "zoe", "speed": 1.0, "instructions": "", "stream": true,
            "stream_format": "audio", "response_format": "pcm",
        })),
    )
    .await;
    assert_eq!(said.code, 200, "{}", String::from_utf8_lossy(&said.body));
    let said = speech(
        s,
        ask(json!({
            "voice": null, "speed": null, "instructions": null, "stream": null,
            "stream_format": null, "response_format": null,
        })),
    )
    .await;
    assert_eq!((said.code, said.kind.as_str()), (200, "audio/mpeg"));
    // the longest input is taken, unless reading it out would take too long
    let input = |text: String| json!({ "model": MODEL, "input": text, "response_format": "pcm" });
    let said = speech(s, input(format!("{:<4096}", "a test"))).await;
    assert_eq!(said.code, 200, "{}", String::from_utf8_lossy(&said.body));
    let said = speech(s, input("é".repeat(4096))).await;
    assert_eq!(said.code, 400);
    assert_eq!(
        parsed(&String::from_utf8_lossy(&said.body))["error"]["param"],
        "input"
    );
}

async fn events(s: &Server) {
    for format in ["pcm", "mp3", "opus"] {
        let said = speech(
            s,
            ask(json!({ "stream_format": "sse", "response_format": format })),
        )
        .await;
        let body = String::from_utf8(said.body).unwrap();
        assert_eq!(said.code, 200, "{body}");
        assert!(said.kind.starts_with("text/event-stream"), "{}", said.kind);
        let events: Vec<Value> = body
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .map(parsed)
            .collect();
        let (done, deltas) = events.split_last().unwrap();
        assert_eq!(done["type"], "speech.audio.done", "{body}");
        let audio: Vec<u8> = deltas
            .iter()
            .flat_map(|d| {
                assert_eq!(d["type"], "speech.audio.delta", "{d}");
                STANDARD.decode(d["audio"].as_str().unwrap()).unwrap()
            })
            .collect();
        let usage = &done["usage"];
        let [input, output, total] =
            ["input_tokens", "output_tokens", "total_tokens"].map(|k| usage[k].as_u64().unwrap());
        assert!(
            input > 0 && output > 0 && total == input + output,
            "{usage}"
        );
        let got = samples(format, &audio).len();
        match format {
            "pcm" => assert_eq!(got as u64, output * FRAME as u64),
            _ => assert!(got >= FRAME),
        }
    }
}

async fn refusals(s: &Server) {
    s.post("/api/generate", json!({ "model": MODEL, "keep_alive": 0 }))
        .await;
    assert_eq!(s.loaded().await, 0);
    let got = async |request: Value| {
        let said = speech(s, request).await;
        (said.code, String::from_utf8(said.body).unwrap())
    };
    for (extra, param) in [
        (json!({ "input": null }), "input"),
        (json!({ "input": "" }), "input"),
        (json!({ "input": 3 }), "input"),
        (json!({ "input": "a".repeat(4097) }), "input"),
        (json!({ "voice": "alloy" }), "voice"),
        (json!({ "voice": { "id": "voice_1" } }), "voice"),
        (json!({ "voice": 1 }), "voice"),
        (json!({ "response_format": "aac" }), "response_format"),
        (json!({ "response_format": "ogg" }), "response_format"),
        (json!({ "speed": 1.5 }), "speed"),
        (json!({ "speed": "1" }), "speed"),
        (json!({ "instructions": "cheerfully" }), "instructions"),
        (json!({ "stream_format": "ws" }), "stream_format"),
        (json!({ "stream": "true" }), "stream"),
        (json!({ "language": "en" }), "language"),
        (json!({ "seed": null }), "seed"),
        (json!({ "sample_rate": 8000 }), "sample_rate"),
        (json!({ "model": null }), "model"),
    ] {
        refused(got(ask(extra)).await, 400, param);
    }
    let why = refused(got(ask(json!({ "voice": "alloy" }))).await, 400, "voice");
    assert!(why.contains("Zoë, default"), "{why}");
    refused(
        got(ask(json!({ "model": "local/nope" }))).await,
        404,
        "model",
    );
    // all refused without loading the model
    assert_eq!(s.loaded().await, 0);
    // what only the model can tell
    for input in ["   ", "\u{1f600}\u{1f600}"] {
        let why = refused(got(ask(json!({ "input": input }))).await, 400, "input");
        assert!(why.contains("no text"), "{why}");
    }
    for body in ["", "[1]", "{"] {
        let r =
            s.c.post(s.url("/v1/audio/speech"))
                .body(body)
                .send()
                .await
                .unwrap();
        assert_eq!(r.status().as_u16(), 400, "{body:?}");
        let v: Value = r.json().await.unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
    }
    let big = ask(json!({ "instructions": "a".repeat(1 << 20) }));
    assert_eq!(speech(s, big).await.code, 413);
}

/// A speech model writes no text, and speaks or listens, not both.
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
        assert!(message.unwrap().contains("text-to-speech"), "{path}: {v}");
    }
    for route in ["transcriptions", "translations"] {
        let form = reqwest::multipart::Form::new()
            .text("model", MODEL)
            .part("file", reqwest::multipart::Part::bytes(vec![0; 64]));
        let r =
            s.c.post(s.url(&format!("/v1/audio/{route}")))
                .multipart(form)
                .send()
                .await
                .unwrap();
        let got = (r.status().as_u16(), r.text().await.unwrap());
        refused(got, 400, "model");
    }
    let llm = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/goldens/tiny-qwen3.gguf");
    for model in [WHISPER.to_string(), llm.display().to_string()] {
        let said = speech(s, ask(json!({ "model": model }))).await;
        let why = refused(
            (said.code, String::from_utf8(said.body).unwrap()),
            400,
            "model",
        );
        assert!(why.contains("isn't a text-to-speech model"), "{why}");
    }
}

async fn load_and_unload(s: &Server) {
    let (code, v) = s
        .post("/api/chat", json!({ "model": MODEL, "messages": [] }))
        .await;
    assert_eq!(code, 200, "{v}");
    let ps = s.get("/api/ps").await;
    let m = ps["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["name"] == MODEL)
        .unwrap();
    assert!(m["size"].as_u64().unwrap() > 0, "{ps}");
    assert_eq!(m["size_vram"], 0);
    assert_eq!(m["details"]["family"], "gradium_phonon_tts");
    let machine = s.get("/api/aie/machine").await;
    let m = machine["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["model"] == MODEL)
        .unwrap();
    assert!(m["bytes_by_tier"]["ram"].as_u64().unwrap() > 0, "{m}");
    assert!(m["memory"][0]["model"].as_u64().unwrap() > 0, "{m}");
}

async fn placement(s: &Server) {
    let url = format!("/api/aie/placement?model={MODEL}");
    let v = s.get(&url).await;
    assert_eq!(v["anatomy"]["speech"], true, "{v}");
    assert_eq!(v["anatomy"]["task"], "text to speech", "{v}");
    assert_eq!(v["anatomy"]["architecture"], "gradium_phonon_tts");
    s.refused_placements(MODEL).await;
    let edits = json!({ "edits": [{ "model": MODEL, "intent": intent(json!("Ram"), "candle") }] });
    let (code, v) = s.post("/api/aie/placement/apply", edits).await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(v["check"]["fits"], true, "{v}");
    assert_eq!(v["results"][0]["ok"], true, "{v}");
    let (ok, out) = s.cli(&["place", MODEL]);
    assert!(
        ok && out.contains("text to speech") && out.contains("saved intent"),
        "{out}"
    );
    let (ok, out) = s.cli(&["place", MODEL, "--auto", "--reload"]);
    assert!(ok, "{out}");
}

/// A preset holds `model`, a GGUF with a codec, and switches to it for speech.
async fn presets(s: &Server, model: &str) {
    let disk = intent(json!("Disk"), "candle");
    let body = json!({ "name": "disk", "models": [{ "model": model, "intent": disk }] });
    let r =
        s.c.put(s.url("/api/aie/presets"))
            .json(&body)
            .send()
            .await
            .unwrap();
    assert_eq!(r.status().as_u16(), 400);
    // saved from what is loaded, as the web UI does it too
    let (ok, out) = s.cli(&["preset", "save", "voice", "--on-request"]);
    assert!(ok && out.contains("1 model"), "{out}");
    let unload = json!({ "model": model, "messages": [], "keep_alive": 0 });
    let (code, v) = s.post("/api/chat", unload.clone()).await;
    assert_eq!((code, s.loaded().await), (200, 0), "{v}");
    let (ok, out) = s.cli(&["preset", "use", "voice"]);
    assert!(ok && out.contains(&format!("loaded: {model}")), "{out}");
    let ps = s.get("/api/ps").await;
    let m = &ps["models"][0];
    assert_eq!(m["expires_at"], "9999-12-31T23:59:59Z", "{ps}");
    assert_eq!(m["size_vram"], 0, "{ps}");
    assert!(m["usage"]["host"]["weights"].as_u64().unwrap() > 0, "{ps}");
    let ask = json!({ "model": model, "input": "Hello there.", "response_format": "pcm" });
    assert_eq!(speech(s, ask.clone()).await.code, 200);
    assert_eq!(s.loaded().await, 1);
    // nothing loaded and no preset active: a speech request switches to it
    let (ok, out) = s.cli(&["preset", "off"]);
    assert!(ok, "{out}");
    let (code, v) = s.post("/api/chat", unload).await;
    assert_eq!((code, s.loaded().await), (200, 0), "{v}");
    assert_eq!(speech(s, ask).await.code, 200);
    let v = s.get("/api/aie/presets").await;
    assert_eq!(v["active"], "voice", "{v}");
    let (ok, out) = s.cli(&["preset", "off"]);
    assert!(ok, "{out}");
}

/// A request that takes the model a good while.
fn long() -> Value {
    let text = "A long test of the voice, and of the one who waits. ".repeat(30);
    json!({ "model": MODEL, "input": text, "response_format": "pcm" })
}

async fn turns_and_hang_ups(s: &Server) {
    let (a, b) = tokio::join!(
        speech(s, ask(json!({ "response_format": "pcm" }))),
        speech(s, ask(json!({ "response_format": "flac" })))
    );
    assert_eq!((a.code, b.code), (200, 200));
    assert!(samples("pcm", &a.body).len() >= FRAME);
    assert!(samples("flac", &b.body).len() >= FRAME);

    let started = Instant::now();
    assert_eq!(speech(s, long()).await.code, 200);
    let whole = started.elapsed();
    let short = json!({ "model": MODEL, "input": "Hi.", "response_format": "pcm" });

    // a client that reads nothing more doesn't keep the model
    let mut unread =
        s.c.post(s.url("/v1/audio/speech"))
            .json(&long())
            .send()
            .await
            .unwrap();
    assert!(unread.chunk().await.unwrap().is_some());
    assert_eq!(speech(s, short.clone()).await.code, 200);
    drop(unread);

    for _ in 0..2 {
        let mut r =
            s.c.post(s.url("/v1/audio/speech"))
                .json(&long())
                .send()
                .await
                .unwrap();
        assert_eq!(r.status().as_u16(), 200);
        assert!(r.chunk().await.unwrap().is_some());
        drop(r);
        // had the long one gone on, this would wait for it
        let started = Instant::now();
        assert_eq!(speech(s, short.clone()).await.code, 200);
        assert!(
            started.elapsed() < whole / 3,
            "{:?} after a hang-up, the whole takes {whole:?}",
            started.elapsed()
        );
    }
}

/// The daemon's worker processes.
fn workers(daemon: u32) -> Vec<String> {
    std::fs::read_dir("/proc")
        .unwrap()
        .filter_map(|e| {
            let pid = e.ok()?.file_name().into_string().ok()?;
            let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
            // "pid (name) state ppid ..."
            let parent = stat.rsplit_once(')')?.1.split_whitespace().nth(1)?;
            (parent.parse() == Ok(daemon)).then_some(pid)
        })
        .collect()
}

async fn a_dead_worker_breaks_the_audio(s: &Server) {
    let kill = || {
        let workers = workers(s.pid);
        assert!(!workers.is_empty());
        for pid in workers {
            std::process::Command::new("kill")
                .args(["-KILL", &pid])
                .status()
                .unwrap();
        }
    };
    for sse in [false, true] {
        let mut request = long();
        if sse {
            request["stream_format"] = json!("sse");
        }
        let mut r =
            s.c.post(s.url("/v1/audio/speech"))
                .json(&request)
                .send()
                .await
                .unwrap();
        assert_eq!(r.status().as_u16(), 200);
        let mut body = r.chunk().await.unwrap().unwrap().to_vec();
        kill();
        let end = loop {
            match tokio::time::timeout(Duration::from_secs(60), r.chunk())
                .await
                .expect("the response didn't end")
            {
                Ok(Some(chunk)) => body.extend_from_slice(&chunk),
                end => break end.map(|_| ()),
            }
        };
        if sse {
            let body = String::from_utf8_lossy(&body);
            let last = body.lines().rfind(|l| l.starts_with("data: ")).unwrap();
            assert!(parsed(&last[6..])["error"].is_object(), "{last}");
            assert!(!body.contains("speech.audio.done"));
        } else {
            assert!(end.is_err(), "cut-off audio ended as if it were whole");
        }
    }
    // a fresh worker takes the next request
    assert_eq!(speech(s, ask(json!({}))).await.code, 200);
}

/// Samples in a frame of the tiny SNAC fixture (the real one makes 2048).
const ORPHEUS_FRAME: usize = 24;
/// The frames the tiny model writes for a part before it ends it.
const ORPHEUS_FRAMES: usize = 6;

/// A llama with Orpheus's tokens whose attention and feed-forward add
/// nothing: the next token depends on the last one alone. It writes
/// [`ORPHEUS_FRAMES`] frames of valid codes, chosen by chance, and ends.
fn tiny_orpheus(path: &Path) {
    use aie_gguf::{GgmlType, Value};
    const SLOTS: usize = 7;
    const CHOICES: usize = 24;
    const TOKENS: usize = ORPHEUS_FRAMES * SLOTS;
    // a state for each token of the speech and the prompt's end, made even
    const WIDTH: usize = TOKENS + 2;
    let custom = aie_gguf::ORPHEUS_CUSTOM_TOKEN_0;
    let vocab = custom + aie_gguf::ORPHEUS_CUSTOM_TOKENS;
    // GPT-2's characters for the 256 bytes
    let mut other = 256;
    let mut tokens: Vec<String> = (0..256u32)
        .map(|b| {
            let c = if matches!(b, 33..=126 | 161..=172 | 174..=255) {
                b
            } else {
                other += 1;
                other - 1
            };
            char::from_u32(c).unwrap().to_string()
        })
        .collect();
    tokens.extend((256..128_000).map(|i| format!("<f{i}>")));
    tokens.extend((128_000..custom).map(|i| format!("<|reserved_{i}|>")));
    tokens.extend((0..vocab - custom).map(|i| format!("<custom_token_{i}>")));
    let types = (0..vocab).map(|i| match i {
        i if i < 128_000 => 1,
        i if i < custom => 3,
        _ => 4,
    });
    // a token's state is its place in the speech; the prompt's last token
    // has one of its own
    let mut embeddings = vec![0.0f32; vocab * WIDTH];
    let mut output = vec![0.0f32; vocab * WIDTH];
    embeddings[128_257 * WIDTH + TOKENS] = 1.0;
    for at in 0..TOKENS {
        for code in 1..=CHOICES {
            let id = custom + 10 + (at % SLOTS) * 4096 + at / SLOTS * CHOICES + code;
            embeddings[id * WIDTH + at] = 1.0;
            let before = if at == 0 { TOKENS } else { at - 1 };
            output[id * WIDTH + before] = 40.0;
        }
    }
    // <custom_token_2>, the end of the speech
    output[(custom + 2) * WIDTH + TOKENS - 1] = 40.0;
    // 8 and 5 are GGUF's types for strings and i32s
    let strings = |v: Vec<String>| Value::Array(8, v.into_iter().map(Value::String).collect());
    let floats = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let mut w = aie_gguf::write::Writer::new()
        .str("general.architecture", "llama")
        .u32("llama.block_count", 1)
        .u32("llama.context_length", 8192)
        .u32("llama.embedding_length", WIDTH as u32)
        .u32("llama.feed_forward_length", WIDTH as u32)
        .u32("llama.attention.head_count", 1)
        .kv("llama.attention.layer_norm_rms_epsilon", Value::F32(1e-5))
        .str("tokenizer.ggml.model", "gpt2")
        .str("tokenizer.ggml.pre", "llama-bpe")
        .kv("tokenizer.ggml.tokens", strings(tokens))
        .kv(
            "tokenizer.ggml.token_type",
            Value::Array(5, types.map(Value::I32).collect()),
        )
        .kv("tokenizer.ggml.merges", strings(Vec::new()))
        .u32("tokenizer.ggml.bos_token_id", 128_000)
        .u32("tokenizer.ggml.eos_token_id", 128_009);
    let (width, vocab) = (WIDTH as u64, vocab as u64);
    w = w.tensor_data(
        "token_embd.weight",
        GgmlType::F32,
        &[width, vocab],
        floats(&embeddings),
    );
    for name in ["attn_norm", "ffn_norm"] {
        w = w.tensor_data(
            format!("blk.0.{name}.weight"),
            GgmlType::F32,
            &[width],
            floats(&[1.0; WIDTH]),
        );
    }
    let zero = ["attn_q", "attn_k", "attn_v", "attn_output"];
    for name in zero.into_iter().chain(["ffn_gate", "ffn_up", "ffn_down"]) {
        w = w.tensor(
            format!("blk.0.{name}.weight"),
            GgmlType::F32,
            &[width, width],
        );
    }
    w.tensor_data(
        "output_norm.weight",
        GgmlType::F32,
        &[width],
        floats(&[1.0; WIDTH]),
    )
    .tensor_data(
        "output.weight",
        GgmlType::F32,
        &[width, vocab],
        floats(&output),
    )
    .write_file(path)
    .unwrap();
}

/// A GGUF with a codec is a text-to-speech model; without one, a text model
/// that says how to add it.
#[tokio::test(flavor = "multi_thread")]
async fn serve_orpheus() {
    const ORPHEUS: &str = "local/tiny-orpheus:latest";
    let home = std::env::temp_dir().join(format!("aie-e2e-orpheus-{}", std::process::id()));
    std::fs::create_dir_all(&home).unwrap();
    std::fs::write(
        home.join("config.toml"),
        format!(
            "stores = [{:?}, {:?}]\nthreads = 2\n",
            home.join("store"),
            home.join("second")
        ),
    )
    .unwrap();
    let codec = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/goldens/orpheus/bin");
    let codec = codec.canonicalize().unwrap();
    let model = home.join("tts.gguf");
    tiny_orpheus(&model);
    let (model, codec) = (model.to_str().unwrap(), codec.to_str().unwrap());

    let (s, _d) = Server::start(&home).await;
    let (ok, out) = s.cli(&["add", model, "--name", "bare"]);
    assert!(ok, "{out}");
    let (ok, out) = s.cli(&["add", model, "--codec", codec, "--name", "tiny-orpheus"]);
    assert!(ok, "{out}");

    // without a codec: refused with the way to add one, nothing loaded
    let ask = |model: &str, format: &str| json!({ "model": model, "input": "Hello there.", "response_format": format });
    let said = speech(&s, ask("local/bare", "wav")).await;
    let got = (said.code, String::from_utf8(said.body).unwrap());
    let why = refused(got, 400, "model");
    assert!(why.contains("pull local/bare:latest --codec REPO"), "{why}");
    let (_, v) = s.post("/api/show", json!({ "model": "local/bare" })).await;
    assert_eq!(v["capabilities"], json!(["completion"]), "{v}");

    let (code, v) = s.post("/api/show", json!({ "model": ORPHEUS })).await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(v["capabilities"], json!(["speech"]), "{v}");
    assert_eq!(v["model_info"]["general.architecture"], "orpheus", "{v}");
    assert_eq!(v["details"]["format"], "gguf", "{v}");
    assert_eq!(v["codec"]["repo"], codec, "{v}");
    let v = s.get(&format!("/v1/audio/voices?model={ORPHEUS}")).await;
    assert_eq!(v["default_voice"], "tara", "{v}");
    assert_eq!(v["voices"].as_array().unwrap().len(), 8, "{v}");
    let v = s.get("/v1/audio/voices").await;
    assert_eq!(v["voices"].as_array().unwrap().len(), 8, "{v}");
    // before a load, `place` says what the fit check counts
    let (ok, out) = s.cli(&["place", ORPHEUS]);
    assert!(
        ok && out.contains("it may take up to") && out.contains("RAM"),
        "{out}"
    );
    assert_eq!(s.loaded().await, 0);
    assert!(v["voices"][0]["model"] == ORPHEUS, "{v}");
    for (path, body) in [
        ("/api/generate", json!({ "model": ORPHEUS, "prompt": "Hi" })),
        ("/api/embed", json!({ "model": ORPHEUS, "input": "Hi" })),
        (
            "/v1/chat/completions",
            json!({ "model": ORPHEUS, "messages": [{ "role": "user", "content": "Hi" }] }),
        ),
    ] {
        let (code, v) = s.post(path, body).await;
        assert_eq!(code, 400, "{path}: {v}");
        assert!(v.to_string().contains("text-to-speech model"), "{v}");
    }
    let form = reqwest::multipart::Form::new().text("model", ORPHEUS).part(
        "file",
        reqwest::multipart::Part::bytes(vec![0; 64]).file_name("a.wav"),
    );
    let r =
        s.c.post(s.url("/v1/audio/transcriptions"))
            .multipart(form)
            .send()
            .await
            .unwrap();
    let got = (r.status().as_u16(), r.text().await.unwrap());
    assert!(refused(got, 400, "model").contains("isn't a speech-to-text model"));
    let mut bad = ask(ORPHEUS, "wav");
    bad["voice"] = json!("alloy");
    let said = speech(&s, bad).await;
    let got = (said.code, String::from_utf8(said.body).unwrap());
    let why = refused(got, 400, "voice");
    assert!(why.contains("tara, leah"), "{why}");

    // every frame, whole and streamed; the second waits its turn
    let want = ORPHEUS_FRAMES * ORPHEUS_FRAME;
    let (wav, pcm) = tokio::join!(
        speech(&s, ask(ORPHEUS, "wav")),
        speech(&s, ask(ORPHEUS, "pcm"))
    );
    assert_eq!(
        (wav.code, pcm.code),
        (200, 200),
        "{}",
        String::from_utf8_lossy(&wav.body)
    );
    assert_eq!(samples("wav", &wav.body).len(), want);
    assert_eq!(samples("pcm", &pcm.body).len(), want);

    let ps = s.get("/api/ps").await;
    let m = &ps["models"][0];
    assert_eq!(m["name"], ORPHEUS, "{ps}");
    assert_eq!(m["size_vram"], 0, "{ps}");
    assert_eq!(m["max_batch"], 1, "{ps}");
    assert!(m["size_weights"].as_u64().unwrap() > 0, "{ps}");
    for part in ["weights", "context"] {
        assert!(m["usage"]["host"][part].as_u64().unwrap() > 0, "{ps}");
    }

    let v = s.get(&format!("/api/aie/placement?model={ORPHEUS}")).await;
    assert_eq!(v["anatomy"]["speech"], true, "{v}");
    assert_eq!(v["anatomy"]["architecture"], "orpheus", "{v}");
    let warnings = v["loaded"]["warnings"].to_string();
    assert!(warnings.contains("slower than real time"), "{v}");
    // a split saved while it was a text model is refused with the reason
    s.refused_placements(ORPHEUS).await;
    let edits =
        json!({ "edits": [{ "model": ORPHEUS, "intent": intent(json!("Ram"), "candle") }] });
    let (code, v) = s.post("/api/aie/placement/apply", edits).await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(v["check"]["fits"], true, "{v}");
    assert_eq!(v["results"][0]["ok"], true, "{v}");

    presets(&s, ORPHEUS).await;

    // a client that leaves: the engine's request ends, so the place is free
    // again for the next one
    let long = json!({ "model": ORPHEUS, "response_format": "pcm",
        "input": "A long test of the voice, and of the one who waits. ".repeat(40) });
    let started = Instant::now();
    assert_eq!(speech(&s, long.clone()).await.code, 200);
    let whole = started.elapsed();
    let mut left = Vec::new();
    for _ in 0..2 {
        let mut r =
            s.c.post(s.url("/v1/audio/speech"))
                .json(&long)
                .send()
                .await
                .unwrap();
        assert!(r.chunk().await.unwrap().is_some());
        left.push(r);
    }
    drop(left);
    let started = Instant::now();
    assert_eq!(speech(&s, ask(ORPHEUS, "pcm")).await.code, 200);
    assert!(
        started.elapsed() < whole / 3,
        "{:?} after two hang-ups, the whole takes {whole:?}",
        started.elapsed()
    );

    let (ok, out) = s.cli(&["pull", "local/bare", "--codec", "a", "--voices", "b"]);
    assert!(!ok && out.contains("cannot be used with"), "{out}");
    let both = json!({ "model": "local/bare", "codec": "hf.co/o/c", "voices": "hf.co/o/v",
        "stream": false });
    let (code, v) = s.post("/api/pull", both).await;
    assert_eq!(code, 400, "{v}");
    // the model is in the first store: nothing goes into another
    for field in ["codec", "voices"] {
        let mut into =
            json!({ "model": "local/bare", "store": home.join("second"), "stream": false });
        into[field] = json!("hf.co/o/c");
        let (_, out) = s.post("/api/pull", into).await;
        let why = format!("already in the store at {}", home.join("store").display());
        assert!(out.to_string().contains(&why), "{out}");
    }
}
