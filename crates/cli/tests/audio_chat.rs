//! Audio in a chat through the real binary: the tiny Gemma 4 and its audio
//! `mmproj` from `fixtures/goldens/`, over the OpenAI and ollama APIs.

#![forbid(unsafe_code)]

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::time::Duration;

struct Daemon(Child, PathBuf);

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = aie_sys::terminate(self.0.id());
        let _ = self.0.wait();
        let _ = std::fs::remove_dir_all(&self.1);
    }
}

async fn post(c: &reqwest::Client, url: String, body: Value) -> (u16, Value) {
    let r = c.post(url).json(&body).send().await.unwrap();
    let code = r.status().as_u16();
    (code, r.json().await.unwrap_or(Value::Null))
}

/// A 16-bit mono WAV of a tone, as base64.
fn wav(rate: u32, samples: u32) -> String {
    let tone: Vec<f32> = (0..samples)
        .map(|i| 0.5 * (i as f32 * 0.07).sin())
        .collect();
    let mut file = aie_audio::wav_header(rate, Some(samples)).to_vec();
    aie_audio::pcm16(&tone, &mut file);
    STANDARD.encode(file)
}

#[tokio::test(flavor = "multi_thread")]
async fn serve_audio_chats() {
    let home = std::env::temp_dir().join(format!("aie-e2e-audio-{}", std::process::id()));
    std::fs::create_dir_all(&home).unwrap();
    std::fs::write(
        home.join("config.toml"),
        format!(
            "stores = [{:?}]\nn_ctx = 2048\nthreads = 2\n",
            home.join("s")
        ),
    )
    .unwrap();
    // a port nothing else here takes
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .unwrap()
        .port();
    let base = format!("http://127.0.0.1:{port}");
    let cli = || {
        let mut c = Command::new(env!("CARGO_BIN_EXE_ai-engine"));
        c.env("AIE_HOME", &home)
            .env("AIE_HOST", format!("127.0.0.1:{port}"))
            .env_remove("AIE_API_KEY");
        c
    };
    let child = cli().arg("serve").spawn().unwrap();
    let _d = Daemon(child, home.clone());
    let c = reqwest::Client::new();
    for _ in 0..100 {
        if c.get(&base).send().await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let fixture = |name: &str| {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/goldens")
            .join(format!("tiny-gemma4-audio{name}"))
    };
    let added = cli()
        .arg("add")
        .arg(fixture(".gguf"))
        .arg("--vision")
        .arg(fixture("-mmproj.gguf"))
        .args(["--name", "g4", "--copy"])
        .status()
        .unwrap();
    assert!(added.success());

    let model = "local/g4";
    let show = async || {
        post(&c, format!("{base}/api/show"), json!({ "model": model }))
            .await
            .1["capabilities"]
            .clone()
    };
    // before it is loaded, from the files
    assert_eq!(show().await, json!(["completion", "audio"]));

    let openai = async |content: Value| {
        post(
            &c,
            format!("{base}/v1/chat/completions"),
            json!({ "model": model, "max_tokens": 4, "temperature": 0,
                    "messages": [{ "role": "user", "content": content }] }),
        )
        .await
    };
    // 1600 samples at 16 kHz: 10 of the tiny model's frames of 160
    let input = |data: String, format: &str| {
        json!([{ "type": "input_audio", "input_audio": { "data": data, "format": format } },
               { "type": "text", "text": "what?" }])
    };
    let (code, v) = openai(input(wav(16_000, 1600), "wav")).await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(
        v["usage"]["prompt_tokens_details"]["audio_tokens"], 10,
        "{v}"
    );
    // resampled: 800 samples at 8 kHz are as long
    let (code, v) = openai(input(wav(8_000, 800), "wav")).await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(
        v["usage"]["prompt_tokens_details"]["audio_tokens"], 10,
        "{v}"
    );
    // exactly 30 s is taken (as 3000 tokens, past this context)
    let (code, v) = openai(input(wav(44_100, 30 * 44_100), "wav")).await;
    assert_eq!(code, 400, "{v}");
    assert!(v.to_string().contains("context"), "{v}");
    for (content, why) in [
        (
            input(wav(8_000, 31 * 8_000), "wav"),
            "longer than 30 seconds",
        ),
        (input(wav(16_000, 1600), "flac"), "wav"),
        (input(wav(16_000, 1600), "mp3"), "isn't mp3"),
        (
            input(STANDARD.encode(b"RIFF\0\0\0\0WAVEjunk"), "wav"),
            "recording 1",
        ),
    ] {
        let (code, v) = openai(content).await;
        assert_eq!(code, 400, "{v}");
        assert!(v["error"]["message"].as_str().unwrap().contains(why), "{v}");
    }
    assert_eq!(show().await, json!(["completion", "audio"]));

    let (code, v) = post(
        &c,
        format!("{base}/api/chat"),
        json!({ "model": model, "stream": false, "options": { "num_predict": 4 },
                "messages": [{ "role": "user", "content": "what?",
                               "audio": [wav(16_000, 1600), wav(16_000, 320)] }] }),
    )
    .await;
    assert_eq!(code, 200, "{v}");
    // the text's tokens, 10 + 2 frames and each recording's two marks
    assert!(v["prompt_eval_count"].as_u64().unwrap() > 16, "{v}");

    let (code, v) = openai(json!([{ "type": "image_url",
        "image_url": { "url": "data:image/png;base64,aGk=" } }]))
    .await;
    assert_eq!(code, 400, "{v}");
    assert!(v.to_string().contains("don't take pictures"), "{v}");
}
