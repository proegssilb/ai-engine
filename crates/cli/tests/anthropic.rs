//! The Anthropic Messages API end to end (#65): the real binary, a worker,
//! and a tiny random model on the candle backend. No downloaded model is
//! needed, only llama.cpp's test vocabularies (vendor/llama.cpp/models); the
//! test skips itself without them.

#![forbid(unsafe_code)]

#[path = "../../candle/tests/common/mod.rs"]
mod common;

use aie_plan::{Backend, Intent, Tier};
use common::{Kind, Remove, Tweak, tiny_with};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::process::{Child, Command};
use std::time::Duration;

const CHATML: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

struct Daemon(Child, PathBuf);

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = aie_sys::terminate(self.0.id());
        let _ = self.0.wait();
        let _ = std::fs::remove_dir_all(&self.1);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn messages_and_count_tokens() {
    let tweak = Tweak {
        chat_template: Some(CHATML),
        ..Default::default()
    };
    let Some(model) = tiny_with(Kind::Qwen3, Kind::Qwen3.default_vocab(), &tweak).map(Remove)
    else {
        return;
    };
    let home = std::env::temp_dir().join(format!("aie-anthropic-{}", std::process::id()));
    std::fs::create_dir_all(&home).unwrap();
    std::fs::write(
        home.join("config.toml"),
        format!(
            "stores = [{:?}]\nn_ctx = 256\nthreads = 2\n",
            home.join("store")
        ),
    )
    .unwrap();
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let base = format!("http://127.0.0.1:{port}");
    let child = Command::new(env!("CARGO_BIN_EXE_ai-engine"))
        .arg("serve")
        .env("AIE_HOME", &home)
        .env("AIE_HOST", format!("127.0.0.1:{port}"))
        .env_remove("AIE_API_KEY")
        .spawn()
        .unwrap();
    let _d = Daemon(child, home.clone());
    let c = reqwest::Client::builder().no_proxy().build().unwrap();
    for _ in 0..100 {
        if c.get(&base).send().await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let name = model.0.to_str().unwrap().to_string();
    let mut intent = Intent::all_on(Tier::Ram, 256);
    intent.backend = Backend::Candle;
    let r = c
        .put(format!("{base}/api/aie/placement"))
        .json(&json!({ "model": name, "intent": intent }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 200, "{}", r.text().await.unwrap());

    let post = async |path: &str, body: Value| {
        let r = c
            .post(format!("{base}{path}"))
            .header("x-api-key", "anything")
            .header("anthropic-version", "2023-06-01")
            .json(&body)
            .send()
            .await
            .unwrap();
        (r.status().as_u16(), r.text().await.unwrap())
    };
    let ask = json!({ "model": name, "max_tokens": 6,
        "messages": [{ "role": "user", "content": "Hello there" }] });

    let (code, text) = post("/v1/messages/count_tokens", ask.clone()).await;
    assert_eq!(code, 200, "{text}");
    let counted = serde_json::from_str::<Value>(&text).unwrap()["input_tokens"]
        .as_u64()
        .unwrap();
    assert!(counted > 3, "{text}");

    let (code, text) = post("/v1/messages", ask.clone()).await;
    assert_eq!(code, 200, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["type"], "message", "{v}");
    assert!(v["id"].as_str().unwrap().starts_with("msg_"), "{v}");
    assert!(
        v["stop_reason"] == "max_tokens" || v["stop_reason"] == "end_turn",
        "{v}"
    );
    // what was counted is what was run
    let usage = &v["usage"];
    assert_eq!(
        usage["input_tokens"].as_u64().unwrap()
            + usage["cache_read_input_tokens"].as_u64().unwrap(),
        counted,
        "{v}"
    );

    let mut streamed = ask.clone();
    streamed["stream"] = json!(true);
    let (code, text) = post("/v1/messages", streamed).await;
    assert_eq!(code, 200, "{text}");
    let names: Vec<&str> = text
        .lines()
        .filter_map(|l| l.strip_prefix("event: "))
        .collect();
    assert_eq!(names.first(), Some(&"message_start"), "{text}");
    assert_eq!(names.last(), Some(&"message_stop"), "{text}");
    assert!(names.contains(&"message_delta"), "{text}");

    let (code, text) = post(
        "/v1/messages",
        json!({ "model": name, "max_tokens": 4,
            "messages": [{ "role": "user", "content": "hello ".repeat(400) }] }),
    )
    .await;
    assert_eq!(code, 400, "{text}");
    assert!(text.contains("prompt is too long: "), "{text}");

    let mut unknown = ask;
    unknown["model"] = json!("hf.co/nobody/nothing:Q4_K_M");
    let (code, text) = post("/v1/messages", unknown).await;
    assert_eq!(code, 404, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["error"]["type"], "not_found_error", "{v}");
}
