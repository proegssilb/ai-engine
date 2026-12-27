//! Which engine a chat model runs on when nothing says, end to end: the real
//! binary, a worker, and tiny random models on the CPU. Needs only llama.cpp's
//! test vocabularies (vendor/llama.cpp/models); skips itself without them.

#![forbid(unsafe_code)]

#[path = "../../candle/tests/common/mod.rs"]
mod common;

use aie_gguf::Value as G;
use aie_plan::{Intent, Tier};
use common::{Kind, Remove, Tweak, tiny_with};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::time::Duration;

const CHATML: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

struct Daemon {
    child: Child,
    home: PathBuf,
    base: String,
    http: reqwest::Client,
}

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = aie_sys::terminate(self.child.id());
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.home);
    }
}

impl Daemon {
    async fn start(name: &str, config: &str) -> Daemon {
        let home = std::env::temp_dir().join(format!("aie-engine-{name}-{}", std::process::id()));
        std::fs::create_dir_all(home.join("placements")).unwrap();
        std::fs::write(
            home.join("config.toml"),
            format!(
                "stores = [{:?}]\nn_ctx = 256\nthreads = 2\n{config}",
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
            .env_remove("AIE_MAX_BATCH")
            .env_remove("AIE_KV_TOKENS")
            .spawn()
            .unwrap();
        let http = reqwest::Client::builder().no_proxy().build().unwrap();
        let d = Daemon {
            child,
            home,
            base,
            http,
        };
        for _ in 0..100 {
            if d.http.get(&d.base).send().await.is_ok() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        d
    }

    async fn get(&self, path: &str) -> Value {
        let r = self.http.get(format!("{}{path}", self.base));
        r.send().await.unwrap().json().await.unwrap()
    }

    /// Chat with `model` and give its `ps` row.
    async fn run(&self, model: &Path) -> Value {
        let r = self
            .http
            .post(format!("{}/api/chat", self.base))
            .json(
                &json!({ "model": model, "stream": false, "options": { "num_predict": 4 },
                "messages": [{ "role": "user", "content": "Hello there" }] }),
            )
            .send()
            .await
            .unwrap();
        let (code, text) = (r.status().as_u16(), r.text().await.unwrap());
        assert_eq!(code, 200, "{text}");
        let ps = self.get("/api/ps").await;
        ps["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["name"] == model.to_str().unwrap())
            .unwrap_or_else(|| panic!("{ps}"))
            .clone()
    }

    /// What `ai-engine <args>` prints.
    fn cli(&self, args: &[&str]) -> String {
        let out = Command::new(env!("CARGO_BIN_EXE_ai-engine"))
            .args(args)
            .env("AIE_HOST", self.base.trim_start_matches("http://"))
            .env_remove("AIE_API_KEY")
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        String::from_utf8(out.stdout).unwrap()
    }
}

/// A tiny Qwen 3 model; `tweak` must give its file a name of its own.
fn model(tweak: Tweak) -> Option<Remove> {
    let tweak = Tweak {
        chat_template: Some(CHATML),
        ..tweak
    };
    tiny_with(Kind::Qwen3, Kind::Qwen3.default_vocab(), &tweak).map(Remove)
}

fn reason(row: &Value) -> &str {
    row["backend_reason"].as_str().unwrap_or("")
}

#[tokio::test(flavor = "multi_thread")]
async fn a_chat_model_runs_on_candle_where_it_can() {
    let Some(plain) = model(Tweak::default()) else {
        return;
    };
    let d = Daemon::start("auto", "").await;

    // nothing saved: candle, with room for four contexts
    let row = d.run(&plain.0).await;
    assert_eq!(row["backend"], "candle", "{row}");
    assert!(reason(&row).contains("candle supports"), "{row}");
    assert_eq!(row["kv_tokens"], 4 * 256, "{row}");
    let name = plain.0.to_str().unwrap();
    let placement = d.get(&format!("/api/aie/placement?model={name}")).await;
    assert_eq!(placement["intent"], Value::Null, "{placement}");
    assert_eq!(placement["loaded"]["backend"], "candle", "{placement}");
    assert_eq!(placement["loaded"]["backend_reason"], row["backend_reason"]);
    let ps = d.cli(&["ps"]);
    assert!(ps.contains("candle") && ps.contains(reason(&row)), "{ps}");
    let place = d.cli(&["place", name]);
    assert!(place.contains("placement: automatic\n"), "{place}");
    assert!(place.contains("engine: candle: "), "{place}");

    // candle lacks this rope scaling: llama.cpp, and why
    let unsupported = model(Tweak {
        extra_kv: Some(("rope.scaling.type", G::String("yarn".into()))),
        ..Default::default()
    })
    .unwrap();
    let row = d.run(&unsupported.0).await;
    assert_eq!(row["backend"], "llama", "{row}");
    assert!(reason(&row).contains("rope scaling \"yarn\""), "{row}");
    // with nothing saved, that is llama.cpp's own fit, recorded as measured
    let name = unsupported.0.to_str().unwrap();
    let placement = d.get(&format!("/api/aie/placement?model={name}")).await;
    assert_eq!(placement["loaded"]["plan_measured"], true, "{placement}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_placement_saved_before_engines_moves_to_candle() {
    let Some(plain) = model(Tweak {
        pad_rows: 2,
        ..Default::default()
    }) else {
        return;
    };
    // an explicit pool: used as it is
    let d = Daemon::start("saved", "kv_tokens = 512\n").await;
    // as 0.1.0 wrote it: no backend
    let name = plain.0.to_str().unwrap();
    let safe: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let old = serde_json::to_value(Intent::all_on(Tier::Ram, 256)).unwrap();
    assert!(old.get("backend").is_none(), "{old}");
    let file = d.home.join("placements").join(format!("{safe}.json"));
    std::fs::write(file, old.to_string()).unwrap();
    let row = d.run(&plain.0).await;
    assert_eq!(row["backend"], "candle", "{row}");
    assert!(reason(&row).contains("saved placement"), "{row}");
    assert_eq!(row["kv_tokens"], 512, "{row}");
}
