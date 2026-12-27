//! What the end-to-end tests of the speech models share.

// each test binary uses its own part
#![allow(dead_code)]

use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::time::Duration;

/// The server, stopped (and its home removed) when dropped.
pub struct Daemon(Child, PathBuf);

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = aie_sys::terminate(self.0.id());
        let _ = self.0.wait();
        let _ = std::fs::remove_dir_all(&self.1);
    }
}

pub struct Server {
    pub c: reqwest::Client,
    pub base: String,
    host: String,
    /// The daemon's process.
    pub pid: u32,
}

impl Server {
    /// Serve the store of `home` (which holds `config.toml`) on a free port.
    pub async fn start(home: &Path) -> (Server, Daemon) {
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .and_then(|l| l.local_addr())
            .unwrap()
            .port();
        let child = Command::new(env!("CARGO_BIN_EXE_ai-engine"))
            .arg("serve")
            .env("AIE_HOME", home)
            .env("AIE_HOST", format!("127.0.0.1:{port}"))
            .env_remove("AIE_API_KEY")
            .env_remove("AIE_MANAGEMENT_HOST")
            .spawn()
            .unwrap();
        let s = Server {
            c: reqwest::Client::builder().no_proxy().build().unwrap(),
            base: format!("http://127.0.0.1:{port}"),
            host: format!("127.0.0.1:{port}"),
            pid: child.id(),
        };
        let daemon = Daemon(child, home.to_path_buf());
        for _ in 0..100 {
            if s.c.get(&s.base).send().await.is_ok() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        (s, daemon)
    }

    /// Run the CLI against this server: whether it succeeded, and its output.
    pub fn cli(&self, args: &[&str]) -> (bool, String) {
        let out = Command::new(env!("CARGO_BIN_EXE_ai-engine"))
            .args(args)
            .env("AIE_HOST", &self.host)
            .env_remove("AIE_API_KEY")
            .env_remove("AIE_MANAGEMENT_HOST")
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout) + String::from_utf8_lossy(&out.stderr);
        (out.status.success(), text.into_owned())
    }

    pub fn url(&self, path: &str) -> String {
        format!("{}{path}", self.base)
    }

    pub async fn post(&self, path: &str, body: Value) -> (u16, Value) {
        let r = self
            .c
            .post(self.url(path))
            .json(&body)
            .send()
            .await
            .unwrap();
        let code = r.status().as_u16();
        (code, r.json().await.unwrap_or(Value::Null))
    }

    pub async fn get(&self, path: &str) -> Value {
        let r = self.c.get(self.url(path)).send().await.unwrap();
        assert_eq!(r.status().as_u16(), 200, "{path}");
        r.json().await.unwrap()
    }

    pub async fn loaded(&self) -> usize {
        self.get("/api/ps").await["models"]
            .as_array()
            .unwrap()
            .len()
    }

    /// Placements a speech model can't have are refused, and none is saved.
    pub async fn refused_placements(&self, model: &str) {
        let s = self;
        let url = format!("/api/aie/placement?model={model}");
        let mut split = intent(json!("Ram"), "candle");
        split["output"] = json!("Disk");
        let gpu = intent(json!({ "Gpu": 0 }), "candle");
        let cases = [
            (split, "split"),
            (intent(json!("Disk"), "candle"), "disk"),
            (intent(json!("Ram"), "llama"), "candle"),
            // this build has no CUDA
            (gpu, "CUDA"),
        ];
        for (bad, want) in cases {
            // a build with CUDA would take the last one
            if want == "CUDA" && cfg!(feature = "cuda") {
                continue;
            }
            let edits = json!({ "edits": [{ "model": model, "intent": bad }] });
            for path in ["/api/aie/placement/check", "/api/aie/placement/apply"] {
                let (code, v) = s.post(path, edits.clone()).await;
                assert_eq!(code, 200, "{v}");
                let check = if v["check"].is_null() {
                    &v
                } else {
                    &v["check"]
                };
                assert_eq!(check["fits"], false, "{v}");
                let why = check["models"][model]["error"].as_str().unwrap();
                assert!(why.contains(want), "{want}: {why}");
            }
            let r =
                s.c.put(s.url("/api/aie/placement"))
                    .json(&json!({ "model": model, "intent": bad }))
                    .send()
                    .await
                    .unwrap();
            assert_eq!(r.status().as_u16(), 400);
            assert!(r.text().await.unwrap().contains(want));
        }
        assert_eq!(s.get(&url).await["intent"], Value::Null);
    }
}

pub fn parsed(body: &str) -> Value {
    serde_json::from_str(body).unwrap_or_else(|e| panic!("{e}: {body}"))
}

/// A refusal in OpenAI's shape, naming `param`.
#[track_caller]
pub fn refused(got: (u16, String), code: u16, param: &str) -> String {
    assert_eq!(got.0, code, "{}", got.1);
    let e = &parsed(&got.1)["error"];
    let keys: Vec<&str> = e.as_object().unwrap().keys().map(String::as_str).collect();
    assert_eq!(keys, ["message", "type", "param", "code"], "{e}");
    assert_eq!(e["param"], param, "{e}");
    e["message"].as_str().unwrap().to_string()
}

/// The intent that puts every part of the model on `tier`.
pub fn intent(tier: Value, backend: &str) -> Value {
    json!({
        "n_ctx": 0, "layers": [{ "tier": tier, "amount": "Rest" }], "subsystems": {},
        "embeddings": null, "output": null, "expert_cache_bytes": 0, "allow_repack": false,
        "backend": backend,
    })
}
