//! HTTP routes.

pub mod aie;
pub mod anthropic;
pub mod audio;
pub mod auth;
pub mod chat;
pub mod clips;
pub mod embeddings;
pub mod images;
pub mod ollama;
pub mod openai;
pub mod presets;
pub mod speak;
pub mod ui;
mod unsupported;

use crate::{ApiError, Daemon};
use axum::Router;
use axum::extract::DefaultBodyLimit;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use std::sync::Arc;

pub type State = axum::extract::State<Arc<Daemon>>;

/// The largest body of an inference request. Agents send long conversations,
/// far past axum's 2 MB, and every turn sends all earlier pictures again:
/// twice Anthropic's limit of 32 MB.
pub const MAX_BODY: usize = 64 << 20;

/// How long a stream stays silent (a long prefill, a tool call being
/// written) before an OpenAI or ollama client is sent something.
pub const KEEP_ALIVE: std::time::Duration = std::time::Duration::from_secs(15);

/// Every route on one address: the default, with no `management_listen`.
pub fn router(d: Arc<Daemon>) -> Router {
    with_auth(inference_routes().merge(management_routes()), d)
}

/// The main address when management has its own (`management_listen`):
/// only what a gateway needs to run models. Model management, placement,
/// machine stats and the web UI answer 404 here, with a pointer to the
/// management address.
pub fn inference_router(d: Arc<Daemon>) -> Router {
    with_auth(inference_routes().fallback(not_here), d)
}

/// The management address: every route, the inference ones included, so
/// the web UI (which loads and unloads models through `/api/chat`) and the
/// CLI work against it alone.
pub fn management_router(d: Arc<Daemon>) -> Router {
    router(d)
}

/// API keys apply the same way whichever address a request came in on.
/// A route layer, so a path the address doesn't serve gets its 404 rather
/// than a 401.
fn with_auth(r: Router<Arc<Daemon>>, d: Arc<Daemon>) -> Router {
    r.route_layer(axum::middleware::from_fn_with_state(
        d.clone(),
        auth::require_key,
    ))
    .with_state(d)
}

/// Running models, and listing what can be run: served on the main
/// address in either mode.
fn inference_routes() -> Router<Arc<Daemon>> {
    Router::new()
        // ollama-compatible
        .route("/", get(|| async { "ai-engine is running" }))
        .route("/api/version", get(ollama::version))
        .route("/api/tags", get(ollama::tags))
        .route("/api/ps", get(ollama::ps))
        .route("/api/show", post(ollama::show))
        // OpenAI-compatible (and Anthropic's list of models)
        .route("/v1/models", get(openai::models))
        .merge(
            Router::new()
                .route("/api/chat", post(ollama::chat))
                .route("/api/generate", post(ollama::generate))
                .route("/v1/chat/completions", post(openai::chat))
                .route("/v1/completions", post(openai::completions))
                .route("/api/embed", post(embeddings::embed))
                .route("/api/embeddings", post(embeddings::legacy))
                .route("/v1/embeddings", post(embeddings::openai))
                // Anthropic-compatible
                .route("/v1/messages", post(anthropic::messages))
                .route("/v1/messages/count_tokens", post(anthropic::count_tokens))
                .layer(DefaultBodyLimit::max(MAX_BODY)),
        )
        // audio uploads, with a limit of their own: the file, and room for
        // the other fields
        .merge(
            Router::new()
                .route("/v1/audio/transcriptions", post(audio::transcriptions))
                .route("/v1/audio/translations", post(audio::translations))
                .layer(DefaultBodyLimit::max(crate::speech::MAX_UPLOAD + (1 << 20))),
        )
        .merge(
            Router::new()
                .route("/v1/audio/speech", post(speak::speech))
                .layer(DefaultBodyLimit::max(speak::MAX_BODY)),
        )
        .route("/v1/audio/voices", get(speak::voices))
}

/// Changing what the server holds and where, machine stats, and the web
/// UI: on the management address when there is one.
fn management_routes() -> Router<Arc<Daemon>> {
    Router::new()
        .route("/api/pull", post(ollama::pull))
        .route("/api/delete", delete(ollama::delete))
        // placement
        .route(
            "/api/aie/placement",
            get(aie::get_placement).put(aie::put_placement),
        )
        .route("/api/aie/placement/check", post(aie::check_edits))
        .route("/api/aie/placement/apply", post(aie::apply_edits))
        .route(
            "/api/aie/presets",
            get(presets::list).put(presets::put).delete(presets::delete),
        )
        .route("/api/aie/presets/activate", post(presets::activate))
        .route("/api/aie/add", post(ollama::add))
        .route("/api/aie/verify", post(ollama::verify))
        .route("/api/aie/machine", get(aie::machine))
        .route("/api/aie/stats", get(aie::stats))
        // web UI
        .route("/ui", get(ui::redirect))
        .route("/ui/", get(ui::index))
        .route("/ui/{*path}", get(ui::file))
}

/// Whether a path belongs to the management address when the two are split.
fn management_path(path: &str) -> bool {
    matches!(path, "/api/pull" | "/api/delete" | "/ui")
        || path.starts_with("/api/aie/")
        || path.starts_with("/ui/")
}

/// The main address's answer to anything it doesn't serve.
async fn not_here(uri: axum::http::Uri) -> ApiError {
    if management_path(uri.path()) {
        ApiError::not_found(
            "not on this address: model management and the web UI are on the server's management address",
        )
    } else {
        ApiError::not_found("not found")
    }
}

/// JSON body regardless of `Content-Type`: ollama accepts requests without
/// one (`curl -d`), so clients rely on it.
pub struct Body<T>(pub T);

impl<T: serde::de::DeserializeOwned, S: Send + Sync> axum::extract::FromRequest<S> for Body<T> {
    type Rejection = ApiError;
    async fn from_request(req: axum::extract::Request, state: &S) -> Result<Self, ApiError> {
        let bytes = axum::body::Bytes::from_request(req, state)
            .await
            // 413 for a body over the limit
            .map_err(|e| ApiError(e.status().as_u16(), e.body_text(), None))?;
        let bytes = if bytes.is_empty() {
            axum::body::Bytes::from_static(b"{}")
        } else {
            bytes
        };
        serde_json::from_slice(&bytes)
            .map(Body)
            .map_err(|e| ApiError::bad_request(format!("invalid JSON: {e}")))
    }
}

/// ollama-style error body: `{"error": "..."}`.
impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let code = StatusCode::from_u16(self.0).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        (code, axum::Json(serde_json::json!({ "error": self.1 }))).into_response()
    }
}

/// Text of a message's `content`: a string, or OpenAI's array of parts
/// (text parts joined; other kinds rejected).
pub fn content_text(v: &serde_json::Value) -> Result<String, ApiError> {
    match v {
        serde_json::Value::Null => Ok(String::new()),
        serde_json::Value::String(s) => Ok(s.clone()),
        serde_json::Value::Array(parts) => {
            let mut out = String::new();
            for p in parts {
                match p.get("type").and_then(|t| t.as_str()) {
                    Some("text") => {
                        out.push_str(p.get("text").and_then(|t| t.as_str()).unwrap_or(""))
                    }
                    Some(other) => return Err(unsupported_part(other)),
                    None => return Err(ApiError::bad_request("content part without a type")),
                }
            }
            Ok(out)
        }
        _ => Err(ApiError::bad_request(
            "message content must be a string or an array of parts",
        )),
    }
}

/// The refusal of a content part that can't be taken here.
pub fn unsupported_part(kind: &str) -> ApiError {
    let why = match kind {
        "image_url" => "; send images in this API's own form",
        "input_audio" | "audio" | "audio_url" => {
            "; audio is taken only in user messages of /v1/chat/completions (input_audio) and \
             /api/chat (audio)"
        }
        "video" | "video_url" => "; video isn't taken, send frames as images",
        "file" | "document" => "; documents aren't taken, send their text (or pages as images)",
        _ => "",
    };
    ApiError::bad_request(format!("content part type {kind:?} isn't supported{why}"))
}

/// The client's session, for either API: the `X-Session-Id` header (#18).
/// Requests with the same one go to the copy of the model holding their
/// cache.
pub fn session_header(h: &axum::http::HeaderMap) -> Option<String> {
    h.get("x-session-id")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(String::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Config;

    /// Serve `app` on a free localhost port; its base URL.
    async fn spawn(app: Router) -> String {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
        format!("http://{addr}")
    }

    fn daemon(home: &std::path::Path, keys: &[&str]) -> Arc<Daemon> {
        let mut cfg = Config::new(home.to_path_buf());
        cfg.api_keys = keys.iter().map(|k| k.to_string()).collect();
        Daemon::new(cfg).unwrap()
    }

    async fn status(c: &reqwest::Client, m: reqwest::Method, url: String) -> u16 {
        c.request(m, url).send().await.unwrap().status().as_u16()
    }

    #[tokio::test]
    async fn split_addresses_serve_their_own_routes() {
        use reqwest::Method as M;
        // removed on drop, so a failed assert doesn't leave it behind
        struct Home(std::path::PathBuf);
        impl Drop for Home {
            fn drop(&mut self) {
                std::fs::remove_dir_all(&self.0).ok();
            }
        }
        let home = Home(std::env::temp_dir().join(format!("aie-routes-{}", std::process::id())));
        std::fs::remove_dir_all(&home.0).ok();
        let home = &home.0;
        let d = daemon(home, &["k"]);
        // straight to localhost, whatever HTTP_PROXY says
        let c = reqwest::Client::builder().no_proxy().build().unwrap();
        let main = spawn(inference_router(d.clone())).await;
        let mgmt = spawn(management_router(d.clone())).await;
        let one = spawn(router(d)).await;

        // the gateway's address: listing and inference, nothing else
        assert_eq!(status(&c, M::GET, format!("{main}/api/tags")).await, 200);
        assert_eq!(status(&c, M::GET, format!("{main}/v1/models")).await, 200);
        assert_eq!(status(&c, M::GET, format!("{main}/api/ps")).await, 200);
        for (m, p) in [
            (M::GET, "/ui/"),
            (M::GET, "/ui"),
            (M::GET, "/ui/assets/x.js"),
            (M::GET, "/api/aie/placement?model=x"),
            (M::POST, "/api/aie/placement/apply"),
            (M::PUT, "/api/aie/placement"),
            (M::POST, "/api/aie/add"),
            (M::POST, "/api/aie/verify"),
            (M::POST, "/api/pull"),
            (M::DELETE, "/api/delete"),
        ] {
            let r = c.request(m, format!("{main}{p}")).send().await.unwrap();
            assert_eq!(r.status().as_u16(), 404, "{p}");
            let body = r.text().await.unwrap();
            assert!(body.contains("management address"), "{p}: {body}");
        }
        let r = c.get(format!("{main}/nope")).send().await.unwrap();
        assert_eq!(r.status().as_u16(), 404);
        assert!(!r.text().await.unwrap().contains("management"));

        // the management address and the single address serve everything,
        // with keys enforced on both
        for base in [&mgmt, &one] {
            assert_eq!(status(&c, M::GET, format!("{base}/ui/")).await, 200);
            assert_eq!(status(&c, M::GET, format!("{base}/api/tags")).await, 200);
            assert_eq!(status(&c, M::POST, format!("{base}/api/pull")).await, 401);
            assert_eq!(
                status(&c, M::DELETE, format!("{base}/api/delete")).await,
                401
            );
            assert_eq!(
                status(&c, M::PUT, format!("{base}/api/aie/placement")).await,
                401
            );
            // an empty chat with keep_alive is an unload: refused without a key
            let r = c
                .post(format!("{base}/api/chat"))
                .body(r#"{"model":"x","messages":[],"keep_alive":0}"#)
                .send()
                .await
                .unwrap();
            assert_eq!(r.status().as_u16(), 401);
        }
        // and on the gateway's address too
        let r = c
            .post(format!("{main}/api/chat"))
            .body(r#"{"model":"x","messages":[],"keep_alive":0}"#)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status().as_u16(), 401);
    }

    /// Bad structured-output fields are refused before any model is looked
    /// up (#63, #64): no model exists here, yet the answer is 400, not 404.
    #[tokio::test]
    async fn bad_structured_output_requests_are_refused() {
        let home = std::env::temp_dir().join(format!("aie-format-{}", std::process::id()));
        let c = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = spawn(router(daemon(&home, &[]))).await;
        let chat = r#""model":"x","messages":[{"role":"user","content":"hi"}]"#;
        for (path, body) in [
            (
                "/api/generate",
                r#"{"model":"x","prompt":"hi","format":"yaml"}"#.to_string(),
            ),
            (
                "/api/generate",
                r#"{"model":"x","prompt":"hi","raw":true,"format":{"not":{}}}"#.into(),
            ),
            ("/api/chat", format!(r#"{{{chat},"format":7}}"#)),
            (
                "/v1/chat/completions",
                format!(r#"{{{chat},"response_format":{{"type":"xml"}}}}"#),
            ),
            (
                "/v1/chat/completions",
                format!(
                    r#"{{{chat},"response_format":{{"type":"json_schema","json_schema":{{"name":"n","schema":{{"type":"string","pattern":"a"}}}}}}}}"#
                ),
            ),
        ] {
            let r = c
                .post(format!("{base}{path}"))
                .header("content-type", "application/json")
                .body(body.clone())
                .send()
                .await
                .unwrap();
            assert_eq!(r.status().as_u16(), 400, "{path} {body}");
        }
        std::fs::remove_dir_all(&home).ok();
    }

    /// What a request can't have is refused, before any model is looked up,
    /// and a body over 2 MB is read.
    #[tokio::test]
    async fn unsupported_fields_and_long_bodies() {
        let home = std::env::temp_dir().join(format!("aie-unsupported-{}", std::process::id()));
        let c = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = spawn(router(daemon(&home, &[]))).await;
        let post = async |path: &str, body: String| {
            let r = c.post(format!("{base}{path}")).body(body).send().await;
            let r = r.unwrap();
            (r.status().as_u16(), r.text().await.unwrap())
        };
        let chat = r#""model":"local/x","messages":[{"role":"user","content":"hi"}]"#;
        let tool = r#""tools":[{"type":"function","function":{"name":"f","strict":true,"parameters":{"type":"object"}}}]"#;
        for (path, field) in [
            ("/v1/chat/completions", r#""presence_penalty":2.5"#),
            ("/v1/chat/completions", r#""frequency_penalty":-3"#),
            ("/v1/chat/completions", r#""repetition_penalty":0"#),
            ("/v1/chat/completions", r#""logit_bias":{"5":-100}"#),
            ("/v1/chat/completions", r#""logprobs":true"#),
            ("/v1/chat/completions", r#""top_logprobs":3"#),
            ("/v1/chat/completions", r#""functions":[{"name":"f"}]"#),
            ("/v1/chat/completions", r#""web_search_options":{}"#),
            ("/v1/chat/completions", r#""modalities":["text","audio"]"#),
            (
                "/v1/chat/completions",
                r#""tools":[{"type":"custom","custom":{"name":"f"}}]"#,
            ),
            (
                "/v1/chat/completions",
                r#""response_format":{"type":"json_schema","json_schema":{"name":"n","schema":{"type":"string","pattern":"(?=a)"}}}"#,
            ),
            ("/api/chat", r#""options":{"repeat_penalty":-1}"#),
            ("/api/chat", r#""options":{"presence_penalty":1e39}"#),
            ("/api/chat", r#""options":{"repeat_last_n":"all"}"#),
            ("/api/chat", r#""logprobs":true"#),
            ("/api/chat", r#""format":{"not":{}}"#),
            ("/v1/chat/completions", r#""thinking_token_budget":-1"#),
            ("/v1/chat/completions", r#""thinking_token_budget":1.5"#),
            ("/v1/chat/completions", r#""thinking_token_budget":"100""#),
        ] {
            let (code, text) = post(path, format!("{{{chat},{field}}}")).await;
            assert_eq!(code, 400, "{path} {field} {text}");
            let v: serde_json::Value = serde_json::from_str(&text).unwrap();
            let openai = path.starts_with("/v1");
            assert_eq!(v["error"]["message"].is_string(), openai, "{text}");
        }
        for (path, body) in [
            (
                "/v1/completions",
                r#"{"model":"local/x","prompt":"a","thinking_token_budget":10}"#,
            ),
            (
                "/v1/completions",
                r#"{"model":"local/x","prompt":"a","suffix":"b"}"#,
            ),
            (
                "/v1/completions",
                r#"{"model":"local/x","prompt":"a","echo":true}"#,
            ),
            (
                "/api/generate",
                r#"{"model":"local/x","prompt":"a","suffix":"b"}"#,
            ),
            (
                "/api/generate",
                r#"{"model":"local/x","prompt":"a","template":"{{.}}"}"#,
            ),
            (
                "/api/generate",
                r#"{"model":"local/x","prompt":"a","context":[1,2]}"#,
            ),
            ("/v1/chat/completions", "{"),
        ] {
            let (code, text) = post(path, body.into()).await;
            assert_eq!(code, 400, "{path} {body} {text}");
            let v: serde_json::Value = serde_json::from_str(&text).unwrap();
            assert_eq!(
                v["error"]["message"].is_string(),
                path.starts_with("/v1"),
                "{text}"
            );
        }
        // defaults, and what harnesses send as a matter of course, get as
        // far as looking the model up
        let (code, text) = post("/v1/chat/completions", format!("{{{chat},{tool}}}")).await;
        assert_eq!(code, 404, "strict under auto: {text}");
        // penalties are followed
        for (path, field) in [
            (
                "/v1/chat/completions",
                r#""presence_penalty":2,"frequency_penalty":-2,"repetition_penalty":1.2"#,
            ),
            (
                "/v1/chat/completions",
                r#""presence_penalty":null,"repetition_penalty":null"#,
            ),
            (
                "/api/chat",
                r#""options":{"repeat_penalty":1.5,"presence_penalty":3,"frequency_penalty":1,"repeat_last_n":-1}"#,
            ),
            ("/api/chat", r#""options":{"repeat_penalty":0}"#),
        ] {
            let (code, text) = post(path, format!("{{{chat},{field}}}")).await;
            assert_eq!(code, 404, "{path} {field} {text}");
        }
        // thinking budgets, as far as looking the model up
        for field in [
            r#""thinking_token_budget":0"#,
            r#""thinking_token_budget":null"#,
        ] {
            let (code, text) = post("/v1/chat/completions", format!("{{{chat},{field}}}")).await;
            assert_eq!(code, 404, "{field} {text}");
        }
        // Anthropic's: at least 1024, and under max_tokens unless thinking
        // is interleaved
        for (budget, max, beta, want) in [
            (1023, 4096, None, 400),
            (2048, 4096, None, 404),
            (4096, 4096, None, 400),
            (8192, 4096, Some("prompt-caching-2024-07-31"), 400),
            (
                8192,
                4096,
                Some("a-beta,interleaved-thinking-2025-05-14"),
                404,
            ),
        ] {
            let body = format!(
                r#"{{{chat},"max_tokens":{max},"thinking":{{"type":"enabled","budget_tokens":{budget}}}}}"#
            );
            let mut r = c.post(format!("{base}/v1/messages")).body(body);
            if let Some(b) = beta {
                r = r.header("anthropic-beta", b);
            }
            let r = r.send().await.unwrap();
            assert_eq!(r.status().as_u16(), want, "{budget} {max} {beta:?}");
        }
        let harmless = r#""presence_penalty":0,"frequency_penalty":0.0,"logit_bias":{},"logprobs":false,"top_logprobs":0,"store":false,"metadata":{},"user":"u","service_tier":"auto","stream_options":{"include_usage":true},"parallel_tool_calls":true,"modalities":["text"],"tools":[{"type":"function","function":{"name":"f","strict":false}}]"#;
        let (code, text) = post("/v1/chat/completions", format!("{{{chat},{harmless}}}")).await;
        assert_eq!(code, 404, "{text}");
        let ollama = r#""options":{"repeat_penalty":1.1,"presence_penalty":0},"logprobs":false,"truncate":true"#;
        let (code, text) = post("/api/chat", format!("{{{chat},{ollama}}}")).await;
        assert_eq!(code, 404, "{text}");
        let long = "a".repeat(3 << 20);
        for path in [
            "/v1/chat/completions",
            "/api/chat",
            "/api/generate",
            "/v1/completions",
        ] {
            let body = format!(
                r#"{{"model":"local/x","prompt":"{long}","messages":[{{"role":"user","content":"{long}"}}]}}"#
            );
            let (code, text) = post(path, body).await;
            assert_eq!(code, 404, "{path} {}", &text[..text.len().min(200)]);
        }
        // images in each API's form get as far as looking the model up
        let big = &"A".repeat(10 << 20);
        let pictures = [
            (
                "/api/generate",
                r#"{"model":"local/x","prompt":"a","images":["DATA"]}"#,
            ),
            ("/api/generate", r#"{"model":"local/x","images":["DATA"]}"#),
            (
                "/api/chat",
                r#"{"model":"local/x","messages":[{"role":"user","content":"hi","images":["DATA"]}]}"#,
            ),
            (
                "/v1/chat/completions",
                r#"{"model":"local/x","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,DATA"}}]}]}"#,
            ),
            (
                "/v1/messages",
                r#"{"model":"local/x","max_tokens":5,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"DATA"}}]}]}"#,
            ),
            (
                "/v1/messages/count_tokens",
                r#"{"model":"local/x","messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"DATA"}}]}]}"#,
            ),
        ];
        for (path, body) in pictures {
            let (code, text) = post(path, body.replace("DATA", "aGVs")).await;
            assert_eq!(code, 404, "{path} {text}");
            // what isn't base64 is refused, in the API's shape, unrepeated
            let (code, text) = post(path, body.replace("DATA", "se!cret")).await;
            assert_eq!(code, 400, "{path} {text}");
            assert!(!text.contains("se!cret"), "{text}");
            let v: serde_json::Value = serde_json::from_str(&text).unwrap();
            assert_eq!(
                v["error"]["message"].is_string(),
                path.starts_with("/v1"),
                "{text}"
            );
        }
        // a 10 MiB image is within the body limit
        let (code, text) = post(pictures[2].0, pictures[2].1.replace("DATA", big)).await;
        assert_eq!(code, 404, "{}", &text[..text.len().min(200)]);
        for (path, body) in [
            (
                "/api/generate",
                r#"{"model":"local/x","prompt":"a","raw":true,"images":["aGk="]}"#,
            ),
            (
                "/api/chat",
                r#"{"model":"local/x","messages":[{"role":"user","content":"hi"}],"images":["aGk="]}"#,
            ),
            (
                "/v1/completions",
                r#"{"model":"local/x","prompt":[{"type":"image_url"}]}"#,
            ),
        ] {
            let (code, text) = post(path, body.into()).await;
            assert_eq!(code, 400, "{path} {body} {text}");
        }
        let (code, _) = post("/v1/chat/completions", " ".repeat(MAX_BODY + 1)).await;
        assert_eq!(code, 413);

        // the list of models, in the shape of whoever asks
        let r = c
            .get(format!("{base}/v1/models"))
            .header("anthropic-version", "2023-06-01")
            .send()
            .await
            .unwrap();
        let v: serde_json::Value = serde_json::from_str(&r.text().await.unwrap()).unwrap();
        assert_eq!(v["has_more"], false, "{v}");
        assert!(v.get("object").is_none(), "{v}");
        std::fs::remove_dir_all(&home).ok();
    }

    #[test]
    fn management_paths() {
        for p in [
            "/ui",
            "/ui/",
            "/ui/x",
            "/api/aie/machine",
            "/api/pull",
            "/api/delete",
        ] {
            assert!(management_path(p), "{p}");
        }
        for p in [
            "/",
            "/api/chat",
            "/api/tags",
            "/v1/models",
            "/uix",
            "/api/aie",
        ] {
            assert!(!management_path(p), "{p}");
        }
    }

    /// A header-only model in `dir`: an embedding model with a pooling type.
    fn model(dir: &std::path::Path, name: &str, pooling: Option<u32>) -> String {
        let mut w = aie_gguf::write::Writer::new()
            .str("general.architecture", "qwen3")
            .str("tokenizer.chat_template", "{{ tools }}<think>")
            .u32("qwen3.block_count", 2)
            .u32("qwen3.embedding_length", 64)
            .u32("qwen3.feed_forward_length", 128)
            .u32("qwen3.context_length", 512)
            .u32("qwen3.attention.head_count", 4)
            .kv(
                "qwen3.attention.layer_norm_rms_epsilon",
                aie_gguf::Value::F32(1e-6),
            );
        if let Some(p) = pooling {
            w = w.u32("qwen3.pooling_type", p);
        }
        let path = dir.join(name);
        w.write_header_file(&path).unwrap();
        path.display().to_string()
    }

    #[tokio::test]
    async fn embedding_and_chat_models_are_told_apart_before_loading() {
        use serde_json::{Value, json};
        let home = std::env::temp_dir().join(format!("aie-embed-{}", std::process::id()));
        std::fs::remove_dir_all(&home).ok();
        let mut cfg = Config::new(home.clone());
        cfg.api_keys = vec!["k".into()];
        // nothing here gets as far as a worker
        cfg.worker_exe = home.join("no-such-worker");
        let d = Daemon::new(cfg).unwrap();
        let embedder = model(&home, "embed.gguf", Some(3));
        let chat = model(&home, "chat.gguf", Some(0));
        let mean = model(&home, "mean.gguf", Some(1));
        let c = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = spawn(inference_router(d.clone())).await;
        let post = async |path: &str, body: Value| {
            let r = c.post(format!("{base}{path}")).json(&body).send();
            let r = r.await.unwrap();
            let code = r.status().as_u16();
            (code, r.json::<Value>().await.unwrap_or_default())
        };

        for (path, body) in [
            ("/api/embed", json!({ "model": chat, "input": "a" })),
            ("/api/embed", json!({ "model": chat })),
            ("/api/embeddings", json!({ "model": chat, "prompt": "a" })),
            ("/v1/embeddings", json!({ "model": chat, "input": "a" })),
        ] {
            let (code, v) = post(path, body).await;
            assert_eq!(code, 400, "{path}: {v}");
            assert!(v.to_string().contains("isn't an embedding model"), "{v}");
        }
        let messages = json!([{ "role": "user", "content": "a" }]);
        for (path, body) in [
            (
                "/api/chat",
                json!({ "model": embedder, "messages": messages }),
            ),
            ("/api/generate", json!({ "model": embedder, "prompt": "a" })),
            (
                "/v1/chat/completions",
                json!({ "model": embedder, "messages": messages }),
            ),
            (
                "/v1/completions",
                json!({ "model": embedder, "prompt": "a" }),
            ),
            (
                "/v1/messages",
                json!({ "model": embedder, "max_tokens": 1, "messages": messages }),
            ),
        ] {
            let (code, v) = post(path, body).await;
            assert_eq!(code, 400, "{path}: {v}");
            assert!(v.to_string().contains("can't generate text"), "{v}");
        }
        // one this server can't run: refused before a worker is asked for
        // (there is none to start: that would be a 500)
        for (path, body) in [
            ("/api/embed", json!({ "model": mean, "input": "a" })),
            ("/api/embed", json!({ "model": mean })),
            ("/api/embeddings", json!({ "model": mean, "prompt": "a" })),
            ("/v1/embeddings", json!({ "model": mean, "input": "a" })),
        ] {
            let (code, v) = post(path, body).await;
            assert_eq!(code, 400, "{path}: {v}");
            let v = v.to_string();
            assert!(v.contains("mean.gguf") && v.contains("mean pooling"), "{v}");
        }
        let (code, v) = post("/api/show", json!({ "model": mean })).await;
        assert_eq!(code, 200, "{v}");
        assert_eq!(v["capabilities"], json!(["embedding"]), "{v}");
        // OpenAI's error shape
        let (code, v) = post("/v1/embeddings", json!({ "model": embedder, "input": [] })).await;
        assert_eq!(code, 400, "{v}");
        assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
        // as on the chat routes, loading or unloading by keep_alive needs a key
        for path in ["/api/embed", "/api/embeddings"] {
            let (code, v) = post(path, json!({ "model": embedder, "keep_alive": 0 })).await;
            assert_eq!(code, 401, "{path}: {v}");
        }
        let (code, v) = post("/api/show", json!({ "model": embedder })).await;
        assert_eq!(code, 200, "{v}");
        assert_eq!(v["capabilities"], json!(["embedding"]), "{v}");
        let (_, v) = post("/api/show", json!({ "model": chat })).await;
        assert_eq!(v["capabilities"][0], "completion", "{v}");
        std::fs::remove_dir_all(&home).ok();
    }

    #[test]
    fn an_embedding_model_always_loads_on_candle() {
        use aie_plan::{Backend, Intent, Tier};
        use aie_worker::Placement;
        let home = std::env::temp_dir().join(format!("aie-embedspec-{}", std::process::id()));
        std::fs::remove_dir_all(&home).ok();
        let d = daemon(&home, &[]);
        let path = model(&home, "m.gguf", Some(3));
        let r = d.resolve(&path).unwrap();
        let spec = d.load_spec(&r, Some(100)).unwrap();
        // the worker chooses candle for an embedding model, and says why
        assert_eq!(spec.backend(), Backend::Auto);
        let Placement::Intent { intent } = spec.placement else {
            panic!("not an intent")
        };
        assert_eq!(intent.n_ctx, 100);
        assert_eq!(intent.embeddings, Some(Tier::Ram));
        assert_eq!(intent.output, Some(Tier::Ram));
        // no more context than it was trained for, as its worker reports, or
        // every request would reload it
        let spec = d.load_spec(&r, Some(100_000)).unwrap();
        let Placement::Intent { intent } = &spec.placement else {
            panic!("not an intent")
        };
        assert_eq!((spec.n_ctx, intent.n_ctx), (512, 512));
        // what candle refuses and llama.cpp doesn't is moved
        use aie_anatomy::Subsystem;
        let share = |tier| {
            vec![aie_plan::Share {
                tier,
                amount: aie_plan::Amount::Rest,
            }]
        };
        for (at, expected) in [(Tier::Gpu(0), Some(Tier::Gpu(0))), (Tier::Disk, None)] {
            let mut put = Intent::all_on(Tier::Gpu(0), 100_000);
            put.embeddings = Some(at);
            put.output = Some(at);
            put.subsystems.insert(Subsystem::DenseFfn, share(at));
            put.subsystems.insert(Subsystem::RoutedExperts, share(at));
            let got = d.effective_intent(&r.path, put);
            assert_eq!((got.embeddings, got.output), (Some(Tier::Ram), expected));
            assert_eq!(got.n_ctx, 512);
            assert_eq!(
                got.subsystems.contains_key(&Subsystem::DenseFfn),
                at != Tier::Disk
            );
            assert!(got.subsystems.contains_key(&Subsystem::RoutedExperts));
        }
        // a saved placement that asks for llama.cpp is moved to candle
        let mut saved = Intent::all_on(Tier::Disk, 200);
        saved.backend = Backend::Llama;
        d.save_intent(&r.name, Some(&saved)).unwrap();
        let spec = d.load_spec(&r, None).unwrap();
        assert_eq!((spec.backend(), spec.n_ctx), (Backend::Candle, 200));
        // the file replaced by a chat model (a re-pull): as any chat model
        std::fs::remove_file(&path).unwrap();
        model(&home, "m.gguf", None);
        assert_eq!(d.load_spec(&r, None).unwrap().backend(), Backend::Llama);
        d.save_intent(&r.name, Some(&Intent::all_on(Tier::Ram, 200)))
            .unwrap();
        assert_eq!(d.load_spec(&r, None).unwrap().backend(), Backend::Auto);
        d.save_intent(&r.name, None).unwrap();
        let spec = d.load_spec(&r, None).unwrap();
        assert!(matches!(spec.placement, Placement::Auto { .. }));
        std::fs::remove_dir_all(&home).ok();
    }
}
