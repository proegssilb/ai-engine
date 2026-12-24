//! HTTP routes.

pub mod aie;
pub mod anthropic;
pub mod auth;
pub mod chat;
pub mod ollama;
pub mod openai;
pub mod ui;

use crate::{ApiError, Daemon};
use axum::Router;
use axum::extract::DefaultBodyLimit;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use std::sync::Arc;

pub type State = axum::extract::State<Arc<Daemon>>;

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
        .route("/api/chat", post(ollama::chat))
        .route("/api/generate", post(ollama::generate))
        // OpenAI-compatible
        .route("/v1/models", get(openai::models))
        .route("/v1/chat/completions", post(openai::chat))
        .route("/v1/completions", post(openai::completions))
        // Anthropic-compatible; its clients send long conversations, so the
        // body limit is Anthropic's 32 MB rather than axum's 2 MB
        .route(
            "/v1/messages",
            post(anthropic::messages).layer(DefaultBodyLimit::max(anthropic::MAX_BODY)),
        )
        .route(
            "/v1/messages/count_tokens",
            post(anthropic::count_tokens).layer(DefaultBodyLimit::max(anthropic::MAX_BODY)),
        )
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
        .route("/api/aie/add", post(ollama::add))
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
            .map_err(|e| ApiError::bad_request(e.to_string()))?;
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
                    Some(other) => {
                        return Err(ApiError::bad_request(format!(
                            "content part type {other:?} isn't supported"
                        )));
                    }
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
}
