//! API keys for the endpoints that change what the server holds: pulling,
//! adding and deleting models, and saving or applying placements. With no
//! key configured they are open, as in ollama; once at least one key is set
//! (`api_keys` in config.toml, or `AIE_API_KEY`), each of them needs
//! `Authorization: Bearer <key>`. Reading and inference endpoints stay open.

use super::State;
use crate::ApiError;
use axum::extract::Request;
use axum::http::{HeaderMap, Method, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use sha2::{Digest, Sha256};

/// Whether a request changes the server's models or placements.
pub fn protected(method: &Method, path: &str) -> bool {
    matches!(
        (method.as_str(), path),
        ("POST", "/api/pull")
            | ("DELETE", "/api/delete")
            | ("POST", "/api/aie/add")
            | ("PUT", "/api/aie/placement")
            | ("POST", "/api/aie/placement/apply")
    )
}

/// The key a request carries: `Authorization: Bearer <key>`.
fn bearer(headers: &HeaderMap) -> Option<&str> {
    let v = headers.get(header::AUTHORIZATION)?.to_str().ok()?;
    let (scheme, key) = v.trim().split_once(' ')?;
    scheme
        .eq_ignore_ascii_case("bearer")
        .then_some(key.trim())
        .filter(|k| !k.is_empty())
}

/// Whether `given` is one of `keys`. Both sides are hashed first, so the
/// comparison has the same length whatever the keys are, and every key is
/// compared in full without stopping early: the time taken doesn't tell a
/// caller how much of a key they guessed.
pub fn matches(keys: &[String], given: &str) -> bool {
    let given = Sha256::digest(given.as_bytes());
    keys.iter().fold(false, |found, k| {
        let k = Sha256::digest(k.as_bytes());
        let diff = k
            .iter()
            .zip(given.iter())
            .fold(0u8, |d, (a, b)| d | (a ^ b));
        found | (diff == 0)
    })
}

/// Middleware: refuse a protected request without a valid key, when keys
/// are configured.
pub async fn require_key(st: State, req: Request, next: Next) -> Response {
    let keys = &st.0.cfg.api_keys;
    if keys.is_empty() || !protected(req.method(), req.uri().path()) {
        return next.run(req).await;
    }
    match bearer(req.headers()) {
        Some(k) if matches(keys, k) => next.run(req).await,
        given => {
            let msg = if given.is_some() {
                "invalid API key"
            } else {
                "this endpoint needs an API key: send Authorization: Bearer <key>"
            };
            let mut r = ApiError(401, msg.into(), None).into_response();
            r.headers_mut().insert(
                header::WWW_AUTHENTICATE,
                "Bearer".parse().expect("valid header"),
            );
            r
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_state_changing_endpoints_are_protected() {
        assert!(protected(&Method::POST, "/api/pull"));
        assert!(protected(&Method::DELETE, "/api/delete"));
        assert!(protected(&Method::POST, "/api/aie/add"));
        assert!(protected(&Method::PUT, "/api/aie/placement"));
        assert!(protected(&Method::POST, "/api/aie/placement/apply"));
        assert!(!protected(&Method::GET, "/api/aie/placement"));
        assert!(!protected(&Method::POST, "/api/aie/placement/check"));
        assert!(!protected(&Method::POST, "/api/chat"));
        assert!(!protected(&Method::GET, "/api/tags"));
    }

    #[test]
    fn keys_match_in_full_only() {
        let keys = vec!["first-key".to_string(), "second-key".to_string()];
        assert!(matches(&keys, "first-key"));
        assert!(matches(&keys, "second-key"));
        assert!(!matches(&keys, "first-ke"));
        assert!(!matches(&keys, "first-key2"));
        assert!(!matches(&keys, ""));
        assert!(!matches(&[], "first-key"));
    }

    #[test]
    fn bearer_header_is_parsed() {
        let mut h = HeaderMap::new();
        assert_eq!(bearer(&h), None);
        h.insert(header::AUTHORIZATION, "Bearer  abc ".parse().unwrap());
        assert_eq!(bearer(&h), Some("abc"));
        h.insert(header::AUTHORIZATION, "bearer abc".parse().unwrap());
        assert_eq!(bearer(&h), Some("abc"));
        h.insert(header::AUTHORIZATION, "Basic abc".parse().unwrap());
        assert_eq!(bearer(&h), None);
        h.insert(header::AUTHORIZATION, "Bearer ".parse().unwrap());
        assert_eq!(bearer(&h), None);
    }
}
