//! Pictures in a request (issue #62). Each API writes them its own way; the
//! worker gets one: a part `{"type": "image", "data": "<base64>"}` among a
//! message's content parts. The server fetches nothing, so only pictures
//! sent in the request are taken.
//!
//! Errors never repeat the data.

use crate::ApiError;
use aie_proto::IMAGE_BASE64;
use base64::Engine as _;
use serde_json::{Value, json};

/// The most pictures one request may hold, earlier turns' included.
pub const MAX_IMAGES: usize = 64;

/// The largest picture file, decoded.
pub const MAX_IMAGE_BYTES: usize = 20 << 20;

fn bad(m: impl Into<String>) -> ApiError {
    ApiError::bad_request(m)
}

/// The part for a picture given as base64, with or without a
/// `data:...;base64,` in front.
pub fn from_base64(data: &str) -> Result<Value, ApiError> {
    let data = match data.strip_prefix("data:") {
        Some(rest) => rest
            .split_once(";base64,")
            .map(|(_, data)| data)
            .ok_or_else(|| bad("an image's data: URL must be a base64 one"))?,
        None => data,
    };
    // line breaks, as `base64` writes them
    let data = if data.bytes().any(|b| b.is_ascii_whitespace()) {
        data.chars().filter(|c| !c.is_ascii_whitespace()).collect()
    } else {
        data.to_string()
    };
    let too_big = || bad(format!("an image is over {} MiB", MAX_IMAGE_BYTES >> 20));
    // by its length first, so that an oversized one isn't decoded
    if data.len() / 4 > MAX_IMAGE_BYTES / 3 + 1 {
        return Err(too_big());
    }
    let size = IMAGE_BASE64
        .decode(&data)
        .map_err(|_| bad("an image's data isn't valid base64"))?
        .len();
    if size == 0 {
        return Err(bad("an image has no data"));
    }
    if size > MAX_IMAGE_BYTES {
        return Err(too_big());
    }
    Ok(json!({ "type": "image", "data": data }))
}

/// The part for an `image_url`, which must be a `data:image/...;base64,` URL.
pub fn from_url(url: &str) -> Result<Value, ApiError> {
    if !url.starts_with("data:image/") {
        return Err(bad(
            "this server doesn't fetch URLs: send the image in the request, \
             as a data:image/...;base64, URL",
        ));
    }
    from_base64(url)
}

/// How many pictures a worker chat request holds, refusing too many.
pub fn check_count(req: &Value) -> Result<(), ApiError> {
    let count = req["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| m["content"].as_array())
        .flatten()
        .filter(|p| p["type"] == "image")
        .count();
    if count > MAX_IMAGES {
        return Err(bad(format!(
            "{count} images in one request, earlier messages included; the most is {MAX_IMAGES}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_in_every_accepted_spelling() {
        for data in [
            "aGk=",
            "aGk",
            "aG\nk=\r\n",
            "data:image/png;base64,aGk=",
            "data:;base64,aGk=",
        ] {
            let p = from_base64(data).unwrap();
            assert_eq!(p["type"], "image");
            assert_eq!(p["data"].as_str().unwrap().trim_end_matches('='), "aGk");
        }
        for data in [
            "",
            "a",
            "@@@@",
            "data:image/png,aGk=",
            "data:image/png;base64,",
        ] {
            let e = from_base64(data).unwrap_err();
            assert_eq!(e.0, 400, "{data:?}");
        }
    }

    #[test]
    fn only_data_urls_and_only_so_large() {
        for url in [
            "http://example.com/a.png",
            "https://example.com/a.png",
            "file:///etc/passwd",
            "data:audio/wav;base64,aGk=",
            "aGk=",
        ] {
            let e = from_url(url).unwrap_err();
            assert!(e.1.contains("data:image/"), "{url}: {}", e.1);
        }
        assert!(from_url("data:image/jpeg;base64,aGk=").is_ok());
        let largest = IMAGE_BASE64.encode(vec![0u8; MAX_IMAGE_BYTES]);
        assert!(from_base64(&largest).is_ok());
        let over = IMAGE_BASE64.encode(vec![0u8; MAX_IMAGE_BYTES + 1]);
        let e = from_base64(&over).unwrap_err();
        assert_eq!(e.1, "an image is over 20 MiB");
    }

    #[test]
    fn too_many_pictures() {
        let parts = vec![json!({ "type": "image" }); MAX_IMAGES];
        let mut req = json!({ "messages": [{ "content": "hi" }, { "content": parts }] });
        assert!(check_count(&req).is_ok());
        req["messages"][1]["content"]
            .as_array_mut()
            .unwrap()
            .push(json!({ "type": "image" }));
        assert!(check_count(&req).unwrap_err().1.contains("65 images"));
    }
}
