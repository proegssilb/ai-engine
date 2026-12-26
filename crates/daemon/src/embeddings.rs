//! What the embedding endpoints do with a model's vectors, and which models
//! have them.

use crate::ApiError;
use crate::sampling::{Stamp, stamp};
use base64::Engine;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Files remembered at once; past this the cache starts over.
const CACHE_FILES: usize = 256;

/// Which files are embedding models ([`aie_gguf::embeds`]). Reading even a
/// header takes a while with a large vocabulary, so the answer is kept until
/// the file changes.
#[derive(Default)]
pub struct Cache(Mutex<HashMap<PathBuf, (Stamp, bool)>>);

impl Cache {
    fn cached(&self, path: &Path, now: &Stamp) -> Option<bool> {
        let cache = self.0.lock().unwrap_or_else(|e| e.into_inner());
        cache
            .get(path)
            .filter(|(seen, _)| seen == now)
            .map(|(_, embeds)| *embeds)
    }

    fn remember(&self, path: &Path, seen: Stamp, embeds: bool) {
        let mut cache = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if cache.len() >= CACHE_FILES && !cache.contains_key(path) {
            cache.clear();
        }
        cache.insert(path.to_path_buf(), (seen, embeds));
    }

    /// Whether the file at `path` is an embedding model. A header that can't
    /// be read says no, and isn't remembered: the load will report it.
    pub fn get(&self, path: &Path) -> bool {
        let now = stamp(path);
        if let Some(embeds) = self.cached(path, &now) {
            return embeds;
        }
        // the lock isn't held while the header is read
        let Some(embeds) = read(path) else {
            return false;
        };
        self.remember(path, now, embeds);
        embeds
    }

    /// [`Cache::get`] with a header not yet seen read off the async threads.
    /// Call it first where a request starts: later [`Cache::get`]s then find
    /// the answer.
    pub async fn load(&self, path: &Path) -> bool {
        let now = stamp(path);
        if let Some(embeds) = self.cached(path, &now) {
            return embeds;
        }
        let file = path.to_path_buf();
        let read = tokio::task::spawn_blocking(move || read(&file)).await;
        let Ok(Some(embeds)) = read else {
            return false;
        };
        self.remember(path, now, embeds);
        embeds
    }
}

/// What the file's header says; `None` if it can't be read.
fn read(path: &Path) -> Option<bool> {
    let g = aie_gguf::Gguf::open_header(path).ok()?;
    Some(aie_gguf::embeds(&g))
}

/// Scale a vector to length 1. A zero vector stays zeros.
pub fn normalize(v: &mut [f32]) -> Result<(), ApiError> {
    if v.iter().any(|x| !x.is_finite()) {
        return Err(ApiError::internal("embedding contains NaN or Inf values"));
    }
    let norm = v
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    if norm > 0.0 {
        for x in v {
            *x = (f64::from(*x) / norm) as f32;
        }
    }
    Ok(())
}

/// A model's pooled output as an API returns it: normalized, and with
/// `dimensions`, cut to its first that many values and normalized again
/// (Matryoshka).
pub fn finish(mut v: Vec<f32>, dimensions: Option<usize>) -> Result<Vec<f32>, ApiError> {
    normalize(&mut v)?;
    if let Some(n) = dimensions {
        if n > v.len() {
            // ollama's words
            return Err(ApiError::bad_request(format!(
                "dimensions {n} exceeds embedding length {}",
                v.len()
            )));
        }
        if n < v.len() {
            v.truncate(n);
            normalize(&mut v)?;
        }
    }
    Ok(v)
}

/// OpenAI's `encoding_format: "base64"`: the values as little-endian f32.
pub fn base64(v: &[f32]) -> String {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &[f32], b: &[f32]) {
        let near = |(a, b): (&f32, &f32)| (a - b).abs() < 1e-6;
        assert!(
            a.len() == b.len() && a.iter().zip(b).all(near),
            "{a:?} {b:?}"
        );
    }

    #[test]
    fn vectors_are_normalized() {
        close(&finish(vec![3.0, 4.0], None).unwrap(), &[0.6, 0.8]);
        assert_eq!(finish(vec![0.0, 0.0], None).unwrap(), [0.0, 0.0]);
        // squares that overflow f32
        close(&finish(vec![3e30, 4e30], None).unwrap(), &[0.6, 0.8]);
        for bad in [f32::NAN, f32::INFINITY] {
            assert_eq!(finish(vec![1.0, bad], None).unwrap_err().0, 500);
        }
    }

    #[test]
    fn dimensions_cut_and_normalize_again() {
        let v = vec![3.0, 4.0, 12.0];
        close(&finish(v.clone(), Some(2)).unwrap(), &[0.6, 0.8]);
        assert_eq!(finish(v.clone(), Some(3)).unwrap().len(), 3);
        let e = finish(v, Some(4)).unwrap_err();
        assert_eq!(
            (e.0, e.1.as_str()),
            (400, "dimensions 4 exceeds embedding length 3")
        );
        assert_eq!(finish(vec![0.0, 1.0], Some(1)).unwrap(), [0.0]);
    }

    #[test]
    fn base64_is_little_endian_f32() {
        assert_eq!(base64(&[1.0, -2.0]), "AACAPwAAAMA=");
        assert_eq!(base64(&[]), "");
    }
}
