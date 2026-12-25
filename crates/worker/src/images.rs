//! Pictures in a chat (issue #62): their data is taken out of the request
//! before the template renders it, each place the template marks is widened
//! to one token per patch of the picture, and the vision tower encodes them.
//!
//! The places are found by the placeholder's token id, never by its text: a
//! client that writes `<|image_pad|>` gets those characters as ordinary
//! text ([`crate::chat::Template::guard`]).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use aie_backend::{ImageSpan, Token};
use aie_image::{Params, Prepared};
use aie_proto::IMAGE_BASE64;
use base64::Engine as _;
use serde_json::Value;
use tonic::Status;

/// Encoded pictures kept: every turn of a chat sends all of them again.
const CACHE_BYTES: usize = 256 << 20;

/// Resized pixels held between counting a request's pictures and encoding
/// them. Past this a picture is decoded a second time.
const HELD_BYTES: usize = 128 << 20;

/// What this needs of a vision tower; a trait so tests need no real one.
pub(crate) trait Tower: Send + Sync {
    /// Decode a picture file and resize it.
    fn prepare(&self, file: &[u8]) -> Result<Prepared, String>;
    /// Its tokens, as (rows, columns).
    fn grid(&self, picture: &Prepared) -> (usize, usize);
    /// A row of embeddings per token of its grid.
    fn encode(&self, picture: &Prepared) -> Result<Vec<f32>, String>;
}

/// The candle engine's tower, with `max_image_tokens` applied.
pub(crate) struct Candle {
    vision: aie_candle::vision::Vision,
    params: Params,
}

impl Candle {
    pub(crate) fn new(vision: aie_candle::vision::Vision, max_image_tokens: usize) -> Candle {
        let params = capped(vision.params().clone(), max_image_tokens);
        Candle { vision, params }
    }
}

/// `params` for pictures of at most `tokens` tokens, though never below the
/// smallest the tower takes.
fn capped(mut params: Params, tokens: usize) -> Params {
    let pixels_per_token = (params.patch * params.merge).pow(2);
    let cap = tokens.saturating_mul(pixels_per_token);
    params.max_pixels = params.max_pixels.min(cap).max(params.min_pixels);
    params
}

impl Tower for Candle {
    fn prepare(&self, file: &[u8]) -> Result<Prepared, String> {
        aie_image::prepare(file, &self.params).map_err(|e| e.to_string())
    }

    fn grid(&self, picture: &Prepared) -> (usize, usize) {
        picture.grid(&self.params)
    }

    fn encode(&self, picture: &Prepared) -> Result<Vec<f32>, String> {
        self.vision.encode(picture).map_err(|e| e.to_string())
    }
}

/// Embeddings by picture ([`Prepared::id`]), dropping the least recently
/// used to stay within `capacity` bytes.
struct Cache {
    entries: HashMap<[u8; 32], (u64, Arc<[f32]>)>,
    bytes: usize,
    capacity: usize,
    /// Counts uses, to know which entry was used longest ago.
    clock: u64,
}

impl Cache {
    fn new(capacity: usize) -> Cache {
        Cache {
            entries: HashMap::new(),
            bytes: 0,
            capacity,
            clock: 0,
        }
    }

    fn get(&mut self, id: &[u8; 32]) -> Option<Arc<[f32]>> {
        self.clock += 1;
        let entry = self.entries.get_mut(id)?;
        entry.0 = self.clock;
        Some(entry.1.clone())
    }

    fn insert(&mut self, id: [u8; 32], embeddings: Arc<[f32]>) {
        let size = |e: &[f32]| std::mem::size_of_val(e);
        if size(&embeddings) > self.capacity || self.get(&id).is_some() {
            return;
        }
        while self.bytes + size(&embeddings) > self.capacity {
            let oldest = self.entries.iter().min_by_key(|(_, e)| e.0);
            let Some(oldest) = oldest.map(|(id, _)| *id) else {
                break;
            };
            if let Some((_, e)) = self.entries.remove(&oldest) {
                self.bytes -= size(&e);
            }
        }
        self.bytes += size(&embeddings);
        self.entries.insert(id, (self.clock, embeddings));
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Take the pictures' data (base64) out of a chat request's messages, in
/// order, leaving each `{"type": "image"}` in its place.
pub(crate) fn take(req: &mut Value) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let messages = req.get_mut("messages").and_then(Value::as_array_mut);
    for m in messages.into_iter().flatten() {
        let parts = m.get_mut("content").and_then(Value::as_array_mut);
        for p in parts.into_iter().flatten() {
            if p["type"] != "image" {
                continue;
            }
            match p.as_object_mut().and_then(|p| p.remove("data")) {
                Some(Value::String(data)) => out.push(data),
                _ => return Err("an image part without data".into()),
            }
        }
    }
    Ok(out)
}

/// One picture's place in a prompt.
struct Place {
    start: usize,
    rows: usize,
    cols: usize,
    id: [u8; 32],
    file: Arc<String>,
    /// The resized picture, unless it is encoded already or too much is held.
    held: Option<Prepared>,
}

/// A prompt with its pictures' places widened, not yet encoded.
pub(crate) struct Layout {
    pub(crate) tokens: Vec<Token>,
    places: Vec<Place>,
}

struct Ready {
    tower: Arc<dyn Tower>,
    placeholder: Token,
    cache: Arc<Mutex<Cache>>,
    /// One picture at a time is decoded or encoded.
    busy: Arc<tokio::sync::Mutex<()>>,
}

/// What the worker knows about pictures.
pub(crate) struct Images {
    /// Or why pictures can't be taken, as the client is told.
    ready: Result<Ready, String>,
}

impl Images {
    pub(crate) fn unavailable(why: impl Into<String>) -> Images {
        Images {
            ready: Err(why.into()),
        }
    }

    pub(crate) fn new(tower: Arc<dyn Tower>, placeholder: Token) -> Images {
        Images {
            ready: Ok(Ready {
                tower,
                placeholder,
                cache: Arc::new(Mutex::new(Cache::new(CACHE_BYTES))),
                busy: Default::default(),
            }),
        }
    }

    /// An error saying why, if pictures can't be taken.
    pub(crate) fn check(&self) -> Result<(), Status> {
        self.ready().map(drop)
    }

    fn ready(&self) -> Result<&Ready, Status> {
        self.ready
            .as_ref()
            .map_err(|why| Status::invalid_argument(why.clone()))
    }

    /// Widen each placeholder of `tokens` to its picture's size. Nothing is
    /// encoded, so a prompt that leaves no room in a context of `n_ctx`
    /// tokens costs only the decoding.
    ///
    /// Dropping the future (the client has gone) stops between pictures.
    pub(crate) async fn layout(
        &self,
        tokens: Vec<Token>,
        pictures: Vec<String>,
        n_ctx: u32,
    ) -> Result<Layout, Status> {
        let r = self.ready()?;
        let marked = tokens.iter().filter(|&&t| t == r.placeholder).count();
        if marked != pictures.len() {
            return Err(Status::invalid_argument(format!(
                "the model's chat template marked {marked} places for {} images: it doesn't \
                 take images in these messages",
                pictures.len()
            )));
        }
        let mut places = Vec::with_capacity(pictures.len());
        let mut held = 0;
        for (i, file) in pictures.into_iter().enumerate() {
            let file = Arc::new(file);
            let busy = r.busy.clone().lock_owned().await;
            let (tower, data) = (r.tower.clone(), file.clone());
            let picture = blocking(move || {
                let _busy = busy;
                decode(tower.as_ref(), &data)
            })
            .await?
            .map_err(|e| Status::invalid_argument(format!("image {}: {e}", i + 1)))?;
            let (rows, cols) = r.tower.grid(&picture);
            if rows == 0 || cols == 0 {
                return Err(Status::invalid_argument(format!(
                    "image {}: too small",
                    i + 1
                )));
            }
            let id = picture.id;
            let keep = lock(&r.cache).get(&id).is_none() && held + picture.rgb.len() <= HELD_BYTES;
            if keep {
                held += picture.rgb.len();
            }
            places.push(Place {
                start: 0,
                rows,
                cols,
                id,
                file,
                held: keep.then_some(picture),
            });
        }
        let added: usize = places.iter().map(|p| p.rows * p.cols - 1).sum();
        if let Some(e) = crate::context_overflow(tokens.len() + added, n_ctx) {
            return Err(e);
        }
        let mut out = Vec::with_capacity(tokens.len() + added);
        let mut next = places.iter_mut();
        for t in tokens {
            // as many places as placeholders: counted above
            match (t == r.placeholder).then(|| next.next()).flatten() {
                Some(p) => {
                    p.start = out.len();
                    out.resize(out.len() + p.rows * p.cols, t);
                }
                None => out.push(t),
            }
        }
        Ok(Layout {
            tokens: out,
            places,
        })
    }

    /// The spans of a laid-out prompt, encoding the pictures not cached.
    ///
    /// Dropping the future stops between pictures; the one being encoded is
    /// finished and cached.
    pub(crate) async fn encode(&self, layout: Layout) -> Result<Vec<ImageSpan>, Status> {
        let r = self.ready()?;
        let mut spans = Vec::with_capacity(layout.places.len());
        for (i, p) in layout.places.into_iter().enumerate() {
            let cached = lock(&r.cache).get(&p.id);
            let embeddings = match cached {
                Some(e) => e,
                None => {
                    let busy = r.busy.clone().lock_owned().await;
                    let (tower, cache) = (r.tower.clone(), r.cache.clone());
                    let (file, held, id) = (p.file, p.held, p.id);
                    blocking(move || {
                        let _busy = busy;
                        // another request may have done it while this waited
                        if let Some(e) = lock(&cache).get(&id) {
                            return Ok(e);
                        }
                        let picture = match held {
                            Some(picture) => picture,
                            None => decode(tower.as_ref(), &file)?,
                        };
                        let e: Arc<[f32]> = tower.encode(&picture)?.into();
                        lock(&cache).insert(id, e.clone());
                        Ok::<_, String>(e)
                    })
                    .await?
                    .map_err(|e| Status::internal(format!("encoding image {}: {e}", i + 1)))?
                }
            };
            spans.push(ImageSpan {
                start: p.start,
                rows: p.rows,
                cols: p.cols,
                id: p.id,
                embeddings,
            });
        }
        Ok(spans)
    }
}

fn decode(tower: &dyn Tower, data: &str) -> Result<Prepared, String> {
    let file = IMAGE_BASE64
        .decode(data)
        .map_err(|_| "its data isn't valid base64".to_string())?;
    tower.prepare(&file)
}

/// Run `f` off the async runtime.
async fn blocking<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Result<T, Status> {
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| Status::internal(format!("processing an image: {e}")))
}

#[cfg(test)]
mod tests;
