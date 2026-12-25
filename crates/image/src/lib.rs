//! Pictures as a vision tower wants them: decoded, turned the right way up
//! and resized to whole patches.

#![forbid(unsafe_code)]

/// Why a picture can't be used, as text for the person who sent it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

/// What the model's vision file says about its input.
#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    /// Side of a patch, in pixels.
    pub patch: usize,
    /// Patches per side that become one token.
    pub merge: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

/// A picture ready for the vision tower.
#[derive(Clone, Debug, PartialEq)]
pub struct Prepared {
    pub width: usize,
    pub height: usize,
    /// `height * width * 3` bytes, row by row.
    pub rgb: Vec<u8>,
    /// SHA-256 of the size and the pixels.
    pub id: [u8; 32],
}

impl Prepared {
    /// Its tokens, as (rows, columns).
    pub fn grid(&self, p: &Params) -> (usize, usize) {
        let side = p.patch * p.merge;
        (self.height / side, self.width / side)
    }
}

/// Decode `bytes` (PNG, JPEG, WebP or GIF) and resize it for `params`.
pub fn prepare(_bytes: &[u8], _params: &Params) -> Result<Prepared, Error> {
    Err(Error("not implemented yet".into()))
}
