//! Pictures as a vision tower wants them: decoded, turned the right way up
//! and resized to whole patches.

#![forbid(unsafe_code)]

mod resample;

use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits, Rgb, RgbImage};
use sha2::{Digest, Sha256};
use std::io::Cursor;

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

/// The most pixels a side of a picture may have, and all of it, before it is
/// resized. They bound what a small file (a "decompression bomb") can make us
/// allocate and compute.
const MAX_SIDE: u32 = 16384;
const MAX_PIXELS: u64 = 100_000_000;
/// The most memory decoding may take.
const MAX_DECODE_BYTES: u64 = 512 << 20;

/// Decode `bytes` (PNG, JPEG, WebP or GIF) and resize it for `params`.
pub fn prepare(bytes: &[u8], params: &Params) -> Result<Prepared, Error> {
    let factor = params.patch * params.merge;
    if factor == 0 {
        return Err(Error("the vision tower has no patch size".into()));
    }
    let image = decode(bytes)?;
    let (width, height) = (image.width() as usize, image.height() as usize);
    let (new_height, new_width) =
        smart_resize(height, width, factor, params.min_pixels, params.max_pixels)?;
    let rgb = resample::bicubic(image.into_raw(), (width, height), (new_width, new_height));
    let mut hash = Sha256::new();
    hash.update((new_width as u64).to_le_bytes());
    hash.update((new_height as u64).to_le_bytes());
    hash.update(&rgb);
    Ok(Prepared {
        width: new_width,
        height: new_height,
        rgb,
        id: hash.finalize().into(),
    })
}

/// The size a picture is resized to, as (height, width): both a multiple of
/// `factor`, about the same shape, and between `min_pixels` and `max_pixels`
/// in all. This is `smart_resize` of transformers' Qwen2-VL image processor.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize), Error> {
    let (long, short) = (height.max(width), height.min(width));
    if short == 0 {
        return Err(Error("the picture is empty".into()));
    }
    if long as f64 / short as f64 > 200.0 {
        return Err(Error(
            "the picture is too long and thin (over 200 to 1)".into(),
        ));
    }
    let (h, w, f) = (height as f64, width as f64, factor as f64);
    // Python's `round` takes halves to the even number
    let mut new_h = (h / f).round_ties_even() * f;
    let mut new_w = (w / f).round_ties_even() * f;
    if new_h * new_w > max_pixels as f64 {
        let beta = (h * w / max_pixels as f64).sqrt();
        new_h = f.max((h / beta / f).floor() * f);
        new_w = f.max((w / beta / f).floor() * f);
    } else if new_h * new_w < min_pixels as f64 {
        let beta = (min_pixels as f64 / (h * w)).sqrt();
        new_h = (h * beta / f).ceil() * f;
        new_w = (w * beta / f).ceil() * f;
    }
    Ok((new_h as usize, new_w as usize))
}

/// The picture in `bytes`, the right way up, as RGB.
fn decode(bytes: &[u8]) -> Result<RgbImage, Error> {
    // the format comes from the bytes, never from what a client says it is
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(broken)?;
    if !matches!(
        reader.format(),
        Some(ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP | ImageFormat::Gif)
    ) {
        return Err(Error("not a PNG, JPEG, WebP or GIF picture".into()));
    }
    let mut limits = Limits::no_limits();
    limits.max_image_width = Some(MAX_SIDE);
    limits.max_image_height = Some(MAX_SIDE);
    limits.max_alloc = Some(MAX_DECODE_BYTES);
    let mut reader = reader;
    reader.limits(limits);
    let mut decoder = reader.into_decoder().map_err(broken)?;
    let (width, height) = decoder.dimensions();
    if u64::from(width) * u64::from(height) > MAX_PIXELS || decoder.total_bytes() > MAX_DECODE_BYTES
    {
        return Err(too_large());
    }
    // a picture with broken EXIF data is shown as it is stored
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let mut image = DynamicImage::from_decoder(decoder).map_err(broken)?;
    image.apply_orientation(orientation);
    if !image.color().has_alpha() {
        return Ok(image.into_rgb8());
    }
    let rgba = image.into_rgba8();
    Ok(RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
        let [r, g, b, a] = rgba.get_pixel(x, y).0;
        // over white, rounded
        let over = |c: u8| {
            let (c, a) = (u32::from(c), u32::from(a));
            ((c * a + 255 * (255 - a) + 127) / 255) as u8
        };
        Rgb([over(r), over(g), over(b)])
    }))
}

fn too_large() -> Error {
    Error("the picture is too large".into())
}

/// The decoder's complaint, in words for the person who sent the picture.
fn broken(e: impl Into<image::ImageError>) -> Error {
    match e.into() {
        image::ImageError::Limits(_) => too_large(),
        _ => Error("the picture is damaged or incomplete".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::codecs::png::PngEncoder;
    use image::{GrayImage, ImageEncoder, Luma, LumaA, Rgba, RgbaImage};

    fn params() -> Params {
        Params {
            patch: 4,
            merge: 2,
            min_pixels: 64,
            max_pixels: 64 * 4096,
            mean: [0.5; 3],
            std: [0.5; 3],
        }
    }

    fn file(image: impl Into<DynamicImage>, format: ImageFormat) -> Vec<u8> {
        let mut out = Cursor::new(Vec::new());
        image.into().write_to(&mut out, format).unwrap();
        out.into_inner()
    }

    /// 16x8: red on the left half, blue on the right.
    fn two_halves() -> RgbImage {
        RgbImage::from_fn(16, 8, |x, _| {
            Rgb(if x < 8 { [255, 0, 0] } else { [0, 0, 255] })
        })
    }

    fn pixel(p: &Prepared, x: usize, y: usize) -> [u8; 3] {
        p.rgb[(y * p.width + x) * 3..][..3].try_into().unwrap()
    }

    fn message(bytes: &[u8]) -> String {
        prepare(bytes, &params()).unwrap_err().0
    }

    #[test]
    fn every_format_is_read() {
        for format in [ImageFormat::Png, ImageFormat::WebP, ImageFormat::Gif] {
            let p = prepare(&file(two_halves(), format), &params()).unwrap();
            assert_eq!((p.width, p.height), (16, 8), "{format:?}");
            assert_eq!(pixel(&p, 0, 0), [255, 0, 0], "{format:?}");
            assert_eq!(pixel(&p, 15, 7), [0, 0, 255], "{format:?}");
            assert_eq!(p.grid(&params()), (1, 2));
        }
        // JPEG is lossy
        let p = prepare(&file(two_halves(), ImageFormat::Jpeg), &params()).unwrap();
        assert!(pixel(&p, 0, 0)[0] > 240 && pixel(&p, 15, 7)[2] > 240);
    }

    #[test]
    fn the_exif_orientation_is_applied() {
        // a TIFF with one entry: orientation 6, "turn a quarter clockwise"
        let exif = [
            &b"II*\0"[..],
            &[8, 0, 0, 0, 1, 0],
            &[0x12, 0x01, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0],
            &[0, 0, 0, 0],
        ]
        .concat();
        let mut png = Vec::new();
        let mut encoder = PngEncoder::new(&mut png);
        encoder.set_exif_metadata(exif).unwrap();
        two_halves().write_with_encoder(encoder).unwrap();
        let p = prepare(&png, &params()).unwrap();
        // red was on the left and is now on top
        assert_eq!((p.width, p.height), (8, 16));
        assert_eq!(pixel(&p, 7, 0), [255, 0, 0]);
        assert_eq!(pixel(&p, 0, 15), [0, 0, 255]);
    }

    #[test]
    fn alpha_is_blended_on_white() {
        let image = RgbaImage::from_fn(8, 8, |x, _| {
            Rgba([0, 100, 200, if x < 4 { 0 } else { 128 }])
        });
        for format in [ImageFormat::Png, ImageFormat::WebP] {
            let p = prepare(&file(image.clone(), format), &params()).unwrap();
            assert_eq!(pixel(&p, 0, 0), [255, 255, 255]);
            // (c * 128 + 255 * 127) / 255
            assert_eq!(pixel(&p, 7, 0), [127, 177, 227]);
        }
    }

    #[test]
    fn gray_and_16_bit_pictures_become_rgb() {
        let gray = GrayImage::from_pixel(8, 8, Luma([77]));
        let p = prepare(&file(gray, ImageFormat::Png), &params()).unwrap();
        assert_eq!(pixel(&p, 3, 3), [77, 77, 77]);
        let deep = image::ImageBuffer::from_pixel(8, 8, Rgb([65535u16, 32896, 0]));
        let deep = DynamicImage::ImageRgb16(deep);
        let p = prepare(&file(deep, ImageFormat::Png), &params()).unwrap();
        assert_eq!(pixel(&p, 3, 3), [255, 128, 0]);
        let clear = image::ImageBuffer::from_pixel(8, 8, LumaA([0u8, 0]));
        let clear = DynamicImage::ImageLumaA8(clear);
        let p = prepare(&file(clear, ImageFormat::Png), &params()).unwrap();
        assert_eq!(pixel(&p, 3, 3), [255, 255, 255]);
    }

    #[test]
    fn a_gif_gives_its_first_frame() {
        let mut gif = Vec::new();
        {
            let mut encoder = image::codecs::gif::GifEncoder::new(&mut gif);
            for color in [[255, 0, 0, 255], [0, 255, 0, 255]] {
                let frame = image::Frame::new(RgbaImage::from_pixel(8, 8, Rgba(color)));
                encoder.encode_frame(frame).unwrap();
            }
        }
        let p = prepare(&gif, &params()).unwrap();
        assert_eq!(pixel(&p, 0, 0), [255, 0, 0]);
    }

    #[test]
    fn huge_pictures_are_refused_before_they_are_decoded() {
        // small files that unpack to more than we allow
        let wide = GrayImage::new(MAX_SIDE + 1, 1);
        assert_eq!(
            message(&file(wide, ImageFormat::Png)),
            "the picture is too large"
        );
        let many = GrayImage::new(12_000, 9_000);
        let many = file(many, ImageFormat::Png);
        assert!(many.len() < 2 << 20, "{} bytes", many.len());
        assert_eq!(message(&many), "the picture is too large");
    }

    #[test]
    fn what_is_not_a_picture_is_refused() {
        let not = "not a PNG, JPEG, WebP or GIF picture";
        assert_eq!(message(b""), not);
        assert_eq!(message(b"hello, I am a text file"), not);
        assert_eq!(message(b"BM\0\0\0\0\0\0\0\0\0\0"), not);
        // the right first bytes and then rubbish
        assert_eq!(
            message(b"\x89PNG\r\n\x1a\nrubbish rubbish rubbish"),
            "the picture is damaged or incomplete"
        );
    }

    #[test]
    fn a_truncated_file_is_refused() {
        let noise = RgbImage::from_fn(64, 64, |x, y| {
            let v = (x * 7919 + y * 104_729) % 251;
            Rgb([v as u8, (v * 3) as u8, (v * 7) as u8])
        });
        for format in [ImageFormat::Png, ImageFormat::WebP, ImageFormat::Gif] {
            let mut bytes = file(noise.clone(), format);
            bytes.truncate(bytes.len() / 2);
            assert_eq!(
                message(&bytes),
                "the picture is damaged or incomplete",
                "{format:?}"
            );
        }
    }

    #[test]
    fn a_very_thin_picture_is_refused() {
        let thin = GrayImage::new(201, 1);
        assert_eq!(
            message(&file(thin, ImageFormat::Png)),
            "the picture is too long and thin (over 200 to 1)"
        );
        assert!(prepare(&file(GrayImage::new(200, 1), ImageFormat::Png), &params()).is_ok());
    }

    #[test]
    fn the_id_names_the_pixels() {
        let png = prepare(&file(two_halves(), ImageFormat::Png), &params()).unwrap();
        let webp = prepare(&file(two_halves(), ImageFormat::WebP), &params()).unwrap();
        assert_eq!(png.id, webp.id);
        let mut other = two_halves();
        other.put_pixel(0, 0, Rgb([254, 0, 0]));
        let other = prepare(&file(other, ImageFormat::Png), &params()).unwrap();
        assert_ne!(png.id, other.id);
        // the same bytes in another shape
        let tall = RgbImage::from_pixel(8, 16, Rgb([9, 9, 9]));
        let wide = RgbImage::from_pixel(16, 8, Rgb([9, 9, 9]));
        let tall = prepare(&file(tall, ImageFormat::Png), &params()).unwrap();
        let wide = prepare(&file(wide, ImageFormat::Png), &params()).unwrap();
        assert_eq!(tall.rgb, wide.rgb);
        assert_ne!(tall.id, wide.id);
    }
}
