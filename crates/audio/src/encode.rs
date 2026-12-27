//! Speech on its way out: mono samples in -1 to 1 as WAV, raw PCM, FLAC,
//! MP3 or Ogg Opus, a piece at a time.
//!
//! Every [`Encoder`] takes samples as they are made and gives out the bytes
//! that are already final, so that they can be sent before the rest exists.
//! Samples outside -1 to 1 are clipped, and NaN is silence.

mod flac;
mod ogg_opus;

/// What [`Encoder`] can write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// 16-bit WAV. The header of a stream can't know its length, and says
    /// the largest it can.
    Wav,
    /// Bare 16-bit little-endian samples.
    Pcm,
    Flac,
    /// Constant bit rate, 64 kb/s.
    Mp3,
    /// Opus in an Ogg file, 32 kb/s.
    Opus,
}

/// Why audio could not be encoded.
#[derive(Clone, Debug, PartialEq)]
pub struct EncodeError(String);

impl std::fmt::Display for EncodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for EncodeError {}

const MP3_KBPS: u32 = 64;

/// A 44-byte header for mono 16-bit WAV holding `len` samples, or a stream
/// of unknown length. A length too large for WAV reads as unknown.
//
// Written here because `hound` needs an output it can seek back in to fill
// in the length, and this one is sent as it is made.
pub fn wav_header(rate: u32, len: Option<u32>) -> [u8; 44] {
    let data = len
        .and_then(|n| n.checked_mul(2))
        .filter(|&n| n <= u32::MAX - 36);
    let (riff, data) = data.map_or((u32::MAX, u32::MAX), |n| (n + 36, n));
    let mut header = [0; 44];
    let fields: [&[u8]; 13] = [
        b"RIFF",
        &riff.to_le_bytes(),
        b"WAVE",
        b"fmt ",
        &16u32.to_le_bytes(),
        &1u16.to_le_bytes(), // PCM
        &1u16.to_le_bytes(), // mono
        &rate.to_le_bytes(),
        &rate.saturating_mul(2).to_le_bytes(),
        &2u16.to_le_bytes(), // bytes a sample
        &16u16.to_le_bytes(),
        b"data",
        &data.to_le_bytes(),
    ];
    let mut at = 0;
    for field in fields {
        header[at..at + field.len()].copy_from_slice(field);
        at += field.len();
    }
    header
}

/// One sample as 16 bits. The cast saturates, and takes NaN to 0.
fn to_i16(sample: f32) -> i16 {
    (sample * 32768.0).round() as i16
}

/// Append `samples` as 16-bit little-endian PCM.
pub fn pcm16(samples: &[f32], out: &mut Vec<u8>) {
    out.extend(samples.iter().flat_map(|&s| to_i16(s).to_le_bytes()));
}

enum Inner {
    Wav { header: Option<[u8; 44]> },
    Pcm,
    Flac(Box<flac::Flac>),
    Mp3(Box<chelys_mp3::Encoder>),
    Opus(Box<ogg_opus::OggOpus>),
}

/// A stream being encoded.
pub struct Encoder(Inner);

impl Encoder {
    /// Start a mono stream of `rate` samples a second. MP3 takes the rates
    /// of MPEG (8 to 48 kHz), Opus 8, 12, 16, 24 and 48 kHz, FLAC up to
    /// 96 kHz.
    pub fn new(format: Format, rate: u32) -> Result<Self, EncodeError> {
        if rate == 0 {
            return Err(EncodeError("a sample rate of 0".into()));
        }
        Ok(Self(match format {
            Format::Wav => Inner::Wav {
                header: Some(wav_header(rate, None)),
            },
            Format::Pcm => Inner::Pcm,
            Format::Flac => Inner::Flac(Box::new(flac::Flac::new(rate)?)),
            Format::Mp3 => {
                use chelys_mp3::{ChannelMode, Config, Rate};
                let config =
                    Config::new(rate, ChannelMode::Mono, Rate::Constant { kbps: MP3_KBPS });
                let encoder = chelys_mp3::Encoder::new(config)
                    .map_err(|e| EncodeError(format!("MP3 at {rate} Hz: {e}")))?;
                Inner::Mp3(Box::new(encoder))
            }
            Format::Opus => Inner::Opus(Box::new(ogg_opus::OggOpus::new(rate)?)),
        }))
    }

    /// Take more samples, and append to `out` whatever is now ready. That
    /// may be nothing: the compressed formats work in blocks.
    pub fn push(&mut self, samples: &[f32], out: &mut Vec<u8>) -> Result<(), EncodeError> {
        match &mut self.0 {
            Inner::Wav { header } => {
                out.extend(header.take().into_iter().flatten());
                pcm16(samples, out);
            }
            Inner::Pcm => pcm16(samples, out),
            Inner::Flac(flac) => flac.push(samples, out)?,
            Inner::Mp3(mp3) => {
                let mut clean = [0.0f32; 1152];
                for chunk in samples.chunks(clean.len()) {
                    for (to, &from) in clean.iter_mut().zip(chunk) {
                        *to = if from.is_nan() {
                            0.0
                        } else {
                            from.clamp(-1.0, 1.0)
                        };
                    }
                    mp3.encode_interleaved(&clean[..chunk.len()], out)
                        .map_err(|e| EncodeError(format!("MP3: {e}")))?;
                }
            }
            Inner::Opus(opus) => opus.push(samples, out)?,
        }
        Ok(())
    }

    /// End the stream, appending the rest of it to `out`.
    pub fn finish(self, out: &mut Vec<u8>) -> Result<(), EncodeError> {
        match self.0 {
            Inner::Wav { header } => out.extend(header.into_iter().flatten()),
            Inner::Pcm => {}
            Inner::Flac(flac) => flac.finish(out)?,
            Inner::Mp3(mp3) => {
                mp3.finish(out);
            }
            Inner::Opus(opus) => opus.finish(out)?,
        }
        Ok(())
    }
}
