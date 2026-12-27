//! Recordings as a speech model wants them: decoded, mixed to mono and
//! resampled.
//!
//! The bytes come from the network. What they are is told from the bytes
//! themselves, what they claim about their own length is never trusted, and
//! decoding stops as soon as the audio runs past the caller's limit.

#![forbid(unsafe_code)]

mod encode;
mod resample;
mod vorbis;

pub use encode::{EncodeError, Encoder, Format, pcm16, wav_header};
pub use resample::Resampler;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::panic::{AssertUnwindSafe, catch_unwind};
use symphonia::core::codecs::CodecParameters;
use symphonia::core::codecs::audio::well_known::{CODEC_ID_MP3, CODEC_ID_OPUS, CODEC_ID_VORBIS};
use symphonia::core::codecs::audio::{AudioDecoder, AudioDecoderOptions};
use symphonia::core::codecs::registry::CodecRegistry;
use symphonia::core::errors::Error;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, FormatReader};
use symphonia::core::io::{MediaSource, MediaSourceStream};
use symphonia::core::meta::MetadataOptions;
use symphonia_opus::OpusDecoder;

/// The recordings [`decode`] takes, for messages to the person who sent one.
pub const FORMATS: &str =
    "WAV, MP3, M4A/MP4 (AAC), Ogg (Vorbis or Opus), FLAC and WebM/MKV (Opus or Vorbis)";

/// The sample rates a recording may have. Real ones run from 8 to 192 kHz.
const SOURCE_RATES: std::ops::RangeInclusive<u32> = 1_000..=384_000;
/// The sample rates that can be asked for.
const TARGET_RATES: std::ops::RangeInclusive<u32> = 4_000..=192_000;
/// The most channels a recording may have (7.1).
const MAX_CHANNELS: usize = 8;
/// The most times a file may change its set of tracks (chained Ogg).
const MAX_RESETS: usize = 256;
/// Opus always decodes at this rate.
const OPUS_RATE: u32 = 48_000;

/// How a WebM or MKV file starts.
const EBML: &[u8] = &[0x1a, 0x45, 0xdf, 0xa3];

/// Why a recording can't be used.
#[derive(Clone, Debug, PartialEq)]
pub enum AudioError {
    /// Not a kind of audio this can read.
    Unsupported(String),
    /// A kind of audio this can read, but broken.
    Malformed(String),
    /// Longer than the caller allows.
    TooLong { limit_seconds: f64 },
    /// No audio in it.
    Empty,
}

impl std::fmt::Display for AudioError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported(what) => write!(f, "unsupported audio: {what}"),
            Self::Malformed(what) => write!(f, "broken audio file: {what}"),
            Self::TooLong { limit_seconds } => {
                write!(f, "the recording is longer than {limit_seconds} seconds")
            }
            Self::Empty => f.write_str("the recording has no audio in it"),
        }
    }
}

impl std::error::Error for AudioError {}

/// Decode `bytes` (one of [`FORMATS`]) to mono samples in -1 to 1, at
/// `target_rate` samples a second. Recordings over `max_seconds` are refused.
///
/// A damaged or cut-off file gives the audio that can still be read.
pub fn decode(bytes: Vec<u8>, target_rate: u32, max_seconds: f64) -> Result<Vec<f32>, AudioError> {
    if !TARGET_RATES.contains(&target_rate) {
        return Err(AudioError::Unsupported(format!(
            "cannot resample to {target_rate} Hz"
        )));
    }
    if bytes.is_empty() {
        return Err(AudioError::Empty);
    }
    if !looks_like_audio(&bytes) {
        return Err(AudioError::Unsupported(format!(
            "not a recording in a known format; send {FORMATS}"
        )));
    }
    // A decoder that panics on hostile input must not take the caller with it.
    catch_unwind(AssertUnwindSafe(|| run(bytes, target_rate, max_seconds)))
        .unwrap_or_else(|_| Err(AudioError::Malformed("the decoder gave up on it".into())))
}

/// Whether the file starts like one of the formats. Without this the format
/// probe would search any file for something that looks like an MP3 frame.
fn looks_like_audio(bytes: &[u8]) -> bool {
    // some MP3 writers pad the start with zeros
    let start = bytes.iter().take(4096).position(|&b| b != 0).unwrap_or(0);
    let mpeg = matches!(bytes[start..], [0xff, b, ..] if b & 0xe0 == 0xe0);
    let at = |offset: usize, magic: &[u8]| bytes.get(offset..offset + magic.len()) == Some(magic);
    mpeg || (at(0, b"RIFF") && at(8, b"WAVE"))
        || at(0, b"OggS")
        || at(0, b"fLaC")
        || at(0, b"ID3")
        || at(4, b"ftyp")
        || at(0, EBML)
}

/// The bytes of the file. No length is stated, and WebM/MKV is read straight
/// through: otherwise symphonia refuses a cut-off file (its index is at the
/// end) instead of reading what is there.
struct Source {
    bytes: Cursor<Vec<u8>>,
    seekable: bool,
}

impl Read for Source {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.bytes.read(buf)
    }
}

impl Seek for Source {
    fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
        self.bytes.seek(to)
    }
}

impl MediaSource for Source {
    fn is_seekable(&self) -> bool {
        self.seekable
    }

    fn byte_len(&self) -> Option<u64> {
        None
    }
}

/// One track being decoded.
struct Track {
    id: u32,
    decoder: Box<dyn AudioDecoder>,
    /// Whether the decoder itself drops encoder delay and padding.
    trims_itself: bool,
    /// Opus samples still to drop from the start.
    pre_skip: usize,
}

fn open_track(format: &dyn FormatReader, codecs: &CodecRegistry) -> Result<Track, AudioError> {
    let mut refused = None;
    for track in format.tracks() {
        let Some(CodecParameters::Audio(params)) = &track.codec_params else {
            continue;
        };
        let mut params = params.clone();
        if params
            .channels
            .as_ref()
            .is_some_and(|c| c.count() > MAX_CHANNELS)
        {
            return Err(too_many_channels());
        }
        let mut pre_skip = 0;
        if params.codec == CODEC_ID_OPUS {
            params.sample_rate = Some(OPUS_RATE);
            if let Some([low, high]) = params.extra_data.as_deref().and_then(|d| d.get(10..12)) {
                let raw = [*low, *high];
                // symphonia copies MP4's big-endian field as it is
                pre_skip = usize::from(if format.format_info().short_name == "isomp4" {
                    u16::from_be_bytes(raw)
                } else {
                    u16::from_le_bytes(raw)
                });
            }
        }
        if params
            .sample_rate
            .is_some_and(|r| !SOURCE_RATES.contains(&r))
        {
            return Err(bad_rate());
        }
        if params.codec == CODEC_ID_VORBIS
            && !params
                .extra_data
                .as_deref()
                .is_none_or(vorbis::setup_is_sane)
        {
            return Err(AudioError::Malformed(
                "its Vorbis headers ask for too much memory".into(),
            ));
        }
        match codecs.make_audio_decoder(&params, &AudioDecoderOptions::default()) {
            Ok(decoder) => {
                return Ok(Track {
                    id: track.id,
                    decoder,
                    trims_itself: params.codec == CODEC_ID_MP3 || params.codec == CODEC_ID_VORBIS,
                    pre_skip,
                });
            }
            Err(error) => refused = Some(error),
        }
    }
    Err(match refused {
        Some(Error::Unsupported(what)) => AudioError::Unsupported(what.into()),
        Some(error) => AudioError::Malformed(error.to_string()),
        None => AudioError::Unsupported("the file has no audio track that can be read".into()),
    })
}

fn too_many_channels() -> AudioError {
    AudioError::Unsupported(format!("more than {MAX_CHANNELS} channels"))
}

fn bad_rate() -> AudioError {
    AudioError::Unsupported("its sample rate is outside 1 to 384 kHz".into())
}

/// The audio gathered so far.
struct Output {
    target_rate: u32,
    max_seconds: f64,
    samples: Vec<f32>,
    /// The rate of the audio now coming in, and its resampler.
    current: Option<(u32, Resampler)>,
    /// Frames taken at the current rate.
    frames: u64,
    /// Seconds taken at earlier rates.
    earlier: f64,
}

impl Output {
    fn push(&mut self, rate: u32, mono: &[f32]) -> Result<(), AudioError> {
        if self.current.as_ref().is_none_or(|(r, _)| *r != rate) {
            if !SOURCE_RATES.contains(&rate) {
                return Err(bad_rate());
            }
            self.finish();
            self.current = Some((rate, Resampler::new(rate, self.target_rate)));
        }
        self.frames += mono.len() as u64;
        let seconds = self.earlier + self.frames as f64 / f64::from(rate);
        // written so that a limit that is not a number refuses everything
        let within = seconds <= self.max_seconds;
        if !within {
            return Err(AudioError::TooLong {
                limit_seconds: self.max_seconds,
            });
        }
        if let Some((_, resampler)) = &mut self.current {
            resampler.push(mono, &mut self.samples);
        }
        Ok(())
    }

    fn finish(&mut self) {
        if let Some((rate, resampler)) = self.current.take() {
            resampler.finish(&mut self.samples);
            self.earlier += self.frames as f64 / f64::from(rate);
            self.frames = 0;
        }
    }
}

fn run(bytes: Vec<u8>, target_rate: u32, max_seconds: f64) -> Result<Vec<f32>, AudioError> {
    // Each packet is stored in the file, so a file that hands out more packets
    // or packet bytes than this is making them up.
    let max_packets = bytes.len() + 1024;
    let max_packet_bytes = bytes.len().saturating_mul(2).saturating_add(1 << 20);

    let source = Source {
        seekable: !bytes.starts_with(EBML),
        bytes: Cursor::new(bytes),
    };
    let source = MediaSourceStream::new(Box::new(source), Default::default());
    let mut format = symphonia::default::get_probe()
        .probe(
            &Hint::new(),
            source,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|error| match error {
            Error::Unsupported(what) => AudioError::Unsupported(what.into()),
            error => AudioError::Malformed(error.to_string()),
        })?;

    let mut codecs = CodecRegistry::new();
    symphonia::default::register_enabled_codecs(&mut codecs);
    codecs.register_audio_decoder::<OpusDecoder>();

    let mut track = open_track(format.as_ref(), &codecs)?;
    let mut output = Output {
        target_rate,
        max_seconds,
        samples: Vec::new(),
        current: None,
        frames: 0,
        earlier: 0.0,
    };
    let mut interleaved: Vec<f32> = Vec::new();
    let mut mono: Vec<f32> = Vec::new();
    let (mut packets, mut packet_bytes, mut resets) = (0usize, 0usize, 0usize);
    let mut broken = None;
    // why a later link of a chained file was not taken
    let mut refused = None;

    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            Err(Error::ResetRequired) if resets < MAX_RESETS => {
                resets += 1;
                match open_track(format.as_ref(), &codecs) {
                    Ok(next) => track = next,
                    // keep what was read, as for a broken file
                    Err(error) => {
                        refused = Some(error);
                        break;
                    }
                }
                continue;
            }
            // the file is cut off or broken from here on: keep what was read
            Err(error) => {
                broken = Some(error);
                break;
            }
        };
        packets += 1;
        packet_bytes = packet_bytes.saturating_add(packet.data.len());
        if packets > max_packets || packet_bytes > max_packet_bytes {
            return Err(AudioError::Malformed(
                "it lists more audio than it holds".into(),
            ));
        }
        if packet.track_id != track.id {
            continue;
        }
        let buffer = match track.decoder.decode(&packet) {
            Ok(buffer) => buffer,
            // one bad packet is skipped, as players do
            Err(error @ (Error::DecodeError(_) | Error::IoError(_))) => {
                broken = Some(error);
                continue;
            }
            Err(error) => {
                broken = Some(error);
                break;
            }
        };
        let rate = buffer.spec().rate();
        let channels = buffer.spec().channels().count();
        if channels == 0 || channels > MAX_CHANNELS {
            return Err(too_many_channels());
        }
        let frames = buffer.frames();
        let (mut front, mut back) = (0, 0);
        if !track.trims_itself {
            let ticks = |d: u64| usize::try_from(d).unwrap_or(usize::MAX);
            front = ticks(packet.trim_start.get());
            back = ticks(packet.trim_end.get());
            let skip = track.pre_skip.min(frames);
            front = front.max(skip);
            track.pre_skip -= skip;
        }
        let end = frames.saturating_sub(back);
        if front >= end {
            continue;
        }
        buffer.copy_to_vec_interleaved(&mut interleaved);
        let kept = interleaved
            .get(front * channels..end * channels)
            .unwrap_or_default();
        mono.clear();
        mono.extend(
            kept.chunks_exact(channels)
                .map(|frame| frame.iter().map(|&s| clean(s)).sum::<f32>() / channels as f32),
        );
        output.push(rate, &mono)?;
    }
    output.finish();

    if !output.samples.is_empty() {
        return Ok(output.samples);
    }
    Err(match (refused, broken) {
        (Some(error), _) => error,
        (None, Some(error)) => AudioError::Malformed(error.to_string()),
        (None, None) => AudioError::Empty,
    })
}

/// A sample in -1 to 1. Float files can hold anything.
fn clean(sample: f32) -> f32 {
    if sample.is_nan() {
        0.0
    } else {
        sample.clamp(-1.0, 1.0)
    }
}
