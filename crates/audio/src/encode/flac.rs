//! Streaming FLAC for mono 16-bit audio (RFC 9639), coded by `flacenc` a
//! frame at a time. The length and MD5 in the header are left "unknown", as
//! they can't be known when it is sent.

use super::{EncodeError, to_i16};
use flacenc::bitsink::ByteSink;
use flacenc::component::{BitRepr, Stream, StreamInfo};
use flacenc::config;
use flacenc::error::{Verified, Verify};
use flacenc::source::{Fill, FrameBuf};

/// Samples in every frame but the last: 80 ms at 24 kHz.
const BLOCK: usize = 1920;

pub(super) struct Flac {
    info: StreamInfo,
    config: Verified<config::Encoder>,
    frame: FrameBuf,
    started: bool,
    pending: Vec<i32>,
    number: usize,
}

fn error(e: impl std::fmt::Display) -> EncodeError {
    EncodeError(format!("FLAC: {e}"))
}

fn write(part: &impl BitRepr, out: &mut Vec<u8>) -> Result<(), EncodeError> {
    let mut sink = ByteSink::new();
    part.write(&mut sink).map_err(error)?;
    out.extend_from_slice(sink.as_slice());
    Ok(())
}

impl Flac {
    pub(super) fn new(rate: u32) -> Result<Self, EncodeError> {
        let mut info = StreamInfo::new(rate as usize, 1, 16)
            .map_err(|e| EncodeError(format!("FLAC at {rate} Hz: {e}")))?;
        // the last frame may be shorter, and is not counted
        info.set_block_sizes(BLOCK, BLOCK).map_err(error)?;
        info.set_frame_sizes(0, 0).map_err(error)?; // unknown
        Ok(Self {
            info,
            config: config::Encoder::default()
                .into_verified()
                .map_err(|(_, e)| error(e))?,
            frame: FrameBuf::with_size(1, BLOCK).map_err(error)?,
            started: false,
            pending: Vec::with_capacity(BLOCK),
            number: 0,
        })
    }

    /// The marker and STREAMINFO: a stream with no frames yet.
    fn header(&mut self, out: &mut Vec<u8>) -> Result<(), EncodeError> {
        if std::mem::replace(&mut self.started, true) {
            return Ok(());
        }
        write(&Stream::with_stream_info(self.info.clone()), out)
    }

    pub(super) fn push(&mut self, samples: &[f32], out: &mut Vec<u8>) -> Result<(), EncodeError> {
        self.header(out)?;
        for &sample in samples {
            self.pending.push(i32::from(to_i16(sample)));
            if self.pending.len() == BLOCK {
                self.block(out)?;
            }
        }
        Ok(())
    }

    pub(super) fn finish(mut self, out: &mut Vec<u8>) -> Result<(), EncodeError> {
        self.header(out)?;
        if !self.pending.is_empty() {
            self.block(out)?;
        }
        Ok(())
    }

    fn block(&mut self, out: &mut Vec<u8>) -> Result<(), EncodeError> {
        self.frame.fill_interleaved(&self.pending).map_err(error)?;
        let frame =
            flacenc::encode_fixed_size_frame(&self.config, &self.frame, self.number, &self.info)
                .map_err(error)?;
        // frame numbers have 31 bits
        self.number = (self.number + 1) & 0x7fff_ffff;
        self.pending.clear();
        write(&frame, out)
    }
}
