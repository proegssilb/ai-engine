//! Opus packets in Ogg pages (RFC 7845), written as they are made. The
//! pages are the `ogg` crate's.

use super::{EncodeError, to_i16};
use ogg::writing::{PacketWriteEndInfo, PacketWriter};
use opura::celt::FrameSize;
use opura::celt::input::InputRate;
use opura::encoder::{EncodeOptions, OpusEncoder};

const BITRATE: u32 = 32_000;
/// The largest packet one frame can make.
const MAX_PACKET: usize = 1275;
/// A 20 ms packet on Opus's 48 kHz clock.
const PACKET_CLOCK: u64 = 960;
/// Pages a second at least, however much is pushed at once.
const MAX_PACKETS_A_PAGE: usize = 50;
/// The stream's serial number: there is only ever one stream in the file.
const SERIAL: u32 = 0x6169_6531;

pub(super) struct OggOpus {
    encoder: OpusEncoder,
    rate: u32,
    pre_skip: u64,
    pending: Vec<i16>,
    /// Samples taken so far.
    taken: u64,
    /// Audio packets made so far.
    packets: u64,
    started: bool,
    writer: PacketWriter<'static, Vec<u8>>,
    /// Audio packets in the page being filled.
    held: usize,
}

impl OggOpus {
    pub(super) fn new(rate: u32) -> Result<Self, EncodeError> {
        let input = match rate {
            8_000 => InputRate::Khz8,
            12_000 => InputRate::Khz12,
            16_000 => InputRate::Khz16,
            24_000 => InputRate::Khz24,
            48_000 => InputRate::Khz48,
            _ => return Err(EncodeError(format!("Opus has no rate of {rate} Hz"))),
        };
        let encoder = OpusEncoder::new(input, 1).map_err(|e| EncodeError(format!("Opus: {e}")))?;
        let pre_skip = u64::from(encoder.lookahead_48k());
        Ok(Self {
            encoder,
            rate,
            pre_skip,
            pending: Vec::new(),
            taken: 0,
            packets: 0,
            started: false,
            writer: PacketWriter::new(Vec::new()),
            held: 0,
        })
    }

    fn frame(&self) -> usize {
        self.rate as usize / 50
    }

    fn headers(&mut self) -> Result<(), EncodeError> {
        if std::mem::replace(&mut self.started, true) {
            return Ok(());
        }
        // each header ends its page, as RFC 7845 asks
        let mut head = b"OpusHead\x01\x01".to_vec(); // version 1, mono
        head.extend((self.pre_skip as u16).to_le_bytes());
        head.extend(self.rate.to_le_bytes());
        head.extend([0, 0, 0]); // no gain, no channel mapping
        self.write(head, PacketWriteEndInfo::EndPage, 0)?;
        // a vendor name and no comments
        let tags = b"OpusTags\x03\0\0\0aie\0\0\0\0".to_vec();
        self.write(tags, PacketWriteEndInfo::EndPage, 0)
    }

    /// Add a packet; its page is written when `end` says so or it is full.
    fn write(
        &mut self,
        packet: Vec<u8>,
        end: PacketWriteEndInfo,
        position: u64,
    ) -> Result<(), EncodeError> {
        self.writer
            .write_packet(packet, SERIAL, end, position)
            .map_err(|e| EncodeError(format!("Ogg: {e}")))
    }

    /// Code one whole frame.
    fn packet(&mut self, pcm: &[i16]) -> Result<Vec<u8>, EncodeError> {
        let options = EncodeOptions {
            bitrate: BITRATE,
            ..EncodeOptions::default()
        };
        let packet = self
            .encoder
            .encode(FrameSize::Ms20, pcm, MAX_PACKET, options)
            .map_err(|e| EncodeError(format!("Opus: {e}")))?;
        self.packets += 1;
        Ok(packet.as_bytes().to_vec())
    }

    pub(super) fn push(&mut self, samples: &[f32], out: &mut Vec<u8>) -> Result<(), EncodeError> {
        self.headers()?;
        self.taken += samples.len() as u64;
        let frame = self.frame();
        let mut pending = std::mem::take(&mut self.pending);
        pending.extend(samples.iter().map(|&s| to_i16(s)));
        let mut whole = pending.chunks_exact(frame).peekable();
        while let Some(pcm) = whole.next() {
            let packet = self.packet(pcm)?;
            self.held += 1;
            // end the page with the push, so that its audio can be sent
            let end = if whole.peek().is_none() || self.held == MAX_PACKETS_A_PAGE {
                self.held = 0;
                PacketWriteEndInfo::EndPage
            } else {
                PacketWriteEndInfo::NormalPacket
            };
            self.write(packet, end, self.packets * PACKET_CLOCK)?;
        }
        let used = pending.len() - pending.len() % frame;
        pending.drain(..used);
        self.pending = pending;
        out.append(self.writer.inner_mut());
        Ok(())
    }

    pub(super) fn finish(mut self, out: &mut Vec<u8>) -> Result<(), EncodeError> {
        self.headers()?;
        // What a player keeps ends here; the pre-skip is at least one sample,
        // so at least one more packet is needed to reach it, and that one
        // ends the stream.
        let end = self.pre_skip + self.taken * u64::from(48_000 / self.rate);
        let mut pcm = std::mem::take(&mut self.pending);
        while self.packets * PACKET_CLOCK < end {
            pcm.resize(self.frame(), 0);
            let packet = self.packet(&pcm)?;
            let position = self.packets * PACKET_CLOCK;
            if position < end {
                self.write(packet, PacketWriteEndInfo::NormalPacket, position)?;
            } else {
                self.write(packet, PacketWriteEndInfo::EndStream, end)?;
            }
            pcm.clear();
        }
        out.append(self.writer.inner_mut());
        Ok(())
    }
}
