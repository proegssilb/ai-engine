//! Opus packets in Ogg pages (RFC 7845), written as they are made.

use super::{EncodeError, to_i16};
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
const FIRST_PAGE: u8 = 2;
const LAST_PAGE: u8 = 4;

pub(super) struct OggOpus {
    encoder: OpusEncoder,
    rate: u32,
    pre_skip: u64,
    pending: Vec<i16>,
    /// Samples taken so far.
    taken: u64,
    /// Audio packets made so far.
    packets: u64,
    pages: u32,
    started: bool,
    /// The lacing table and body of the page being filled.
    lacing: Vec<u8>,
    body: Vec<u8>,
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
            pages: 0,
            started: false,
            lacing: Vec::new(),
            body: Vec::new(),
            held: 0,
        })
    }

    fn frame(&self) -> usize {
        self.rate as usize / 50
    }

    fn headers(&mut self, out: &mut Vec<u8>) {
        if std::mem::replace(&mut self.started, true) {
            return;
        }
        let mut head = b"OpusHead\x01\x01".to_vec(); // version 1, mono
        head.extend((self.pre_skip as u16).to_le_bytes());
        head.extend(self.rate.to_le_bytes());
        head.extend([0, 0, 0]); // no gain, no channel mapping
        self.add(&head);
        self.page(out, FIRST_PAGE, 0);
        // a vendor name and no comments
        self.add(b"OpusTags\x03\0\0\0aie\0\0\0\0");
        self.page(out, 0, 0);
    }

    fn add(&mut self, packet: &[u8]) {
        self.lacing
            .extend(std::iter::repeat_n(255, packet.len() / 255));
        self.lacing.push((packet.len() % 255) as u8);
        self.body.extend_from_slice(packet);
        self.held += 1;
    }

    /// Write the packets held as one page ending at `position`.
    fn page(&mut self, out: &mut Vec<u8>, flags: u8, position: u64) {
        let start = out.len();
        out.extend(b"OggS\0");
        out.push(flags);
        out.extend(position.to_le_bytes());
        out.extend(SERIAL.to_le_bytes());
        out.extend(self.pages.to_le_bytes());
        out.extend([0; 4]); // the checksum, filled in below
        out.push(self.lacing.len() as u8);
        out.append(&mut self.lacing);
        out.append(&mut self.body);
        let crc = crc(&out[start..]);
        out[start + 22..start + 26].copy_from_slice(&crc.to_le_bytes());
        self.pages = self.pages.wrapping_add(1);
        self.held = 0;
    }

    /// Code one whole frame. A page that is full is written first, so that
    /// there is always a packet left for the last page.
    fn packet(&mut self, pcm: &[i16], out: &mut Vec<u8>) -> Result<(), EncodeError> {
        let options = EncodeOptions {
            bitrate: BITRATE,
            ..EncodeOptions::default()
        };
        let packet = self
            .encoder
            .encode(FrameSize::Ms20, pcm, MAX_PACKET, options)
            .map_err(|e| EncodeError(format!("Opus: {e}")))?;
        let bytes = packet.as_bytes();
        // a page's table has room for 255 entries
        if self.held == MAX_PACKETS_A_PAGE || self.lacing.len() + bytes.len() / 255 + 1 > 255 {
            self.page(out, 0, self.packets * PACKET_CLOCK);
        }
        self.add(bytes);
        self.packets += 1;
        Ok(())
    }

    pub(super) fn push(&mut self, samples: &[f32], out: &mut Vec<u8>) -> Result<(), EncodeError> {
        self.headers(out);
        self.taken += samples.len() as u64;
        let frame = self.frame();
        let mut pending = std::mem::take(&mut self.pending);
        pending.extend(samples.iter().map(|&s| to_i16(s)));
        let mut whole = pending.chunks_exact(frame);
        for pcm in &mut whole {
            self.packet(pcm, out)?;
        }
        let used = pending.len() - whole.remainder().len();
        pending.drain(..used);
        self.pending = pending;
        if self.held > 0 {
            self.page(out, 0, self.packets * PACKET_CLOCK);
        }
        Ok(())
    }

    pub(super) fn finish(mut self, out: &mut Vec<u8>) -> Result<(), EncodeError> {
        self.headers(out);
        // What a player keeps ends here; the pre-skip is at least one sample,
        // so at least one more packet is needed to reach it.
        let end = self.pre_skip + self.taken * u64::from(48_000 / self.rate);
        let mut pcm = std::mem::take(&mut self.pending);
        while self.packets * PACKET_CLOCK < end {
            pcm.resize(self.frame(), 0);
            self.packet(&pcm, out)?;
            pcm.clear();
        }
        self.page(out, LAST_PAGE, end);
        Ok(())
    }
}

fn crc(data: &[u8]) -> u32 {
    data.iter().fold(0, |crc, &byte| {
        (0..8).fold(crc ^ u32::from(byte) << 24, |c, _| {
            (c << 1) ^ if c & 0x8000_0000 != 0 { 0x04c1_1db7 } else { 0 }
        })
    })
}
