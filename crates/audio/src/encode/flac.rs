//! A small streaming FLAC writer for mono 16-bit audio (RFC 9639): the
//! fixed predictors with Rice-coded residuals, or the samples as they are
//! where that is smaller. The length and MD5 in the header are left
//! "unknown", as they can't be known when it is sent.

use super::{EncodeError, to_i16};

/// Samples in every frame but the last: 80 ms at 24 kHz.
const BLOCK: usize = 1920;
const MAX_ORDER: usize = 4;
const MAX_PARTITION_ORDER: u32 = 6;
/// The largest Rice parameter of the 4-bit method (15 is an escape).
const MAX_PARAMETER: u32 = 14;

pub(super) struct Flac {
    rate: u32,
    started: bool,
    pending: Vec<i16>,
    frame: u32,
}

impl Flac {
    pub(super) fn new(rate: u32) -> Result<Self, EncodeError> {
        if rate > 655_350 {
            return Err(EncodeError(format!("FLAC has no rate of {rate} Hz")));
        }
        Ok(Self {
            rate,
            started: false,
            pending: Vec::with_capacity(BLOCK),
            frame: 0,
        })
    }

    fn header(&mut self, out: &mut Vec<u8>) {
        if std::mem::replace(&mut self.started, true) {
            return;
        }
        out.extend(b"fLaC");
        out.extend([0x80, 0, 0, 34]); // the last metadata block: STREAMINFO
        out.extend((BLOCK as u16).to_be_bytes());
        out.extend((BLOCK as u16).to_be_bytes());
        out.extend([0; 6]); // frame sizes unknown
        // rate (20 bits), channels - 1 (3), bits - 1 (5), samples (36)
        let packed = u64::from(self.rate) << 44 | 15 << 36;
        out.extend(packed.to_be_bytes());
        out.extend([0; 16]); // MD5 unknown
    }

    pub(super) fn push(&mut self, samples: &[f32], out: &mut Vec<u8>) {
        self.header(out);
        for &sample in samples {
            self.pending.push(to_i16(sample));
            if self.pending.len() == BLOCK {
                self.block(out);
            }
        }
    }

    pub(super) fn finish(mut self, out: &mut Vec<u8>) {
        self.header(out);
        if !self.pending.is_empty() {
            self.block(out);
        }
    }

    fn block(&mut self, out: &mut Vec<u8>) {
        let start = out.len();
        // sync, fixed block size; size in 16 bits below, rate from STREAMINFO;
        // mono, 16 bits
        out.extend([0xff, 0xf8, 0x70, 0x08]);
        // the frame number, coded as UTF-8 codes a character
        coded_number(self.frame, out);
        self.frame = self.frame.wrapping_add(1) & 0x7fff_ffff;
        out.extend(((self.pending.len() - 1) as u16).to_be_bytes());
        out.push(crc8(&out[start..]));
        subframe(&self.pending, out);
        let crc = crc16(&out[start..]);
        out.extend(crc.to_be_bytes());
        self.pending.clear();
    }
}

fn coded_number(n: u32, out: &mut Vec<u8>) {
    if n < 0x80 {
        out.push(n as u8);
        return;
    }
    // continuation bytes of 6 bits, after a lead byte counting them
    let bits = 32 - n.leading_zeros();
    let more = (bits - 2) / 5;
    let lead = (0xff00u32 >> (more + 1)) as u8;
    out.push(lead | (n >> (6 * more)) as u8);
    for i in (0..more).rev() {
        out.push(0x80 | ((n >> (6 * i)) & 0x3f) as u8);
    }
}

struct Bits<'a> {
    out: &'a mut Vec<u8>,
    held: u64,
    count: u32,
}

impl Bits<'_> {
    /// Append the low `n` (at most 32) bits of `value`.
    fn put(&mut self, value: u32, n: u32) {
        let mask = (1u64 << n) - 1;
        self.held = self.held << n | (u64::from(value) & mask);
        self.count += n;
        while self.count >= 8 {
            self.count -= 8;
            self.out.push((self.held >> self.count) as u8);
        }
    }

    fn pad(mut self) {
        if self.count > 0 {
            self.put(0, 8 - self.count);
        }
    }
}

/// A residual as the unsigned number that is coded.
fn zigzag(r: i32) -> u32 {
    ((r << 1) ^ (r >> 31)) as u32
}

/// The best Rice parameter for one partition, and the bits it takes.
fn parameter(values: &[u32]) -> (u32, u64) {
    (0..=MAX_PARAMETER)
        .map(|k| {
            let quotients: u64 = values.iter().map(|&v| u64::from(v >> k)).sum();
            (k, quotients + values.len() as u64 * u64::from(k + 1))
        })
        .min_by_key(|&(_, bits)| bits)
        .unwrap_or((0, 0))
}

fn subframe(samples: &[i16], out: &mut Vec<u8>) {
    let n = samples.len();
    if samples.iter().all(|&s| s == samples[0]) {
        out.push(0); // constant
        out.extend(samples[0].to_be_bytes());
        return;
    }
    // the residuals of each fixed predictor are the differences of the last
    let mut residual: Vec<i32> = samples.iter().map(|&s| i32::from(s)).collect();
    let mut best: Option<(u64, usize, Vec<u32>)> = None;
    for order in 0..=MAX_ORDER.min(n - 1) {
        if order > 0 {
            for i in (order..n).rev() {
                residual[i] -= residual[i - 1];
            }
        }
        let coded: Vec<u32> = residual[order..].iter().map(|&r| zigzag(r)).collect();
        let cost = coded.iter().map(|&v| u64::from(v)).sum::<u64>();
        if best.as_ref().is_none_or(|b| cost < b.0) {
            best = Some((cost, order, coded));
        }
    }
    let (_, order, coded) = best.expect("order 0 is always tried");

    let mut choice: Option<(u64, u32, Vec<u32>)> = None;
    for partition_order in 0..=MAX_PARTITION_ORDER {
        let size = n >> partition_order;
        if !n.is_multiple_of(1 << partition_order) || size <= order {
            break;
        }
        let mut bits = 0;
        let mut parameters = Vec::with_capacity(1 << partition_order);
        let mut at = 0;
        for partition in 0..1 << partition_order {
            let len = if partition == 0 { size - order } else { size };
            let (k, cost) = parameter(&coded[at..at + len]);
            bits += cost + 4;
            parameters.push(k);
            at += len;
        }
        if choice.as_ref().is_none_or(|c| bits < c.0) {
            choice = Some((bits, partition_order, parameters));
        }
    }

    match choice {
        Some((bits, partition_order, parameters))
            if bits + 6 + 16 * (order as u64) < 16 * n as u64 =>
        {
            out.push((8 + order as u8) << 1); // fixed predictor
            let mut writer = Bits {
                out,
                held: 0,
                count: 0,
            };
            for &s in &samples[..order] {
                writer.put(s as u32, 16);
            }
            writer.put(0, 2); // Rice with 4-bit parameters
            writer.put(partition_order, 4);
            let size = n >> partition_order;
            let mut at = 0;
            for (partition, &k) in parameters.iter().enumerate() {
                writer.put(k, 4);
                let len = if partition == 0 { size - order } else { size };
                for &v in &coded[at..at + len] {
                    let mut zeros = v >> k;
                    while zeros >= 32 {
                        writer.put(0, 32);
                        zeros -= 32;
                    }
                    writer.put(0, zeros);
                    writer.put(1, 1);
                    writer.put(v, k);
                }
                at += len;
            }
            writer.pad();
        }
        _ => {
            out.push(1 << 1); // verbatim
            out.extend(samples.iter().flat_map(|s| s.to_be_bytes()));
        }
    }
}

fn crc8(data: &[u8]) -> u8 {
    data.iter().fold(0, |crc, &byte| {
        (0..8).fold(crc ^ byte, |c, _| {
            (c << 1) ^ if c & 0x80 != 0 { 0x07 } else { 0 }
        })
    })
}

fn crc16(data: &[u8]) -> u16 {
    data.iter().fold(0, |crc, &byte| {
        (0..8).fold(crc ^ u16::from(byte) << 8, |c, _| {
            (c << 1) ^ if c & 0x8000 != 0 { 0x8005 } else { 0 }
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_numbers_are_coded_as_utf8() {
        for n in [0, 0x7f, 0x80, 0x7ff, 0x800, 0xffff, 0x1_0000, 0x10_ffff] {
            let mut out = Vec::new();
            coded_number(n, &mut out);
            if let Some(c) = char::from_u32(n) {
                assert_eq!(out, c.to_string().as_bytes(), "{n:#x}");
            }
        }
    }
}
