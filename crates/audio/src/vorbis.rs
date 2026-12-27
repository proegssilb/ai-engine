//! A look at Vorbis headers before the decoder does.
//!
//! symphonia bounds each codebook, but not all of them together: a few
//! kilobytes can describe 256 codebooks of 16 MB each. This adds them up.

/// The most entries all codebooks may have, and the most numbers their lookup
/// tables may hold. Encoders use a small fraction of either.
const MAX_ENTRIES: u64 = 1 << 20;
const MAX_VALUES: u64 = 1 << 22;

/// Whether the codebooks in `headers` are of a sensible total size. Headers
/// that can't be read are left for the decoder to refuse.
pub(crate) fn setup_is_sane(headers: &[u8]) -> bool {
    const SETUP: &[u8] = b"\x05vorbis";
    // Where the setup header starts depends on the container's packing, so
    // every place it could is checked.
    let mut starts = headers
        .windows(SETUP.len())
        .enumerate()
        .filter(|(_, w)| *w == SETUP)
        .map(|(i, _)| i + SETUP.len());
    starts
        .by_ref()
        .take(4)
        .all(|at| codebooks(&mut Bits(&headers[at..], 0)) != Some(false))
        && starts.next().is_none()
}

/// The bits of a header, lowest first.
struct Bits<'a>(&'a [u8], usize);

impl Bits<'_> {
    fn read(&mut self, count: u32) -> Option<u64> {
        let mut value = 0;
        for i in 0..count {
            let byte = self.0.get(self.1 / 8)?;
            value |= u64::from((byte >> (self.1 % 8)) & 1) << i;
            self.1 += 1;
        }
        Some(value)
    }

    fn skip(&mut self, count: u64) -> Option<()> {
        self.1 = self.1.checked_add(usize::try_from(count).ok()?)?;
        (self.1 <= self.0.len() * 8).then_some(())
    }
}

/// `Some(false)` if the codebooks are too big, `None` if they end early.
fn codebooks(bits: &mut Bits<'_>) -> Option<bool> {
    let (mut entries_in_all, mut values_in_all) = (0u64, 0u64);
    for _ in 0..=bits.read(8)? {
        if bits.read(24)? != 0x564342 {
            return None;
        }
        let dimensions = bits.read(16)?;
        let entries = bits.read(24)?;
        entries_in_all += entries;
        if entries_in_all > MAX_ENTRIES {
            return Some(false);
        }
        if bits.read(1)? == 0 {
            let sparse = bits.read(1)? == 1;
            for _ in 0..entries {
                if !sparse || bits.read(1)? == 1 {
                    bits.skip(5)?;
                }
            }
        } else {
            bits.skip(5)?;
            let mut done = 0;
            while done < entries {
                done += bits.read(u64::BITS - (entries - done).leading_zeros())?;
            }
        }
        let lookup = bits.read(4)?;
        if lookup == 0 {
            continue;
        }
        if lookup > 2 || dimensions == 0 {
            return None;
        }
        values_in_all += entries * dimensions;
        if values_in_all > MAX_VALUES {
            return Some(false);
        }
        bits.skip(64)?;
        let value_bits = bits.read(4)? + 1;
        bits.skip(1)?;
        let values = if lookup == 2 {
            entries * dimensions
        } else {
            // the largest n with n to the power of `dimensions` <= entries
            let fits = |n: u64| {
                u32::try_from(dimensions)
                    .ok()
                    .and_then(|d| n.checked_pow(d))
                    .is_some_and(|p| p <= entries)
            };
            let mut n = (entries as f64).powf(1.0 / dimensions as f64) as u64;
            while n > 0 && !fits(n) {
                n -= 1;
            }
            while fits(n + 1) && n < entries {
                n += 1;
            }
            n
        };
        bits.skip(values * value_bits)?;
    }
    Some(true)
}

#[cfg(test)]
mod tests {
    use super::setup_is_sane;

    /// A setup header of `count` codebooks that each take a few bytes to
    /// describe: 2^16 entries of one length, with 32 numbers each.
    fn setup(count: usize) -> Vec<u8> {
        let mut bits = Vec::new();
        let mut put = |value: u64, n: u32| (0..n).for_each(|i| bits.push((value >> i) & 1 == 1));
        put(count as u64 - 1, 8);
        for _ in 0..count {
            put(0x564342, 24);
            put(32, 16);
            put(1 << 16, 24);
            put(1, 1); // ordered
            put(15, 5); // all 16 bits long
            put(1 << 16, 17);
            put(1, 4); // lookup type 1, one value of one bit
            put(0, 64);
            put(0, 4);
            put(0, 1);
            put(0, 1);
        }
        let mut out = b"\x05vorbis".to_vec();
        out.extend(bits.chunks(8).map(|byte| {
            byte.iter()
                .enumerate()
                .fold(0u8, |v, (i, &b)| v | u8::from(b) << i)
        }));
        out
    }

    #[test]
    fn codebooks_are_bounded_together() {
        assert!(setup_is_sane(&setup(2)));
        assert!(!setup_is_sane(&setup(3)));
        assert!(!setup_is_sane(&setup(256)));
        // a harmless decoy in front does not hide the real one
        let mut both = setup(1);
        both.extend(setup(256));
        assert!(!setup_is_sane(&both));
    }
}
