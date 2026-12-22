//! A test hook: activations moved by one ulp
//! ([`Model::set_input_nudge`](crate::Model::set_input_nudge)).

use candle_core::{Result, Tensor};

/// SplitMix64: a well-mixed value from any counter.
fn mix(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Which way each element goes: the same for the same seed, block and
/// position, so that a run can be repeated, and different otherwise.
pub(crate) fn key(seed: u64, il: usize, kind: &str, start: usize) -> u64 {
    let block = kind.bytes().fold(mix(seed), |h, b| mix(h ^ u64::from(b)));
    mix(mix(block ^ il as u64) ^ start as u64)
}

/// `x` (f32) with every element replaced by the next float up or down, by a
/// bit drawn from `key` and the element's index. Same shape and device; the
/// values go through host memory.
pub(crate) fn one_ulp(x: &Tensor, key: u64) -> Result<Tensor> {
    let mut v = x.flatten_all()?.to_vec1::<f32>()?;
    for (i, v) in v.iter_mut().enumerate() {
        *v = if mix(key ^ i as u64) >> 63 == 0 {
            v.next_up()
        } else {
            v.next_down()
        };
    }
    Tensor::from_vec(v, x.shape(), x.device())
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn every_element_moves_by_one_ulp() {
        let x = [0.0f32, 1.0, -1.0, 3.5e-9, 1234.5, -0.25, 7.0, -7.0];
        let t = Tensor::from_slice(&x, (2, 4), &Device::Cpu).unwrap();
        let run = |seed| {
            let y = one_ulp(&t, key(seed, 3, "qsa", 9)).unwrap();
            assert_eq!(y.dims(), [2, 4]);
            y.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        };
        for (y, x) in run(1).iter().zip(x) {
            assert!(*y == x.next_up() || *y == x.next_down(), "{x} to {y}");
        }
        assert_eq!(run(1), run(1));
        assert!((2..6).any(|seed| run(seed) != run(1)));
    }
}
