//! Picking the next token from the logits.
//!
//! The chain is llama.cpp's, in its order (see `aie-llama`'s `Sampler::new`):
//! greedy when the temperature is 0 or less; otherwise top-k, top-p, min-p,
//! temperature, then a random draw from what is left.

use aie_backend::{Sampling, Token};

/// A small seeded random number generator (xorshift64*): the same seed gives
/// the same draws, which is all a sampler needs.
struct Rng(u64);

impl Rng {
    fn new(seed: u32) -> Rng {
        // llama.cpp's "no seed" value means: pick one
        let seed = if seed == u32::MAX {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0x1234_5678, |d| d.as_nanos() as u64)
        } else {
            u64::from(seed)
        };
        // splitmix64 step, so that small seeds make well-spread states
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        Rng(if z == 0 { 1 } else { z })
    }

    /// A number in `[0, 1)`.
    fn next_f64(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let x = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (x >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Chooses tokens for one generation.
pub struct Sampler {
    cfg: Sampling,
    rng: Rng,
}

impl Sampler {
    pub fn new(cfg: &Sampling) -> Sampler {
        Sampler {
            cfg: cfg.clone(),
            rng: Rng::new(cfg.seed),
        }
    }

    /// The next token, given the logits of the last position.
    pub fn sample(&mut self, logits: &[f32]) -> Token {
        let s = &self.cfg;
        if s.temperature <= 0.0 {
            return argmax(logits);
        }
        // candidates: (token, logit), best first
        let mut cand: Vec<(Token, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| (i as Token, l))
            .collect();
        let by_logit_desc = |a: &(Token, f32), b: &(Token, f32)| b.1.total_cmp(&a.1);
        // the stable sort keeps lower ids first among equal logits
        cand.sort_by(by_logit_desc);
        if s.top_k > 0 {
            cand.truncate(s.top_k as usize);
        }
        if s.top_p < 1.0 {
            // keep the smallest top set whose probability reaches top_p
            let probs = softmax(&cand);
            let mut sum = 0.0;
            let mut keep = cand.len();
            for (i, p) in probs.iter().enumerate() {
                sum += p;
                if sum >= s.top_p {
                    keep = i + 1;
                    break;
                }
            }
            cand.truncate(keep.max(1));
        }
        if s.min_p > 0.0 {
            // keep tokens at least min_p times as likely as the best one
            // (llama.cpp compares logits: logit >= best + ln(min_p))
            let floor = cand[0].1 + s.min_p.ln();
            let keep = cand.iter().take_while(|c| c.1 >= floor).count();
            cand.truncate(keep.max(1));
        }
        for c in &mut cand {
            c.1 /= s.temperature;
        }
        let probs = softmax(&cand);
        let r = self.rng.next_f64() * probs.iter().map(|&p| f64::from(p)).sum::<f64>();
        let mut acc = 0.0;
        for (c, &p) in cand.iter().zip(&probs) {
            acc += f64::from(p);
            if r < acc {
                return c.0;
            }
        }
        cand[cand.len() - 1].0
    }
}

/// The index of the largest value; the first one on a tie, as llama.cpp's
/// greedy sampler.
pub fn argmax(logits: &[f32]) -> Token {
    let mut best = 0;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best as Token
}

/// Probabilities of candidates, from their logits.
fn softmax(cand: &[(Token, f32)]) -> Vec<f32> {
    let max = cand.iter().map(|c| c.1).fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = cand.iter().map(|c| (c.1 - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|e| e / sum).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampling(temperature: f32, top_k: i32, top_p: f32, min_p: f32, seed: u32) -> Sampling {
        Sampling {
            temperature,
            top_k,
            top_p,
            min_p,
            seed,
        }
    }

    #[test]
    fn greedy_takes_the_first_largest() {
        let mut s = Sampler::new(&Sampling::greedy());
        assert_eq!(s.sample(&[0.1, 3.0, 2.0, 3.0]), 1);
        // a temperature of zero or less is greedy whatever the rest says
        let mut s = Sampler::new(&sampling(-1.0, 5, 0.5, 0.5, 7));
        assert_eq!(s.sample(&[0.1, 3.0, 2.0]), 1);
    }

    #[test]
    fn same_seed_same_tokens() {
        let logits: Vec<f32> = (0..50).map(|i| ((i * 7) % 11) as f32 * 0.3).collect();
        let draw = |seed| {
            let mut s = Sampler::new(&sampling(1.0, 0, 1.0, 0.0, seed));
            (0..40).map(|_| s.sample(&logits)).collect::<Vec<_>>()
        };
        assert_eq!(draw(5), draw(5));
        assert_ne!(draw(5), draw(6));
    }

    #[test]
    fn top_k_limits_the_choice() {
        let logits = [5.0, 4.0, 3.0, 2.0, 1.0];
        let mut s = Sampler::new(&sampling(5.0, 2, 1.0, 0.0, 1));
        for _ in 0..200 {
            assert!(s.sample(&logits) < 2);
        }
    }

    #[test]
    fn top_p_keeps_the_smallest_set_reaching_p() {
        // probabilities about 0.64, 0.24, 0.09, 0.03: p = 0.7 needs two tokens
        let logits = [3.0f32, 2.0, 1.0, 0.0];
        let mut s = Sampler::new(&sampling(1.0, 0, 0.7, 0.0, 3));
        let seen: std::collections::HashSet<_> = (0..300).map(|_| s.sample(&logits)).collect();
        assert_eq!(seen, [0, 1].into_iter().collect());
    }

    #[test]
    fn min_p_drops_unlikely_tokens() {
        // token 2 is e^-3 (about 0.05) times as likely as the best: gone at 0.1
        let logits = [3.0f32, 2.9, 0.0, 0.0];
        let mut s = Sampler::new(&sampling(1.0, 0, 1.0, 0.1, 9));
        for _ in 0..300 {
            assert!(s.sample(&logits) < 2);
        }
    }

    #[test]
    fn low_temperature_approaches_greedy() {
        let logits = [1.0f32, 1.5, 1.2, 0.3];
        let mut s = Sampler::new(&sampling(0.01, 0, 1.0, 0.0, 2));
        for _ in 0..50 {
            assert_eq!(s.sample(&logits), 1);
        }
    }

    #[test]
    fn draws_follow_the_probabilities() {
        // two tokens, 3:1
        let logits = [(3.0f32).ln(), 0.0];
        let mut s = Sampler::new(&sampling(1.0, 0, 1.0, 0.0, 11));
        let first = (0..4000).filter(|_| s.sample(&logits) == 0).count();
        assert!((2800..3200).contains(&first), "{first} of 4000");
    }
}
