//! Picking the next token from the logits.
//!
//! The chain is llama.cpp's, in its order (see `aie-llama`'s `Sampler::new`):
//! greedy when the temperature is 0 or less; otherwise top-k, top-p, min-p,
//! temperature, then a random draw from what is left. Penalties change the
//! logits before all of that, greedy included.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use aie_backend::{Constraint, PenaltyScope, Sampling, Token};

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

/// How often each token occurs in a penalty's scope.
struct History {
    counts: HashMap<Token, u32>,
    /// For [`PenaltyScope::Last`]: the tokens counted, oldest first, and how
    /// many of them there may be.
    window: Option<(VecDeque<Token>, usize)>,
}

impl History {
    /// The history as it is before the first token of the reply.
    fn new(scope: PenaltyScope, prompt: &[Token]) -> History {
        let (window, seen) = match scope {
            PenaltyScope::Output => (None, &prompt[..0]),
            PenaltyScope::All => (None, prompt),
            PenaltyScope::Last(n) => {
                let n = n as usize;
                let seen = &prompt[prompt.len().saturating_sub(n)..];
                (Some((VecDeque::new(), n)), seen)
            }
        };
        let mut history = History {
            counts: HashMap::new(),
            window,
        };
        for &t in seen {
            history.push(t);
        }
        history
    }

    fn push(&mut self, t: Token) {
        if let Some((window, n)) = &mut self.window {
            if *n == 0 {
                return;
            }
            if window.len() == *n
                && let Some(old) = window.pop_front()
                && let Some(count) = self.counts.get_mut(&old)
            {
                *count -= 1;
                if *count == 0 {
                    self.counts.remove(&old);
                }
            }
            window.push_back(t);
        }
        *self.counts.entry(t).or_insert(0) += 1;
    }
}

/// The penalties of one generation, and what they have counted.
struct Penalties {
    presence: f32,
    frequency: f32,
    repetition: f32,
    /// For presence and frequency; `None` when both are off.
    counted: Option<History>,
    /// For repetition; `None` when it is off.
    repeated: Option<History>,
    /// Tokens never penalised.
    exempt: Arc<HashSet<Token>>,
}

impl Penalties {
    /// `None` when `cfg` penalises nothing.
    fn new(cfg: &Sampling, prompt: &[Token], exempt: &Arc<HashSet<Token>>) -> Option<Penalties> {
        if !cfg.penalised() {
            return None;
        }
        let counts = cfg.presence_penalty != 0.0 || cfg.frequency_penalty != 0.0;
        Some(Penalties {
            presence: cfg.presence_penalty,
            frequency: cfg.frequency_penalty,
            repetition: cfg.repetition_penalty,
            counted: counts.then(|| History::new(cfg.count_scope, prompt)),
            repeated: (cfg.repetition_penalty != 1.0)
                .then(|| History::new(cfg.repetition_scope, prompt)),
            exempt: exempt.clone(),
        })
    }

    /// A copy of `logits` with the penalties taken, as llama.cpp and vLLM
    /// take them: repetition first, then frequency and presence.
    fn apply(&self, logits: &[f32]) -> Vec<f32> {
        let mut out = logits.to_vec();
        let penalised = |h: &'_ Option<History>| {
            h.iter()
                .flat_map(|h| &h.counts)
                .filter(|(t, _)| !self.exempt.contains(t))
                .map(|(&t, &n)| (t as usize, n))
                .collect::<Vec<_>>()
        };
        for (t, _) in penalised(&self.repeated) {
            if let Some(l) = out.get_mut(t) {
                *l = if *l <= 0.0 {
                    *l * self.repetition
                } else {
                    *l / self.repetition
                };
            }
        }
        for (t, n) in penalised(&self.counted) {
            if let Some(l) = out.get_mut(t) {
                *l -= n as f32 * self.frequency + self.presence;
            }
        }
        out
    }

    fn push(&mut self, t: Token) {
        for h in self.counted.iter_mut().chain(&mut self.repeated) {
            h.push(t);
        }
    }
}

/// Chooses tokens for one generation.
pub struct Sampler {
    cfg: Sampling,
    rng: Rng,
    /// `None` when nothing is penalised: the logits are used as they are.
    penalties: Option<Penalties>,
    /// Tokens that are never chosen (the file's `suppress_tokens`).
    suppressed: Arc<Vec<Token>>,
    /// Temperature scales the logits before the filters see them.
    temperature_first: bool,
}

impl Sampler {
    /// A sampler for the reply to `prompt` (the whole of it, cached or not).
    /// `exempt` are the tokens no penalty touches.
    pub fn new(cfg: &Sampling, prompt: &[Token], exempt: &Arc<HashSet<Token>>) -> Sampler {
        Sampler {
            cfg: cfg.clone(),
            rng: Rng::new(cfg.seed),
            penalties: Penalties::new(cfg, prompt, exempt),
            suppressed: Arc::default(),
            temperature_first: false,
        }
    }

    /// Never choose `tokens`.
    pub fn suppressing(mut self, tokens: &Arc<Vec<Token>>) -> Sampler {
        self.suppressed = tokens.clone();
        self
    }

    /// The logits with the penalties taken and the suppressed tokens out of
    /// reach; `None` when that changes nothing.
    fn adjusted(&self, logits: &[f32]) -> Option<Vec<f32>> {
        let mut out = self.penalties.as_ref().map(|p| p.apply(logits));
        if !self.suppressed.is_empty() || !self.cfg.banned.is_empty() {
            let out = out.get_or_insert_with(|| logits.to_vec());
            for &t in self.suppressed.iter().chain(&self.cfg.banned) {
                if let Some(l) = out.get_mut(t as usize) {
                    *l = f32::NEG_INFINITY;
                }
            }
        }
        out
    }

    pub(crate) fn temperature_first(mut self, on: bool) -> Sampler {
        self.temperature_first = on;
        self
    }

    /// The next token, given the logits of the last position.
    pub fn sample(&mut self, logits: &[f32]) -> Token {
        let adjusted = self.adjusted(logits);
        let t = self.pick(adjusted.as_deref().unwrap_or(logits));
        self.record(t);
        t
    }

    /// Count a chosen token for the penalties.
    fn record(&mut self, t: Token) {
        if let Some(p) = &mut self.penalties {
            p.push(t);
        }
    }

    /// The chain over the whole vocabulary.
    fn pick(&mut self, logits: &[f32]) -> Token {
        let s = &self.cfg;
        if s.temperature <= 0.0 {
            return argmax(logits);
        }
        let cand = self.filtered(logits);
        self.draw(cand)
    }

    /// What the filters leave of `logits`; above temperature 0 only.
    fn filtered(&self, logits: &[f32]) -> Candidates {
        if !self.temperature_first {
            return candidates(&self.cfg, logits);
        }
        let t = self.cfg.temperature;
        let tempered: Vec<f32> = logits.iter().map(|l| l / t).collect();
        candidates(&self.cfg, &tempered)
    }

    /// Temperature and the random draw, over what the filters left.
    fn draw(&mut self, mut cand: Candidates) -> Token {
        let s = &self.cfg;
        if !self.temperature_first {
            for c in &mut cand {
                c.1 /= s.temperature;
            }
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

    /// Choose the next token within `constraint`, and tell it the choice.
    /// `None` when it allows no token at all: the output can't be finished,
    /// and generation must end as cut off ([`aie_backend::Stop::Length`]).
    pub(crate) fn next(
        &mut self,
        logits: &[f32],
        constraint: Option<&mut (dyn Constraint + 'static)>,
    ) -> Option<Token> {
        let Some(c) = constraint else {
            return Some(self.sample(logits));
        };
        let t = if c.active() {
            // penalised first, then masked
            let adjusted = self.adjusted(logits);
            let logits = adjusted.as_deref().unwrap_or(logits);
            let Some(t) = self.sample_within(logits, c) else {
                eprintln!(
                    "error: the output constraint allows no next token; \
                     ending the answer as cut off"
                );
                return None;
            };
            self.record(t);
            t
        } else {
            self.sample(logits)
        };
        c.accept(t);
        Some(t)
    }

    /// The same chain as [`Sampler::pick`], over the allowed tokens only.
    ///
    /// Checking every token is slow when most are allowed (inside a string),
    /// and then the likeliest ones are enough. So those are checked first,
    /// and the whole vocabulary only when too few of them are allowed.
    fn sample_within(&mut self, logits: &[f32], c: &mut dyn Constraint) -> Option<Token> {
        let greedy = self.cfg.temperature <= 0.0;
        // how many allowed tokens decide the outcome, if a number does
        let need = match self.cfg.top_k {
            _ if greedy => Some(1),
            k if k > 0 => Some(k as usize),
            _ => None,
        };
        let mut ids = Vec::new();
        if let Some(need) = need {
            let look = need.saturating_mul(4).max(128).min(logits.len());
            for (t, _) in best(logits, look) {
                if c.allows(t) {
                    ids.push(t);
                    if ids.len() == need {
                        break;
                    }
                }
            }
        }
        if need.is_none_or(|n| ids.len() < n) {
            ids = c.allowed();
        }
        ids.retain(|&t| {
            (t as usize) < logits.len()
                && !self.suppressed.contains(&t)
                && !self.cfg.banned.contains(&t)
        });
        // in id order, so ties fall as they do without a constraint
        ids.sort_unstable();
        if ids.is_empty() {
            return None;
        }
        let kept: Vec<f32> = ids.iter().map(|&t| logits[t as usize]).collect();
        if greedy {
            return Some(ids[argmax(&kept) as usize]);
        }
        let cand = self.filtered(&kept);
        Some(ids[self.draw(cand) as usize])
    }
}

/// Candidates: (token, logit).
type Candidates = Vec<(Token, f32)>;

/// Best first: by logit, and the lower id first among equal logits. No two
/// candidates compare equal, so unstable sorts and selections are exact.
fn best_first(a: &(Token, f32), b: &(Token, f32)) -> Ordering {
    b.1.total_cmp(&a.1).then(a.0.cmp(&b.0))
}

/// The `m` best tokens, best first, without sorting the rest of the vocabulary.
fn best(logits: &[f32], m: usize) -> Candidates {
    let all = logits.iter().enumerate().map(|(i, &l)| (i as Token, l));
    if m >= logits.len() / 2 {
        // much of the vocabulary is wanted: sort it all. It starts in id
        // order, so a stable sort by logit alone leaves ties as `best_first`
        let mut cand: Candidates = all.collect();
        cand.sort_by(|a, b| b.1.total_cmp(&a.1));
        cand.truncate(m);
        return cand;
    }
    // hold at most 2m: when full, drop the worse half, and from then on only
    // take tokens that beat the worst one kept
    let mut held = Vec::with_capacity(2 * m);
    let mut worst: Option<f32> = None;
    for c in all {
        // ids only rise, so a token that ties the worst one loses to it
        if worst.is_none_or(|w| c.1.total_cmp(&w) == Ordering::Greater) {
            held.push(c);
            if held.len() == 2 * m {
                held.select_nth_unstable_by(m - 1, best_first);
                held.truncate(m);
                worst = Some(held[m - 1].1);
            }
        }
    }
    if m < held.len() {
        held.select_nth_unstable_by(m, best_first);
        held.truncate(m);
    }
    held.sort_unstable_by(best_first);
    held
}

/// What top-k, top-p and min-p leave, best first. Each of them keeps a prefix
/// of the tokens in that order, so only the start of the order is ever sorted.
fn candidates(s: &Sampling, logits: &[f32]) -> Candidates {
    let k = if s.top_k > 0 {
        logits.len().min(s.top_k as usize)
    } else {
        logits.len()
    };
    let cuts = s.top_p < 1.0 || s.min_p > 0.0;
    if !cuts {
        return best(logits, k);
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    // NaN or an infinite best logit: no shortcuts, sort all that top-k keeps
    let odd = !max.is_finite() || logits.iter().any(|l| l.is_nan());
    // no more than this many can be left after min-p
    let limit = if s.min_p > 0.0 && !odd {
        let floor = max + s.min_p.ln();
        k.min(logits.iter().filter(|&&l| l >= floor).count().max(1))
    } else {
        k
    };

    let mut cand;
    if s.top_p < 1.0 {
        // keep the smallest top set whose probability reaches top_p. The
        // probabilities are over all of the top-k set, summed in f32 best
        // first: sort a growing prefix until what follows cannot change the sum
        let mut m = if odd { k } else { k.min(256) };
        loop {
            cand = best(logits, m);
            if m < k && !sum_is_complete(&cand) {
                m = k.min(m.saturating_mul(16));
                continue;
            }
            let mut sum = 0.0;
            let reached = softmax(&cand).iter().position(|p| {
                sum += p;
                sum >= s.top_p
            });
            match reached {
                Some(i) => cand.truncate(i + 1),
                // the cut lies further on than what is sorted
                None if cand.len() < limit => {
                    m = limit;
                    continue;
                }
                None => {}
            }
            break;
        }
    } else {
        cand = best(logits, limit);
    }
    if s.min_p > 0.0 {
        // keep tokens at least min_p times as likely as the best one
        // (llama.cpp compares logits: logit >= best + ln(min_p))
        let floor = cand[0].1 + s.min_p.ln();
        let keep = cand.iter().take_while(|c| c.1 >= floor).count();
        cand.truncate(keep.max(1));
    }
    cand
}

/// Whether the softmax denominator of this best-first prefix is already that of
/// any longer one: its last term no longer changes the f32 sum, so no smaller
/// term can.
fn sum_is_complete(prefix: &[(Token, f32)]) -> bool {
    let Some(&(_, max)) = prefix.first() else {
        return false;
    };
    let mut sum = 0.0f32;
    let mut last = 0.0f32;
    for c in prefix {
        last = (c.1 - max).exp();
        sum += last;
    }
    sum + last == sum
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
mod test_sampler {
    use super::*;

    /// A sampler with no prompt and no exempt tokens.
    pub fn plain(cfg: &Sampling) -> Sampler {
        Sampler::new(cfg, &[], &Arc::default())
    }
}

#[cfg(test)]
mod tests {
    use super::test_sampler::plain;
    use super::*;

    #[test]
    fn a_suppressed_token_is_never_chosen() {
        let out = Arc::new(vec![1]);
        for temperature in [0.0, 1.0] {
            let cfg = Sampling {
                temperature,
                top_k: 0,
                ..Sampling::greedy()
            };
            let mut s = Sampler::new(&cfg, &[], &Arc::default()).suppressing(&out);
            for _ in 0..50 {
                assert_ne!(s.sample(&[0.0, 5.0, 1.0]), 1);
            }
        }
    }

    #[test]
    fn a_banned_token_is_never_chosen_for_that_request() {
        let suppressed = Arc::new(vec![1]);
        for temperature in [0.0, 1.0] {
            let cfg = Sampling {
                temperature,
                top_k: 0,
                banned: vec![2],
                ..Sampling::greedy()
            };
            let mut s = Sampler::new(&cfg, &[], &Arc::default()).suppressing(&suppressed);
            for _ in 0..50 {
                assert_eq!(s.sample(&[0.0, 5.0, 4.0]), 0);
            }
        }
    }

    fn sampling(temperature: f32, top_k: i32, top_p: f32, min_p: f32, seed: u32) -> Sampling {
        Sampling {
            temperature,
            top_k,
            top_p,
            min_p,
            seed,
            ..Sampling::default()
        }
    }

    #[test]
    fn greedy_takes_the_first_largest() {
        let mut s = plain(&Sampling::greedy());
        assert_eq!(s.sample(&[0.1, 3.0, 2.0, 3.0]), 1);
        // a temperature of zero or less is greedy whatever the rest says
        let mut s = plain(&sampling(-1.0, 5, 0.5, 0.5, 7));
        assert_eq!(s.sample(&[0.1, 3.0, 2.0]), 1);
    }

    #[test]
    fn same_seed_same_tokens() {
        let logits: Vec<f32> = (0..50).map(|i| ((i * 7) % 11) as f32 * 0.3).collect();
        let draw = |seed| {
            let mut s = plain(&sampling(1.0, 0, 1.0, 0.0, seed));
            (0..40).map(|_| s.sample(&logits)).collect::<Vec<_>>()
        };
        assert_eq!(draw(5), draw(5));
        assert_ne!(draw(5), draw(6));
    }

    #[test]
    fn top_k_limits_the_choice() {
        let logits = [5.0, 4.0, 3.0, 2.0, 1.0];
        let mut s = plain(&sampling(5.0, 2, 1.0, 0.0, 1));
        for _ in 0..200 {
            assert!(s.sample(&logits) < 2);
        }
    }

    #[test]
    fn top_p_keeps_the_smallest_set_reaching_p() {
        // probabilities about 0.64, 0.24, 0.09, 0.03: p = 0.7 needs two tokens
        let logits = [3.0f32, 2.0, 1.0, 0.0];
        let mut s = plain(&sampling(1.0, 0, 0.7, 0.0, 3));
        let seen: std::collections::HashSet<_> = (0..300).map(|_| s.sample(&logits)).collect();
        assert_eq!(seen, [0, 1].into_iter().collect());
    }

    #[test]
    fn min_p_drops_unlikely_tokens() {
        // token 2 is e^-3 (about 0.05) times as likely as the best: gone at 0.1
        let logits = [3.0f32, 2.9, 0.0, 0.0];
        let mut s = plain(&sampling(1.0, 0, 1.0, 0.1, 9));
        for _ in 0..300 {
            assert!(s.sample(&logits) < 2);
        }
    }

    #[test]
    fn low_temperature_approaches_greedy() {
        let logits = [1.0f32, 1.5, 1.2, 0.3];
        let mut s = plain(&sampling(0.01, 0, 1.0, 0.0, 2));
        for _ in 0..50 {
            assert_eq!(s.sample(&logits), 1);
        }
    }

    #[test]
    fn draws_follow_the_probabilities() {
        // two tokens, 3:1
        let logits = [(3.0f32).ln(), 0.0];
        let mut s = plain(&sampling(1.0, 0, 1.0, 0.0, 11));
        let first = (0..4000).filter(|_| s.sample(&logits) == 0).count();
        assert!((2800..3200).contains(&first), "{first} of 4000");
    }

    /// The sampler as it was, sorting the whole vocabulary: what `candidates`
    /// and `sample` must still agree with, bit for bit.
    fn reference_candidates(s: &Sampling, logits: &[f32]) -> Candidates {
        let mut cand: Candidates = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| (i as Token, l))
            .collect();
        // the stable sort keeps lower ids first among equal logits
        cand.sort_by(|a, b| b.1.total_cmp(&a.1));
        if s.top_k > 0 {
            cand.truncate(s.top_k as usize);
        }
        if s.top_p < 1.0 {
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
            let floor = cand[0].1 + s.min_p.ln();
            let keep = cand.iter().take_while(|c| c.1 >= floor).count();
            cand.truncate(keep.max(1));
        }
        cand
    }

    fn reference_sample(s: &Sampling, rng: &mut Rng, logits: &[f32]) -> Token {
        if s.temperature <= 0.0 {
            return argmax(logits);
        }
        let mut cand = reference_candidates(s, logits);
        for c in &mut cand {
            c.1 /= s.temperature;
        }
        let probs = softmax(&cand);
        let r = rng.next_f64() * probs.iter().map(|&p| f64::from(p)).sum::<f64>();
        let mut acc = 0.0;
        for (c, &p) in cand.iter().zip(&probs) {
            acc += f64::from(p);
            if r < acc {
                return c.0;
            }
        }
        cand[cand.len() - 1].0
    }

    fn pick<T: Copy>(rng: &mut Rng, of: &[T]) -> T {
        of[(rng.next_f64() * of.len() as f64) as usize]
    }

    fn random_logits(rng: &mut Rng, n: usize) -> Vec<f32> {
        let shape = pick(rng, &[0, 1, 2, 3, 4]);
        let mut logits: Vec<f32> = (0..n)
            .map(|_| {
                let x = rng.next_f64() as f32;
                match shape {
                    // spread out
                    0 => x * 60.0 - 30.0,
                    // nearly flat: the sum never saturates early
                    1 => x * 0.01,
                    // many ties
                    2 => (x * 6.0).floor(),
                    // a long tail under a few peaks
                    3 => x * 4.0 + if x > 0.99 { 20.0 } else { 0.0 },
                    _ => x * 30.0,
                }
            })
            .collect();
        // now and then, values that are not ordinary numbers
        if rng.next_f64() < 0.3 {
            let odd = [
                f32::NAN,
                -f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                0.0,
                -0.0,
                f32::MAX,
            ];
            let one = pick(rng, &odd);
            for _ in 0..pick(rng, &[1, 2, n / 2 + 1, 4 * n]) {
                let i = (rng.next_f64() * n as f64) as usize;
                logits[i] = if rng.next_f64() < 0.8 {
                    one
                } else {
                    pick(rng, &odd)
                };
            }
        }
        logits
    }

    fn bits(c: &[(Token, f32)]) -> Vec<(Token, u32)> {
        c.iter().map(|c| (c.0, c.1.to_bits())).collect()
    }

    #[test]
    fn same_as_sorting_everything() {
        let mut rng = Rng::new(1234);
        for case in 0..6000 {
            let n = pick(&mut rng, &[1, 2, 3, 10, 100, 600, 1000, 6000]);
            let logits = random_logits(&mut rng, n);
            let cfg = sampling(
                pick(&mut rng, &[0.0, 0.01, 0.7, 1.0, 2.0]),
                pick(&mut rng, &[-1, 0, 1, 2, 40, 300, n as i32, n as i32 + 5]),
                pick(
                    &mut rng,
                    &[-0.5, 0.0, 0.3, 0.9, 0.95, 0.999_999, 1.0, 1.5, f32::NAN],
                ),
                pick(&mut rng, &[0.0, 1e-30, 0.001, 0.05, 0.5, 1.0, 1.5]),
                case,
            );
            assert_eq!(
                bits(&candidates(&cfg, &logits)),
                bits(&reference_candidates(&cfg, &logits)),
                "case {case}: {cfg:?}, {n} logits"
            );
            let mut new = plain(&cfg);
            let mut old = Rng::new(cfg.seed);
            for draw in 0..8 {
                assert_eq!(
                    new.sample(&logits),
                    reference_sample(&cfg, &mut old, &logits),
                    "case {case}, draw {draw}: {cfg:?}, {n} logits"
                );
            }
            assert_eq!(new.rng.0, old.0, "case {case}: RNG draws differ");
        }
    }

    /// `cargo test --release -p aie-candle sampler_speed -- --ignored --nocapture`
    #[test]
    #[ignore = "a timing, not a check of behaviour"]
    fn sampler_speed() {
        use std::time::Instant;
        const N: usize = 248_000;
        const DRAWS: u32 = 100;
        // most tokens around 0 (Box-Muller, deviation 2.5), a few likely ones
        let mut rng = Rng::new(7);
        let mut logits: Vec<f32> = (0..N)
            .map(|_| {
                let (a, b) = (1.0 - rng.next_f64(), rng.next_f64());
                (2.5 * (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()) as f32
            })
            .collect();
        for i in 0..20 {
            logits[i * 12_007] = 22.0 - i as f32 * 0.5;
        }
        for (name, top_k, top_p, min_p) in [
            ("top_k=40 top_p=0.95 min_p=0.05", 40, 0.95, 0.05),
            ("top_k=40", 40, 1.0, 0.0),
            ("min_p=0.05", 0, 1.0, 0.05),
            ("top_p=0.95", 0, 0.95, 0.0),
            ("no filters", 0, 1.0, 0.0),
        ] {
            let cfg = sampling(0.8, top_k, top_p, min_p, 3);
            let mut old = Rng::new(cfg.seed);
            let start = Instant::now();
            let before: Vec<Token> = (0..DRAWS)
                .map(|_| reference_sample(&cfg, &mut old, std::hint::black_box(&logits)))
                .collect();
            let old_ms = start.elapsed().as_secs_f64() * 1e3 / f64::from(DRAWS);
            let mut new = plain(&cfg);
            let start = Instant::now();
            let after: Vec<Token> = (0..DRAWS)
                .map(|_| new.sample(std::hint::black_box(&logits)))
                .collect();
            let new_ms = start.elapsed().as_secs_f64() * 1e3 / f64::from(DRAWS);
            println!("{name:32} before {old_ms:7.3} ms/token, after {new_ms:7.3} ms/token");
            assert_eq!(before, after);
        }
    }
}

#[cfg(test)]
mod penalty_tests {
    use super::*;

    /// Greedy, with the given penalties.
    fn greedy(presence: f32, frequency: f32, repetition: f32) -> Sampling {
        Sampling {
            presence_penalty: presence,
            frequency_penalty: frequency,
            repetition_penalty: repetition,
            ..Sampling::greedy()
        }
    }

    fn scoped(scope: PenaltyScope) -> Sampling {
        Sampling {
            count_scope: scope,
            repetition_scope: scope,
            ..greedy(0.5, 0.25, 2.0)
        }
    }

    fn sampler(cfg: &Sampling, prompt: &[Token], exempt: &[Token]) -> Sampler {
        Sampler::new(cfg, prompt, &Arc::new(exempt.iter().copied().collect()))
    }

    /// The logits `s` would choose from, `logits` being the model's.
    fn after(s: &Sampler, logits: &[f32]) -> Vec<f32> {
        s.penalties.as_ref().expect("penalties").apply(logits)
    }

    /// vLLM's order: with a temperature below 1, top-p keeps fewer tokens.
    #[test]
    fn temperature_before_top_p() {
        let cfg = Sampling {
            temperature: 0.5,
            top_k: 0,
            top_p: 0.65,
            min_p: 0.0,
            ..Sampling::default()
        };
        // probabilities 0.6 and 0.4; at temperature 0.5, 0.69 and 0.31
        let logits = [0.6f32.ln(), 0.4f32.ln()];
        assert_eq!(sampler(&cfg, &[], &[]).filtered(&logits).len(), 2);
        let first = sampler(&cfg, &[], &[]).temperature_first(true);
        assert_eq!(first.filtered(&logits).len(), 1);
    }

    #[test]
    fn each_penalty_by_hand() {
        let logits = [4.0, -4.0, 0.0, 6.0];
        // the prompt holds tokens 0, 1 and 2 twice each
        let prompt = [0, 1, 2, 0, 1, 2];
        let all = |p, f, r| Sampling {
            count_scope: PenaltyScope::All,
            ..greedy(p, f, r)
        };
        let of = |cfg| after(&sampler(&cfg, &prompt, &[]), &logits);
        assert_eq!(of(all(1.5, 0.0, 1.0)), [2.5, -5.5, -1.5, 6.0]);
        assert_eq!(of(all(0.0, 0.5, 1.0)), [3.0, -5.0, -1.0, 6.0]);
        // a positive logit is divided, one of 0 or less multiplied
        assert_eq!(of(all(0.0, 0.0, 2.0)), [2.0, -8.0, 0.0, 6.0]);
        // repetition first, then frequency and presence
        assert_eq!(of(all(1.5, 0.5, 2.0)), [-0.5, -10.5, -2.5, 6.0]);
        // below 1 and below 0, they reward
        assert_eq!(of(all(-1.0, -0.5, 0.5)), [10.0, 0.0, 2.0, 6.0]);
    }

    #[test]
    fn each_scope_counts_its_own_tokens() {
        let logits = [8.0; 6];
        let prompt = [0, 1, 2];
        let of = |scope| {
            let mut s = sampler(&scoped(scope), &prompt, &[]);
            // the reply so far: 3, 3
            s.record(3);
            s.record(3);
            after(&s, &logits)
        };
        // once: 8 / 2 - 0.25 - 0.5; twice: 8 / 2 - 0.5 - 0.5
        assert_eq!(of(PenaltyScope::Output), [8.0, 8.0, 8.0, 3.0, 8.0, 8.0]);
        assert_eq!(of(PenaltyScope::All), [3.25, 3.25, 3.25, 3.0, 8.0, 8.0]);
        assert_eq!(of(PenaltyScope::Last(3)), [8.0, 8.0, 3.25, 3.0, 8.0, 8.0]);
        assert_eq!(of(PenaltyScope::Last(0)), [8.0; 6]);
        assert_eq!(
            of(PenaltyScope::Last(u32::MAX)),
            [3.25, 3.25, 3.25, 3.0, 8.0, 8.0]
        );
    }

    #[test]
    fn the_two_scopes_are_separate() {
        let cfg = Sampling {
            count_scope: PenaltyScope::Output,
            repetition_scope: PenaltyScope::All,
            ..greedy(1.0, 0.0, 2.0)
        };
        let mut s = sampler(&cfg, &[0], &[]);
        s.record(1);
        assert_eq!(after(&s, &[8.0, 8.0]), [4.0, 3.0]);
    }

    #[test]
    fn the_window_forgets_the_oldest_token_one_at_a_time() {
        let cfg = Sampling {
            count_scope: PenaltyScope::Last(3),
            ..greedy(0.0, 1.0, 1.0)
        };
        // the prompt is longer than the window: only 1, 0, 1 are in it
        let mut s = sampler(&cfg, &[2, 1, 0, 1], &[]);
        assert_eq!(after(&s, &[9.0; 3]), [8.0, 7.0, 9.0]);
        // the first 1 leaves; the other stays counted
        s.record(2);
        assert_eq!(after(&s, &[9.0; 3]), [8.0, 8.0, 8.0]);
        s.record(2);
        assert_eq!(after(&s, &[9.0; 3]), [9.0, 8.0, 7.0]);
        s.record(2);
        assert_eq!(after(&s, &[9.0; 3]), [9.0, 9.0, 6.0]);
    }

    #[test]
    fn exempt_tokens_are_never_penalised() {
        let cfg = scoped(PenaltyScope::All);
        let mut s = sampler(&cfg, &[0, 1], &[0]);
        s.record(0);
        assert_eq!(after(&s, &[8.0, 8.0]), [8.0, 3.25]);
        // they still take their places in a window
        let mut s = sampler(&scoped(PenaltyScope::Last(1)), &[1], &[0]);
        s.record(0);
        assert_eq!(after(&s, &[8.0, 8.0]), [8.0, 8.0]);
    }

    #[test]
    fn greedy_is_penalised_and_counts_its_choices() {
        let mut s = sampler(&greedy(1.5, 0.0, 1.0), &[0, 1], &[]);
        let logits = [3.0, 2.0, 1.0];
        // the prompt is not in the output's scope
        assert_eq!(s.sample(&logits), 0);
        assert_eq!(s.sample(&logits), 1);
        // 1.5, 0.5, 1.0: presence is taken once, however often seen
        assert_eq!(s.sample(&logits), 0);
        // a token not yet seen can win, until it has been
        assert_eq!(s.next(&[3.0, 2.0, 2.5], None), Some(2));
        assert_eq!(s.next(&[3.0, 2.0, 2.5], None), Some(0));
    }

    #[test]
    fn neutral_penalties_change_nothing() {
        let logits: Vec<f32> = (0..50).map(|i| ((i * 7) % 11) as f32 * 0.3).collect();
        let cfg = Sampling {
            seed: 5,
            temperature: 1.0,
            ..Sampling::default()
        };
        let scoped = Sampling {
            count_scope: PenaltyScope::Last(9),
            repetition_scope: PenaltyScope::Output,
            ..cfg.clone()
        };
        let mut a = sampler(&cfg, &[], &[]);
        let mut b = sampler(&scoped, &[1, 2, 3], &[4]);
        assert!(a.penalties.is_none() && b.penalties.is_none());
        for _ in 0..100 {
            assert_eq!(a.sample(&logits), b.sample(&logits));
        }
        assert_eq!(a.rng.0, b.rng.0);
    }

    /// Penalties so strong that every token already seen loses, under a
    /// constraint: the output is still within it, and what it chose counts.
    #[test]
    fn a_constraint_still_holds_under_strong_penalties() {
        struct Two {
            left: u32,
        }
        impl Constraint for Two {
            fn active(&self) -> bool {
                true
            }
            fn finished(&self) -> bool {
                self.left == 0
            }
            fn allows(&mut self, t: Token) -> bool {
                t < 2
            }
            fn allowed(&mut self) -> Vec<Token> {
                vec![0, 1]
            }
            fn accept(&mut self, _: Token) {
                self.left -= 1;
            }
        }
        for temperature in [0.0, 0.001] {
            let cfg = Sampling {
                temperature,
                seed: 3,
                ..greedy(100.0, 100.0, 1.0)
            };
            let mut s = sampler(&cfg, &[], &[]);
            let mut c = Two { left: 6 };
            let mut logits = [1.0; 300];
            logits[1] = 0.5;
            let out: Vec<_> = (0..6)
                .map(|_| s.next(&logits, Some(&mut c)).unwrap())
                .collect();
            // the penalties take turns between the two it allows
            assert_eq!(out, [0, 1, 0, 1, 0, 1], "temperature {temperature}");
        }
    }
}

#[cfg(test)]
mod constrained_tests {
    use std::sync::Arc;
    use std::time::Instant;

    use aie_constrain::{
        CallSyntax, Schema, Start, ThinkClose, ThinkingBudget, TokenConstraint, Tool, Vocab,
    };
    use serde_json::{Value, json};

    use super::test_sampler::plain;
    use super::*;

    const EOS: usize = 0;

    /// EOS, every byte, and some longer pieces; `extra` random words pad it
    /// to a real model's size.
    fn pieces(extra: usize) -> Vec<Vec<u8>> {
        let mut p = vec![b"<eos>".to_vec()];
        p.extend((0..=255u8).map(|b| vec![b]));
        for s in [
            "{\"", "\":", "\",\"", "\"}", "name", "age", "tags", "ok", ": ", ", ", "true", "false",
            "null", "```", "}\n", " \"", "[\"", "\"]", "12", ".5", "é",
        ] {
            p.push(s.as_bytes().to_vec());
        }
        let mut rng = Rng::new(5);
        for _ in 0..extra {
            let n = 2 + (rng.next_f64() * 7.0) as usize;
            let mut w = if rng.next_f64() < 0.5 {
                vec![b' ']
            } else {
                vec![]
            };
            w.extend((0..n).map(|_| b'a' + (rng.next_f64() * 26.0) as u8));
            // about as many as a real vocabulary has with quotes and such
            if rng.next_f64() < 0.1 {
                w.push(b'"');
            }
            p.push(w);
        }
        p
    }

    fn vocab(p: &[Vec<u8>]) -> Arc<Vocab> {
        Arc::new(Vocab::new(
            p.len(),
            |t, _| p[t as usize].clone(),
            |t| t as usize == EOS,
        ))
    }

    fn schema() -> Value {
        json!({
            "type": "object",
            "properties": {
                "name": { "type": "string" },
                "age": { "type": "integer" },
                "ok": { "type": "boolean" },
                "tags": { "type": "array", "items": { "type": "string" }, "maxItems": 3 }
            },
            "required": ["name", "age", "ok", "tags"],
            "additionalProperties": false
        })
    }

    fn random(rng: &mut Rng, n: usize) -> Vec<f32> {
        (0..n).map(|_| rng.next_f64() as f32 * 12.0).collect()
    }

    /// Greedy or random, the sampler writes the end of the reasoning at the
    /// budget, whatever the logits favour, and then goes on to the answer.
    #[test]
    fn a_thinking_budget_forces_the_close() {
        let mut p = pieces(0);
        let close = p.len() as Token;
        p.push(b"</think>".to_vec());
        let v = vocab(&p);
        let newline = Token::from(b'\n') + 1;
        // the newline, and a token for the sentence after it
        let sentence = Token::from(b'.') + 1;
        let tokenize = |s: &str| Some(vec![if s == "\n" { newline } else { sentence }]);
        let tags = Arc::new(ThinkClose::new(&v, false, tokenize).unwrap());
        for temperature in [0.0, 1.5] {
            let cfg = Sampling {
                temperature,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                seed: 4,
                ..Sampling::default()
            };
            let mut sampler = plain(&cfg);
            let answer = TokenConstraint::new(
                v.clone(),
                Schema::new(&json!({ "type": "boolean" })).unwrap(),
                Start::Reasoning,
                false,
            );
            let mut c = ThinkingBudget::new(
                v.clone(),
                tags.clone(),
                Some(Box::new(answer)),
                Start::Reasoning,
                5,
            );
            // a word that neither closes reasoning nor ends the reply
            let mut logits = vec![0.0; p.len()];
            logits[usize::from(b'a') + 1] = 30.0;
            let out: Vec<Token> = (0..8)
                .map(|_| sampler.next(&logits, Some(&mut c)).unwrap())
                .collect();
            assert_eq!(
                out[5..],
                [newline, sentence, close],
                "temperature {temperature}"
            );
            let mut text = Vec::new();
            while !c.finished() {
                let t = sampler.next(&logits, Some(&mut c)).unwrap();
                text.extend_from_slice(&p[t as usize]);
                assert!(text.len() <= 5);
            }
            assert!(text == b"true" || text == b"false", "{text:?}");
        }
    }

    #[test]
    fn random_logits_give_valid_json() {
        let p = pieces(0);
        let v = vocab(&p);
        let mut finished = 0;
        for (seed, (temperature, top_k, top_p, min_p)) in [
            (0.0, 40, 0.95, 0.05),
            (1.0, 40, 0.95, 0.05),
            (1.5, 0, 1.0, 0.0),
            (0.8, 1, 1.0, 0.0),
            (1.0, 0, 0.9, 0.0),
            (1.0, 100_000, 1.0, 0.1),
        ]
        .into_iter()
        .cycle()
        .take(120)
        .enumerate()
        {
            let cfg = Sampling {
                temperature,
                top_k,
                top_p,
                min_p,
                seed: seed as u32,
                ..Sampling::default()
            };
            let mut sampler = plain(&cfg);
            let mut c = TokenConstraint::new(
                v.clone(),
                Schema::new(&schema()).unwrap(),
                Start::Answer { may_think: false },
                false,
            );
            let mut rng = Rng::new(seed as u32 + 1000);
            let mut text = Vec::new();
            for _ in 0..3000 {
                let logits = random(&mut rng, p.len() + 8);
                let t = sampler.next(&logits, Some(&mut c)).expect("no way on") as usize;
                if t == EOS {
                    break;
                }
                text.extend_from_slice(&p[t]);
                if c.finished() {
                    break;
                }
            }
            // random text may never close a string; what closes must be right
            if !c.finished() {
                continue;
            }
            finished += 1;
            let got: Value = serde_json::from_slice(&text)
                .unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&text)));
            assert!(got["name"].is_string(), "{got}");
            assert!(got["age"].is_i64() || got["age"].is_u64(), "{got}");
            assert!(got["ok"].is_boolean(), "{got}");
            let tags = got["tags"].as_array().unwrap();
            assert!(
                tags.len() <= 3 && tags.iter().all(Value::is_string),
                "{got}"
            );
            assert_eq!(got.as_object().unwrap().len(), 4);
        }
        assert!(finished > 60, "only {finished} finished");
    }

    /// A call the model chooses to make under `auto`, of a `strict` tool:
    /// whatever the logits say inside it, its arguments keep the schema.
    #[test]
    fn a_strict_call_under_auto_keeps_its_schema() {
        let mut p = pieces(0);
        let (open, close) = (p.len(), p.len() + 1);
        p.push(b"<tool_call>".to_vec());
        p.push(b"</tool_call>".to_vec());
        let v = vocab(&p);
        let parameters = json!({ "type": "object", "additionalProperties": false,
            "required": ["n"],
            "properties": { "n": { "type": "integer", "minimum": 3, "maximum": 7 } } });
        let tools = [Tool {
            name: "f",
            parameters: &parameters,
            strict: true,
        }];
        let calls = Schema::tool_calls(CallSyntax::Json, &tools, false).unwrap();
        for seed in 0..20 {
            let cfg = Sampling {
                seed,
                ..Sampling::default()
            };
            let mut sampler = plain(&cfg);
            let mut c = TokenConstraint::strict_calls(v.clone(), calls.clone(), Start::Reasoning);
            let mut rng = Rng::new(seed + 50);
            // the model closes no reasoning it didn't open here
            c.accept(p.iter().position(|x| x == b"<eos>").unwrap() as Token);
            for b in b"</think>" {
                c.accept(Token::from(*b) + 1);
            }
            // left to itself it opens a call
            let mut logits = random(&mut rng, p.len());
            logits[open] = 100.0;
            assert_eq!(sampler.next(&logits, Some(&mut c)), Some(open as Token));
            // and starts the call, which holds it from here
            for b in b"\n{" {
                let mut logits = random(&mut rng, p.len());
                let t = Token::from(*b) + 1;
                logits[t as usize] = 100.0;
                assert_eq!(sampler.next(&logits, Some(&mut c)), Some(t));
            }
            let mut text = b"{".to_vec();
            loop {
                let mut logits = random(&mut rng, p.len());
                logits[close] = 100.0;
                let t = sampler.next(&logits, Some(&mut c)).expect("no way on") as usize;
                if t == close {
                    break;
                }
                text.extend_from_slice(&p[t]);
                assert!(text.len() < 200, "{}", String::from_utf8_lossy(&text));
            }
            let call: Value = serde_json::from_slice(text.trim_ascii()).unwrap();
            let n = call["arguments"]["n"].as_i64().unwrap();
            assert!(call["name"] == "f" && (3..=7).contains(&n), "{call}");
            assert!(!c.active() && !c.finished());
        }
    }

    /// A pattern no check of the schema refuses, but no call can satisfy:
    /// an XML call's text may not hold the closing tag it has to be.
    #[test]
    fn a_dead_end_gives_no_token() {
        let p = pieces(0);
        let parameters = json!({ "type": "object", "additionalProperties": false,
            "required": ["s"],
            "properties": { "s": { "type": "string", "pattern": "^</parameter>$" } } });
        let tools = [Tool {
            name: "f",
            parameters: &parameters,
            strict: true,
        }];
        let calls = Schema::tool_calls(CallSyntax::Xml, &tools, false).unwrap();
        let start = Start::Answer { may_think: false };
        for temperature in [0.0, 1.0] {
            let cfg = Sampling {
                temperature,
                ..Sampling::default()
            };
            let mut sampler = plain(&cfg);
            let mut c = TokenConstraint::tool_calls(vocab(&p), calls.clone(), start);
            let mut rng = Rng::new(1);
            let mut text = Vec::new();
            while let Some(t) = sampler.next(&random(&mut rng, p.len()), Some(&mut c)) {
                text.extend_from_slice(&p[t as usize]);
                assert!(
                    t as usize != EOS && text.len() < 200,
                    "{t} {}",
                    String::from_utf8_lossy(&text)
                );
            }
            assert!(text.ends_with(b"</parameter"), "{text:?}");
            assert!(!c.finished());
        }
    }

    #[test]
    fn a_constraint_that_allows_the_choice_changes_nothing() {
        let p = pieces(0);
        let mut c = TokenConstraint::new(vocab(&p), Schema::json_object(), Start::Reasoning, false);
        let cfg = Sampling {
            seed: 3,
            ..Sampling::default()
        };
        let (mut a, mut b) = (plain(&cfg), plain(&cfg));
        let logits = random(&mut Rng::new(2), p.len());
        for _ in 0..20 {
            // reasoning: nothing is masked, and EOS (id 0) is left to chance
            assert_eq!(a.next(&logits, Some(&mut c)), Some(b.sample(&logits)));
        }
    }

    /// `cargo test --release -p aie-candle constraint_speed -- --ignored --nocapture`
    #[test]
    #[ignore = "a timing, not a check of behaviour"]
    fn constraint_speed() {
        let p = pieces(248_000 - 278);
        let started = Instant::now();
        let v = vocab(&p);
        println!(
            "vocabulary of {}: built in {:.0?}",
            p.len(),
            started.elapsed()
        );
        let cfg = Sampling {
            seed: 1,
            ..Sampling::default()
        };
        let logits = random(&mut Rng::new(9), p.len());
        let id = |s: &str| p.iter().position(|x| x == s.as_bytes()).unwrap();
        for (name, before) in [
            ("before the object", vec![]),
            ("at a key", vec!["{\""]),
            ("at a colon", vec!["{\"", "name", "\""]),
            ("inside a string", vec!["{\"", "name", "\":", " \""]),
        ] {
            let mut c = TokenConstraint::new(
                v.clone(),
                Schema::new(&schema()).unwrap(),
                Start::Answer { may_think: false },
                false,
            );
            for s in &before {
                c.accept(id(s) as Token);
            }
            let time = |c: &mut TokenConstraint, logits: &[f32]| {
                let mut s = plain(&cfg);
                let start = Instant::now();
                for _ in 0..100 {
                    s.sample_within(std::hint::black_box(logits), c).unwrap();
                }
                start.elapsed().as_secs_f64() * 10.0
            };
            let typical = time(&mut c, &logits);
            let free = {
                let mut s = plain(&cfg);
                let start = Instant::now();
                for _ in 0..100 {
                    s.sample(std::hint::black_box(&logits));
                }
                start.elapsed().as_secs_f64() * 10.0
            };
            // the worst case: the likeliest tokens are all refused, and the
            // whole vocabulary is walked
            // the first walk for a state; a second in the same state is cached
            let mut fresh = TokenConstraint::new(
                v.clone(),
                Schema::new(&schema()).unwrap(),
                Start::Answer { may_think: false },
                false,
            );
            for s in &before {
                fresh.accept(id(s) as Token);
            }
            let start = Instant::now();
            let n = fresh.allowed().len();
            let worst = start.elapsed().as_secs_f64() * 1e3;
            let start = Instant::now();
            for _ in 0..20 {
                fresh.allowed();
            }
            let cached = start.elapsed().as_secs_f64() * 50.0;
            println!(
                "{name:20} unconstrained {free:.3} ms, constrained {typical:.3} ms, \
                 full walk {worst:.3} ms, cached {cached:.3} ms ({n} allowed)"
            );
        }
    }
}
