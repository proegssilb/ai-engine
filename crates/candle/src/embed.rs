//! Embeddings: the last token's hidden state after the final norm, of a
//! causal model with last-token pooling (anything else is refused at load,
//! see `config`). Not normalized.
//!
//! Short inputs are packed into one forward pass; an input longer than a
//! prefill chunk runs alone, in chunks. Each such group gets a KV pool of
//! its own, the size of its tokens, dropped when the group is done.

use crate::kv::{BLOCK_SIZE, SeqKv};
use crate::weights::{SeqWork, Want, Weights};
use crate::{Engine, Model, err};
use aie_backend::{Error, Result, Token};
use std::ops::Range;

/// Cut inputs of these `lengths` into runs, in order: each at most `chunk`
/// tokens, and at most `chunk` positions of KV cache (rounded up to whole
/// blocks, of which every input takes its own). A longer input is alone.
fn pack(lengths: &[usize], chunk: usize) -> Vec<Range<usize>> {
    let room = chunk.next_multiple_of(BLOCK_SIZE);
    let mut groups = Vec::new();
    let (mut start, mut tokens, mut positions) = (0, 0, 0);
    for (i, &n) in lengths.iter().enumerate() {
        let taken = n.next_multiple_of(BLOCK_SIZE);
        if i > start && (tokens + n > chunk || positions + taken > room) {
            groups.push(start..i);
            (start, tokens, positions) = (i, 0, 0);
        }
        tokens += n;
        positions += taken;
    }
    if start < lengths.len() {
        groups.push(start..lengths.len());
    }
    groups
}

/// One run of [`pack`]'s.
fn embed_group(
    w: &Weights,
    ids: &[Vec<u32>],
    chunk: usize,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> candle_core::Result<Option<Vec<Vec<f32>>>> {
    let blocks = ids.iter().map(|i| i.len().div_ceil(BLOCK_SIZE)).sum();
    let mut pool = w.new_pool(blocks, 1)?;
    let mut seqs: Vec<SeqKv> = ids.iter().map(|_| SeqKv::new()).collect();
    // only an input on its own can be longer than one step
    let steps = match ids {
        [one] => one.len().div_ceil(chunk),
        _ => 1,
    };
    let mut out = Vec::new();
    for step in 0..steps {
        if cancelled() {
            return Ok(None);
        }
        let last = step + 1 == steps;
        let mut work: Vec<SeqWork> = seqs
            .iter_mut()
            .zip(ids)
            .map(|(kv, tokens)| SeqWork {
                kv,
                tokens: if steps == 1 {
                    tokens
                } else {
                    let from = step * chunk;
                    &tokens[from..tokens.len().min(from + chunk)]
                },
                want: if last { Want::Hidden } else { Want::Nothing },
            })
            .collect();
        out = w.forward_batch(&mut pool, &mut work, usize::MAX)?;
    }
    out.into_iter()
        .map(|v| v.ok_or_else(|| candle_core::Error::msg("the model gave no hidden state")))
        .collect::<candle_core::Result<Vec<_>>>()
        .map(Some)
}

impl Model {
    /// Whether this is an embedding model: [`embed`](Self::embed) works on
    /// it (and its logits mean nothing).
    pub fn embeds(&self) -> bool {
        self.embeds
    }

    /// The runs of inputs (of these lengths in tokens) that share a forward
    /// pass. [`embed`](Self::embed) does this itself; a caller that wants
    /// to do other work in between calls it once per run.
    pub fn embed_groups(&self, lengths: &[usize]) -> Vec<Range<usize>> {
        pack(lengths, self.prefill_chunk)
    }

    /// One embedding per input, in order: `n_embd` values each, the same
    /// whatever else is in `inputs`. Each input is its tokens as they are
    /// (the caller adds BOS or EOS), at least one. `cancelled` is asked
    /// before every forward pass; once it says yes the result is `None`.
    /// A value that isn't finite is an error.
    pub fn embed(
        &self,
        inputs: &[&[Token]],
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Result<Option<Vec<Vec<f32>>>> {
        self.embed_in_chunks(inputs, self.prefill_chunk, cancelled)
    }

    /// [`embed`](Self::embed) with a prefill chunk of any size, for tests:
    /// loading refuses chunks as small as the tiny test models need.
    #[doc(hidden)]
    pub fn embed_in_chunks(
        &self,
        inputs: &[&[Token]],
        chunk: usize,
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Result<Option<Vec<Vec<f32>>>> {
        let chunk = chunk.max(1);
        if !self.embeds {
            return Err(Error("this isn't an embedding model".into()));
        }
        let Engine::Own(w) = &self.engine else {
            return Err(Error("embeddings need the engine's own model code".into()));
        };
        let n_vocab = self.tokenizer.n_vocab();
        let mut ids = Vec::with_capacity(inputs.len());
        for input in inputs {
            if input.is_empty() {
                return Err(Error("an input has no tokens".into()));
            }
            let checked = input.iter().map(|&t| match u32::try_from(t) {
                Ok(id) if (id as usize) < n_vocab => Ok(id),
                _ => Err(Error(format!("token {t} is outside the vocabulary"))),
            });
            ids.push(checked.collect::<Result<Vec<u32>>>()?);
        }
        let lengths: Vec<usize> = ids.iter().map(Vec::len).collect();
        let mut out = Vec::with_capacity(ids.len());
        for group in pack(&lengths, chunk) {
            match self.run(|| embed_group(w, &ids[group], chunk, cancelled)) {
                Ok(Some(vectors)) => out.extend(vectors),
                Ok(None) => return Ok(None),
                Err(e) => {
                    let e = err(e);
                    // the group's pool is gone by now
                    if e.is_out_of_memory() {
                        self.free_for_retry();
                    }
                    return Err(e);
                }
            }
        }
        if out.iter().flatten().any(|v| !v.is_finite()) {
            return Err(Error(
                "the model gave an embedding with values that aren't finite".into(),
            ));
        }
        Ok(Some(out))
    }
}

#[cfg(test)]
mod tests {
    use super::pack;
    use crate::kv::SeqKv;
    use crate::weights::{SeqWork, Want};
    use crate::{Engine, LoadOptions, Model};

    /// One step whose sequences want different things gives each what it
    /// would get on its own.
    #[test]
    fn a_step_can_mix_what_its_sequences_want() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/goldens/tiny-qwen3.gguf");
        let model = Model::load(&path, &LoadOptions::with_threads(1)).unwrap();
        let Engine::Own(w) = &model.engine else {
            panic!("our own code");
        };
        let tokens = [5u32, 9, 100, 7, 3];
        let step = |wants: &[Want]| {
            let mut pool = w.new_pool(wants.len(), 1).unwrap();
            let mut seqs: Vec<SeqKv> = wants.iter().map(|_| SeqKv::new()).collect();
            let mut work: Vec<SeqWork> = seqs
                .iter_mut()
                .zip(wants)
                .map(|(kv, &want)| SeqWork {
                    kv,
                    tokens: &tokens,
                    want,
                })
                .collect();
            w.forward_batch(&mut pool, &mut work, usize::MAX).unwrap()
        };
        let logits = step(&[Want::Logits]).remove(0).unwrap();
        let hidden = step(&[Want::Hidden]).remove(0).unwrap();
        assert_eq!((logits.len(), hidden.len()), (512, 64));
        let mixed = step(&[Want::Hidden, Want::Nothing, Want::Logits, Want::Hidden]);
        assert!(mixed[1].is_none());
        for (at, alone) in [(0, &hidden), (2, &logits), (3, &hidden)] {
            let got = mixed[at].as_ref().unwrap();
            assert_eq!(got.len(), alone.len());
            let close = |(a, b): (&f32, &f32)| (a - b).abs() <= 1e-6 + 1e-6 * b.abs();
            assert!(got.iter().zip(alone).all(close), "sequence {at}");
        }
    }

    #[test]
    fn inputs_are_packed_by_tokens_and_by_blocks() {
        assert!(pack(&[], 64).is_empty());
        assert_eq!(pack(&[30, 30, 4], 64), [0..2, 2..3]);
        // one token takes a whole block: four to a chunk of 64
        assert_eq!(pack(&[1; 9], 64), [0..4, 4..8, 8..9]);
        // a long input is alone
        assert_eq!(pack(&[5, 200, 5, 5], 64), [0..1, 1..2, 2..4]);
        assert_eq!(pack(&[64, 64], 64), [0..1, 1..2]);
    }
}
