//! The LSTM prediction network, the joint network and greedy TDT decoding,
//! all in F32.

use super::config::Config;
use super::encoder::Source;
use crate::error::{Result, check, model_err};
use candle_core::{DType, Device, Tensor};
use candle_nn::ops::sigmoid;
use candle_nn::{Linear, Module};

struct Lstm {
    /// `[inputs, 4 * hidden]`: the gates i, f, g, o side by side.
    input: Tensor,
    recurrent: Tensor,
    /// Both biases summed, `[1, 4 * hidden]`.
    bias: Tensor,
}

impl Lstm {
    fn load(s: &mut Source, layer: usize, d: usize) -> Result<Lstm> {
        let name = |p: &str| format!("decoder.lstm.{p}_l{layer}");
        let weight = |s: &mut Source, p: &str| {
            s.derive(&[(&name(p), &[4 * d, d])], &[d, 4 * d], DType::F32, |t| {
                Ok(t[0].t()?.contiguous()?)
            })
        };
        let input = weight(s, "weight_ih")?;
        let recurrent = weight(s, "weight_hh")?;
        let (a, b) = (name("bias_ih"), name("bias_hh"));
        let bias = s.derive(
            &[(&a, &[4 * d]), (&b, &[4 * d])],
            &[1, 4 * d],
            DType::F32,
            |t| Ok((&t[0] + &t[1])?.unsqueeze(0)?),
        )?;
        Ok(Lstm {
            input,
            recurrent,
            bias,
        })
    }

    /// One step of `[1, d]`, updating `h` and `c`.
    fn step(&self, x: &Tensor, h: &mut Tensor, c: &mut Tensor) -> Result<()> {
        let d = h.dim(1)?;
        let gates = ((x.matmul(&self.input)? + h.matmul(&self.recurrent)?)? + &self.bias)?;
        let gate = |i: usize| gates.narrow(1, i * d, d)?.contiguous();
        let keep = (sigmoid(&gate(1)?)? * &*c)?;
        *c = (keep + (sigmoid(&gate(0)?)? * gate(2)?.tanh()?)?)?;
        *h = (sigmoid(&gate(3)?)? * c.tanh()?)?;
        Ok(())
    }
}

/// A token the model said.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Token {
    pub id: u32,
    /// The encoder frame it was said on, from the start of the recording.
    pub frame: usize,
    /// Frames it lasts, as predicted.
    pub duration: usize,
    pub logprob: f32,
}

/// The prediction network's state and the frame pointer; they carry over from
/// one window of audio to the next.
pub(super) struct State {
    hidden: Vec<Tensor>,
    cell: Vec<Tensor>,
    /// The prediction network's output, `[1, d]`.
    output: Tensor,
    pub frame: usize,
    /// Tokens said on this frame so far.
    on_frame: usize,
}

impl State {
    /// Moves on to `frame` without decoding what lies before it.
    pub fn skip_to(&mut self, frame: usize) {
        if frame > self.frame {
            self.frame = frame;
            self.on_frame = 0;
        }
    }
}

pub(super) struct Decoder {
    projector: Linear,
    /// `[vocab, d]`.
    embedding: Tensor,
    lstm: Vec<Lstm>,
    output: Linear,
    joint: Linear,
    vocab: usize,
    durations: usize,
    blank: u32,
    max_symbols: usize,
    hidden: usize,
    device: Device,
}

impl Decoder {
    pub fn load(s: &mut Source, c: &Config) -> Result<Decoder> {
        let d = c.decoder_hidden;
        let projector = s.linear("encoder_projector", (c.hidden, d), true, DType::F32)?;
        let embedding = s.load("decoder.embedding.weight", &[c.vocab, d], DType::F32)?;
        let lstm = (0..c.decoder_layers)
            .map(|i| Lstm::load(s, i, d))
            .collect::<Result<Vec<_>>>()?;
        Ok(Decoder {
            projector,
            embedding,
            lstm,
            output: s.linear("decoder.decoder_projector", (d, d), true, DType::F32)?,
            joint: s.linear("joint.head", (d, c.vocab + c.durations), true, DType::F32)?,
            vocab: c.vocab,
            durations: c.durations,
            blank: c.blank,
            max_symbols: c.max_symbols,
            hidden: d,
            device: s.device.clone(),
        })
    }

    /// The encoder's output, projected for the joint network.
    pub fn project(&self, encoded: &Tensor) -> Result<Tensor> {
        Ok(self.projector.forward(&encoded.to_dtype(DType::F32)?)?)
    }

    /// Feeds `token` to the prediction network.
    fn predict(&self, token: u32, state: &mut State) -> Result<()> {
        let id = Tensor::from_slice(&[token], 1, &self.device)?;
        let mut x = self.embedding.index_select(&id, 0)?;
        for ((layer, h), c) in self.lstm.iter().zip(&mut state.hidden).zip(&mut state.cell) {
            layer.step(&x, h, c)?;
            x = h.clone();
        }
        state.output = self.output.forward(&x)?;
        Ok(())
    }

    /// Before any audio: the network has seen a blank.
    pub fn start(&self) -> Result<State> {
        let zeros = Tensor::zeros((1, self.hidden), DType::F32, &self.device)?;
        let mut state = State {
            hidden: vec![zeros.clone(); self.lstm.len()],
            cell: vec![zeros.clone(); self.lstm.len()],
            output: zeros,
            frame: 0,
            on_frame: 0,
        };
        self.predict(self.blank, &mut state)?;
        Ok(state)
    }

    /// Greedy decoding from `state.frame` while it is below `until`.
    /// `projected` holds the frames from `first` on. `tap` sees each step's
    /// logits.
    pub fn decode(
        &self,
        projected: &Tensor,
        (first, until): (usize, usize),
        state: &mut State,
        cancelled: &dyn Fn() -> bool,
        emit: &mut dyn FnMut(Token) -> Result<()>,
        tap: &mut dyn FnMut(&[f32]),
    ) -> Result<()> {
        let until = until.min(first + projected.dim(0)?);
        while state.frame < until {
            check(cancelled)?;
            let frame = state.frame.saturating_sub(first);
            let joined = (projected.narrow(0, frame, 1)? + &state.output)?.relu()?;
            let logits: Vec<f32> = self.joint.forward(&joined)?.flatten_all()?.to_vec1()?;
            tap(&logits);
            if logits.iter().any(|v| !v.is_finite()) {
                return model_err("the model's output isn't a number");
            }
            let (tokens, durations) = logits.split_at(self.vocab);
            let id = argmax(tokens);
            let duration = argmax(durations).min(self.durations - 1);
            let mut advance = duration;
            if id as u32 == self.blank {
                advance = advance.max(1);
            } else {
                emit(Token {
                    id: id as u32,
                    frame: state.frame,
                    duration,
                    logprob: log_probability(tokens, id),
                })?;
                self.predict(id as u32, state)?;
                state.on_frame += 1;
                // NeMo's limit on the symbols of one frame
                if advance == 0 && state.on_frame >= self.max_symbols {
                    advance = 1;
                }
            }
            if advance > 0 {
                state.frame += advance;
                state.on_frame = 0;
            }
        }
        Ok(())
    }
}

/// The first of the largest values.
fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    best
}

fn log_probability(logits: &[f32], id: usize) -> f32 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = logits.iter().map(|&v| (v - max).exp()).sum();
    logits[id] - max - sum.ln()
}
