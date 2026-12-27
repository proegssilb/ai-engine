//! The flow language model: a transformer over the voice prompt, the text and
//! the audio latents so far, and the head that turns its state and noise into
//! the next latent in one Lagrangian self-distillation step.

use super::config::Config;
use super::layers::{Linear, Source, Transformer};
use crate::error::{Result, model_err};
use candle_core::{D, Tensor};
use candle_nn::ops::silu;
use candle_nn::{LayerNorm, Module};

struct Block {
    norm: LayerNorm,
    linear0: Linear,
    linear2: Linear,
}

struct Head {
    cond_embed: Linear,
    input_proj: Linear,
    blocks: Vec<Block>,
    last: Linear,
    /// Every block's adaLN projection and the last layer's, side by side, so
    /// that one product gives all shifts, scales and gates.
    modulation: Linear,
    /// The mean of the embeddings of the times 0 and 1, `[1, flow_dim]`.
    time: Tensor,
}

pub(super) struct Flow {
    pub transformer: Transformer,
    pub text: Tensor,
    speaker: Linear,
    input: Linear,
    /// What the speaker count and a duration change of zero add to every
    /// audio frame's input, `[1, d_model]`.
    condition: Tensor,
    /// `[1, latent]`
    pub bos: Tensor,
    pub mean: Tensor,
    pub std: Tensor,
    out_norm: LayerNorm,
    eos: Linear,
    head: Head,
}

fn modulate(x: &Tensor, shift: &Tensor, scale: &Tensor) -> Result<Tensor> {
    Ok(((x * (scale + 1.0)?)? + shift)?)
}

impl Head {
    fn load(s: &mut Source, cfg: &Config) -> Result<Head> {
        let p = "flow_lm.flow_net";
        let (d, latent, depth) = (cfg.flow_dim, cfg.latent, cfg.flow_depth);
        let mut blocks = Vec::with_capacity(depth);
        let mut weights = Vec::new();
        let mut biases = Vec::new();
        for i in 0..depth {
            let p = format!("{p}.res_blocks.{i}");
            blocks.push(Block {
                norm: s.norm(&format!("{p}.in_ln"), d, 1e-6)?,
                linear0: s.linear(&format!("{p}.mlp.0"), d, d)?,
                linear2: s.linear(&format!("{p}.mlp.2"), d, d)?,
            });
            let ada = format!("{p}.adaLN_modulation.1");
            weights.push(s.transposed(&format!("{ada}.weight"), 3 * d, d)?);
            biases.push(s.load(&format!("{ada}.bias"), &[3 * d])?);
        }
        let ada = format!("{p}.final_layer.adaLN_modulation.1");
        weights.push(s.transposed(&format!("{ada}.weight"), 2 * d, d)?);
        biases.push(s.load(&format!("{ada}.bias"), &[2 * d])?);
        let cond_embed = s.linear(&format!("{p}.cond_embed"), cfg.flow.d_model, d)?;
        let input_proj = s.linear(&format!("{p}.input_proj"), latent, d)?;
        let last = s.linear(&format!("{p}.final_layer.linear"), d, latent)?;

        // with one step, the start and target times are always 0 and 1
        let mut embeddings = Vec::new();
        for (i, t) in [0.0, 1.0].into_iter().enumerate() {
            let p = format!("{p}.time_embed.{i}");
            let name = format!("{p}.freqs");
            let half = s.weights.shape(&name).map_or(0, |shape| {
                shape.iter().fold(1, |n: usize, &d| n.saturating_mul(d))
            });
            if half == 0 || half > 1 << 12 {
                return model_err(format!("tensor {name} is missing or the wrong size"));
            }
            let freqs = s.load(&name, &[half])?;
            let linear0 = s.linear(&format!("{p}.mlp.0"), 2 * half, d)?;
            let linear2 = s.linear(&format!("{p}.mlp.2"), d, d)?;
            let alpha = s.load(&format!("{p}.mlp.3.alpha"), &[d])?;
            if !s.plan {
                let args = (freqs.reshape((1, half))? * t)?;
                let x = Tensor::cat(&[args.cos()?, args.sin()?], 1)?;
                let x = linear2.forward(&silu(&linear0.forward(&x)?)?)?;
                // uncentred RMS norm, as audiocraft computes it
                let scale = (x.sqr()?.mean_keepdim(D::Minus1)? + 1e-5)?
                    .sqrt()?
                    .recip()?;
                embeddings.push(x.broadcast_mul(&alpha)?.broadcast_mul(&scale)?);
            }
        }
        let (modulation, time) = if s.plan {
            (None, Tensor::zeros((), candle_core::DType::F32, s.device)?)
        } else {
            (
                Some(Linear {
                    weight: Tensor::cat(&weights, 1)?.contiguous()?,
                    bias: Some(Tensor::cat(&biases, 0)?),
                }),
                ((&embeddings[0] + &embeddings[1])? * 0.5)?,
            )
        };
        Ok(Head {
            cond_embed,
            input_proj,
            blocks,
            last,
            modulation: modulation.unwrap_or(Linear {
                weight: time.clone(),
                bias: None,
            }),
            time,
        })
    }

    /// The latent `[1, latent]` for a state `c` `[1, d_model]` and noise of
    /// the latent's size.
    fn sample(&self, c: &Tensor, noise: &Tensor) -> Result<Tensor> {
        let y = (self.cond_embed.forward(c)? + &self.time)?;
        let modulation = self.modulation.forward(&silu(&y)?)?;
        let d = y.dim(1)?;
        let part = |i: usize| modulation.narrow(1, i * d, d);
        let mut x = self.input_proj.forward(noise)?;
        for (i, b) in self.blocks.iter().enumerate() {
            let h = modulate(&b.norm.forward(&x)?, &part(3 * i)?, &part(3 * i + 1)?)?;
            let h = b.linear2.forward(&silu(&b.linear0.forward(&h)?)?)?;
            x = (x + (part(3 * i + 2)? * h)?)?;
        }
        let n = 3 * self.blocks.len();
        // a layer norm without weights
        let mean = x.mean_keepdim(D::Minus1)?;
        let centred = x.broadcast_sub(&mean)?;
        let scale = (centred.sqr()?.mean_keepdim(D::Minus1)? + 1e-6)?
            .sqrt()?
            .recip()?;
        let x = centred.broadcast_mul(&scale)?;
        let x = modulate(&x, &part(n)?, &part(n + 1)?)?;
        Ok((noise + self.last.forward(&x)?)?)
    }
}

impl Flow {
    /// The width of a voice file's frames.
    pub fn speaker_dim(weights: &crate::weights::Weights) -> Result<usize> {
        let name = "flow_lm.condition_provider.conditioners.speaker_wavs.output_proj.weight";
        match weights.shape(name) {
            Some(&[_, n]) if n > 0 && n <= 1 << 14 => Ok(n),
            _ => model_err(format!("tensor {name} is missing or not a matrix")),
        }
    }

    pub fn load(s: &mut Source, cfg: &Config) -> Result<Flow> {
        let p = "flow_lm.condition_provider.conditioners";
        let (d, latent) = (cfg.flow.d_model, cfg.latent);
        let text = s.load(
            &format!("{p}.transcript_in_segment.embed.weight"),
            &[cfg.text_rows, d],
        )?;
        s.absent(&format!("{p}.transcript_in_segment.output_proj.weight"))?;
        let speaker_dim = Flow::speaker_dim(s.weights)?;
        let speaker = s.linear(&format!("{p}.speaker_wavs.output_proj"), speaker_dim, d)?;
        let speakers = s.load(
            &format!("{p}.num_speakers.embed.weight"),
            &[cfg.speakers_rows, cfg.speakers_dim],
        )?;
        let speakers_proj = s.linear(
            &format!("{p}.num_speakers.output_proj"),
            cfg.speakers_dim,
            d,
        )?;
        let duration_proj = s.linear(
            &format!("{p}.duration_delta.output_proj"),
            cfg.duration_dim,
            d,
        )?;
        let condition = if s.plan {
            text.clone()
        } else {
            let row = speakers.narrow(0, cfg.speakers_value, 1)?.contiguous()?;
            // the sinusoidal embedding of zero: cosines of one, sines of zero
            let half = cfg.duration_dim / 2;
            let mut duration = vec![0.0f32; cfg.duration_dim];
            duration[..half].fill(1.0);
            let duration = Tensor::from_vec(duration, (1, cfg.duration_dim), s.device)?;
            (speakers_proj.forward(&row)? + duration_proj.forward(&duration)?)?
        };
        let row = |t: Tensor, plan: bool| -> Result<Tensor> {
            Ok(if plan { t } else { t.reshape((1, latent))? })
        };
        let bos = s.load("flow_lm.bos_emb", &[latent])?;
        let mean = s.load("flow_lm.emb_mean", &[latent])?;
        let std = s.load("flow_lm.emb_std", &[latent])?;
        Ok(Flow {
            transformer: Transformer::load(s, "flow_lm.transformer", &cfg.flow, None)?,
            text,
            speaker,
            input: s.linear("flow_lm.input_linear", latent, d)?,
            condition,
            bos: row(bos, s.plan)?,
            mean: row(mean, s.plan)?,
            std: row(std, s.plan)?,
            out_norm: s.norm("flow_lm.out_norm", d, 1e-5)?,
            eos: s.linear("flow_lm.out_eos", d, 1)?,
            head: Head::load(s, cfg)?,
        })
    }

    /// A voice's latents `[1, speaker_dim, frames]` in the model's embedding
    /// space, `[frames, d_model]`.
    pub fn voice_prompt(&self, wavs: &Tensor) -> Result<Tensor> {
        let frames = wavs.squeeze(0)?.t()?.contiguous()?;
        self.speaker.forward(&frames)
    }

    /// The transformer's input for the latent before the one wanted.
    pub fn audio_input(&self, latent: &Tensor) -> Result<Tensor> {
        Ok((self.input.forward(latent)? + &self.condition)?)
    }

    /// The transformer's states after the final norm.
    pub fn normed(&self, states: &Tensor) -> Result<Tensor> {
        Ok(self.out_norm.forward(states)?)
    }

    /// The end-of-speech logit and the latent `[1, latent]` for the
    /// transformer's last state `[1, d_model]`.
    pub fn output(&self, state: &Tensor, noise: &Tensor) -> Result<(f32, Tensor)> {
        let h = self.normed(state)?;
        let eos = self.eos.forward(&h)?.flatten_all()?.to_vec1::<f32>()?[0];
        Ok((eos, self.head.sample(&h, noise)?))
    }
}
