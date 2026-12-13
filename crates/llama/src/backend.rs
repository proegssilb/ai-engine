//! llama.cpp behind the engine-neutral traits in `aie-backend`. Plain
//! delegation, no `unsafe`: the FFI stays in `model.rs` and `context.rs`.

use crate::{Context, Model};
use aie_backend::{Generation, Result, Sampling, Token};

impl aie_backend::Model for Model {
    fn tokenize(&self, text: &str, special: bool) -> Result<Vec<Token>> {
        Model::tokenize(self, text, special).map_err(|e| e.to_string().into())
    }

    fn piece(&self, token: Token, special: bool) -> Vec<u8> {
        self.piece_special(token, special)
    }
}

impl aie_backend::Session for Context {
    fn n_ctx(&self) -> u32 {
        Context::n_ctx(self)
    }

    fn clear(&mut self) {
        Context::clear(self)
    }

    fn generate(
        &mut self,
        prompt: &[Token],
        max_tokens: usize,
        sampling: &Sampling,
        on_token: &mut dyn FnMut(Token) -> bool,
    ) -> Result<Generation> {
        Context::generate(self, prompt, max_tokens, sampling, on_token)
            .map_err(|e| e.to_string().into())
    }
}
