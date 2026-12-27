//! What is done to a request's text before the network sees it: the
//! publisher's normalisation, its prompt preparation and its chunking, and the
//! checkpoint's tokenizer. Ported from Ollama's `mlxrunner/model/phonon`
//! (`text.go`, `normalize.go`, `rewrite.go`), which follows `xn-ptts`.
//!
//! Ollama is under the MIT license:
//!
//! Copyright (c) Ollama
//!
//! Permission is hereby granted, free of charge, to any person obtaining a copy
//! of this software and associated documentation files (the "Software"), to deal
//! in the Software without restriction, including without limitation the rights
//! to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//! copies of the Software, and to permit persons to whom the Software is
//! furnished to do so, subject to the following conditions:
//!
//! The above copyright notice and this permission notice shall be included in all
//! copies or substantial portions of the Software.
//!
//! THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//! IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//! FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//! AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//! LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//! OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//! SOFTWARE.

mod normalize;
mod rewrite;
mod tokenizer;
mod unicode;

#[cfg(test)]
mod tests;

pub(crate) use normalize::normalize;
pub(crate) use tokenizer::{MAX_TOKENS, Unigram};
pub(crate) use unicode::fold_name;

/// The words of `text`, one space apart, capitalised and ending in
/// punctuation, as the reference `prepare_text_prompt` leaves them; and the
/// frames to generate after the model signals the end of speech. `None` if
/// there is nothing to say.
pub(crate) fn prepare(text: &str) -> Option<(String, usize)> {
    let words: Vec<&str> = text.split_whitespace().collect();
    let tail = if words.len() <= 4 { 3 } else { 1 };
    let joined = words.join(" ");
    let mut chars = joined.chars();
    let first = chars.next()?;
    let mut out: String = first.to_uppercase().collect();
    out.push_str(chars.as_str());
    if out.chars().next_back().is_some_and(char::is_alphanumeric) {
        out.push('.');
    }
    Some((out, tail))
}
