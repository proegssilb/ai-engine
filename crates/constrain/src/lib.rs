//! Constrained decoding: keep a model's output to a JSON object, or to a
//! JSON Schema, by allowing only tokens whose bytes can continue it
//! (Ollama's `format`, OpenAI's `response_format`).
//!
//! - [`Schema`] compiles the supported subset of JSON Schema, and refuses
//!   what it can't enforce.
//! - [`Schema::tool_calls`] compiles a forced tool call (`tool_choice`).
//! - [`Matcher`] is the byte-level automaton for one output.
//! - [`Vocab`] and [`TokenConstraint`] turn it into a token mask that any
//!   backend's sampler can use through [`aie_backend::Constraint`].
//!
//! Written here rather than taken from a crate: llguidance and outlines-core
//! would both bring `unsafe` code (and outlines-core a C regex library).

#![forbid(unsafe_code)]

mod calls;
mod matcher;
mod schema;
mod strict;
mod tokens;

pub use calls::{
    CALL_CLOSE, CALL_OPEN, CallSyntax, FUNCTION_OPEN, MAX_TOOLS, PARAMETER_CLOSE, PARAMETER_OPEN,
    Tool,
};
pub use matcher::Matcher;
pub use schema::Schema;
pub use strict::{check_strict, unenforced_format};
pub use tokens::{Start, TokenConstraint, Vocab};

#[cfg(test)]
mod tests;
