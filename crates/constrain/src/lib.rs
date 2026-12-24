//! Constrained decoding: keep a model's output to a JSON object, or to a
//! JSON Schema, by allowing only tokens whose bytes can continue it
//! (Ollama's `format`, OpenAI's `response_format`).
//!
//! - [`Schema`] compiles the supported subset of JSON Schema, and refuses
//!   what it can't enforce.
//! - [`Schema::tool_calls`] compiles tool calls: forced (`tool_choice`), or
//!   the model's own where a tool is `strict`.
//! - [`Matcher`] is the byte-level automaton for one output.
//! - [`Vocab`] and [`TokenConstraint`] turn it into a token mask that any
//!   backend's sampler can use through [`aie_backend::Constraint`].
//! - [`ThinkingBudget`] wraps one (or none) to cap the reasoning's tokens.
//!
//! Written here rather than taken from a crate: llguidance and outlines-core
//! would both bring `unsafe` code (and outlines-core a C regex library).

#![forbid(unsafe_code)]

mod budget;
mod calls;
mod matcher;
mod numbers;
mod regex;
mod schema;
mod strict;
mod strings;
mod tokens;
mod xml;

pub use budget::{ThinkClose, ThinkingBudget};
pub use calls::{
    CALL_CLOSE, CALL_OPEN, CallSyntax, FUNCTION_OPEN, MAX_TOOLS, PARAMETER_CLOSE, PARAMETER_OPEN,
    Tool,
};
pub use matcher::Matcher;
pub use schema::Schema;
pub use strict::{check_strict, check_strict_tools};
pub use tokens::{Start, TokenConstraint, Vocab};
pub use xml::{XmlValue, xml_value};

#[cfg(test)]
mod keyword_tests;
#[cfg(test)]
mod tests;
