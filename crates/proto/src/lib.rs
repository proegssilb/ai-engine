//! The daemon <-> worker gRPC protocol, generated from `proto/`.

#![forbid(unsafe_code)]

/// The largest gRPC message either side sends or takes. A chat request holds
/// a whole HTTP body (up to 32 MB), re-escaped, so tonic's 4 MiB is too small.
pub const MAX_MESSAGE_BYTES: usize = 64 << 20;

#[allow(clippy::all)]
pub mod worker {
    tonic::include_proto!("aie.worker.v1");
}

/// gRPC response metadata of `Generate`: the prompt's length in tokens.
pub const PROMPT_TOKENS: &str = "aie-prompt-tokens";
