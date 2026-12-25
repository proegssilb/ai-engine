//! The daemon <-> worker gRPC protocol, generated from `proto/`.

#![forbid(unsafe_code)]

use base64::alphabet;
use base64::engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig};

/// The largest gRPC message either side sends or takes. A chat request holds
/// a whole HTTP body (up to 64 MiB, most of it pictures), re-escaped, so
/// tonic's 4 MiB is too small.
pub const MAX_MESSAGE_BYTES: usize = 96 << 20;

/// How a chat request's pictures are written (the `data` of an `image`
/// part): standard base64, padded or not.
pub const IMAGE_BASE64: GeneralPurpose = GeneralPurpose::new(
    &alphabet::STANDARD,
    GeneralPurposeConfig::new().with_decode_padding_mode(DecodePaddingMode::Indifferent),
);

#[allow(clippy::all)]
pub mod worker {
    tonic::include_proto!("aie.worker.v1");
}

/// gRPC response metadata of `Generate`: the prompt's length in tokens.
pub const PROMPT_TOKENS: &str = "aie-prompt-tokens";
