use std::fmt;

/// Why a model could not be loaded or a request could not be served.
#[derive(Debug)]
pub enum Error {
    /// The model's files are missing, malformed or not a model this crate runs.
    Model(String),
    /// The request asks for something this model can't do (the caller's 400).
    Request(String),
    /// `cancelled` returned true.
    Cancelled,
    /// candle failed (out of memory, a device error).
    Backend(candle_core::Error),
}

pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn check(cancelled: &dyn Fn() -> bool) -> Result<()> {
    if cancelled() {
        Err(Error::Cancelled)
    } else {
        Ok(())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Model(m) => write!(f, "speech model: {m}"),
            Error::Request(m) => f.write_str(m),
            Error::Cancelled => f.write_str("cancelled"),
            Error::Backend(e) => write!(f, "speech model: {e}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Backend(e) => Some(e),
            _ => None,
        }
    }
}

impl From<candle_core::Error> for Error {
    fn from(e: candle_core::Error) -> Self {
        Error::Backend(e)
    }
}

pub(crate) fn model_err<T>(message: impl Into<String>) -> Result<T> {
    Err(Error::Model(message.into()))
}
