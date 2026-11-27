use crate::backend::BackendError;
use crate::cache::lengths::LengthError;

/// Why a cache manager call failed.
#[derive(Debug, PartialEq, Eq)]
pub enum CacheError {
    InvalidCapacity,
    IdExhausted,
    UnknownRequest,
    InvalidTarget,
    CleanupPending,
    RequestReleasing,
    ShuttingDown,
    Backend(BackendError),
    Length(LengthError),
}

impl std::fmt::Display for CacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for CacheError {}

impl From<BackendError> for CacheError {
    fn from(error: BackendError) -> Self {
        Self::Backend(error)
    }
}

impl From<LengthError> for CacheError {
    fn from(error: LengthError) -> Self {
        Self::Length(error)
    }
}
