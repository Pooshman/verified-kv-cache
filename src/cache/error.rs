use crate::backend::BackendError;
use crate::cache::lengths::LengthError;

/// Why a cache manager call failed.
#[derive(Debug, PartialEq, Eq)]
pub enum CacheError {
    /// The capacity is zero or not a whole number of pages.
    InvalidCapacity,
    /// No more request ids are available.
    IdExhausted,
    /// No request has this id.
    UnknownRequest,
    /// The target is not a whole number of pages, or is beyond the reservation.
    InvalidTarget,
    /// A failure left pages mapped. Call `retry_cleanup` first.
    CleanupPending,
    /// The request is being released.
    RequestReleasing,
    /// The manager is shutting down.
    ShuttingDown,
    /// The backend reported a failure.
    Backend(BackendError),
    /// A length rule was broken.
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
