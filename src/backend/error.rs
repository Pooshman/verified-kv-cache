/// Why a backend operation failed.
#[derive(Debug, PartialEq, Eq)]
pub enum BackendError {
    IdExhausted,
    AllocationFailed,
    MappingFailed,
    AccessFailed,
    ClearFailed,
    WriteFailed,
    ReadFailed,
    SynchronizationFailed,
    UnmappingFailed,
    ReservationFreeFailed,
    PageReleaseFailed,
    ReservationFailed,
}

impl std::fmt::Display for BackendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for BackendError {}
