/// Why a backend operation failed.
#[derive(Debug, PartialEq, Eq)]
pub enum BackendError {
    /// No more ids are available.
    IdExhausted,
    /// A physical page could not be created.
    AllocationFailed,
    /// A page could not be mapped.
    MappingFailed,
    /// A mapping could not be made accessible.
    AccessFailed,
    /// A mapping could not be cleared.
    ClearFailed,
    /// Bytes could not be written.
    WriteFailed,
    /// Bytes could not be read.
    ReadFailed,
    /// Waiting for submitted work failed.
    SynchronizationFailed,
    /// A mapping could not be removed.
    UnmappingFailed,
    /// A reservation could not be freed.
    ReservationFreeFailed,
    /// A physical page could not be released.
    PageReleaseFailed,
    /// An address range could not be reserved.
    ReservationFailed,
}

impl std::fmt::Display for BackendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for BackendError {}
