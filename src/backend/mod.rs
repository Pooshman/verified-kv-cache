use flux_rs::attrs::spec;

pub mod mock;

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

/// Backend abstraction for managing virtual reservations,
/// physical pages, and their mappings.
///
/// # Ownership
///
/// Each physical page must have exactly one owner.
///
/// - `create_page` transfers ownership to the caller.
/// - `map` transfers ownership from a page into a mapping.
/// - `unmap` transfers ownership from a mapping back into a page.
/// - `release` destroys an owned physical page.
/// - `free` destroys an owned virtual reservation.
///
/// # Failure safety
///
/// Operations that consume resources must return those resources
/// on failure without invalidating them.
///
/// Failed operations must not leave untracked allocations,
/// mappings, or asynchronous work.
///
/// # Synchronization
///
/// `set_access` must complete synchronously.
///
/// `clear` may schedule asynchronous work.
///
/// A successful `wait` guarantees all previously submitted
/// backend operations have completed.
///
/// A failed `wait` does not establish synchronization.
pub trait PageBackend {
    type Reservation;
    type Page;
    type Mapping;
    type Address: Copy;

    /// Returns the size of one physical page in bytes.
    ///
    /// The value is greater than zero and must not change for the lifetime
    /// of the backend.
    ///
    /// Reservation sizes and mapping offsets are multiples of this size.
    #[spec(fn(&Self) -> usize{bytes: bytes > 0})]
    fn page_bytes(&self) -> usize;

    /// Reserves a virtual address range of `bytes` bytes.
    ///
    /// `bytes` must be a multiple of `page_bytes`.
    ///
    /// No physical pages are allocated or mapped.
    ///
    /// On success, ownership of the reservation transfers to the caller.
    ///
    /// On failure, no reservation is created.
    fn reserve(&mut self, bytes: usize) -> Result<Self::Reservation, BackendError>;

    /// Returns the base address of a reservation.
    ///
    /// The address does not change for the lifetime of the reservation.
    ///
    /// Only bytes backed by a mapped and accessible page may be accessed
    /// through it. The address must not be used after the reservation
    /// is freed.
    fn address(&self, reservation: &Self::Reservation) -> Self::Address;

    /// Allocates one physical page of `page_bytes` bytes.
    ///
    /// The page is not mapped and its contents are unspecified.
    ///
    /// On success, ownership of the page transfers to the caller.
    ///
    /// On failure, no page is allocated.
    fn create_page(&mut self) -> Result<Self::Page, BackendError>;

    /// Maps a physical page into a reservation.
    ///
    /// On success, ownership of the page transfers to the mapping.
    ///
    /// On failure, no mapping is created and the original page
    /// is returned, remaining valid for reuse or release.
    fn map(
        &mut self,
        reservation: &Self::Reservation,
        offset: usize,
        page: Self::Page,
    ) -> Result<Self::Mapping, (Self::Page, BackendError)>;

    /// Removes a mapping and returns its physical page.
    ///
    /// Must not succeed while asynchronous operations may still
    /// access the mapping.
    ///
    /// On failure, the mapping remains valid and can be retried.
    fn unmap(
        &mut self,
        mapping: Self::Mapping,
    ) -> Result<Self::Page, (Self::Mapping, BackendError)>;

    /// Makes a mapped page readable and writable.
    ///
    /// A mapping is not accessible until this succeeds.
    ///
    /// Must complete synchronously.
    ///
    /// On failure, the mapping remains valid and can be unmapped.
    fn set_access(&mut self, mapping: &Self::Mapping) -> Result<(), BackendError>;

    /// Clears the physical page associated with the mapping.
    ///
    /// May schedule asynchronous work.
    ///
    /// A successful call does not guarantee completion.
    /// The caller must call `wait()` before relying on cleared data
    /// or attempting to reclaim the mapping.
    fn clear(&mut self, mapping: &Self::Mapping) -> Result<(), BackendError>;

    /// Copies `data` into a reservation starting at byte `offset`.
    ///
    /// Every page in the range must be mapped and accessible.
    ///
    /// May schedule asynchronous work.
    ///
    /// A successful call does not guarantee completion.
    /// The caller must call `wait()` before relying on the written data.
    ///
    /// On failure, the range may be partially written.
    fn write_bytes(
        &mut self,
        reservation: &Self::Reservation,
        offset: usize,
        data: &[u8],
    ) -> Result<(), BackendError>;

    /// Reads `length` bytes from a reservation starting at byte `offset`.
    ///
    /// Every page in the range must be mapped and accessible.
    ///
    /// Must complete synchronously.
    ///
    /// On failure, no data is returned.
    fn read_bytes(
        &mut self,
        reservation: &Self::Reservation,
        offset: usize,
        length: usize,
    ) -> Result<Vec<u8>, BackendError>;

    /// Waits for previously submitted backend operations.
    ///
    /// On success, all previously submitted operations are complete.
    ///
    /// On failure, outstanding operations may remain, and their
    /// associated mappings must not be reclaimed.
    fn wait(&mut self) -> Result<(), BackendError>;

    /// Releases an allocated physical page.
    ///
    /// On failure, the page remains allocated and is returned
    /// in a state that permits another release attempt.
    fn release(&mut self, page: Self::Page) -> Result<(), (Self::Page, BackendError)>;

    /// Releases a virtual memory reservation.
    ///
    /// Must not succeed while mappings remain in the reservation.
    ///
    /// On failure, the reservation remains valid and is returned
    /// in a state that permits another release attempt.
    fn free(
        &mut self,
        reservation: Self::Reservation,
    ) -> Result<(), (Self::Reservation, BackendError)>;
}
