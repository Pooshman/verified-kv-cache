use crate::backend::{BackendError, PageBackend};
use crate::cache::lengths::{LengthError, Lengths};
use crate::cache::manager::pool::PagePool;
use crate::util::id::next_id;
use std::collections::HashMap;

mod lifecycle;
mod pool;
mod prepare;
mod request;
#[cfg(test)]
mod tests;
mod view;
use request::{RequestState, RequestStatus};
pub use view::KvView;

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

/// Identifies one request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RequestId(u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ManagerStatus {
    Running,
    ShuttingDown,
}

/// Counts of what the manager currently holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheStats {
    pub requests: usize,
    pub mapped_pages: usize,
    pub cleanup_pages: usize,
    pub free_pages: usize,
    pub quarantined_pages: usize,
    pub reserved_bytes: usize,
    pub prepared_bytes: usize,
    pub valid_bytes: usize,
}

/// Gives each request its own range of memory and grows it on demand.
///
/// Pages are cleared before a request can use them.
pub struct CacheManager<B: PageBackend> {
    backend: B,
    requests: HashMap<RequestId, RequestState<B>>,
    pool: PagePool<B>,
    next_request_id: u64,
    status: ManagerStatus,
}

impl<B: PageBackend> CacheManager<B> {
    /// Creates a manager that owns `backend`.
    pub fn new(backend: B) -> Self {
        CacheManager {
            backend,
            requests: HashMap::new(),
            pool: PagePool::new(),
            next_request_id: 0,
            status: ManagerStatus::Running,
        }
    }

    fn ensure_running(&self) -> Result<(), CacheError> {
        if self.status != ManagerStatus::Running {
            return Err(CacheError::ShuttingDown);
        }
        Ok(())
    }

    fn generate_next_id(&mut self) -> Result<RequestId, CacheError> {
        let id = next_id(&mut self.next_request_id).ok_or(CacheError::IdExhausted)?;
        Ok(RequestId(id))
    }

    fn find_request_mut(
        requests: &mut HashMap<RequestId, RequestState<B>>,
        request_id: RequestId,
    ) -> Result<&mut RequestState<B>, CacheError> {
        requests
            .get_mut(&request_id)
            .ok_or(CacheError::UnknownRequest)
    }

    fn find_request(
        requests: &HashMap<RequestId, RequestState<B>>,
        request_id: RequestId,
    ) -> Result<&RequestState<B>, CacheError> {
        requests.get(&request_id).ok_or(CacheError::UnknownRequest)
    }

    /// Retries the unmapping that a failed `prepare` left unfinished.
    pub fn retry_cleanup(&mut self, request_id: RequestId) -> Result<(), CacheError> {
        let request = Self::find_request_mut(&mut self.requests, request_id)?;
        if request.cleanup_mappings.is_empty() {
            return Ok(());
        }

        self.backend.wait()?;

        let mappings = std::mem::take(&mut request.cleanup_mappings);

        request.unmap_all(&mut self.backend, &mut self.pool, mappings);

        if !request.cleanup_mappings.is_empty() {
            return Err(CacheError::CleanupPending);
        }

        Ok(())
    }

    /// Size of one page in bytes.
    pub fn page_bytes(&self) -> usize {
        self.backend.page_bytes()
    }

    /// Returns the current counts.
    pub fn stats(&self) -> CacheStats {
        let mut stats = CacheStats {
            requests: self.requests.len(),
            mapped_pages: 0,
            cleanup_pages: 0,
            free_pages: self.pool.free_len(),
            quarantined_pages: self.pool.quarantined_len(),
            reserved_bytes: 0,
            prepared_bytes: 0,
            valid_bytes: 0,
        };
        for request in self.requests.values() {
            stats.mapped_pages += request.mappings.len();
            stats.cleanup_pages += request.cleanup_mappings.len();
            stats.reserved_bytes += request.lengths.reserved();
            stats.prepared_bytes += request.lengths.prepared();
            stats.valid_bytes += request.lengths.valid();
        }
        stats
    }

    /// Copies `data` from the host to the end of the valid bytes and commits it.
    pub fn write(&mut self, request_id: RequestId, data: &[u8]) -> Result<(), CacheError> {
        self.ensure_running()?;
        let request = Self::find_request_mut(&mut self.requests, request_id)?;
        request.ensure_usable()?;
        let offset = request.lengths.valid();
        let Some(end) = offset.checked_add(data.len()) else {
            return Err(CacheError::Length(LengthError::Overflow));
        };
        if end > request.lengths.prepared() {
            return Err(CacheError::Length(LengthError::ExceedsPrepared));
        }
        self.backend
            .write_bytes(&request.reservation, offset, data)?;
        self.backend.wait()?;
        request.lengths.record_completed_prefix(end)?;
        Ok(())
    }

    /// Copies `length` valid bytes back to the host, starting at `offset`.
    pub fn read(
        &mut self,
        request_id: RequestId,
        offset: usize,
        length: usize,
    ) -> Result<Vec<u8>, CacheError> {
        self.ensure_running()?;
        let request = Self::find_request(&self.requests, request_id)?;
        request.ensure_usable()?;
        let Some(end) = offset.checked_add(length) else {
            return Err(CacheError::Length(LengthError::Overflow));
        };
        if end > request.lengths.valid() {
            return Err(CacheError::Length(LengthError::ExceedsValid));
        }
        let bytes = self
            .backend
            .read_bytes(&request.reservation, offset, length)?;
        self.backend.wait()?;
        Ok(bytes)
    }

    /// Marks the first `bytes` of the request as valid.
    ///
    /// Waits for the backend first, so everything written so far has finished.
    /// `bytes` cannot go down, and cannot pass the prepared bytes.
    pub fn commit(&mut self, request_id: RequestId, bytes: usize) -> Result<(), CacheError> {
        self.ensure_running()?;
        let request = Self::find_request_mut(&mut self.requests, request_id)?;
        request.ensure_usable()?;
        self.backend.wait()?;
        request.lengths.record_completed_prefix(bytes)?;
        Ok(())
    }
}
