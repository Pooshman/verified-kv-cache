use crate::backend::{BackendError, PageBackend};
use crate::cache::error::CacheError;
use crate::cache::lengths::{LengthError, Lengths};
use crate::cache::manager::pool::PagePool;
use crate::id::next_id;
use std::collections::HashMap;

mod access;
mod lifecycle;
mod pool;
mod prepare;
mod request;
#[cfg(test)]
mod tests;
pub use access::KvView;
use request::{RequestState, RequestStatus};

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
    /// Requests that exist, including ones being released.
    pub requests: usize,
    /// Pages mapped into requests and ready to use.
    pub mapped_pages: usize,
    /// Pages a failure left mapped, waiting for a retry.
    pub cleanup_pages: usize,
    /// Pages in the pool, ready to be reused.
    pub free_pages: usize,
    /// Pages the backend refused to release.
    pub quarantined_pages: usize,
    /// Bytes reserved, summed over all requests.
    pub reserved_bytes: usize,
    /// Bytes prepared, summed over all requests.
    pub prepared_bytes: usize,
    /// Bytes committed, summed over all requests.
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
}
