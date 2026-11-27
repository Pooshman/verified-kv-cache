use crate::backend::{BackendError, PageBackend};
use crate::cache::manager::pool::PagePool;
use crate::cache::{LengthError, Lengths};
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RequestId(u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ManagerStatus {
    Running,
    ShuttingDown,
}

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

pub struct CacheManager<B: PageBackend> {
    backend: B,
    requests: HashMap<RequestId, RequestState<B>>,
    pool: PagePool<B>,
    next_request_id: u64,
    status: ManagerStatus,
}

impl<B: PageBackend> CacheManager<B> {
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

    pub fn page_bytes(&self) -> usize {
        self.backend.page_bytes()
    }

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

    pub fn record_completed_prefix(
        &mut self,
        request_id: RequestId,
        bytes: usize,
    ) -> Result<(), CacheError> {
        self.ensure_running()?;
        let request = Self::find_request_mut(&mut self.requests, request_id)?;
        request.ensure_usable()?;
        self.backend.wait()?;
        request.lengths.record_completed_prefix(bytes)?;
        Ok(())
    }

    pub fn request_lengths(&self, request_id: RequestId) -> Result<&Lengths, CacheError> {
        let request = Self::find_request(&self.requests, request_id)?;
        if request.status == RequestStatus::Releasing {
            return Err(CacheError::RequestReleasing);
        }
        Ok(&request.lengths)
    }
}
