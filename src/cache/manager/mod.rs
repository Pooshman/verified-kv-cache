use crate::backend::PageBackend;
use crate::cache::error::CacheError;
use crate::cache::pool::PagePool;
use crate::cache::request::{KvView, RequestState};
use crate::id::next_id;
use std::collections::HashMap;
use std::collections::hash_map::Entry;

#[cfg(test)]
mod tests;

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

    /// Reserves `capacity` bytes of address space for a new request.
    ///
    /// No memory is mapped until `prepare`.
    pub fn create_request(&mut self, capacity: usize) -> Result<RequestId, CacheError> {
        self.ensure_running()?;
        if capacity == 0 || !capacity.is_multiple_of(self.backend.page_bytes()) {
            return Err(CacheError::InvalidCapacity);
        }
        let request_id = self.generate_next_id()?;
        let reservation = self.backend.reserve(capacity)?;
        let state = RequestState::new(reservation, capacity);
        self.requests.insert(request_id, state);
        Ok(request_id)
    }

    /// Maps and clears pages until the first `target_bytes` are prepared.
    ///
    /// On failure the prepared bytes are unchanged.
    pub fn prepare(
        &mut self,
        request_id: RequestId,
        target_bytes: usize,
    ) -> Result<(), CacheError> {
        self.ensure_running()?;
        let request = Self::find_request_mut(&mut self.requests, request_id)?;
        request.ensure_usable()?;
        request.prepare(&mut self.backend, &mut self.pool, target_bytes)
    }

    /// Retries the unmapping that a failed `prepare` left unfinished.
    pub fn retry_cleanup(&mut self, request_id: RequestId) -> Result<(), CacheError> {
        let request = Self::find_request_mut(&mut self.requests, request_id)?;
        request.retry_cleanup(&mut self.backend, &mut self.pool)
    }

    /// Returns a view of the request for one forward pass.
    ///
    /// Bytes below `valid` are committed and bytes below `prepared` are
    /// mapped, accessible and were cleared before they became usable.
    ///
    /// ```
    /// use verified_kv_cache::CacheManager;
    /// use verified_kv_cache::backend::mock::MockBackend;
    ///
    /// let mut cache = CacheManager::new(MockBackend::new(4));
    /// let request_id = cache.create_request(8).unwrap();
    /// cache.prepare(request_id, 4).unwrap();
    ///
    /// let view = cache.view(request_id).unwrap();
    /// assert_eq!(view.prepared(), 4);
    /// ```
    ///
    /// Releasing the request while the view is still in use does not compile:
    ///
    /// ```compile_fail
    /// use verified_kv_cache::CacheManager;
    /// use verified_kv_cache::backend::mock::MockBackend;
    ///
    /// let mut cache = CacheManager::new(MockBackend::new(4));
    /// let request_id = cache.create_request(8).unwrap();
    /// cache.prepare(request_id, 4).unwrap();
    ///
    /// let view = cache.view(request_id).unwrap();
    /// cache.release_request(request_id).unwrap();
    /// assert_eq!(view.prepared(), 4);
    /// ```
    pub fn view(&self, request_id: RequestId) -> Result<KvView<'_, B>, CacheError> {
        self.ensure_running()?;
        let request = Self::find_request(&self.requests, request_id)?;
        request.ensure_usable()?;
        Ok(request.view(&self.backend))
    }

    /// Marks the first `bytes` of the request as valid.
    ///
    /// Waits for the backend first, so everything written so far has finished.
    /// `bytes` cannot go down, and cannot pass the prepared bytes.
    pub fn commit(&mut self, request_id: RequestId, bytes: usize) -> Result<(), CacheError> {
        self.ensure_running()?;
        let request = Self::find_request_mut(&mut self.requests, request_id)?;
        request.ensure_usable()?;
        request.commit(&mut self.backend, bytes)
    }

    /// Copies `data` from the host to the end of the valid bytes and commits it.
    pub fn write(&mut self, request_id: RequestId, data: &[u8]) -> Result<(), CacheError> {
        self.ensure_running()?;
        let request = Self::find_request_mut(&mut self.requests, request_id)?;
        request.ensure_usable()?;
        request.write(&mut self.backend, data)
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
        request.read(&mut self.backend, offset, length)
    }

    /// Unmaps the request's pages and frees its reservation.
    ///
    /// On failure the request stays, and the call can be repeated.
    pub fn release_request(&mut self, request_id: RequestId) -> Result<(), CacheError> {
        let Entry::Occupied(mut entry) = self.requests.entry(request_id) else {
            return Err(CacheError::UnknownRequest);
        };
        entry
            .get_mut()
            .release_pages(&mut self.backend, &mut self.pool)?;

        let request = entry.remove();
        match request.free_reservation(&mut self.backend) {
            Ok(()) => Ok(()),
            Err((request, error)) => {
                self.requests.insert(request_id, request);
                Err(CacheError::Backend(error))
            }
        }
    }

    /// Releases every request and every page.
    ///
    /// On failure it can be called again to retry what is left.
    pub fn shutdown(&mut self) -> Result<(), CacheError> {
        self.status = ManagerStatus::ShuttingDown;
        let request_ids: Vec<RequestId> = self.requests.keys().copied().collect();
        let mut first_error: Option<CacheError> = None;

        for request_id in request_ids {
            if let Err(error) = self.release_request(request_id) {
                first_error.get_or_insert(error);
            }
        }
        if let Err(error) = self.pool.retry_quarantined(&mut self.backend) {
            first_error.get_or_insert(CacheError::from(error));
        }
        if let Err(error) = self.pool.release_free(&mut self.backend) {
            first_error.get_or_insert(CacheError::from(error));
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// Hands the unused pages back to the backend.
    pub fn release_free_pages(&mut self) -> Result<(), CacheError> {
        Ok(self.pool.release_free(&mut self.backend)?)
    }

    /// Retries releasing pages the backend refused to release earlier.
    pub fn retry_quarantined_pages(&mut self) -> Result<(), CacheError> {
        Ok(self.pool.retry_quarantined(&mut self.backend)?)
    }

    /// Size of one page in bytes.
    pub fn page_bytes(&self) -> usize {
        self.backend.page_bytes()
    }

    /// Returns the current counts.
    ///
    /// A sum that would overflow stops at `usize::MAX`.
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
            add_capped(&mut stats.mapped_pages, request.mappings.len());
            add_capped(&mut stats.cleanup_pages, request.cleanup_mappings.len());
            add_capped(&mut stats.reserved_bytes, request.lengths.reserved());
            add_capped(&mut stats.prepared_bytes, request.lengths.prepared());
            add_capped(&mut stats.valid_bytes, request.lengths.valid());
        }
        stats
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
}

/// Adds `amount` to `total`, stopping at `usize::MAX` instead of overflowing.
fn add_capped(total: &mut usize, amount: usize) {
    *total = total.saturating_add(amount);
}
