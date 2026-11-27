use super::*;

impl<B: PageBackend> CacheManager<B> {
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

    /// Unmaps the request's pages and frees its reservation.
    ///
    /// On failure the request stays, and the call can be repeated.
    pub fn release_request(&mut self, request_id: RequestId) -> Result<(), CacheError> {
        let request = Self::find_request_mut(&mut self.requests, request_id)?;
        request.status = RequestStatus::Releasing;
        self.backend.wait()?;

        let mut mappings = std::mem::take(&mut request.mappings);
        mappings.append(&mut request.cleanup_mappings);

        request.unmap_all(&mut self.backend, &mut self.pool, mappings);

        if !request.cleanup_mappings.is_empty() {
            return Err(CacheError::CleanupPending);
        }
        let request = self
            .requests
            .remove(&request_id)
            .expect("request was found above");
        match self.backend.free(request.reservation) {
            Ok(()) => Ok(()),
            Err((reservation, error)) => {
                self.requests.insert(
                    request_id,
                    RequestState {
                        reservation,
                        ..request
                    },
                );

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
}
