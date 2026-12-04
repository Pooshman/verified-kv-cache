use super::*;

impl<B: PageBackend> CacheManager<B> {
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
        if !target_bytes.is_multiple_of(self.backend.page_bytes())
            || target_bytes > request.lengths.reserved()
        {
            return Err(CacheError::InvalidTarget);
        }
        if target_bytes <= request.lengths.prepared() {
            return Ok(());
        }
        let additional_bytes = target_bytes - request.lengths.prepared();
        let additional_pages = additional_bytes / self.backend.page_bytes();
        let pages = self.pool.acquire(&mut self.backend, additional_pages)?;

        let new_mappings = request.map_pages(&mut self.backend, &mut self.pool, pages)?;
        let new_mappings =
            request.initialize_mappings(&mut self.backend, &mut self.pool, new_mappings)?;
        request.mappings.extend(new_mappings);
        request
            .lengths
            .add_prepared(additional_bytes)
            .expect("validated target cannot exceed reserved capacity");
        Ok(())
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
}
