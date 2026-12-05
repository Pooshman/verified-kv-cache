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
        request.prepare(&mut self.backend, &mut self.pool, target_bytes)
    }

    /// Retries the unmapping that a failed `prepare` left unfinished.
    pub fn retry_cleanup(&mut self, request_id: RequestId) -> Result<(), CacheError> {
        let request = Self::find_request_mut(&mut self.requests, request_id)?;
        request.retry_cleanup(&mut self.backend, &mut self.pool)
    }
}
