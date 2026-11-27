use super::*;

/// A request's base address together with its lengths.
///
/// The view borrows the manager, so the manager cannot prepare, commit,
/// release or shut down while a view is alive.
#[derive(Debug)]
pub struct KvView<'a, B: PageBackend> {
    address: B::Address,
    lengths: &'a Lengths,
}

impl<'a, B: PageBackend> KvView<'a, B> {
    /// Where the request's memory starts.
    pub fn address(&self) -> B::Address {
        self.address
    }

    /// Bytes that hold committed data.
    pub fn valid(&self) -> usize {
        self.lengths.valid()
    }

    /// Bytes that are mapped, cleared and safe to use.
    pub fn prepared(&self) -> usize {
        self.lengths.prepared()
    }

    /// The most bytes the request may ever use.
    pub fn reserved(&self) -> usize {
        self.lengths.reserved()
    }
}

impl<B: PageBackend> CacheManager<B> {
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
        Ok(KvView {
            address: self.backend.address(&request.reservation),
            lengths: &request.lengths,
        })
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
}
