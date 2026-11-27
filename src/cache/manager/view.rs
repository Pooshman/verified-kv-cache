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
    pub fn address(&self) -> B::Address {
        self.address
    }

    pub fn valid(&self) -> usize {
        self.lengths.valid()
    }

    pub fn prepared(&self) -> usize {
        self.lengths.prepared()
    }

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
}
