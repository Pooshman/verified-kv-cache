use super::*;
use flux_rs::attrs::{refined_by, spec, trusted};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RequestStatus {
    Active,
    Releasing,
}

// refined by the request's lengths: valid, prepared, reserved
#[refined_by(v: int, p: int, r: int)]
pub(super) struct RequestState<B: PageBackend> {
    pub(super) reservation: B::Reservation,
    pub(super) mappings: Vec<B::Mapping>,
    pub(super) cleanup_mappings: Vec<B::Mapping>,
    #[field(Lengths[v, p, r])]
    pub(super) lengths: Lengths,
    pub(super) status: RequestStatus,
}

impl<B: PageBackend> RequestState<B> {
    pub(super) fn new(reservation: B::Reservation, capacity: usize) -> Self {
        RequestState {
            reservation,
            mappings: Vec::new(),
            cleanup_mappings: Vec::new(),
            lengths: Lengths::empty(capacity),
            status: RequestStatus::Active,
        }
    }
    pub(super) fn ensure_usable(&self) -> Result<(), CacheError> {
        if self.status == RequestStatus::Releasing {
            return Err(CacheError::RequestReleasing);
        }
        if !self.cleanup_mappings.is_empty() {
            return Err(CacheError::CleanupPending);
        }
        Ok(())
    }

    /// Unmap each mapping. Recovered pages return to the pool;
    /// mappings that fail to unmap are kept in `cleanup_mappings`.
    // the lengths stay the same
    #[spec(fn(&mut RequestState<B>[@v, @p, @r], &mut B, &mut PagePool<B>, Vec<B::Mapping>))]
    pub(super) fn unmap_all(
        &mut self,
        backend: &mut B,
        pool: &mut PagePool<B>,
        mut mappings: Vec<B::Mapping>,
    ) {
        while let Some(mapping) = mappings.pop() {
            match backend.unmap(mapping) {
                Ok(page) => pool.put_back(page),
                Err((mapping, _)) => {
                    self.cleanup_mappings.push(mapping);
                }
            }
        }
    }

    // the lengths stay the same
    // trusted: Flux cannot yet show that `offset += page_size` does not overflow
    #[trusted]
    #[spec(fn(&mut RequestState<B>[@v, @p, @r], &mut B, &mut PagePool<B>, Vec<B::Page>)
        -> Result<Vec<B::Mapping>, CacheError>)]
    pub(super) fn map_pages(
        &mut self,
        backend: &mut B,
        pool: &mut PagePool<B>,
        mut pages: Vec<B::Page>,
    ) -> Result<Vec<B::Mapping>, CacheError> {
        let page_size = backend.page_bytes();
        let mut offset = self.lengths.prepared();
        let mut new_mappings: Vec<B::Mapping> = Vec::new();
        while let Some(page) = pages.pop() {
            match backend.map(&self.reservation, offset, page) {
                Ok(mapping) => {
                    new_mappings.push(mapping);
                    offset += page_size;
                }
                Err((page, map_error)) => {
                    pool.put_back(page);
                    pool.put_back_all(pages);
                    self.unmap_all(backend, pool, new_mappings);
                    return Err(CacheError::Backend(map_error));
                }
            }
        }
        Ok(new_mappings)
    }

    // the lengths stay the same
    #[spec(fn(&mut RequestState<B>[@v, @p, @r], &mut B, &mut PagePool<B>, Vec<B::Mapping>)
        -> Result<Vec<B::Mapping>, CacheError>)]
    pub(super) fn initialize_mappings(
        &mut self,
        backend: &mut B,
        pool: &mut PagePool<B>,
        mappings: Vec<B::Mapping>,
    ) -> Result<Vec<B::Mapping>, CacheError> {
        let access_result = mappings
            .iter()
            .try_for_each(|mapping| backend.set_access(mapping));

        if let Err(error) = access_result {
            self.unmap_all(backend, pool, mappings);
            return Err(CacheError::Backend(error));
        }

        let clear_result = mappings
            .iter()
            .try_for_each(|mapping| backend.clear(mapping));

        if let Err(clear_error) = clear_result {
            match backend.wait() {
                Ok(()) => {
                    self.unmap_all(backend, pool, mappings);
                }
                Err(_) => {
                    self.cleanup_mappings.extend(mappings);
                }
            }
            return Err(CacheError::Backend(clear_error));
        }
        if let Err(error) = backend.wait() {
            self.cleanup_mappings.extend(mappings);
            return Err(CacheError::Backend(error));
        }
        Ok(mappings)
    }

    // valid and reserved stay the same
    // on success prepared is raised to target_bytes if it was below it
    // otherwise prepared is unchanged
    #[spec(fn(self: &strg RequestState<B>[@v, @p, @r], &mut B, &mut PagePool<B>, target_bytes: usize)
        -> Result<(), CacheError>[#ok]
        ensures self: RequestState<B>[v, if ok && p < target_bytes { target_bytes } else { p }, r])]
    pub(super) fn prepare(
        &mut self,
        backend: &mut B,
        pool: &mut PagePool<B>,
        target_bytes: usize,
    ) -> Result<(), CacheError> {
        let prepared = self.lengths.prepared();
        if !target_bytes.is_multiple_of(backend.page_bytes())
            || target_bytes > self.lengths.reserved()
        {
            return Err(CacheError::InvalidTarget);
        }
        if target_bytes <= prepared {
            return Ok(());
        }
        let additional_bytes = target_bytes - prepared;
        let additional_pages = additional_bytes / backend.page_bytes();
        let pages = pool.acquire(backend, additional_pages)?;

        let new_mappings = self.map_pages(backend, pool, pages)?;
        let new_mappings = self.initialize_mappings(backend, pool, new_mappings)?;
        self.mappings.extend(new_mappings);
        self.lengths
            .add_prepared(additional_bytes)
            .expect("validated target cannot exceed reserved capacity");
        Ok(())
    }
}
