use crate::backend::{BackendError, PageBackend};
use crate::cache::error::CacheError;
use crate::cache::pool::PagePool;
use flux_rs::attrs::{refined_by, spec};

mod lengths;
mod view;
pub use lengths::LengthError;
use lengths::Lengths;
pub use view::KvView;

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

    /// Take one page for each page offset from `start` up to `end`.
    /// Offsets are in bytes from the start of the reservation.
    /// All or nothing: on failure, every page taken so far goes back to the pool.
    // each page starts at or after start and ends at or before end
    #[spec(fn(&mut B, &mut PagePool<B>, page_size: usize, start: usize, end: usize{start <= end})
        -> Result<Vec<(usize{o: start <= o && o + page_size <= end}, B::Page)>, CacheError>)]
    pub(super) fn acquire_pages(
        backend: &mut B,
        pool: &mut PagePool<B>,
        page_size: usize,
        start: usize,
        end: usize,
    ) -> Result<Vec<(usize, B::Page)>, CacheError> {
        let mut pages: Vec<(usize, B::Page)> = Vec::new();
        let mut offset = start;
        while page_size <= end - offset {
            match pool.take(backend) {
                Ok(page) => pages.push((offset, page)),
                Err(error) => {
                    Self::put_back_pages(pool, pages);
                    return Err(CacheError::Backend(error));
                }
            }
            offset += page_size;
        }
        Ok(pages)
    }

    fn put_back_pages(pool: &mut PagePool<B>, mut pages: Vec<(usize, B::Page)>) {
        while let Some((_, page)) = pages.pop() {
            pool.put_back(page);
        }
    }

    /// Map each page at its offset.
    // the lengths stay the same
    // requires each page to start at or above prepared and below reserved
    #[spec(fn(&mut RequestState<B>[@v, @p, @r], &mut B, &mut PagePool<B>,
            Vec<(usize{o: p <= o && o < r}, B::Page)>)
        -> Result<Vec<B::Mapping>, CacheError>)]
    pub(super) fn map_pages(
        &mut self,
        backend: &mut B,
        pool: &mut PagePool<B>,
        mut pages: Vec<(usize, B::Page)>,
    ) -> Result<Vec<B::Mapping>, CacheError> {
        let mut new_mappings: Vec<B::Mapping> = Vec::new();
        while let Some((offset, page)) = pages.pop() {
            match backend.map(&self.reservation, offset, page) {
                Ok(mapping) => new_mappings.push(mapping),
                Err((page, map_error)) => {
                    pool.put_back(page);
                    Self::put_back_pages(pool, pages);
                    self.unmap_all(backend, pool, new_mappings);
                    return Err(CacheError::Backend(map_error));
                }
            }
        }
        Ok(new_mappings)
    }

    /// Make each mapping accessible, clear it, and wait for the clears to finish.
    /// On failure the mappings are unmapped, or kept in `cleanup_mappings`
    /// when the wait fails.
    // the lengths stay the same
    #[spec(fn(&mut RequestState<B>[@v, @p, @r], &mut B, &mut PagePool<B>, Vec<B::Mapping>)
        -> Result<Vec<B::Mapping>, CacheError>)]
    pub(super) fn initialize_mappings(
        &mut self,
        backend: &mut B,
        pool: &mut PagePool<B>,
        mappings: Vec<B::Mapping>,
    ) -> Result<Vec<B::Mapping>, CacheError> {
        for mapping in &mappings {
            if let Err(error) = backend.set_access(mapping) {
                self.unmap_all(backend, pool, mappings);
                return Err(CacheError::Backend(error));
            }
        }

        for mapping in &mappings {
            if let Err(clear_error) = backend.clear(mapping) {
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
        let page_size = backend.page_bytes();
        let prepared = self.lengths.prepared();
        if !target_bytes.is_multiple_of(page_size) || target_bytes > self.lengths.reserved() {
            return Err(CacheError::InvalidTarget);
        }
        if target_bytes <= prepared {
            return Ok(());
        }
        let additional_bytes = target_bytes - prepared;
        let pages = Self::acquire_pages(backend, pool, page_size, prepared, target_bytes)?;

        let new_mappings = self.map_pages(backend, pool, pages)?;
        let new_mappings = self.initialize_mappings(backend, pool, new_mappings)?;
        self.mappings.extend(new_mappings);
        self.lengths
            .add_prepared(additional_bytes)
            .expect("validated target cannot exceed reserved capacity");
        Ok(())
    }

    pub(super) fn retry_cleanup(
        &mut self,
        backend: &mut B,
        pool: &mut PagePool<B>,
    ) -> Result<(), CacheError> {
        if self.cleanup_mappings.is_empty() {
            return Ok(());
        }

        backend.wait()?;

        let mappings = std::mem::take(&mut self.cleanup_mappings);

        self.unmap_all(backend, pool, mappings);

        if !self.cleanup_mappings.is_empty() {
            return Err(CacheError::CleanupPending);
        }

        Ok(())
    }

    // the view shows this request's lengths
    #[spec(fn(&RequestState<B>[@v, @p, @r], &B) -> KvView<B>[v, p, r])]
    pub(super) fn view(&self, backend: &B) -> KvView<'_, B> {
        KvView {
            address: backend.address(&self.reservation),
            lengths: &self.lengths,
        }
    }

    // prepared and reserved stay the same
    // on success valid becomes bytes, otherwise valid is unchanged
    #[spec(fn(self: &strg RequestState<B>[@v, @p, @r], &mut B, bytes: usize)
        -> Result<(), CacheError>[#ok]
        ensures self: RequestState<B>[if ok { bytes } else { v }, p, r])]
    pub(super) fn commit(&mut self, backend: &mut B, bytes: usize) -> Result<(), CacheError> {
        backend.wait()?;
        self.lengths.record_completed_prefix(bytes)?;
        Ok(())
    }

    // prepared and reserved stay the same
    // on success valid grows by the length of data, otherwise valid is unchanged
    #[spec(fn(self: &strg RequestState<B>[@v, @p, @r], &mut B, data: &[u8][@n])
        -> Result<(), CacheError>[#ok]
        ensures self: RequestState<B>[if ok { v + n } else { v }, p, r])]
    pub(super) fn write(&mut self, backend: &mut B, data: &[u8]) -> Result<(), CacheError> {
        let offset = self.lengths.valid();
        let Some(end) = offset.checked_add(data.len()) else {
            return Err(CacheError::Length(LengthError::Overflow));
        };
        if end > self.lengths.prepared() {
            return Err(CacheError::Length(LengthError::ExceedsPrepared));
        }
        backend.write_bytes(&self.reservation, offset, data)?;
        backend.wait()?;
        self.lengths.record_completed_prefix(end)?;
        Ok(())
    }

    // succeeds only when the bytes from offset to offset + length are valid
    #[spec(fn(&RequestState<B>[@v, @p, @r], &mut B, offset: usize, length: usize)
        -> Result<Vec<u8>, CacheError>[#ok]
        ensures ok => offset + length <= v)]
    pub(super) fn read(
        &self,
        backend: &mut B,
        offset: usize,
        length: usize,
    ) -> Result<Vec<u8>, CacheError> {
        let Some(end) = offset.checked_add(length) else {
            return Err(CacheError::Length(LengthError::Overflow));
        };
        if end > self.lengths.valid() {
            return Err(CacheError::Length(LengthError::ExceedsValid));
        }
        let bytes = backend.read_bytes(&self.reservation, offset, length)?;
        backend.wait()?;
        Ok(bytes)
    }

    /// Mark the request as releasing and unmap all of its pages.
    /// Mappings that fail to unmap are kept in `cleanup_mappings`.
    pub(super) fn release_pages(
        &mut self,
        backend: &mut B,
        pool: &mut PagePool<B>,
    ) -> Result<(), CacheError> {
        self.status = RequestStatus::Releasing;
        backend.wait()?;

        let mut mappings = std::mem::take(&mut self.mappings);
        mappings.append(&mut self.cleanup_mappings);

        self.unmap_all(backend, pool, mappings);

        if !self.cleanup_mappings.is_empty() {
            return Err(CacheError::CleanupPending);
        }
        Ok(())
    }

    /// Free the reservation. On failure the request is handed back.
    pub(super) fn free_reservation(self, backend: &mut B) -> Result<(), (Self, BackendError)> {
        match backend.free(self.reservation) {
            Ok(()) => Ok(()),
            Err((reservation, error)) => Err((
                RequestState {
                    reservation,
                    ..self
                },
                error,
            )),
        }
    }
}
