use super::*;

pub(super) struct PagePool<B: PageBackend> {
    free: Vec<B::Page>,
    quarantined: Vec<B::Page>,
}

impl<B: PageBackend> PagePool<B> {
    pub(super) fn new() -> Self {
        PagePool {
            free: Vec::new(),
            quarantined: Vec::new(),
        }
    }

    /// Take `count` pages: reuse free ones first, create the rest.
    /// All or nothing: on failure, every page taken so far goes back to `free`.
    pub(super) fn acquire(
        &mut self,
        backend: &mut B,
        count: usize,
    ) -> Result<Vec<B::Page>, BackendError> {
        let mut pages: Vec<B::Page> = Vec::new();
        for _ in 0..count {
            let page = match self.free.pop() {
                Some(page) => page,
                None => match backend.create_page() {
                    Ok(page) => page,
                    Err(error) => {
                        self.free.extend(pages);
                        return Err(error);
                    }
                },
            };

            pages.push(page);
        }
        Ok(pages)
    }

    pub(super) fn put_back(&mut self, page: B::Page) {
        self.free.push(page);
    }

    pub(super) fn put_back_all(&mut self, pages: Vec<B::Page>) {
        self.free.extend(pages);
    }

    pub(super) fn release_free(&mut self, backend: &mut B) -> Result<(), BackendError> {
        if self.free.is_empty() {
            return Ok(());
        }

        let mut first_error = None;

        while let Some(page) = self.free.pop() {
            match backend.release(page) {
                Ok(_) => {}
                Err((page, err)) => {
                    self.quarantined.push(page);
                    first_error.get_or_insert(err);
                }
            }
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// Try the quarantined pages again; ones that still fail stay quarantined.
    pub(super) fn retry_quarantined(&mut self, backend: &mut B) -> Result<(), BackendError> {
        if self.quarantined.is_empty() {
            return Ok(());
        }

        let mut first_error = None;
        let mut failed_pages: Vec<B::Page> = Vec::new();

        while let Some(page) = self.quarantined.pop() {
            match backend.release(page) {
                Ok(_) => {}
                Err((page, err)) => {
                    failed_pages.push(page);
                    first_error.get_or_insert(err);
                }
            }
        }
        self.quarantined.extend(failed_pages);
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    pub(super) fn free_len(&self) -> usize {
        self.free.len()
    }

    pub(super) fn quarantined_len(&self) -> usize {
        self.quarantined.len()
    }
}

impl<B: PageBackend> CacheManager<B> {
    /// Hands the unused pages back to the backend.
    pub fn release_free_pages(&mut self) -> Result<(), CacheError> {
        Ok(self.pool.release_free(&mut self.backend)?)
    }

    /// Retries releasing pages the backend refused to release earlier.
    pub fn retry_quarantined_pages(&mut self) -> Result<(), CacheError> {
        Ok(self.pool.retry_quarantined(&mut self.backend)?)
    }
}
