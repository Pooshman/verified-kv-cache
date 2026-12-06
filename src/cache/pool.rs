use crate::backend::{BackendError, PageBackend};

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

    /// Take one page: reuse a free one, or create a new one.
    pub(super) fn take(&mut self, backend: &mut B) -> Result<B::Page, BackendError> {
        match self.free.pop() {
            Some(page) => Ok(page),
            None => backend.create_page(),
        }
    }

    pub(super) fn put_back(&mut self, page: B::Page) {
        self.free.push(page);
    }

    pub(super) fn release_free(&mut self, backend: &mut B) -> Result<(), BackendError> {
        let pages = std::mem::take(&mut self.free);
        self.release_all(backend, pages)
    }

    /// Try the quarantined pages again; ones that still fail stay quarantined.
    pub(super) fn retry_quarantined(&mut self, backend: &mut B) -> Result<(), BackendError> {
        let pages = std::mem::take(&mut self.quarantined);
        self.release_all(backend, pages)
    }

    pub(super) fn free_len(&self) -> usize {
        self.free.len()
    }

    pub(super) fn quarantined_len(&self) -> usize {
        self.quarantined.len()
    }

    /// Release each page. Pages that fail to release are quarantined.
    fn release_all(
        &mut self,
        backend: &mut B,
        mut pages: Vec<B::Page>,
    ) -> Result<(), BackendError> {
        let mut first_error = None;

        while let Some(page) = pages.pop() {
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
}
