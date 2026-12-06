use crate::backend::{BackendError, PageBackend};
use flux_rs::attrs::{invariant, refined_by, spec};

#[cfg(test)]
mod tests;

/// Pages mapped one after another into a reservation.
// refined by the bytes they cover: from start up to end, never past limit
#[refined_by(start: int, end: int, limit: int)]
#[invariant(start <= end)]
#[invariant(end <= limit)]
pub(in crate::cache) struct Mappings<B: PageBackend> {
    list: Vec<B::Mapping>,
    #[field(usize[start])]
    start: usize,
    #[field(usize[end])]
    end: usize,
    #[field(usize[limit])]
    limit: usize,
}

impl<B: PageBackend> Mappings<B> {
    #[spec(fn(start: usize, limit: usize{start <= limit}) -> Mappings<B>[start, start, limit])]
    pub(super) fn new(start: usize, limit: usize) -> Self {
        Mappings {
            list: Vec::new(),
            start,
            end: start,
            limit,
        }
    }

    // maps one page at the end, which then moves one page further
    // fails without mapping if the page would pass the limit
    #[spec(fn(self: &strg Mappings<B>[@s, @e, @l], &mut B, &B::Reservation, B::Page, page_size: usize)
        -> Result<(), (B::Page, BackendError)>[#ok]
        ensures self: Mappings<B>[s, if ok { e + page_size } else { e }, l])]
    pub(super) fn map_next(
        &mut self,
        backend: &mut B,
        reservation: &B::Reservation,
        page: B::Page,
        page_size: usize,
    ) -> Result<(), (B::Page, BackendError)> {
        if page_size > self.limit - self.end {
            return Err((page, BackendError::MappingFailed));
        }
        match backend.map(reservation, self.end, page) {
            Ok(mapping) => {
                self.push(mapping, page_size);
                Ok(())
            }
            Err(error) => Err(error),
        }
    }

    // true when the pages reach the limit
    #[spec(fn(&Mappings<B>[@s, @e, @l]) -> bool[e == l])]
    pub(super) fn is_complete(&self) -> bool {
        self.end == self.limit
    }

    // adds a batch that starts where these pages end
    #[spec(fn(self: &strg Mappings<B>[@s, @e, @l], Mappings<B>[e, @e2, @l2])
        requires e2 <= l
        ensures self: Mappings<B>[s, e2, l])]
    pub(super) fn append(&mut self, batch: Mappings<B>) {
        self.list.extend(batch.list);
        self.end = batch.end;
    }

    // hands every mapping over, leaving none
    #[spec(fn(self: &strg Mappings<B>[@s, @e, @l]) -> Vec<B::Mapping>
        ensures self: Mappings<B>[s, s, l])]
    pub(super) fn take_all(&mut self) -> Vec<B::Mapping> {
        self.end = self.start;
        std::mem::take(&mut self.list)
    }

    pub(super) fn into_list(self) -> Vec<B::Mapping> {
        self.list
    }

    pub(super) fn iter(&self) -> std::slice::Iter<'_, B::Mapping> {
        self.list.iter()
    }

    pub(in crate::cache) fn len(&self) -> usize {
        self.list.len()
    }

    #[cfg(test)]
    pub(in crate::cache) fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    // adds a mapping that sits exactly at the end, which then moves one page further
    #[spec(fn(self: &strg Mappings<B>[@s, @e, @l], B::Mapping{m: B::mapped_at(m, e)},
            page_size: usize{e + page_size <= l})
        ensures self: Mappings<B>[s, e + page_size, l])]
    fn push(&mut self, mapping: B::Mapping, page_size: usize) {
        self.list.push(mapping);
        self.end += page_size;
    }
}
