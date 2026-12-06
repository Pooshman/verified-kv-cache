use crate::backend::{BackendError, PageBackend};
use flux_rs::attrs::{invariant, refined_by, spec};

#[cfg(test)]
mod tests;

/// Pages mapped one after another into a reservation.
// refined by the bytes they cover: from start up to end, never past limit
// every mapping in the list is cleared
#[refined_by(start: int, end: int, limit: int)]
#[invariant(start <= end)]
#[invariant(end <= limit)]
pub(in crate::cache) struct Mappings<B: PageBackend> {
    #[field(Vec<B::Mapping{m: B::cleared(m)}>)]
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

    // maps one page at the end and hands the mapping over, to be added once it is cleared
    // fails without mapping if the page would pass the limit
    #[spec(fn(&Mappings<B>[@s, @e, @l], &mut B, &B::Reservation, B::Page, page_size: usize)
        -> Result<B::Mapping{m: B::mapped_at(m, e)}, (B::Page, BackendError)>[#ok]
        ensures ok => e + page_size <= l)]
    pub(super) fn map_next(
        &self,
        backend: &mut B,
        reservation: &B::Reservation,
        page: B::Page,
        page_size: usize,
    ) -> Result<B::Mapping, (B::Page, BackendError)> {
        if page_size > self.limit - self.end {
            return Err((page, BackendError::MappingFailed));
        }
        backend.map(reservation, self.end, page)
    }

    // adds a cleared mapping that sits exactly at the end, which then moves one page further
    #[spec(fn(self: &strg Mappings<B>[@s, @e, @l], B::Mapping{m: B::mapped_at(m, e) && B::cleared(m)},
            page_size: usize{e + page_size <= l})
        ensures self: Mappings<B>[s, e + page_size, l])]
    pub(super) fn push(&mut self, mapping: B::Mapping, page_size: usize) {
        self.list.push(mapping);
        self.end += page_size;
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
    pub(super) fn append(&mut self, mut batch: Mappings<B>) {
        self.list.append(&mut batch.list);
        self.end = batch.end;
    }

    // hands every mapping over, leaving none
    #[spec(fn(self: &strg Mappings<B>[@s, @e, @l]) -> Vec<B::Mapping>
        ensures self: Mappings<B>[s, s, l])]
    pub(super) fn take_all(&mut self) -> Vec<B::Mapping> {
        let mut mappings = Vec::new();
        mappings.append(&mut self.list);
        self.end = self.start;
        mappings
    }

    pub(super) fn into_list(self) -> Vec<B::Mapping> {
        self.list
    }

    pub(in crate::cache) fn len(&self) -> usize {
        self.list.len()
    }

    #[cfg(test)]
    pub(in crate::cache) fn is_empty(&self) -> bool {
        self.list.is_empty()
    }
}
