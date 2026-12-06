use super::{BackendError, PageBackend};
use crate::backend::BackendError::{IdExhausted, ReservationFailed};
use crate::id::next_id;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

struct IdGenerator {
    counter: AtomicU64,
}

impl IdGenerator {
    const fn new(start: u64) -> Self {
        Self {
            counter: AtomicU64::new(start),
        }
    }
    fn try_next_id(&self) -> Result<u64, BackendError> {
        self.counter
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
                current.checked_add(1)
            })
            .map_err(|_| IdExhausted)
    }
}

static GLOBAL_IDS: IdGenerator = IdGenerator::new(1);

#[derive(Debug)]
struct MappingState {
    page_id: u64,
    access_granted: bool,
    clear_pending: bool,
    cleared: bool,
    data: Rc<RefCell<Vec<u8>>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MockOperation {
    Reserve,
    CreatePage,
    Map,
    SetAccess,
    Clear,
    Write,
    Read,
    Wait,
    Unmap,
    Release,
    Free,
}
#[derive(Debug)]
pub struct MockBackend {
    backend_id: u64,
    page_bytes: usize,
    next_id: u64,
    active_reservations: HashMap<u64, usize>,
    active_mappings: HashMap<(u64, usize), MappingState>,
    active_pages: HashSet<u64>,
    fail_next: Option<MockOperation>,
}

#[derive(Debug)]
pub struct MockReservation {
    id: u64,
    backend_id: u64,
    bytes: usize,
}

#[derive(Debug)]
pub struct MockPage {
    id: u64,
    backend_id: u64,
    data: Rc<RefCell<Vec<u8>>>,
}

#[derive(Debug)]
pub struct MockMapping {
    reservation_id: u64,
    backend_id: u64,
    offset: usize,
    page: MockPage,
}

impl MockBackend {
    pub fn new(page_bytes: usize) -> Self {
        assert!(page_bytes > 0);
        MockBackend {
            backend_id: GLOBAL_IDS.try_next_id().expect("backed IDs exhausted"),
            page_bytes,
            next_id: 0,
            active_reservations: HashMap::new(),
            active_mappings: HashMap::new(),
            active_pages: HashSet::new(),
            fail_next: None,
        }
    }
    fn generate_id(&mut self) -> Result<u64, BackendError> {
        next_id(&mut self.next_id).ok_or(IdExhausted)
    }

    pub fn inject_failure(&mut self, operation: MockOperation) {
        self.fail_next = Some(operation);
    }

    fn should_fail(&mut self, operation: MockOperation) -> bool {
        if let Some(val) = self.fail_next
            && val == operation
        {
            self.fail_next = None;
            return true;
        }
        false
    }

    fn is_range_accessible(
        &self,
        reservation: &MockReservation,
        offset: usize,
        length: usize,
    ) -> bool {
        if reservation.backend_id != self.backend_id
            || self.active_reservations.get(&reservation.id) != Some(&reservation.bytes)
        {
            return false;
        }
        let Some(end) = offset.checked_add(length) else {
            return false;
        };
        if end > reservation.bytes {
            return false;
        }
        for position in offset..end {
            let page_offset = position - position % self.page_bytes;
            let Some(state) = self.active_mappings.get(&(reservation.id, page_offset)) else {
                return false;
            };
            if !state.access_granted || state.clear_pending {
                return false;
            }
        }
        true
    }
}

impl PageBackend for MockBackend {
    type Reservation = MockReservation;
    type Page = MockPage;
    type Mapping = MockMapping;
    type Address = u64;

    fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    fn reserve(&mut self, bytes: usize) -> Result<Self::Reservation, BackendError> {
        if self.should_fail(MockOperation::Reserve) {
            return Err(ReservationFailed);
        }
        let id = self.generate_id()?;
        self.active_reservations.insert(id, bytes);
        Ok(MockReservation {
            id,
            backend_id: self.backend_id,
            bytes,
        })
    }

    fn address(&self, reservation: &Self::Reservation) -> Self::Address {
        reservation.id
    }

    fn create_page(&mut self) -> Result<Self::Page, BackendError> {
        if self.should_fail(MockOperation::CreatePage) {
            return Err(BackendError::AllocationFailed);
        }
        let mut data = Vec::new();

        data.try_reserve_exact(self.page_bytes)
            .map_err(|_| BackendError::AllocationFailed)?;

        data.resize(self.page_bytes, 0);

        let id = self.generate_id()?;
        self.active_pages.insert(id);
        Ok(MockPage {
            id,
            backend_id: self.backend_id,
            data: Rc::new(RefCell::new(data)),
        })
    }

    fn map(
        &mut self,
        reservation: &Self::Reservation,
        offset: usize,
        page: Self::Page,
    ) -> Result<Self::Mapping, (Self::Page, BackendError)> {
        if self.should_fail(MockOperation::Map)
            || reservation.backend_id != self.backend_id
            || page.backend_id != self.backend_id
            || !self.active_pages.contains(&page.id)
            || !offset.is_multiple_of(self.page_bytes())
        {
            return Err((page, BackendError::MappingFailed));
        }
        let Some(end_offset) = offset.checked_add(self.page_bytes()) else {
            return Err((page, BackendError::MappingFailed));
        };
        if self.active_reservations.get(&reservation.id) != Some(&reservation.bytes) {
            return Err((page, BackendError::MappingFailed));
        }
        if end_offset > reservation.bytes
            || self.active_mappings.contains_key(&(reservation.id, offset))
        {
            return Err((page, BackendError::MappingFailed));
        }

        self.active_mappings.insert(
            (reservation.id, offset),
            MappingState {
                page_id: page.id,
                access_granted: false,
                clear_pending: false,
                cleared: false,
                data: Rc::clone(&page.data),
            },
        );
        Ok(MockMapping {
            reservation_id: reservation.id,
            backend_id: self.backend_id,
            offset,
            page,
        })
    }

    fn unmap(
        &mut self,
        mapping: Self::Mapping,
    ) -> Result<Self::Page, (Self::Mapping, BackendError)> {
        if self.should_fail(MockOperation::Unmap) {
            return Err((mapping, BackendError::UnmappingFailed));
        }
        let key = (mapping.reservation_id, mapping.offset);

        if mapping.backend_id != self.backend_id
            || !self
                .active_mappings
                .get(&key)
                .is_some_and(|state| state.page_id == mapping.page.id && !state.clear_pending)
        {
            return Err((mapping, BackendError::UnmappingFailed));
        }

        self.active_mappings.remove(&key);
        Ok(mapping.page)
    }

    fn set_access(&mut self, mapping: &Self::Mapping) -> Result<(), BackendError> {
        if self.should_fail(MockOperation::SetAccess) || mapping.backend_id != self.backend_id {
            return Err(BackendError::AccessFailed);
        }

        let key = (mapping.reservation_id, mapping.offset);

        let Some(state) = self.active_mappings.get_mut(&key) else {
            return Err(BackendError::AccessFailed);
        };

        if state.page_id != mapping.page.id {
            return Err(BackendError::AccessFailed);
        }

        state.access_granted = true;
        Ok(())
    }

    fn clear(&mut self, mapping: &Self::Mapping) -> Result<(), BackendError> {
        if self.should_fail(MockOperation::Clear) || mapping.backend_id != self.backend_id {
            return Err(BackendError::ClearFailed);
        }
        let Some(active_mapping) = self
            .active_mappings
            .get_mut(&(mapping.reservation_id, mapping.offset))
        else {
            return Err(BackendError::ClearFailed);
        };

        if mapping.page.id != active_mapping.page_id || !active_mapping.access_granted {
            return Err(BackendError::ClearFailed);
        }
        active_mapping.clear_pending = true;
        active_mapping.cleared = false;
        Ok(())
    }

    fn write_bytes(
        &mut self,
        reservation: &Self::Reservation,
        offset: usize,
        data: &[u8],
    ) -> Result<(), BackendError> {
        if self.should_fail(MockOperation::Write)
            || !self.is_range_accessible(reservation, offset, data.len())
        {
            return Err(BackendError::WriteFailed);
        }
        for (index, &byte) in data.iter().enumerate() {
            let position = offset + index;
            let page_offset = position - position % self.page_bytes;
            let Some(state) = self.active_mappings.get(&(reservation.id, page_offset)) else {
                return Err(BackendError::WriteFailed);
            };
            let mut page = state
                .data
                .try_borrow_mut()
                .map_err(|_| BackendError::WriteFailed)?;
            page[position - page_offset] = byte;
        }
        Ok(())
    }

    fn read_bytes(
        &mut self,
        reservation: &Self::Reservation,
        offset: usize,
        length: usize,
    ) -> Result<Vec<u8>, BackendError> {
        if self.should_fail(MockOperation::Read)
            || !self.is_range_accessible(reservation, offset, length)
        {
            return Err(BackendError::ReadFailed);
        }
        let mut bytes = Vec::new();
        for position in offset..offset + length {
            let page_offset = position - position % self.page_bytes;
            let Some(state) = self.active_mappings.get(&(reservation.id, page_offset)) else {
                return Err(BackendError::ReadFailed);
            };
            let page = state
                .data
                .try_borrow()
                .map_err(|_| BackendError::ReadFailed)?;
            bytes.push(page[position - page_offset]);
        }
        Ok(bytes)
    }

    fn wait(&mut self) -> Result<(), BackendError> {
        if self.should_fail(MockOperation::Wait) {
            return Err(BackendError::SynchronizationFailed);
        }
        for mapping in self.active_mappings.values_mut() {
            if mapping.clear_pending {
                let mut data = mapping
                    .data
                    .try_borrow_mut()
                    .map_err(|_| BackendError::SynchronizationFailed)?;
                data.fill(0);
                mapping.clear_pending = false;
                mapping.cleared = true;
            }
        }
        Ok(())
    }

    fn release(&mut self, page: Self::Page) -> Result<(), (Self::Page, BackendError)> {
        if self.should_fail(MockOperation::Release)
            || page.backend_id != self.backend_id
            || !self.active_pages.contains(&page.id)
        {
            return Err((page, BackendError::PageReleaseFailed));
        }
        self.active_pages.remove(&page.id);
        Ok(())
    }

    fn free(
        &mut self,
        reservation: Self::Reservation,
    ) -> Result<(), (Self::Reservation, BackendError)> {
        if self.should_fail(MockOperation::Free)
            || reservation.backend_id != self.backend_id
            || self.active_reservations.get(&reservation.id) != Some(&reservation.bytes)
        {
            return Err((reservation, BackendError::ReservationFreeFailed));
        }

        for &(reservation_id, _) in self.active_mappings.keys() {
            if reservation_id == reservation.id {
                return Err((reservation, BackendError::ReservationFreeFailed));
            }
        }
        self.active_reservations.remove(&reservation.id);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
