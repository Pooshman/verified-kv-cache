use super::{BackendError, PageBackend};
use crate::backend::BackendError::{IdExhausted, ReservationFailed};
use crate::util::id::next_id;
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
mod tests {
    use super::*;
    use crate::backend::BackendError::{MappingFailed, UnmappingFailed};
    use std::collections::HashSet;

    #[test]
    fn backend_should_generate_unique_ids() {
        let mut backend = MockBackend::new(4);

        let reservation = backend.reserve(8).unwrap();
        let page = backend.create_page().unwrap();
        let reservation2 = backend.reserve(8).unwrap();
        let page2 = backend.create_page().unwrap();

        let length = HashSet::from([reservation.id, page.id, reservation2.id, page2.id]).len();
        assert_eq!(length, 4);
    }
    #[test]
    fn create_page_should_allocate_exact_page_size() {
        let mut backend = MockBackend::new(4);
        let page = backend.create_page().unwrap();
        assert_eq!(page.data.borrow().len(), 4);

        for &val in &*page.data.borrow() {
            assert_eq!(val, 0)
        }
    }

    #[test]
    fn generate_id_should_reject_overflow() {
        let mut backend = MockBackend::new(4);

        backend.next_id = u64::MAX;

        assert_eq!(backend.generate_id(), Err(IdExhausted));
        assert_eq!(backend.next_id, u64::MAX);
    }

    #[test]
    fn map_should_accept_aligned_offset() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        let page = backend.create_page().unwrap();
        let page_id = page.id;
        let mapping = backend.map(&reservation, 4, page).unwrap();
        assert_eq!(mapping.reservation_id, reservation.id);
        assert_eq!(mapping.offset, 4);
        assert_eq!(mapping.page.id, page_id)
    }

    #[test]
    fn map_should_reject_unaligned_offset() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        let page = backend.create_page().unwrap();
        let page_id = page.id;
        let (returned_page, error) = backend.map(&reservation, 2, page).unwrap_err();

        assert_eq!(error, MappingFailed);
        assert_eq!(returned_page.id, page_id);
        assert_eq!(*returned_page.data.borrow(), vec![0; 4]);
    }

    #[test]
    fn map_should_reject_exceeding_reservation() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        let page = backend.create_page().unwrap();
        let page_id = page.id;
        let (returned_page, error) = backend.map(&reservation, 8, page).unwrap_err();

        assert_eq!(error, MappingFailed);
        assert_eq!(returned_page.id, page_id);
        assert_eq!(*returned_page.data.borrow(), vec![0; 4]);
    }

    #[test]
    fn unmap_should_return_original_page() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        let page = backend.create_page().unwrap();
        let page_id = page.id;
        let mapping = backend.map(&reservation, 0, page).unwrap();
        assert_eq!(backend.unmap(mapping).unwrap().id, page_id);
    }

    #[test]
    fn unmap_should_preserve_page_contents() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        let page = backend.create_page().unwrap();
        *page.data.borrow_mut() = vec![1, 2, 3, 4];
        let mapping = backend.map(&reservation, 0, page).unwrap();
        assert_eq!(
            *backend.unmap(mapping).unwrap().data.borrow(),
            vec![1, 2, 3, 4]
        );
    }

    #[test]
    fn map_should_reject_occupied_offset() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        let page = backend.create_page().unwrap();
        let page2 = backend.create_page().unwrap();
        let page2_id = page2.id;
        backend.map(&reservation, 0, page).unwrap();

        let (returned_page, error) = backend.map(&reservation, 0, page2).unwrap_err();

        assert_eq!(error, MappingFailed);
        assert_eq!(returned_page.id, page2_id);
    }

    #[test]
    fn map_should_allow_same_offset_in_different_reservations() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        let reservation2 = backend.reserve(8).unwrap();
        let page = backend.create_page().unwrap();
        let page2 = backend.create_page().unwrap();
        backend.map(&reservation, 0, page).unwrap();
        backend.map(&reservation2, 0, page2).unwrap();
    }

    #[test]
    fn unmap_should_release_occupied_offset() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        let page = backend.create_page().unwrap();
        let page2 = backend.create_page().unwrap();
        let mapping = backend.map(&reservation, 0, page).unwrap();
        backend.unmap(mapping).unwrap();
        backend.map(&reservation, 0, page2).unwrap();
    }

    #[test]
    fn address_should_identify_reservation() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        let reservation2 = backend.reserve(8).unwrap();

        assert_eq!(backend.address(&reservation), backend.address(&reservation));
        assert_ne!(
            backend.address(&reservation),
            backend.address(&reservation2)
        );
    }

    #[test]
    fn reserve_should_register_reservation() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        assert_eq!(
            *backend.active_reservations.get(&reservation.id).unwrap(),
            8
        )
    }

    #[test]
    fn map_should_reject_unknown_reservation() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        let mut backend2 = MockBackend::new(4);
        let page = backend2.create_page().unwrap();
        let (_, error) = backend2.map(&reservation, 0, page).unwrap_err();

        assert_eq!(error, MappingFailed);
    }

    #[test]
    fn map_should_reject_mismatched_reservation_size() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();

        let reservation2 = MockReservation {
            id: reservation.id,
            backend_id: backend.backend_id,
            bytes: 4,
        };
        let page = backend.create_page().unwrap();
        let (_, error) = backend.map(&reservation2, 0, page).unwrap_err();

        assert_eq!(error, MappingFailed);
    }
    #[test]
    fn map_should_reject_foreign_reservation() {
        let mut backend = MockBackend::new(4);
        let mut backend2 = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        let reservation2 = backend2.reserve(8).unwrap();

        let page = backend.create_page().unwrap();
        let (_, error) = backend.map(&reservation2, 0, page).unwrap_err();

        assert_eq!(error, MappingFailed);
        assert_eq!(reservation.id, reservation2.id);
        assert_ne!(reservation.backend_id, reservation2.backend_id);
    }

    #[test]
    fn backend_should_generate_unique_backend_ids() {
        let backend = MockBackend::new(4);
        let backend2 = MockBackend::new(4);
        assert_ne!(backend.backend_id, backend2.backend_id)
    }

    #[test]
    fn map_should_reject_foreign_page() {
        let mut backend = MockBackend::new(4);
        let mut backend2 = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        let page = backend2.create_page().unwrap();
        let (_, error) = backend.map(&reservation, 0, page).unwrap_err();
        assert_eq!(error, MappingFailed);
    }
    #[test]
    fn unmap_should_reject_foreign_mapping() {
        let mut backend = MockBackend::new(4);
        let mut backend2 = MockBackend::new(4);
        let reservation = backend2.reserve(8).unwrap();
        let page = backend2.create_page().unwrap();
        let mapping = backend2.map(&reservation, 4, page).unwrap();
        let (_, error) = backend.unmap(mapping).unwrap_err();

        assert_eq!(error, UnmappingFailed);
    }

    #[test]
    fn free_should_remove_reservation() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        let reservation_id = reservation.id;
        assert_eq!(backend.free(reservation).unwrap(), ());
        assert_eq!(backend.active_reservations.get(&reservation_id), None)
    }
    #[test]
    fn free_should_reject_reservation_with_active_mappings() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        let reservation_id = reservation.id;
        let page = backend.create_page().unwrap();
        let mapping = backend.map(&reservation, 0, page).unwrap();
        let (reservation, error) = backend.free(reservation).unwrap_err();

        assert_eq!(error, BackendError::ReservationFreeFailed);
        assert_ne!(backend.active_reservations.get(&reservation_id), None);
        backend.unmap(mapping).unwrap();

        assert_eq!(backend.free(reservation).unwrap(), ());
    }

    #[test]
    fn free_should_reject_foreign_reservation() {
        let mut backend = MockBackend::new(4);
        let mut backend2 = MockBackend::new(4);
        let reservation = backend2.reserve(8).unwrap();
        let (reservation, error) = backend.free(reservation).unwrap_err();
        assert_eq!(error, BackendError::ReservationFreeFailed);
        assert_eq!(backend2.free(reservation).unwrap(), ());
    }

    #[test]
    fn create_page_should_register_page() {
        let mut backend = MockBackend::new(4);
        let page = backend.create_page().unwrap();
        assert!(backend.active_pages.contains(&page.id));
    }

    #[test]
    fn release_should_remove_page() {
        let mut backend = MockBackend::new(4);
        let page = backend.create_page().unwrap();
        let page_id = page.id;
        backend.release(page).unwrap();
        assert!(!backend.active_pages.contains(&page_id));
    }

    #[test]
    fn release_should_reject_foreign_page() {
        let mut backend = MockBackend::new(4);
        let mut backend2 = MockBackend::new(4);
        let page = backend2.create_page().unwrap();
        let (page, err) = backend.release(page).unwrap_err();

        assert_eq!(err, BackendError::PageReleaseFailed);
        backend2.release(page).unwrap();
    }

    #[test]
    fn release_should_reject_unknown_page() {
        let mut backend = MockBackend::new(4);
        let page = MockPage {
            id: 0,
            backend_id: backend.backend_id,
            data: Rc::new(RefCell::new(Vec::new())),
        };
        let (_, err) = backend.release(page).unwrap_err();
        assert_eq!(err, BackendError::PageReleaseFailed);
    }

    #[test]
    fn map_should_reject_unknown_page() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        let page = MockPage {
            id: 0,
            backend_id: backend.backend_id,
            data: Rc::new(RefCell::new(Vec::new())),
        };
        let (_, err) = backend.map(&reservation, 0, page).unwrap_err();
        assert_eq!(err, MappingFailed);
    }

    #[test]
    fn map_should_initialize_access_as_denied() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        let page = backend.create_page().unwrap();
        let mapping = backend.map(&reservation, 0, page).unwrap();
        assert!(
            !backend
                .active_mappings
                .get(&(mapping.reservation_id, mapping.offset))
                .unwrap()
                .access_granted
        )
    }

    #[test]
    fn set_access_should_grant_access() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        let page = backend.create_page().unwrap();
        let mapping = backend.map(&reservation, 0, page).unwrap();
        assert!(
            !backend
                .active_mappings
                .get(&(mapping.reservation_id, mapping.offset))
                .unwrap()
                .access_granted
        );
        backend.set_access(&mapping).unwrap();
        assert!(
            backend
                .active_mappings
                .get(&(mapping.reservation_id, mapping.offset))
                .unwrap()
                .access_granted
        );
    }

    #[test]
    fn set_access_should_reject_unknown_mapping() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        let page = backend.create_page().unwrap();
        let mapping = MockMapping {
            reservation_id: reservation.id,
            page,
            backend_id: backend.backend_id,
            offset: 0,
        };
        assert_eq!(
            backend.set_access(&mapping).unwrap_err(),
            BackendError::AccessFailed
        );
    }

    #[test]
    fn set_access_should_reject_foreign_mapping() {
        let mut backend = MockBackend::new(4);
        let mut backend2 = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        let page = backend.create_page().unwrap();
        let mapping = backend.map(&reservation, 0, page).unwrap();
        assert_eq!(
            backend2.set_access(&mapping).unwrap_err(),
            BackendError::AccessFailed
        );
    }
    #[test]
    fn set_access_should_reject_mismatched_page_id() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        let page = backend.create_page().unwrap();
        let original_mapping = backend.map(&reservation, 0, page).unwrap();
        let fake_mapping = MockMapping {
            offset: 0,
            backend_id: backend.backend_id,
            reservation_id: reservation.id,
            page: MockPage {
                id: 3,
                backend_id: backend.backend_id,
                data: Rc::new(RefCell::new(Vec::new())),
            },
        };
        assert_eq!(
            backend.set_access(&fake_mapping).unwrap_err(),
            BackendError::AccessFailed
        );
        backend.set_access(&original_mapping).unwrap();
        backend.unmap(original_mapping).unwrap();
    }
    #[test]
    fn clear_should_reject_mapping_without_access() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        let page = backend.create_page().unwrap();
        let mapping = backend.map(&reservation, 0, page).unwrap();
        assert_eq!(
            backend.clear(&mapping).unwrap_err(),
            BackendError::ClearFailed
        )
    }
    #[test]
    fn clear_should_mark_operation_pending() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        let page = backend.create_page().unwrap();
        let mapping = backend.map(&reservation, 0, page).unwrap();
        backend.set_access(&mapping).unwrap();
        backend.clear(&mapping).unwrap();
        assert!(
            backend
                .active_mappings
                .get(&(mapping.reservation_id, mapping.offset))
                .unwrap()
                .clear_pending
        );
    }
    #[test]
    fn clear_should_not_modify_memory_before_wait() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        let page = backend.create_page().unwrap();
        page.data.borrow_mut().fill(2);
        let mapping = backend.map(&reservation, 0, page).unwrap();
        backend.set_access(&mapping).unwrap();
        backend.clear(&mapping).unwrap();
        assert!(
            backend
                .active_mappings
                .get(&(mapping.reservation_id, mapping.offset))
                .unwrap()
                .clear_pending
        );
        assert_eq!(mapping.page.data.borrow().as_slice(), &[2, 2, 2, 2])
    }
    #[test]
    fn wait_should_complete_pending_clears() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        let page = backend.create_page().unwrap();
        page.data.borrow_mut().fill(2);
        let mapping = backend.map(&reservation, 0, page).unwrap();
        backend.set_access(&mapping).unwrap();
        backend.clear(&mapping).unwrap();
        assert_eq!(mapping.page.data.borrow().as_slice(), &[2, 2, 2, 2]);
        backend.wait().unwrap();
        let active_mapping = backend
            .active_mappings
            .get(&(mapping.reservation_id, mapping.offset))
            .unwrap();
        assert!(!active_mapping.clear_pending && active_mapping.cleared);
        assert_eq!(mapping.page.data.borrow().as_slice(), &[0, 0, 0, 0])
    }
    #[test]
    fn unmap_should_reject_pending_clear() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        let page = backend.create_page().unwrap();
        let mapping = backend.map(&reservation, 0, page).unwrap();
        backend.set_access(&mapping).unwrap();
        backend.clear(&mapping).unwrap();
        let (mapping, err) = backend.unmap(mapping).unwrap_err();

        assert_eq!(err, UnmappingFailed);

        backend.wait().unwrap();
        backend.unmap(mapping).unwrap();
    }
    #[test]
    fn wait_should_report_borrow_conflict() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        let page = backend.create_page().unwrap();
        let mapping = backend.map(&reservation, 0, page).unwrap();
        backend.set_access(&mapping).unwrap();
        backend.clear(&mapping).unwrap();
        let data = mapping.page.data.borrow_mut();
        assert_eq!(
            backend.wait().unwrap_err(),
            BackendError::SynchronizationFailed
        );
        drop(data);
        backend.wait().unwrap();
    }

    #[test]
    fn wait_should_complete_multiple_pending_clears() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();

        let page1 = backend.create_page().unwrap();
        let page2 = backend.create_page().unwrap();

        page1.data.borrow_mut().fill(1);
        page2.data.borrow_mut().fill(2);

        let mapping1 = backend.map(&reservation, 0, page1).unwrap();
        let mapping2 = backend.map(&reservation, 4, page2).unwrap();

        backend.set_access(&mapping1).unwrap();
        backend.set_access(&mapping2).unwrap();
        backend.clear(&mapping1).unwrap();
        backend.clear(&mapping2).unwrap();

        assert_eq!(mapping1.page.data.borrow().as_slice(), &[1; 4]);
        assert_eq!(mapping2.page.data.borrow().as_slice(), &[2; 4]);

        backend.wait().unwrap();

        assert_eq!(mapping1.page.data.borrow().as_slice(), &[0; 4]);
        assert_eq!(mapping2.page.data.borrow().as_slice(), &[0; 4]);

        for mapping in [&mapping1, &mapping2] {
            let state = backend
                .active_mappings
                .get(&(mapping.reservation_id, mapping.offset))
                .unwrap();
            assert!(!state.clear_pending);
            assert!(state.cleared);
        }

        backend.unmap(mapping1).unwrap();
        backend.unmap(mapping2).unwrap();
    }

    #[test]
    fn should_fail_should_consume_matching_failure() {
        let mut backend = MockBackend::new(4);

        backend.inject_failure(MockOperation::Map);

        assert!(backend.should_fail(MockOperation::Map));
        assert!(!backend.should_fail(MockOperation::Map));
        assert_eq!(backend.fail_next, None);
    }

    #[test]
    fn should_fail_should_preserve_unmatched_failure() {
        let mut backend = MockBackend::new(4);

        backend.inject_failure(MockOperation::Map);

        assert!(!backend.should_fail(MockOperation::Clear));
        assert_eq!(backend.fail_next, Some(MockOperation::Map));

        assert!(backend.should_fail(MockOperation::Map));
        assert_eq!(backend.fail_next, None);
    }

    #[test]
    fn map_should_return_page_on_injected_failure() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();

        let page = backend.create_page().unwrap();
        let page_id = page.id;
        page.data.borrow_mut().fill(7);

        backend.inject_failure(MockOperation::Map);

        let (page, error) = backend.map(&reservation, 0, page).unwrap_err();

        assert_eq!(error, BackendError::MappingFailed);
        assert_eq!(page.id, page_id);
        assert_eq!(page.data.borrow().as_slice(), &[7; 4]);

        assert!(backend.active_mappings.is_empty());
        assert!(backend.active_pages.contains(&page_id));

        let mapping = backend.map(&reservation, 0, page).unwrap();

        assert_eq!(mapping.page.id, page_id);

        let page = backend.unmap(mapping).unwrap();

        backend.release(page).unwrap();
        backend.free(reservation).unwrap();
    }

    #[test]
    fn wait_should_preserve_pending_clears_on_injected_failure() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();

        let page = backend.create_page().unwrap();
        page.data.borrow_mut().fill(9);

        let mapping = backend.map(&reservation, 0, page).unwrap();
        let key = (mapping.reservation_id, mapping.offset);

        backend.set_access(&mapping).unwrap();
        backend.clear(&mapping).unwrap();

        backend.inject_failure(MockOperation::Wait);

        assert_eq!(
            backend.wait().unwrap_err(),
            BackendError::SynchronizationFailed
        );

        let state = backend.active_mappings.get(&key).unwrap();

        assert!(state.clear_pending);
        assert!(!state.cleared);
        assert_eq!(mapping.page.data.borrow().as_slice(), &[9; 4]);

        backend.wait().unwrap();

        let state = backend.active_mappings.get(&key).unwrap();

        assert!(!state.clear_pending);
        assert!(state.cleared);
        assert_eq!(mapping.page.data.borrow().as_slice(), &[0; 4]);

        let page = backend.unmap(mapping).unwrap();

        backend.release(page).unwrap();
        backend.free(reservation).unwrap();
    }

    #[test]
    fn write_bytes_should_write_across_page_boundaries() {
        let mut backend = MockBackend::new(4);

        let reservation = backend.reserve(8).unwrap();

        let page_a = backend.create_page().unwrap();
        let page_b = backend.create_page().unwrap();

        let mapping_a = backend.map(&reservation, 0, page_a).unwrap();
        let mapping_b = backend.map(&reservation, 4, page_b).unwrap();

        backend.set_access(&mapping_a).unwrap();
        backend.set_access(&mapping_b).unwrap();

        backend.clear(&mapping_a).unwrap();
        backend.clear(&mapping_b).unwrap();
        backend.wait().unwrap();

        backend
            .write_bytes(&reservation, 2, &[10, 20, 30, 40])
            .unwrap();

        assert_eq!(mapping_a.page.data.borrow().as_slice(), &[0, 0, 10, 20]);

        assert_eq!(mapping_b.page.data.borrow().as_slice(), &[30, 40, 0, 0]);
    }

    #[test]
    fn read_bytes_should_return_written_data() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        let page = backend.create_page().unwrap();
        let page2 = backend.create_page().unwrap();
        let mapping = backend.map(&reservation, 0, page).unwrap();
        let mapping2 = backend.map(&reservation, 4, page2).unwrap();
        backend.set_access(&mapping).unwrap();
        backend.set_access(&mapping2).unwrap();

        backend
            .write_bytes(&reservation, 2, &[10, 20, 30, 40])
            .unwrap();

        assert_eq!(
            backend.read_bytes(&reservation, 0, 8).unwrap(),
            vec![0, 0, 10, 20, 30, 40, 0, 0]
        );
    }

    #[test]
    fn write_bytes_should_reject_exceeding_reservation() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(4).unwrap();
        let page = backend.create_page().unwrap();
        let mapping = backend.map(&reservation, 0, page).unwrap();
        backend.set_access(&mapping).unwrap();

        assert_eq!(
            backend
                .write_bytes(&reservation, 2, &[1, 2, 3])
                .unwrap_err(),
            BackendError::WriteFailed
        );
        assert_eq!(mapping.page.data.borrow().as_slice(), &[0; 4]);
    }

    #[test]
    fn read_bytes_should_reject_exceeding_reservation() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(4).unwrap();
        let page = backend.create_page().unwrap();
        let mapping = backend.map(&reservation, 0, page).unwrap();
        backend.set_access(&mapping).unwrap();

        assert_eq!(
            backend.read_bytes(&reservation, 2, 3).unwrap_err(),
            BackendError::ReadFailed
        );
    }

    #[test]
    fn write_bytes_should_reject_unmapped_page() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(8).unwrap();
        let page = backend.create_page().unwrap();
        let mapping = backend.map(&reservation, 0, page).unwrap();
        backend.set_access(&mapping).unwrap();

        assert_eq!(
            backend.write_bytes(&reservation, 3, &[1, 2]).unwrap_err(),
            BackendError::WriteFailed
        );
        assert_eq!(mapping.page.data.borrow().as_slice(), &[0; 4]);
    }

    #[test]
    fn write_bytes_should_reject_mapping_without_access() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(4).unwrap();
        let page = backend.create_page().unwrap();
        let mapping = backend.map(&reservation, 0, page).unwrap();

        assert_eq!(
            backend.write_bytes(&reservation, 0, &[1]).unwrap_err(),
            BackendError::WriteFailed
        );
        assert_eq!(mapping.page.data.borrow().as_slice(), &[0; 4]);
    }

    #[test]
    fn write_bytes_should_reject_pending_clear() {
        let mut backend = MockBackend::new(4);
        let reservation = backend.reserve(4).unwrap();
        let page = backend.create_page().unwrap();
        let mapping = backend.map(&reservation, 0, page).unwrap();
        backend.set_access(&mapping).unwrap();
        backend.clear(&mapping).unwrap();

        assert_eq!(
            backend.write_bytes(&reservation, 0, &[1]).unwrap_err(),
            BackendError::WriteFailed
        );

        backend.wait().unwrap();
        backend.write_bytes(&reservation, 0, &[1]).unwrap();
        assert_eq!(mapping.page.data.borrow().as_slice(), &[1, 0, 0, 0]);
    }
}
