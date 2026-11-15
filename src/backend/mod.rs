pub mod mock;

#[derive(Debug, PartialEq)]
pub enum BackendError {
    IdExhausted,
    AllocationFailed,
    MappingFailed,
    AccessFailed,
    ClearFailed,
    SynchronizationFailed,
    UnmappingFailed,
    ReservationFreeFailed,
    PageReleaseFailed,
    ReservationFailed,
}

pub trait PageBackend {
    type Reservation;
    type Page;
    type Mapping;

    fn page_bytes(&self) -> usize;

    fn reserve(&mut self, bytes: usize) -> Result<Self::Reservation, BackendError>;

    fn create_page(&mut self) -> Result<Self::Page, BackendError>;

    fn map(
        &mut self,
        reservation: &Self::Reservation,
        offset: usize,
        page: Self::Page,
    ) -> Result<Self::Mapping, (Self::Page, BackendError)>;

    fn unmap(
        &mut self,
        mapping: Self::Mapping,
    ) -> Result<Self::Page, (Self::Mapping, BackendError)>;

    fn set_access(&mut self, mapping: &Self::Mapping) -> Result<(), BackendError>;
    fn clear(&mut self, mapping: &Self::Mapping) -> Result<(), BackendError>;
    fn wait(&mut self) -> Result<(), BackendError>;
    fn release(&mut self, page: Self::Page) -> Result<(), (Self::Page, BackendError)>;
    fn free(
        &mut self,
        reservation: Self::Reservation,
    ) -> Result<(), (Self::Reservation, BackendError)>;
}
