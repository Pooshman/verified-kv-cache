use super::*;
use crate::backend::mock::MockBackend;

#[test]
fn map_pages_should_reject_too_few_pages() {
    let mut backend = MockBackend::new(4);
    let mut pool = PagePool::new();
    let reservation = backend.reserve(8).unwrap();
    let mut request = RequestState::new(reservation, 8);
    let pages = vec![backend.create_page().unwrap()];

    let result = request.map_pages(&mut backend, &mut pool, pages, 4, 8);

    assert!(matches!(result, Err(CacheError::InvalidTarget)));
    assert_eq!(pool.free_len(), 1);
    assert!(request.mappings.is_empty());
}

#[test]
fn map_pages_should_reject_too_many_pages() {
    let mut backend = MockBackend::new(4);
    let mut pool = PagePool::new();
    let reservation = backend.reserve(8).unwrap();
    let mut request = RequestState::new(reservation, 8);
    let pages = vec![
        backend.create_page().unwrap(),
        backend.create_page().unwrap(),
        backend.create_page().unwrap(),
    ];

    let result = request.map_pages(&mut backend, &mut pool, pages, 4, 8);

    assert!(matches!(
        result,
        Err(CacheError::Backend(BackendError::MappingFailed))
    ));
    assert_eq!(pool.free_len(), 3);
    assert!(request.mappings.is_empty());
}
