use super::*;
use crate::backend::mock::{MockBackend, MockOperation};

#[test]
fn map_next_should_not_add_the_mapping() {
    let mut backend = MockBackend::new(4);
    let reservation = backend.reserve(8).unwrap();
    let page = backend.create_page().unwrap();
    let mappings = Mappings::new(0, 8);

    mappings
        .map_next(&mut backend, &reservation, page, 4)
        .unwrap();

    assert!(mappings.is_empty());
}

#[test]
fn map_next_should_refuse_a_page_past_the_limit() {
    let mut backend = MockBackend::new(4);
    let reservation = backend.reserve(8).unwrap();
    let first = backend.create_page().unwrap();
    let second = backend.create_page().unwrap();
    let mut mappings = Mappings::new(0, 4);
    let mapping = mappings
        .map_next(&mut backend, &reservation, first, 4)
        .unwrap();
    mappings.push(mapping, 4);

    let result = mappings.map_next(&mut backend, &reservation, second, 4);

    assert!(matches!(result, Err((_, BackendError::MappingFailed))));
    assert_eq!(mappings.len(), 1);
}

#[test]
fn map_next_should_keep_the_page_on_mapping_failure() {
    let mut backend = MockBackend::new(4);
    let reservation = backend.reserve(8).unwrap();
    let page = backend.create_page().unwrap();
    let mappings = Mappings::new(0, 8);
    backend.inject_failure(MockOperation::Map);

    let result = mappings.map_next(&mut backend, &reservation, page, 4);

    assert!(matches!(result, Err((_, BackendError::MappingFailed))));
    assert!(mappings.is_empty());
}

#[test]
fn push_should_add_one_mapping() {
    let mut backend = MockBackend::new(4);
    let reservation = backend.reserve(8).unwrap();
    let page = backend.create_page().unwrap();
    let mut mappings = Mappings::new(0, 8);
    let mapping = mappings
        .map_next(&mut backend, &reservation, page, 4)
        .unwrap();

    mappings.push(mapping, 4);

    assert_eq!(mappings.len(), 1);
    assert!(!mappings.is_complete());
}

#[test]
fn push_should_reach_the_limit_one_page_at_a_time() {
    let mut backend = MockBackend::new(4);
    let reservation = backend.reserve(8).unwrap();
    let first = backend.create_page().unwrap();
    let second = backend.create_page().unwrap();
    let mut mappings = Mappings::new(0, 8);

    let mapping = mappings
        .map_next(&mut backend, &reservation, first, 4)
        .unwrap();
    mappings.push(mapping, 4);
    let mapping = mappings
        .map_next(&mut backend, &reservation, second, 4)
        .unwrap();
    mappings.push(mapping, 4);

    assert_eq!(mappings.len(), 2);
    assert!(mappings.is_complete());
}

#[test]
fn append_should_add_a_batch_at_the_end() {
    let mut backend = MockBackend::new(4);
    let reservation = backend.reserve(8).unwrap();
    let first = backend.create_page().unwrap();
    let second = backend.create_page().unwrap();
    let mut mappings = Mappings::new(0, 8);
    let mapping = mappings
        .map_next(&mut backend, &reservation, first, 4)
        .unwrap();
    mappings.push(mapping, 4);
    let mut batch = Mappings::new(4, 8);
    let mapping = batch
        .map_next(&mut backend, &reservation, second, 4)
        .unwrap();
    batch.push(mapping, 4);

    mappings.append(batch);

    assert_eq!(mappings.len(), 2);
    assert!(mappings.is_complete());
}

#[test]
fn take_all_should_leave_none() {
    let mut backend = MockBackend::new(4);
    let reservation = backend.reserve(8).unwrap();
    let page = backend.create_page().unwrap();
    let mut mappings = Mappings::new(0, 8);
    let mapping = mappings
        .map_next(&mut backend, &reservation, page, 4)
        .unwrap();
    mappings.push(mapping, 4);

    let taken = mappings.take_all();

    assert_eq!(taken.len(), 1);
    assert!(mappings.is_empty());
}
