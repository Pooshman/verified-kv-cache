use super::*;
use crate::backend::BackendError::SynchronizationFailed;
use crate::backend::mock::{MockBackend, MockOperation};

#[test]
fn manager_should_start_empty() {
    let cache = CacheManager::new(MockBackend::new(4));
    assert_eq!(cache.requests.len(), 0);
    assert_eq!(cache.pool.free_len(), 0);
    assert_eq!(cache.next_request_id, 0);
}

#[test]
fn create_request_should_register_request() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    let request = cache.requests.get(&request_id).unwrap();

    assert_eq!(request.lengths.reserved(), 8);
    assert_eq!(request.lengths.prepared(), 0);
    assert_eq!(request.lengths.valid(), 0);
    assert!(request.mappings.is_empty());
    assert_eq!(cache.requests.len(), 1);
}
#[test]
fn create_request_should_generate_unique_ids() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(4).unwrap();
    let request_id2 = cache.create_request(4).unwrap();
    assert_ne!(request_id, request_id2)
}
#[test]
fn create_request_should_reject_invalid_capacity() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    assert_eq!(
        cache.create_request(3).unwrap_err(),
        CacheError::InvalidCapacity
    );
    assert_eq!(
        cache.create_request(5).unwrap_err(),
        CacheError::InvalidCapacity
    );
    assert_eq!(cache.create_request(0), Err(CacheError::InvalidCapacity));
    assert_eq!(cache.next_request_id, 0);
    assert!(cache.requests.is_empty());
}
#[test]
fn create_request_should_propagate_backend_failure() {
    let mut cache = CacheManager::new(MockBackend::new(4));

    cache.backend.inject_failure(MockOperation::Reserve);

    assert_eq!(
        cache.create_request(8),
        Err(CacheError::Backend(BackendError::ReservationFailed))
    );

    assert!(cache.requests.is_empty());
}

#[test]
fn create_request_should_reject_id_exhaustion() {
    let mut cache = CacheManager::new(MockBackend::new(4));

    cache.next_request_id = u64::MAX;

    assert_eq!(cache.create_request(8), Err(CacheError::IdExhausted));

    assert!(cache.requests.is_empty());
    assert_eq!(cache.next_request_id, u64::MAX);
}

#[test]
fn prepare_should_reject_unknown_request() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request = RequestId(2);
    assert_eq!(
        cache.prepare(request, 4).unwrap_err(),
        CacheError::UnknownRequest
    )
}

#[test]
fn prepare_should_reject_unaligned_target() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request = cache.create_request(4).unwrap();
    assert_eq!(
        cache.prepare(request, 3).unwrap_err(),
        CacheError::InvalidTarget
    );
}
#[test]
fn prepare_should_reject_target_exceeding_reservation() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request = cache.create_request(4).unwrap();
    assert_eq!(
        cache.prepare(request, 8).unwrap_err(),
        CacheError::InvalidTarget
    );
}
#[test]
fn prepare_should_accept_zero_target() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();

    assert_eq!(cache.prepare(request_id, 0), Ok(()));

    let request = cache.requests.get(&request_id).unwrap();
    assert_eq!(request.lengths.prepared(), 0);
    assert!(request.mappings.is_empty());
}

#[test]
fn prepare_should_restore_free_pages_on_allocation_failure() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();

    let page = cache.backend.create_page().unwrap();
    cache.pool.put_back(page);

    cache.backend.inject_failure(MockOperation::CreatePage);

    assert_eq!(
        cache.prepare(request_id, 8),
        Err(CacheError::Backend(BackendError::AllocationFailed))
    );

    assert_eq!(cache.pool.free_len(), 1);

    let request = cache.requests.get(&request_id).unwrap();
    assert_eq!(request.lengths.prepared(), 0);
    assert!(request.mappings.is_empty());
}

#[test]
fn prepare_should_recover_pages_on_mapping_failure() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(4).unwrap();

    cache.backend.inject_failure(MockOperation::Map);

    assert_eq!(
        cache.prepare(request_id, 4),
        Err(CacheError::Backend(BackendError::MappingFailed))
    );

    assert_eq!(cache.pool.free_len(), 1);

    let request = cache.requests.get(&request_id).unwrap();
    assert_eq!(request.lengths.prepared(), 0);
    assert!(request.mappings.is_empty());
    assert!(request.cleanup_mappings.is_empty());
}

#[test]
fn prepare_should_rollback_on_access_failure() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();

    cache.backend.inject_failure(MockOperation::SetAccess);

    assert_eq!(
        cache.prepare(request_id, 8),
        Err(CacheError::Backend(BackendError::AccessFailed))
    );

    let request = cache.requests.get(&request_id).unwrap();

    assert_eq!(request.lengths.prepared(), 0);
    assert!(request.mappings.is_empty());
    assert!(request.cleanup_mappings.is_empty());

    assert_eq!(cache.pool.free_len(), 2);
}

#[test]
fn prepare_should_prepare_requested_pages() {
    let page_size = 4;
    let mut cache = CacheManager::new(MockBackend::new(page_size));
    let request_id = cache.create_request(12).unwrap();

    for i in 1..4 {
        cache.prepare(request_id, i * 4).unwrap();
        let request = cache.requests.get(&request_id).unwrap();
        let prepared = i * 4;
        assert_eq!(request.lengths.reserved(), 12);
        assert_eq!(request.lengths.prepared(), prepared);
        assert_eq!(request.lengths.valid(), 0);
        assert_eq!(request.mappings.len(), prepared / page_size);
        assert!(request.cleanup_mappings.is_empty());
    }
}

#[test]
fn prepare_should_rollback_on_clear_failure() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.backend.inject_failure(MockOperation::Clear);
    assert_eq!(
        cache.prepare(request_id, 8).unwrap_err(),
        CacheError::Backend(BackendError::ClearFailed)
    );
    assert_eq!(cache.pool.free_len(), 2);

    let request = cache.requests.get(&request_id).unwrap();

    assert_eq!(request.lengths.prepared(), 0);
    assert!(request.mappings.is_empty());
    assert!(request.cleanup_mappings.is_empty());
}

#[test]
fn prepare_should_retain_mappings_on_wait_failure() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.backend.inject_failure(MockOperation::Wait);
    assert_eq!(
        cache.prepare(request_id, 8).unwrap_err(),
        CacheError::Backend(SynchronizationFailed)
    );
    let request = cache.requests.get(&request_id).unwrap();

    assert_eq!(request.cleanup_mappings.len(), 2);
    assert_eq!(request.lengths.prepared(), 0);
    assert!(request.mappings.is_empty());
    assert_eq!(
        cache.prepare(request_id, 8),
        Err(CacheError::CleanupPending)
    );
}

#[test]
fn retry_cleanup_should_recover_pending_mappings() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.backend.inject_failure(MockOperation::Wait);

    assert!(cache.prepare(request_id, 8).is_err());
    assert_eq!(cache.retry_cleanup(request_id), Ok(()));
    let request = cache.requests.get(&request_id).unwrap();

    assert!(request.cleanup_mappings.is_empty());
    assert_eq!(request.lengths.prepared(), 0);
    assert_eq!(cache.pool.free_len(), 2);
    assert_eq!(cache.prepare(request_id, 8), Ok(()));
}

#[test]
fn retry_cleanup_should_preserve_failed_unmaps() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();

    cache.backend.inject_failure(MockOperation::Wait);
    assert!(cache.prepare(request_id, 8).is_err());

    cache.backend.inject_failure(MockOperation::Unmap);
    assert_eq!(
        cache.retry_cleanup(request_id),
        Err(CacheError::CleanupPending)
    );

    let request = cache.requests.get(&request_id).unwrap();

    assert_eq!(request.cleanup_mappings.len(), 1);
    assert_eq!(cache.pool.free_len(), 1);
    assert_eq!(cache.retry_cleanup(request_id), Ok(()));
}

#[test]
fn retry_cleanup_should_reject_unknown_request() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request = RequestId(2);
    assert_eq!(
        cache.retry_cleanup(request).unwrap_err(),
        CacheError::UnknownRequest
    )
}

#[test]
fn retry_cleanup_should_succeed_when_nothing_pending() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request = cache.create_request(8).unwrap();
    cache.retry_cleanup(request).unwrap()
}

#[test]
fn retry_cleanup_should_preserve_mappings_on_wait_failure() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request = cache.create_request(8).unwrap();
    cache.backend.inject_failure(MockOperation::Wait);
    cache.prepare(request, 8).unwrap_err();
    cache.backend.inject_failure(MockOperation::Wait);
    assert_eq!(
        cache.retry_cleanup(request).unwrap_err(),
        CacheError::Backend(SynchronizationFailed)
    );

    let request = cache.requests.get(&request).unwrap();
    assert_eq!(request.cleanup_mappings.len(), 2)
}

#[test]
fn page_bytes_should_return_backend_page_size() {
    let cache = CacheManager::new(MockBackend::new(4));
    assert_eq!(cache.page_bytes(), 4)
}

#[test]
fn stats_should_start_empty() {
    let cache = CacheManager::new(MockBackend::new(4));
    let stats = cache.stats();
    assert_eq!(stats.requests, 0);
    assert_eq!(stats.mapped_pages, 0);
    assert_eq!(stats.cleanup_pages, 0);
    assert_eq!(stats.free_pages, 0);
    assert_eq!(stats.quarantined_pages, 0);
    assert_eq!(stats.reserved_bytes, 0);
    assert_eq!(stats.prepared_bytes, 0);
    assert_eq!(stats.valid_bytes, 0);
}

#[test]
fn stats_should_sum_lengths_across_requests() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    let request_id2 = cache.create_request(4).unwrap();
    cache.prepare(request_id, 8).unwrap();
    cache.prepare(request_id2, 4).unwrap();
    cache.write(request_id, &[1, 2, 3]).unwrap();
    cache.write(request_id2, &[4]).unwrap();
    let stats = cache.stats();
    assert_eq!(stats.requests, 2);
    assert_eq!(stats.mapped_pages, 3);
    assert_eq!(stats.reserved_bytes, 12);
    assert_eq!(stats.prepared_bytes, 12);
    assert_eq!(stats.valid_bytes, 4);
}

#[test]
fn stats_should_count_free_pages_after_release() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.prepare(request_id, 8).unwrap();
    cache.release_request(request_id).unwrap();
    let stats = cache.stats();
    assert_eq!(stats.requests, 0);
    assert_eq!(stats.mapped_pages, 0);
    assert_eq!(stats.free_pages, 2);
}

#[test]
fn stats_should_count_pending_cleanup_pages() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.backend.inject_failure(MockOperation::Wait);
    cache.prepare(request_id, 8).unwrap_err();
    let stats = cache.stats();
    assert_eq!(stats.mapped_pages, 0);
    assert_eq!(stats.cleanup_pages, 2);
    assert_eq!(stats.prepared_bytes, 0);
}

#[test]
fn stats_should_count_quarantined_pages() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.prepare(request_id, 8).unwrap();
    cache.release_request(request_id).unwrap();
    cache.backend.inject_failure(MockOperation::Release);
    cache.release_free_pages().unwrap_err();
    let stats = cache.stats();
    assert_eq!(stats.free_pages, 0);
    assert_eq!(stats.quarantined_pages, 1);
}

#[test]
fn write_should_update_valid_length() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.prepare(request_id, 8).unwrap();
    cache.write(request_id, &[1, 2, 3]).unwrap();
    cache.write(request_id, &[4, 5]).unwrap();
    let request = cache.requests.get(&request_id).unwrap();
    assert_eq!(request.lengths.valid(), 5)
}

#[test]
fn write_should_reject_unknown_request() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request = RequestId(2);
    assert_eq!(
        cache.write(request, &[1]).unwrap_err(),
        CacheError::UnknownRequest
    )
}

#[test]
fn write_should_reject_exceeding_prepared() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.prepare(request_id, 4).unwrap();
    assert_eq!(
        cache.write(request_id, &[1, 2, 3, 4, 5]).unwrap_err(),
        CacheError::Length(LengthError::ExceedsPrepared)
    );
    let request = cache.requests.get(&request_id).unwrap();
    assert_eq!(request.lengths.valid(), 0)
}

#[test]
fn write_should_reject_pending_cleanup() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.backend.inject_failure(MockOperation::Wait);
    cache.prepare(request_id, 4).unwrap_err();
    assert_eq!(
        cache.write(request_id, &[1]).unwrap_err(),
        CacheError::CleanupPending
    );
}

#[test]
fn write_should_preserve_valid_on_backend_failure() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.prepare(request_id, 4).unwrap();
    cache.backend.inject_failure(MockOperation::Write);
    assert_eq!(
        cache.write(request_id, &[1, 2]).unwrap_err(),
        CacheError::Backend(BackendError::WriteFailed)
    );
    let request = cache.requests.get(&request_id).unwrap();
    assert_eq!(request.lengths.valid(), 0)
}

#[test]
fn write_should_preserve_valid_on_wait_failure() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.prepare(request_id, 4).unwrap();
    cache.backend.inject_failure(MockOperation::Wait);
    assert_eq!(
        cache.write(request_id, &[1, 2]).unwrap_err(),
        CacheError::Backend(SynchronizationFailed)
    );
    let request = cache.requests.get(&request_id).unwrap();
    assert_eq!(request.lengths.valid(), 0)
}

#[test]
fn read_should_return_written_data() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.prepare(request_id, 8).unwrap();
    cache.write(request_id, &[1, 2, 3]).unwrap();
    cache.write(request_id, &[4, 5, 6]).unwrap();
    assert_eq!(
        cache.read(request_id, 0, 6).unwrap(),
        vec![1, 2, 3, 4, 5, 6]
    );
}

#[test]
fn read_should_reject_unknown_request() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request = RequestId(2);
    assert_eq!(
        cache.read(request, 0, 1).unwrap_err(),
        CacheError::UnknownRequest
    )
}

#[test]
fn read_should_reject_exceeding_valid() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.prepare(request_id, 4).unwrap();
    cache.write(request_id, &[1, 2]).unwrap();
    assert_eq!(
        cache.read(request_id, 0, 3).unwrap_err(),
        CacheError::Length(LengthError::ExceedsValid)
    );
}

#[test]
fn read_should_propagate_backend_failure() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.prepare(request_id, 4).unwrap();
    cache.write(request_id, &[1, 2]).unwrap();
    cache.backend.inject_failure(MockOperation::Read);
    assert_eq!(
        cache.read(request_id, 0, 2).unwrap_err(),
        CacheError::Backend(BackendError::ReadFailed)
    );
}

#[test]
fn record_completed_prefix_should_update_valid_length() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.prepare(request_id, 4).unwrap();
    cache.record_completed_prefix(request_id, 3).unwrap();
    let request = cache.requests.get(&request_id).unwrap();
    assert_eq!(request.lengths.valid(), 3)
}

#[test]
fn record_completed_prefix_should_reject_unknown_request() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request = RequestId(2);
    assert_eq!(
        cache.record_completed_prefix(request, 4).unwrap_err(),
        CacheError::UnknownRequest
    )
}

#[test]
fn record_completed_prefix_should_reject_unprepared_bytes() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.prepare(request_id, 4).unwrap();
    assert_eq!(
        cache.record_completed_prefix(request_id, 6).unwrap_err(),
        CacheError::Length(LengthError::ExceedsPrepared)
    );
    let request = cache.requests.get(&request_id).unwrap();
    assert_eq!(request.lengths.valid(), 0)
}

#[test]
fn record_completed_prefix_should_preserve_valid_on_wait_failure() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.prepare(request_id, 4).unwrap();
    cache.backend.inject_failure(MockOperation::Wait);
    assert_eq!(
        cache.record_completed_prefix(request_id, 2).unwrap_err(),
        CacheError::Backend(SynchronizationFailed)
    );
    let request = cache.requests.get(&request_id).unwrap();
    assert_eq!(request.lengths.valid(), 0)
}

#[test]
fn record_completed_prefix_should_reject_shrinking_valid() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.prepare(request_id, 4).unwrap();
    cache.record_completed_prefix(request_id, 3).unwrap();
    assert_eq!(
        cache.record_completed_prefix(request_id, 2).unwrap_err(),
        CacheError::Length(LengthError::ShrinksValid)
    );
    let request = cache.requests.get(&request_id).unwrap();
    assert_eq!(request.lengths.valid(), 3)
}
#[test]
fn record_completed_prefix_should_reject_pending_cleanup() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.backend.inject_failure(MockOperation::Wait);
    cache.prepare(request_id, 4).unwrap_err();
    assert_eq!(
        cache.record_completed_prefix(request_id, 2).unwrap_err(),
        CacheError::CleanupPending
    );
}

#[test]
fn release_request_should_preserve_request_on_wait_failure() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();

    cache.prepare(request_id, 4).unwrap();
    cache.backend.inject_failure(MockOperation::Wait);

    assert_eq!(
        cache.release_request(request_id),
        Err(CacheError::Backend(SynchronizationFailed))
    );

    let request = cache.requests.get(&request_id).unwrap();
    assert_eq!(request.status, RequestStatus::Releasing);

    assert_eq!(
        cache.prepare(request_id, 8),
        Err(CacheError::RequestReleasing)
    );
}

#[test]
fn release_request_should_release_empty_request() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    assert!(cache.requests.contains_key(&request_id));
    cache.release_request(request_id).unwrap();
    assert!(!cache.requests.contains_key(&request_id));
}

#[test]
fn release_request_should_reclaim_prepared_pages() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.prepare(request_id, 8).unwrap();
    cache.release_request(request_id).unwrap();
    assert_eq!(cache.pool.free_len(), 2);
}

#[test]
fn release_request_should_preserve_failed_unmaps() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();

    cache.prepare(request_id, 8).unwrap();
    cache.backend.inject_failure(MockOperation::Unmap);

    assert_eq!(
        cache.release_request(request_id),
        Err(CacheError::CleanupPending)
    );

    let request = cache.requests.get(&request_id).unwrap();

    assert_eq!(request.status, RequestStatus::Releasing);
    assert!(request.mappings.is_empty());
    assert_eq!(request.cleanup_mappings.len(), 1);
    assert_eq!(cache.pool.free_len(), 1);

    assert_eq!(cache.release_request(request_id), Ok(()));
    assert!(!cache.requests.contains_key(&request_id));
    assert_eq!(cache.pool.free_len(), 2);
}

#[test]
fn release_request_should_preserve_reservation_on_free_failure() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();

    cache.prepare(request_id, 8).unwrap();
    cache.backend.inject_failure(MockOperation::Free);

    assert_eq!(
        cache.release_request(request_id),
        Err(CacheError::Backend(BackendError::ReservationFreeFailed))
    );

    let request = cache.requests.get(&request_id).unwrap();

    assert_eq!(request.status, RequestStatus::Releasing);
    assert!(request.mappings.is_empty());
    assert!(request.cleanup_mappings.is_empty());
    assert_eq!(cache.pool.free_len(), 2);

    assert_eq!(cache.release_request(request_id), Ok(()));
    assert!(!cache.requests.contains_key(&request_id));
}
#[test]
fn release_request_should_reclaim_pending_cleanup() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.backend.inject_failure(MockOperation::Wait);
    cache.prepare(request_id, 8).unwrap_err();
    let request = cache.requests.get(&request_id).unwrap();
    assert_eq!(request.cleanup_mappings.len(), 2);
    cache.release_request(request_id).unwrap();
    assert!(!cache.requests.contains_key(&request_id));
    assert_eq!(cache.pool.free_len(), 2);
}

#[test]
fn view_should_return_address_and_lengths() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.prepare(request_id, 4).unwrap();
    cache.write(request_id, &[1, 2]).unwrap();

    let request = cache.requests.get(&request_id).unwrap();
    let address = cache.backend.address(&request.reservation);

    let view = cache.view(request_id).unwrap();
    assert_eq!(view.address(), address);
    assert_eq!(view.valid(), 2);
    assert_eq!(view.prepared(), 4);
}

#[test]
fn view_should_differ_between_requests() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    let request_id2 = cache.create_request(8).unwrap();

    let view = cache.view(request_id).unwrap();
    let view2 = cache.view(request_id2).unwrap();
    assert_ne!(view.address(), view2.address());
}

#[test]
fn view_should_follow_committed_bytes() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.prepare(request_id, 8).unwrap();
    assert_eq!(cache.view(request_id).unwrap().valid(), 0);

    cache.record_completed_prefix(request_id, 6).unwrap();

    let view = cache.view(request_id).unwrap();
    assert_eq!(view.valid(), 6);
    assert_eq!(view.prepared(), 8);
}

#[test]
fn view_should_reject_unknown_request() {
    let cache = CacheManager::new(MockBackend::new(4));
    let request = RequestId(2);
    assert_eq!(cache.view(request).unwrap_err(), CacheError::UnknownRequest)
}

#[test]
fn view_should_reject_pending_cleanup() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.backend.inject_failure(MockOperation::Wait);
    cache.prepare(request_id, 4).unwrap_err();
    assert_eq!(
        cache.view(request_id).unwrap_err(),
        CacheError::CleanupPending
    );
}

#[test]
fn view_should_reject_releasing_request() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.backend.inject_failure(MockOperation::Wait);
    cache.release_request(request_id).unwrap_err();
    assert_eq!(
        cache.view(request_id).unwrap_err(),
        CacheError::RequestReleasing
    );
}

#[test]
fn view_should_reject_shutdown() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.backend.inject_failure(MockOperation::Free);
    cache.shutdown().unwrap_err();
    assert_eq!(
        cache.view(request_id).unwrap_err(),
        CacheError::ShuttingDown
    );
}

#[test]
fn request_lengths_should_return_current_lengths() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    let lengths = cache.request_lengths(request_id).unwrap();
    assert_eq!(lengths.reserved(), 8);
    assert_eq!(lengths.prepared(), 0);
    assert_eq!(lengths.valid(), 0);

    cache.prepare(request_id, 8).unwrap();
    let lengths = cache.request_lengths(request_id).unwrap();
    assert_eq!(lengths.reserved(), 8);
    assert_eq!(lengths.prepared(), 8);
    assert_eq!(lengths.valid(), 0);

    cache.record_completed_prefix(request_id, 4).unwrap();

    let lengths = cache.request_lengths(request_id).unwrap();
    assert_eq!(lengths.reserved(), 8);
    assert_eq!(lengths.prepared(), 8);
    assert_eq!(lengths.valid(), 4);
}

#[test]
fn request_lengths_should_reject_unknown_request() {
    let cache = CacheManager::new(MockBackend::new(4));
    let request_id = RequestId(2);
    assert_eq!(
        cache.request_lengths(request_id).unwrap_err(),
        CacheError::UnknownRequest
    )
}

#[test]
fn request_lengths_should_reject_releasing_request() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.prepare(request_id, 8).unwrap();
    cache.backend.inject_failure(MockOperation::Unmap);
    cache.release_request(request_id).unwrap_err();
    assert_eq!(
        cache.request_lengths(request_id).unwrap_err(),
        CacheError::RequestReleasing
    )
}

#[test]
fn release_free_pages_should_release_all_pages() {
    let mut cache = CacheManager::new(MockBackend::new(4));

    for _ in 0..3 {
        let page = cache.backend.create_page().unwrap();
        cache.pool.put_back(page);
    }

    assert_eq!(cache.pool.free_len(), 3);
    assert_eq!(cache.pool.release_free(&mut cache.backend), Ok(()));
    assert_eq!(cache.pool.free_len(), 0);
    assert_eq!(cache.pool.quarantined_len(), 0);
}

#[test]
fn release_free_pages_should_quarantine_failed_pages() {
    let mut cache = CacheManager::new(MockBackend::new(4));

    for _ in 0..3 {
        let page = cache.backend.create_page().unwrap();
        cache.pool.put_back(page);
    }

    cache.backend.inject_failure(MockOperation::Release);

    assert!(matches!(
        cache.release_free_pages(),
        Err(CacheError::Backend(_))
    ));
    assert_eq!(cache.pool.free_len(), 0);
    assert_eq!(cache.pool.quarantined_len(), 1);
    assert_eq!(cache.release_free_pages(), Ok(()));
    assert_eq!(cache.pool.quarantined_len(), 1);
}

#[test]
fn release_free_pages_should_succeed_when_pool_empty() {
    let mut cache = CacheManager::new(MockBackend::new(4));

    assert_eq!(cache.release_free_pages(), Ok(()));
    assert_eq!(cache.pool.free_len(), 0);
    assert_eq!(cache.pool.quarantined_len(), 0);
}

#[test]
fn retry_quarantined_pages_should_release_recovered_pages() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let page = cache.backend.create_page().unwrap();
    cache.pool.put_back(page);
    cache.backend.inject_failure(MockOperation::Release);

    assert!(cache.release_free_pages().is_err());
    assert_eq!(cache.pool.quarantined_len(), 1);
    assert_eq!(cache.retry_quarantined_pages(), Ok(()));
    assert_eq!(cache.pool.quarantined_len(), 0);
    assert_eq!(cache.pool.free_len(), 0);
}
#[test]
fn retry_quarantined_pages_should_preserve_failed_pages() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let page = cache.backend.create_page().unwrap();
    cache.pool.put_back(page);
    cache.backend.inject_failure(MockOperation::Release);

    cache.release_free_pages().unwrap_err();
    assert_eq!(cache.pool.quarantined_len(), 1);

    cache.backend.inject_failure(MockOperation::Release);

    assert!(matches!(
        cache.retry_quarantined_pages(),
        Err(CacheError::Backend(_))
    ));
    assert_eq!(cache.pool.quarantined_len(), 1);
    assert_eq!(cache.pool.free_len(), 0);

    assert_eq!(cache.retry_quarantined_pages(), Ok(()));
    assert_eq!(cache.pool.quarantined_len(), 0);
}

#[test]
fn retry_quarantined_pages_should_succeed_when_empty() {
    let mut cache = CacheManager::new(MockBackend::new(4));

    assert_eq!(cache.retry_quarantined_pages(), Ok(()));
    assert_eq!(cache.pool.quarantined_len(), 0);
    assert_eq!(cache.pool.free_len(), 0);
}

#[test]
fn shutdown_should_release_all_resources() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let active_request = cache.create_request(8).unwrap();
    cache.prepare(active_request, 8).unwrap();
    let completed_request = cache.create_request(4).unwrap();
    cache.prepare(completed_request, 4).unwrap();
    cache.release_request(completed_request).unwrap();

    cache.backend.inject_failure(MockOperation::Release);

    cache.release_free_pages().unwrap_err();
    assert_eq!(cache.pool.quarantined_len(), 1);

    let page = cache.backend.create_page().unwrap();
    cache.pool.put_back(page);

    assert_eq!(cache.shutdown(), Ok(()));
    assert_eq!(cache.status, ManagerStatus::ShuttingDown);
    assert!(cache.requests.is_empty());
    assert_eq!(cache.pool.free_len(), 0);
    assert_eq!(cache.pool.quarantined_len(), 0);
}

#[test]
fn shutdown_should_reject_new_work() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.prepare(request_id, 4).unwrap();
    cache.shutdown().unwrap();

    assert_eq!(cache.status, ManagerStatus::ShuttingDown);
    assert_eq!(cache.create_request(8), Err(CacheError::ShuttingDown));
    assert_eq!(cache.prepare(request_id, 8), Err(CacheError::ShuttingDown));
    assert_eq!(
        cache.record_completed_prefix(request_id, 4),
        Err(CacheError::ShuttingDown)
    );
}

#[test]
fn shutdown_should_continue_after_request_failure() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_a = cache.create_request(4).unwrap();
    let request_b = cache.create_request(4).unwrap();
    let request_c = cache.create_request(4).unwrap();
    cache.prepare(request_a, 4).unwrap();
    cache.prepare(request_b, 4).unwrap();
    cache.prepare(request_c, 4).unwrap();

    cache.backend.inject_failure(MockOperation::Free);

    assert_eq!(
        cache.shutdown(),
        Err(CacheError::Backend(BackendError::ReservationFreeFailed))
    );
    assert_eq!(cache.status, ManagerStatus::ShuttingDown);
    assert_eq!(cache.requests.len(), 1);

    let remaining_id = *cache.requests.keys().next().unwrap();

    assert!([request_a, request_b, request_c].contains(&remaining_id));

    let remaining = cache.requests.get(&remaining_id).unwrap();
    assert_eq!(remaining.status, RequestStatus::Releasing);
    assert!(remaining.mappings.is_empty());
    assert_eq!(cache.pool.free_len(), 0);
    assert_eq!(cache.pool.quarantined_len(), 0);
}

#[test]
fn shutdown_should_preserve_failed_mappings() {
    let mut cache = CacheManager::new(MockBackend::new(4));
    let request_id = cache.create_request(8).unwrap();
    cache.prepare(request_id, 8).unwrap();

    cache.backend.inject_failure(MockOperation::Unmap);

    assert_eq!(cache.shutdown(), Err(CacheError::CleanupPending));
    assert_eq!(cache.status, ManagerStatus::ShuttingDown);
    assert!(cache.requests.contains_key(&request_id));

    let request = cache.requests.get(&request_id).unwrap();
    assert_eq!(request.status, RequestStatus::Releasing);
    assert!(request.mappings.is_empty());
    assert_eq!(request.cleanup_mappings.len(), 1);
    assert_eq!(cache.pool.free_len(), 0);

    assert_eq!(cache.shutdown(), Ok(()));
    assert!(cache.requests.is_empty());
    assert_eq!(cache.pool.free_len(), 0);
    assert_eq!(cache.pool.quarantined_len(), 0);
}

#[test]
fn shutdown_should_preserve_failed_page_releases() {
    let mut cache = CacheManager::new(MockBackend::new(4));

    for _ in 0..3 {
        let page = cache.backend.create_page().unwrap();
        cache.pool.put_back(page);
    }

    cache.backend.inject_failure(MockOperation::Release);

    assert!(matches!(cache.shutdown(), Err(CacheError::Backend(_))));
    assert_eq!(cache.status, ManagerStatus::ShuttingDown);
    assert_eq!(cache.pool.free_len(), 0);
    assert_eq!(cache.pool.quarantined_len(), 1);

    assert_eq!(cache.shutdown(), Ok(()));
    assert!(cache.requests.is_empty());
    assert_eq!(cache.pool.free_len(), 0);
    assert_eq!(cache.pool.quarantined_len(), 0);
}

#[test]
fn shutdown_should_be_idempotent() {
    let mut cache = CacheManager::new(MockBackend::new(4));

    assert_eq!(cache.shutdown(), Ok(()));
    assert_eq!(cache.status, ManagerStatus::ShuttingDown);

    assert_eq!(cache.shutdown(), Ok(()));
    assert_eq!(cache.shutdown(), Ok(()));
    assert!(cache.requests.is_empty());
    assert_eq!(cache.pool.free_len(), 0);
    assert_eq!(cache.pool.quarantined_len(), 0);

    assert_eq!(cache.create_request(4), Err(CacheError::ShuttingDown));
}
