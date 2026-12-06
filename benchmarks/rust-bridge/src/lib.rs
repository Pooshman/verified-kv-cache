//! Minimal C ABI over `CacheManager<VmmContext>` for the Python/Triton KV-cache benchmarks.

use verified_kv_cache::vmm::VmmContext;
use verified_kv_cache::{CacheManager, RequestId};

pub struct Bridge {
    mgr: CacheManager<VmmContext>,
    reqs: Vec<Option<RequestId>>,
}

#[unsafe(no_mangle)]
pub extern "C" fn kv_new(device: i32) -> *mut Bridge {
    match VmmContext::new(device) {
        Ok(vmm) => Box::into_raw(Box::new(Bridge {
            mgr: CacheManager::new(vmm),
            reqs: Vec::new(),
        })),
        Err(e) => {
            eprintln!("kv_new failed: {e}");
            std::ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kv_page_bytes(b: *const Bridge) -> usize {
    // SAFETY: Caller passes a valid `Bridge` pointer from `kv_new`.
    unsafe { (*b).mgr.page_bytes() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kv_create_request(b: *mut Bridge, capacity_bytes: usize) -> i32 {
    // SAFETY: Caller has exclusive access to `b` for the duration of the FFI call.
    let b = unsafe { &mut *b };
    match b.mgr.create_request(capacity_bytes) {
        Ok(id) => {
            if let Some((idx, slot)) = b.reqs.iter_mut().enumerate().find(|(_, s)| s.is_none()) {
                *slot = Some(id);
                idx as i32
            } else {
                let idx = b.reqs.len();
                b.reqs.push(Some(id));
                idx as i32
            }
        }
        Err(e) => {
            eprintln!("kv_create_request failed: {e:?}");
            -1
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kv_prepare(b: *mut Bridge, handle: i32, target_bytes: usize) -> i32 {
    // SAFETY: Caller has exclusive access to `b`.
    let b = unsafe { &mut *b };
    let Some(Some(id)) = b.reqs.get(handle as usize).copied() else {
        return -2;
    };
    match b.mgr.prepare(id, target_bytes) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("kv_prepare failed: {e:?}");
            -1
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kv_view_ptr(b: *const Bridge, handle: i32) -> u64 {
    // SAFETY: Caller passes a valid `Bridge` pointer.
    let b = unsafe { &*b };
    let Some(Some(id)) = b.reqs.get(handle as usize).copied() else {
        return 0;
    };
    b.mgr.view(id).map(|v| v.address()).unwrap_or(0)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kv_view_prepared(b: *const Bridge, handle: i32) -> usize {
    // SAFETY: Caller passes a valid `Bridge` pointer.
    let b = unsafe { &*b };
    let Some(Some(id)) = b.reqs.get(handle as usize).copied() else {
        return 0;
    };
    b.mgr.view(id).map(|v| v.prepared()).unwrap_or(0)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kv_commit(b: *mut Bridge, handle: i32, bytes: usize) -> i32 {
    // SAFETY: Caller has exclusive access to `b`.
    let b = unsafe { &mut *b };
    let Some(Some(id)) = b.reqs.get(handle as usize).copied() else {
        return -2;
    };
    match b.mgr.commit(id, bytes) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("kv_commit failed: {e:?}");
            -1
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kv_release_request(b: *mut Bridge, handle: i32) -> i32 {
    // SAFETY: Caller has exclusive access to `b`.
    let b = unsafe { &mut *b };
    let Some(slot) = b.reqs.get_mut(handle as usize) else {
        return -2;
    };
    let Some(id) = slot.take() else {
        return -2;
    };
    match b.mgr.release_request(id) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("kv_release_request failed: {e:?}");
            -1
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kv_stats_free_pages(b: *const Bridge) -> usize {
    // SAFETY: Caller passes a valid `Bridge` pointer.
    unsafe { (*b).mgr.stats().free_pages }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kv_stats_prepared_bytes(b: *const Bridge) -> usize {
    // SAFETY: Caller passes a valid `Bridge` pointer.
    unsafe { (*b).mgr.stats().prepared_bytes }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kv_destroy(b: *mut Bridge) {
    if !b.is_null() {
        // SAFETY: `b` was allocated by `Box::into_raw` in `kv_new` and is freed once.
        let mut boxed = unsafe { Box::from_raw(b) };
        let _ = boxed.mgr.shutdown();
    }
}
