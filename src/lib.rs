//! A GPU KV-cache memory manager.
//!
//! [`CacheManager`] gives each request its own range of address space and
//! backs it with pages as the request grows. A page is cleared before a
//! request can use it, so a request never sees another request's data.
//!
//! The manager runs on any [`PageBackend`]. `backend::mock::MockBackend`
//! runs on the CPU for tests. `vmm::VmmContext`, behind the `cuda` feature,
//! is the CUDA backend.
//!
//! ```
//! use verified_kv_cache::CacheManager;
//! use verified_kv_cache::backend::mock::MockBackend;
//!
//! let mut cache = CacheManager::new(MockBackend::new(4));
//!
//! // Reserve room for 8 bytes, then map and clear the first 4.
//! let request_id = cache.create_request(8).unwrap();
//! cache.prepare(request_id, 4).unwrap();
//!
//! // The engine writes at the view's address, below `prepared`.
//! let view = cache.view(request_id).unwrap();
//! assert_eq!(view.prepared(), 4);
//! assert_eq!(view.valid(), 0);
//!
//! // Then it commits what it wrote.
//! cache.commit(request_id, 3).unwrap();
//! assert_eq!(cache.view(request_id).unwrap().valid(), 3);
//!
//! cache.release_request(request_id).unwrap();
//! cache.shutdown().unwrap();
//! ```

#![allow(unexpected_cfgs)]
#![cfg_attr(flux, feature(step_trait))]

extern crate flux_core;

#[forbid(unsafe_code)]
pub mod backend;
#[forbid(unsafe_code)]
pub mod cache;
#[forbid(unsafe_code)]
mod id;

#[cfg(feature = "cuda")]
pub mod vmm;

pub use backend::{BackendError, PageBackend};
pub use cache::{CacheError, CacheManager, CacheStats, KvView, LengthError, RequestId};
