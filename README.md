# Verified KV-Cache

CSE 291Y (Fall 2026) research project by Purush Ram and Abdulaziz Aldhalaan.

A Rust GPU KV-cache manager using CUDA virtual memory, with Rust ownership and Flux refinement types for memory isolation. The cache manager and its CUDA backend are implemented. Connecting them to an inference engine is in progress.

![Target KV-cache architecture](docs/architecture.svg)

[Project proposal (PDF)](docs/proposal.pdf) · [LaTeX source](docs/proposal.tex) · [Figure source](docs/fig-mapping.tex) · [Design log](docs/design-log.md)

Rebuild the proposal with `tectonic -X compile docs/proposal.tex`.

## Using the cache

Each request gets its own range of address space. Pages are mapped and cleared as the request grows, so a request never sees another request's data.

```rust
use verified_kv_cache::CacheManager;
use verified_kv_cache::backend::mock::MockBackend;

let mut cache = CacheManager::new(MockBackend::new(4));

// Reserve room for 8 bytes, then map and clear the first 4.
let request_id = cache.create_request(8).unwrap();
cache.prepare(request_id, 4).unwrap();

// The engine writes at the view's address, below `prepared`.
let view = cache.view(request_id).unwrap();
assert_eq!(view.prepared(), 4);

// Then it commits what it wrote.
cache.commit(request_id, 3).unwrap();

cache.release_request(request_id).unwrap();
cache.shutdown().unwrap();
```

`MockBackend` runs on the CPU. On a GPU, use `vmm::VmmContext` with the `cuda` feature.

The manager keeps three byte counts for each request, and they always satisfy `valid <= prepared <= reserved`:

- `reserved`: the most the request may ever use.
- `prepared`: mapped, cleared and safe to use.
- `valid`: holds committed data.

## Layout

- [`src/cache/lengths.rs`](src/cache/lengths.rs): the `Lengths` model for valid, prepared, and reserved bytes, with its Flux contracts.
- [`src/cache/manager.rs`](src/cache/manager.rs) and [`src/cache/manager/`](src/cache/manager): the cache manager. Its public methods are in `manager.rs`, the work on one request is in `request.rs`, and the page pool is in `pool.rs`.
- [`src/backend/mod.rs`](src/backend/mod.rs): `PageBackend`, what the manager needs from a GPU.
- [`src/backend/mock.rs`](src/backend/mock.rs): a CPU backend with failure injection, for tests.
- [`src/vmm.rs`](src/vmm.rs): the CUDA backend. It is the only file with `unsafe`.

## Checks

```sh
cargo fmt --check
cargo check
cargo test
cargo clippy -- -D warnings
cargo clippy --features cuda --all-targets -- -D warnings
```

The last line builds the CUDA backend and its tests. It does not need a GPU.

Flux checks `src/cache/lengths.rs` and `src/cache/manager/request.rs`. Run it with `cargo flux` (Linux, with Flux installed).

On an NVIDIA GPU with a CUDA driver, run the GPU tests with:

```sh
cargo test --features cuda -- --ignored --nocapture
```
