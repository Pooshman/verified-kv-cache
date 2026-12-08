# Verified KV-Cache

CSE 291Y (Fall 2026) research project by Purush Ram and Abdulaziz Aldhalaan.

A Rust GPU KV-cache manager built on CUDA virtual memory (`cuMem*`), using Rust ownership and [Flux](https://github.com/flux-rs/flux) refinement types to enforce per-request isolation, page zeroing on reuse, synchronization ordering, and byte bounds.

![Target KV-cache architecture](docs/architecture.svg)

[Project proposal (PDF)](docs/proposal.pdf) · [Proposal source](docs/proposal.tex) · [Benchmarks](benchmarks/README.md)

## Using the cache

Each request gets its own range of virtual address space. Physical pages are mapped, granted access, and cleared before their bytes become visible, so a request never sees another request's residual data.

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

`MockBackend` runs on the CPU with fault injection. On an NVIDIA GPU, use `vmm::VmmContext` with the `cuda` feature.

The manager tracks three byte counts for each request, satisfying `valid <= prepared <= reserved`:

- `reserved`: the most the request may ever use.
- `prepared`: mapped, cleared, and safe to write.
- `valid`: committed data ready to read.

## Layout

- [`src/cache/manager/`](src/cache/manager): `CacheManager` and its public API.
- [`src/cache/request/`](src/cache/request): per-request state (`mod.rs`), borrow-scoped view (`view.rs`), mapped pages (`mappings/`), and byte bounds (`lengths/`).
- [`src/cache/pool.rs`](src/cache/pool.rs): free and quarantined page pool.
- [`src/backend/mod.rs`](src/backend/mod.rs): `PageBackend` trait and Flux `#[assoc]` backend contracts.
- [`src/backend/mock/`](src/backend/mock): CPU backend with failure injection for unit tests.
- [`src/vmm.rs`](src/vmm.rs): CUDA VMM backend (206 prod LOC, 14 `unsafe` blocks; the only file in `src/` with `unsafe`).
- [`bug-injection/`](bug-injection): planted-bug test suite and runner (`bug-injection/check.sh`).
- [`examples/`](examples): CUDA VMM hazard reproducer (`vmm_hazards.rs`) and TLB/bandwidth sweep (`tlb_scaling.rs`).
- [`benchmarks/`](benchmarks): `Qwen2.5-0.5B-Instruct` Triton GQA benchmark comparing Static 4K, PagedAttention (16-token blocks), Microsoft `vattention`, and `verified-kv-cache`, plus saved RTX 4060 results and plotting script.

## Checks

```sh
cargo fmt --check
cargo check
cargo test
cargo clippy -- -D warnings
cargo clippy --features cuda --all-targets -- -D warnings
```

Flux checks all modules in `src/cache/` under strict overflow checking:

```sh
cargo flux
./bug-injection/check.sh
```

On an NVIDIA GPU with a CUDA driver:

```sh
cargo test --features cuda -- --ignored --nocapture
cargo run --release --features cuda --example vmm_hazards
cargo run --release --features cuda --example tlb_scaling > benchmarks/results/tlb_scaling.csv
```
