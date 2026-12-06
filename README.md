# Verified KV-Cache

CSE 291Y (Fall 2026) research project by Purush Ram and Abdulaziz Aldhalaan.

A Rust GPU KV-cache manager using CUDA virtual memory, with Rust ownership and Flux refinement types for memory isolation. The cache manager and its CUDA backend are implemented. Connecting them to an inference engine is in progress.

![Target KV-cache architecture](docs/architecture.svg)

[Project paper (PDF)](docs/paper.pdf) · [Talk slides (PDF)](docs/slides.pdf) · [Project proposal (PDF)](docs/proposal.pdf) · [Design log](docs/design-log.md)

Rebuild the paper or slides with `tectonic -X compile docs/paper.tex` or `tectonic -X compile docs/slides.tex`.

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

- [`src/cache/manager/`](src/cache/manager): the cache manager and its public methods.
- [`src/cache/request/`](src/cache/request): one request. Its state and the work done on it are in `mod.rs`, the view an engine borrows is in `view.rs`, its mapped pages are in `mappings/`, and its valid, prepared and reserved bytes are in `lengths/`.
- [`src/cache/pool.rs`](src/cache/pool.rs): the pool of unused pages, used by the manager and by each request.
- [`src/backend/mod.rs`](src/backend/mod.rs): `PageBackend`, what the manager needs from a GPU.
- [`src/backend/mock/`](src/backend/mock): a CPU backend with failure injection, for tests.
- [`src/vmm.rs`](src/vmm.rs): the CUDA backend (`219` prod LOC). It is the only file with `unsafe`.
- [`examples/`](examples): RTX 4060 hardware hazard proofs (`a5_hazards.rs`), TLB/multi-tenant scaling microbenchmark (`a1_tlb_scaling.rs`), and multi-page decode benchmark (`e1_decode_bench.rs`), gated behind `--features cuda`.
- [`scripts/plot_results.py`](scripts/plot_results.py): generates the PDF/PNG plots from the `a1_tlb_scaling` and `e1_decode_bench` CSV outputs.

## Checks

```sh
cargo fmt --check
cargo check
cargo test
cargo clippy -- -D warnings
cargo clippy --features cuda --all-targets -- -D warnings
```

The last line builds the CUDA backend and its tests. It does not need a GPU.

Flux checks all the code in `src/cache/`. Run it with `cargo flux` (Linux, with Flux installed).

On an NVIDIA GPU with a CUDA driver, run the GPU tests and hardware benchmarks with:

```sh
cargo test --features cuda -- --ignored --nocapture --test-threads=1
cargo run --release --features cuda --example a5_hazards
cargo run --release --features cuda --example a1_tlb_scaling > a1_tlb_scaling.csv
cargo run --release --features cuda --example e1_decode_bench > e1_decode_bench.csv
```
