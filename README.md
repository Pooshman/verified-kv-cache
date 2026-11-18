# Verified KV-Cache

CSE 291Y (Fall 2026) research project by Purush Ram and Abdulaziz Aldhalaan.

A Rust GPU KV-cache manager using CUDA virtual memory, with Rust ownership and Flux refinement types for memory isolation. The manager and engine integration are still planned.

![Target KV-cache architecture](docs/architecture.svg)

[Project proposal (PDF)](docs/proposal.pdf) · [LaTeX source](docs/proposal.tex) · [Figure source](docs/fig-mapping.tex)

Rebuild the proposal with `tectonic -X compile docs/proposal.tex`.

- [`src/cache/lengths.rs`](src/cache/lengths.rs): the `Lengths` model for valid, prepared, and reserved bytes, with its Flux contracts. Check it with `cargo flux` (Linux, with Flux installed).
- [`src/vmm.rs`](src/vmm.rs): a CUDA VMM capability probe, run as a GPU-only unit test.

```sh
cargo fmt --check
cargo check
cargo test
cargo clippy -- -D warnings
```

On an NVIDIA GPU with a CUDA driver, run the probe with:

```sh
cargo test --features cuda vmm::driver_supports_vmm -- --ignored --nocapture
```
