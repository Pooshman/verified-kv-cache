# Verified KV-Cache (`verified-kv-cache`)

CSE 291Y (Fall 2026) research project by Purush Ram and Abdulaziz Al-Shahrani.
[Project Proposal (PDF)](docs/proposal.pdf) · [Technical Design](docs/design.md) · [Candle Qwen Baseline](experiments/candle-qwen/README.md)

We are building a GPU KV-cache memory manager in Rust modeled after [vAttention](https://arxiv.org/abs/2405.04437) and verifying its memory-isolation and address-mapping invariants with [Flux](https://github.com/flux-rs/flux).

Instead of maintaining a software block table like PagedAttention, vAttention reserves a contiguous virtual address range per LLM request and maps physical GPU pages on demand through the CUDA Virtual Memory Management (VMM) driver API (`cuMemAddressReserve`, `cuMemCreate`, `cuMemMap`, `cuMemSetAccess`, `cuMemUnmap`). Because the CUDA driver accepts raw `u64` offsets, allows duplicate physical-page mappings, and leaves previous tenants' data in unmapped pages ([CVE-2026-53923](https://advisories.gitlab.com/pypi/vllm/CVE-2026-53923/)), our manager splits verification across:

1. **Rust Ownership & Typestate:** Non-copyable page handles (`PhysicalPage<Dirty>` $\to$ `PhysicalPage<Clean>`) prevent double-mapping and force scrubbing before reuse.
2. **Flux Refinement Types:** Refined lengths and offsets (`Lengths[@valid, @prepared, @reserved]`) prove at compile time that each newly mapped page sits at `base + prepared`, fits within `reserved`, and bounds all reader/writer slices.

![Memory reuse test: A and B start with separate GPU pages; A grows by mapping a second page; after A retires, C reuses A's page only after scrubbing while B stays intact.](docs/assets/memory-reuse.svg)

## Repository Layout

| Path | Contents |
|---|---|
| `src/` | Rust KV-cache manager and CUDA VMM wrapper (in progress) |
| `examples/driver_probe.rs` | Standalone CUDA VMM capability and page-granularity probe |
| `tests/flux/pass/lengths.rs` | Passing Flux refinement proofs for `Lengths[@v, @p, @r]` |
| `tests/flux/fail/invalid_length.rs` | Negative control rejected by Flux (`E0999`) |
| `experiments/candle-qwen/` | Reproducible Candle 0.11.1 `Qwen2.5-0.5B-Instruct` CUDA baseline |
| `docs/design.md` | Memory model, Rust/Flux contracts, and Candle adapter notes |
| `docs/proposal.pdf` | Submitted project proposal |

## Running Checks

| Check | Command |
|---|---|
| Rust (`rustfmt`, `cargo check`, `clippy`) | `bash scripts/check-host.sh` |
| Docs & links | `python3 scripts/check-docs.py` |
| Flux proofs (Linux x86_64) | `bash scripts/setup-flux.sh && bash scripts/check-flux.sh` |
| CUDA VMM capability probe (NVIDIA Linux) | `bash scripts/check-gpu.sh` |
| UCSD DSMLP GPU pod helper | `python3 scripts/dsmlp.py status` (`connect`, `start`, `sync`, `check all`, `stop`) |
