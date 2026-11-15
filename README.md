# Verified KV-Cache

CSE 291Y (Fall 2026) research project by Purush Ram and Abdulaziz Al-Shahrani.

A GPU KV-cache manager in Rust, modeled after [vAttention](https://arxiv.org/abs/2405.04437). Each request gets a contiguous virtual buffer; CUDA maps physical GPU pages as it grows. Rust ownership will control page reuse, and [Flux](https://github.com/flux-rs/flux) will check address and length arithmetic.

![Target architecture: Candle Qwen, a Rust and Flux KV manager, a CUDA VMM wrapper, and GPU virtual slots mapped to physical pages with a scrub-before-reuse cycle.](docs/assets/architecture.svg)

The diagram shows the target system. Today the repo contains the [Flux-refined length model](src/lib.rs), [CUDA VMM probe](examples/driver_probe.rs), and [Candle Qwen baseline](experiments/candle-qwen/README.md). The manager, trusted wrapper, and engine adapter are still to be built.

[Proposal (PDF)](docs/proposal.pdf) · [Technical design](docs/design.md)

## Checks

| Check | Command |
|---|---|
| Rust formatting, compilation, Clippy | `bash scripts/check-host.sh` |
| Flux proofs, including a rejected negative control (Linux x86_64) | `bash scripts/setup-flux.sh && bash scripts/check-flux.sh` |
| CUDA VMM probe (NVIDIA Linux) | `bash scripts/check-gpu.sh` |

For UCSD DSMLP, use `python3 scripts/dsmlp.py status`. The helper also supports `connect`, `start`, `sync`, `check all`, and `stop`; see the [baseline instructions](experiments/candle-qwen/README.md) for a full run.
