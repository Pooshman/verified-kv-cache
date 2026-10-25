# Verified KV-cache

Rust ownership and Flux contracts for GPU key-value cache memory management.

[Proposal](docs/proposal.pdf) · [Design](docs/design.md) · [Setup](docs/setup.md) · [Research plan](docs/plan.md)

## Overview

A language model's key-value cache stores attention data from earlier tokens. Each generation request needs its own memory, which grows as the request produces more tokens. When a request finishes, the manager can reuse that memory for another request after waiting for GPU work to finish and clearing the old data.

We are building a Rust manager based on [vAttention's](https://arxiv.org/abs/2405.04437) use of CUDA virtual memory. Physical GPU pages are added on demand while each request keeps a continuous virtual address range. We investigate how Rust ownership and [Flux](https://github.com/flux-rs/flux) can check page ownership, mapping addresses, and access bounds in the implementation.

The research question is whether these checks can prevent incorrect growth and reuse while supporting an inference engine with acceptable overhead. The [design](docs/design.md) explains the proposed types, operations, and assumptions. The [plan](docs/plan.md) covers integration and evaluation.

## Status

Early development. The repository contains a CUDA capability probe and two small Flux examples. The memory manager, mapping proof, and engine adapter are not implemented yet.

## Getting started

With Git, Rust through rustup, and Python 3.10 or later installed:

```sh
git clone https://github.com/Pooshman/verified-kv-cache.git
cd verified-kv-cache
bash scripts/check-host.sh
python3 scripts/check-docs.py
```

These commands check formatting, compilation, Clippy, documentation links, and the unchanged proposal. They need no GPU. See [setup](docs/setup.md) for Flux on Linux, the NVIDIA probe, and recorded results.

## Development

The repository uses one Rust package. `src/` is reserved for the manager, `examples/` contains the CUDA probe, `proofs/` contains the executable Flux examples, and `scripts/` contains setup and check commands.

Use [Issues](https://github.com/Pooshman/verified-kv-cache/issues) for current work and [CONTRIBUTING](CONTRIBUTING.md) for the team workflow. The first implementation target is the [GPU memory-reuse test](docs/design.md#the-first-gpu-test).

CSE 291Y, Fall 2026. The original [submitted proposal](docs/proposal.pdf) defines the project scope.
