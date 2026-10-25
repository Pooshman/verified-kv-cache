# Verified KV-cache

A research prototype exploring Rust ownership and Flux verification for CUDA virtual-memory KV-cache management.

[Get started](docs/setup.md) · [Design](docs/design/overview.md) · [Verification scope](docs/design/trust-boundary.md) · [Research plan](docs/research/outline.md) · [Contribute](CONTRIBUTING.md)

> Early development. This repository contains a CUDA capability probe and small Flux examples. The request manager, mapped-prefix proof, and inference-engine adapter are not implemented.

## What we investigate

An inference request needs private GPU storage that can grow and later be reused. We investigate how Rust ownership and Flux contracts can connect request lifetimes and byte bounds to real CUDA mappings.

The proposed manager reserves contiguous virtual address ranges and adds physical pages on demand. Reused pages must be cleared before exposure to a new owner. Driver behavior, wrapper contracts, and kernel completion remain explicit assumptions.

## Proposed architecture

![Proposed architecture. Request records track ownership and byte bounds, Flux checks their contracts, virtual ranges map through a trusted CUDA wrapper to physical GPU pages. The manager and adapter are not implemented.](docs/assets/architecture.svg)

The [first lifecycle milestone](https://github.com/Pooshman/verified-kv-cache/milestone/1) joins these pieces. A and B receive different pages, A grows and finishes, then C reuses A's exact physical pages after completed clearing while B stays correct. The demonstration includes failed growth and a deliberately broken proof. [The lifecycle design](docs/design/overview.md) defines that finish line.

## Run the available checks

With Git, repository access, and Rust installed through rustup:

```sh
git clone https://github.com/Pooshman/verified-kv-cache.git
cd verified-kv-cache
bash scripts/check-host.sh
```

A successful exit means formatting, compilation, and Clippy passed for the current scaffold. No GPU workload runs. With Python 3.10 or later, check the documentation separately:

```sh
python3 scripts/check-docs.py
```

Follow [setup](docs/setup.md) for the pinned Linux Flux examples and NVIDIA capability probe. Flux must accept the positive example and reject the deliberately invalid contract with the expected refinement diagnostic.

## Evidence and limits

| Area | Observed scope |
|---|---|
| CPU | Host checks pass for the current scaffold on macOS and Linux. |
| Flux | The scalar length example is accepted; the deliberate violation is rejected. |
| GPU | Capability discovery ran on Cortex's RTX 4060. No allocation or kernel test ran. |
| Manager and inference | Implementation, mapped-prefix proof, lifecycle tests, and engine evaluation remain planned. |

[Environment evidence](docs/evidence/environment.md) records dates, versions, and exact checks. [Verification scope](docs/design/trust-boundary.md) separates intended guarantees from trusted components.

## Repository map

| Path | Purpose |
|---|---|
| [src](src/) | The single Rust package, currently an empty manager scaffold. |
| [examples](examples/) | The CUDA driver capability probe. |
| [proofs](proofs/README.md) | Executable scalar Flux learning and regression fixtures. |
| [scripts](scripts/) | Pinned setup and separate CPU, documentation, Flux, and GPU checks. |
| [docs](docs/README.md) | Setup, design, research, host notes, and evidence. |

## Development and research

[CONTRIBUTING](CONTRIBUTING.md) defines task ownership, review, and result recording. [Issues](https://github.com/Pooshman/verified-kv-cache/issues) own active work; [milestones](https://github.com/Pooshman/verified-kv-cache/milestones) group demonstrable outcomes.

This is a CSE 291Y, Fall 2026 research project inspired by vAttention. The unchanged [submitted proposal](docs/research/proposal.pdf) and [technical sources](docs/research/sources.md) give its research context. No software license has been selected. Cargo publication is disabled.
