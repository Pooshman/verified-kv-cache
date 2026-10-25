# A verified KV-cache manager in Rust

CSE 291Y, Fall 2026. Build a vAttention-style GPU memory manager and investigate which guarantees Rust and Flux can establish.

Start with [the one-page design](docs/design.md). [The type walkthrough](docs/types-and-contracts.md) explains each Rust object and the first Flux contracts. [Team workflow](docs/team.md) says where work and decisions belong. [Setup](docs/setup.md) gets a teammate to the first working checks.

[The full project outline](docs/project-outline.md) maps the proposal to components, subtasks, dependencies, proof obligations, experiments, and delivery checks.

[The planning research](docs/project-planning.md) proposes how to turn the research questions into evidence, milestones, and weekly team work. It is a discussion draft with primary sources, not agreed assignments or course deadlines.

## Current state

This repository contains project preparation, a CUDA capability probe, and small Flux learning examples. The request manager, real mapping wrapper, A/B/C lifecycle, and engine adapter are not implemented. Passing setup checks does not verify the proposed manager.

The [first milestone](https://github.com/Pooshman/verified-kv-cache/milestone/1) is a complete A/B/C lifecycle: A and B receive different pages, A grows, A finishes, C reuses A's physical pages after clearing, and B stays correct. Include a failed growth operation and a deliberately broken proof.

[Open work](https://github.com/Pooshman/verified-kv-cache/issues) is the task owner. [Milestones](https://github.com/Pooshman/verified-kv-cache/milestones) group finish lines. Neither this README nor a separate checklist duplicates issue status.

## Checks

On a Rust development machine, run `bash scripts/check-host.sh`. On Linux with NVIDIA CUDA, run `bash scripts/check-gpu.sh`. On Cortex, source `scripts/env.sh` first to select its existing Rust installation.

The pinned Flux installer is `bash scripts/setup-flux.sh`. Then run `bash scripts/check-flux.sh`. It must accept the small length example and reject the deliberately invalid one. The installer currently targets Linux x86_64; use Cortex for Flux when developing on a Mac.

[Verification evidence](docs/verification.md) distinguishes measured checks from planned work. [Sources](docs/sources.md) links the submitted proposal and technical references. No software license has been selected; `publish = false` prevents accidental Cargo publication.
