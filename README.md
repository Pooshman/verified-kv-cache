# Verified KV-cache

A research project on using Rust and Flux to manage a language model's GPU memory.

[Setup](docs/setup.md) · [Design](docs/design/overview.md) · [Project plan](docs/research/outline.md) · [Working together](CONTRIBUTING.md)

## The problem

When a language model generates text, it saves attention data from earlier tokens so it can use that data again. This is the key-value cache, or KV cache. Each generation request needs memory for its own cache, and that cache grows as the model produces more tokens.

Once a request finishes, another request can reuse its memory. The manager must wait until the GPU has finished using that memory and clear the old contents before the next request can access it. It must also keep active requests from overwriting each other's data.

We plan to build that manager in Rust and investigate which of these rules Rust and [Flux](docs/design/contracts.md) can check. Flux adds conditions to Rust types and functions, such as a requirement that an access stays within a buffer's length.

## How we plan to manage the memory

Each request gets a range of virtual addresses. These are the addresses the GPU code uses. CUDA connects those addresses to physical pages, which are fixed-size blocks of GPU memory.

The manager adds pages as a request grows, while keeping the request's starting address unchanged. Those pages can come from different physical locations. When a request finishes, the manager can give its pages to a later request after clearing them.

[The design](docs/design/overview.md) explains the operations and what must happen when a CUDA call fails.

## The first test we want to build

Start with three small test requests, A, B, and C. Use known data patterns instead of running a language model yet.

1. Give A and B different pages and write a different pattern to each.
2. Add a second page to A. Check that A's existing data and B's data are unchanged.
3. Finish A and wait for its GPU work to complete.
4. Give C one of A's exact pages. Clear the whole page and wait before allowing C to access it.
5. Check that the page is clear, write C's data, and check B again.

![Three stages of the planned GPU test. A and B start on separate pages. A grows by adding page 2. A then finishes, and C receives page 0 after it is cleared. B keeps page 1 throughout.](docs/assets/architecture.svg)

The [first GitHub milestone](https://github.com/Pooshman/verified-kv-cache/milestone/1) groups the tasks needed for this test, including a failed-growth case and a deliberately broken Flux example.

After that, we still need to connect the manager to an inference engine and evaluate correctness, bug detection, and performance. The [full project plan](docs/research/outline.md) covers that work.

## What works today

The manager is not implemented. The repository currently contains:

- A Rust package that passes formatting, compilation, and Clippy checks.
- A CUDA probe that reports the GPU's virtual-memory support. It has run on Cortex's RTX 4060, but allocates no pages and runs no kernels.
- A small Flux example that checks relationships between byte counts, plus an incorrect example that Flux rejects. Neither checks real GPU mappings.

[Recorded check results](docs/evidence/environment.md) give the commands, versions, and limits. [What the proof can cover](docs/design/trust-boundary.md) explains which rules we want to check and which behavior we must assume from CUDA and GPU code.

## Get started

Install Git and Rust through rustup, then use your own GitHub access to clone this private repository:

```sh
git clone https://github.com/Pooshman/verified-kv-cache.git
cd verified-kv-cache
bash scripts/check-host.sh
```

With Python 3.10 or later, check documentation links separately:

```sh
python3 scripts/check-docs.py
```

See [setup](docs/setup.md) for the Linux Flux installation and NVIDIA probe. [Working together](CONTRIBUTING.md) explains issues, branches, and review.

## Find the code and documents

| Path | Contents |
|---|---|
| [src](src/) | Rust package. The manager implementation goes here. |
| [examples](examples/) | CUDA capability probe. |
| [proofs](proofs/README.md) | The two executable Flux examples. |
| [scripts](scripts/) | Setup and check commands. |
| [docs](docs/README.md) | Design explanations, project plan, setup, and recorded results. |

This is a CSE 291Y project for Fall 2026, based on the memory-management approach in vAttention. The [submitted proposal](docs/research/proposal.pdf) and [sources](docs/research/sources.md) describe the research background. No software license has been selected. Cargo publication is disabled.
