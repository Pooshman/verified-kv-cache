# Verified KV-cache

A Rust research project on growing and reusing GPU memory for language-model KV caches.

The KV cache stores attention data from earlier tokens. Its memory grows as a request generates text and becomes reusable when that request finishes. We are investigating how Rust ownership and Flux contracts can keep that process correct, using CUDA virtual memory to add physical pages without moving the request's starting address.

CSE 291Y, Fall 2026. [Original submitted proposal (PDF)](docs/proposal.pdf).

> Early development: the available code is a CUDA capability probe, two Flux test cases, and an unchanged-engine inference baseline. The memory manager and inference-engine integration are not implemented yet.

## Run the current checks

With Git, Rust through rustup, and Python 3.10 or later installed:

```sh
git clone https://github.com/Pooshman/verified-kv-cache.git
cd verified-kv-cache
bash scripts/check-host.sh
python3 scripts/check-docs.py
```

The Rust check exits successfully after formatting, compilation, and Clippy pass. The documentation check prints `PASS`. Neither command needs a GPU. Linux Flux installation and NVIDIA instructions are in the [development guide](CONTRIBUTING.md).

## Documentation and work

| Task | Location |
|---|---|
| Install the tools, run Flux or GPU checks, or change code | [Development guide](CONTRIBUTING.md) |
| Understand the memory model, Rust types, proof assumptions, and planned experiments | [Manager design and evaluation](docs/design.md) |
| Choose a task or coordinate work with your teammate | [Project issues](https://github.com/Pooshman/verified-kv-cache/issues) |

## Code and verification

| Artifact | What it does | How it is checked |
|---|---|---|
| [CUDA probe](examples/driver_probe.rs) | Queries the GPU, driver, virtual-memory support, and page size. No allocation or kernel runs. | `bash scripts/check-gpu.sh` on an NVIDIA host. |
| [Passing Flux case](tests/flux/pass/lengths.rs) | Checks `valid <= prepared <= reserved` and numeric updates. | `bash scripts/check-flux.sh` must accept it. |
| [Failing Flux case](tests/flux/fail/invalid_length.rs) | Deliberately returns a length beyond its stated capacity. | The same script must recognize its Flux refinement error. |
| [Pinned Candle baseline](experiments/candle-qwen/README.md) | Runs the unchanged Qwen CUDA example with checked model hashes and retained outputs. | Two fixed-prompt runs generated matching text on DSMLP Blackwell. No adapter or manager check. |
| [Rust library](src/lib.rs) | Empty package for the future manager. | The host check builds the package; it does not verify a manager. |

The project builds on [vAttention](https://arxiv.org/abs/2405.04437) and [Flux](https://github.com/flux-rs/flux). The [technical document](docs/design.md#references) lists research references. Build results, scalar Flux checks, and GPU capability queries establish different facts; none currently establishes safe cache reuse.
