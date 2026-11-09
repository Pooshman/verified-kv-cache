# Verified KV-cache

When a language model generates text, it keeps data from earlier tokens in GPU memory so it can use that data again. That data is called the **KV cache**. We’re building a Rust library that gives each request more GPU memory as it grows and safely reuses that memory when the request finishes.

## The first GPU test

Requests A and B start with separate blocks of GPU memory, called pages. A grows by adding a page without changing its starting address. When A finishes, C gets one of A’s old pages. The test checks that the page is clear before C writes to it and that B’s data stays intact.

![A and B start with separate GPU pages. A adds a page as it grows. C reuses A’s cleared page while B keeps its data.](docs/assets/memory-reuse.svg)

CUDA lets us give A consecutive addresses even when its physical pages are scattered across the GPU. We’re using Rust to track who owns each page and Flux, a checker for Rust, to check that new pages go at the right address and fit within the reserved space.

## Start here

**First task:** trace how one request gets its first usable page. Decide when the request can use it and who keeps track of the page if mapping succeeds but enabling access fails. [Shared contracts issue](https://github.com/Pooshman/verified-kv-cache/issues/1)

The repo has a CUDA capability probe, two small Flux examples, and a Qwen run for comparison. The page manager and the reuse test are the next milestone. [First GPU test milestone](https://github.com/Pooshman/verified-kv-cache/milestone/1)

- [Set up the repo and run the checks](CONTRIBUTING.md)
- [Read the memory model and test steps](docs/design.md)
- [See the Qwen baseline run](experiments/candle-qwen/README.md)

CSE 291Y, Fall 2026. [Submitted proposal (PDF)](docs/proposal.pdf)
