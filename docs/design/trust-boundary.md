# What Rust, Flux, and GPU tests can check

We want the manager to give each request the right memory, keep accesses within bounds, and reuse pages only when it is safe. Different parts of that argument need different checks.

A proof checks code against stated assumptions. If the assumptions about CUDA or a GPU kernel are wrong, the proof cannot fix them. The boundary between checked code and those assumptions is the project's trust boundary.

## What we have checked so far

| Check | Observed result | What it does not establish |
|---|---|---|
| Rust format, compilation, and Clippy | The package and capability probe pass. | Correct memory allocation or reuse. |
| [Flux byte-count example](../../proofs/lengths.rs) | Flux checks five functions, with zero trusted or ignored functions. | Correct mapping addresses, physical-page ownership, or GPU completion. |
| [Deliberately incorrect example](../../proofs/invalid_length.rs) | Flux rejects the wrong postcondition. | That the manager's future contracts are sufficient. |
| [CUDA capability probe](../../examples/driver_probe.rs) | Cortex can access its GPU driver and query virtual-memory support. | Allocation, clearing, reuse, or language-model execution. |

[Recorded results](../evidence/environment.md) give exact commands and versions. Only the files in [the Flux example guide](../../proofs/README.md) have been checked by Flux. The types in [the design walkthrough](contracts.md) are proposed code.

## What we want Rust and Flux to enforce

Rust ownership should stop callers from copying our page handles or using a request after `retire` takes it. Private fields should stop callers from extracting a GPU address and keeping it after the request ends.

Flux should check that access lengths stay within their allowed ranges. We also need to investigate whether it can check that each new mapping starts exactly where the previous mapping ends. That proof must constrain the real addresses passed to CUDA, rather than a separate model that the implementation can ignore.

The rule `valid <= prepared <= reserved` checks the order of three byte counts. It does not prove that a page was cleared or that a GPU writer finished. Those facts need contracts for the operations that do the work.

## What the proof must assume

The CUDA driver must carry out the documented operations. The Rust wrapper around CUDA must call them with the right arguments and preserve resources on failure. Any function that the proof assumes to be correct is trusted code.

GPU kernels must stay within the memory ranges they receive. The initial launch helpers must wait for GPU work to finish before ending the corresponding Rust borrow. A successful CPU call can merely queue GPU work, and a failed call does not necessarily mean earlier work stopped.

The helper that inspects a cleared page is trusted too. Its result is useful only if it reads the whole intended page and waits for completion.

Record each trusted function's assumptions and check its behavior on the GPU where possible. Do not mark the entire mapping-update operation trusted to avoid proving the central claim. An inference engine that continues GPU work after a function returns needs additional lifetime rules before it can use this interface.

## What the first GPU test must demonstrate

The [memory-reuse test](overview.md#the-first-gpu-test-step-by-step) must reuse one of A's exact physical pages for C. It must inspect that whole page after clearing and before C writes, then check that B's data is unchanged.

A failed-growth test must leave the unfinished page inaccessible through the manager. If GPU completion is uncertain, the manager must retain the resources and block affected requests. Matching page counts is not enough to detect a duplicated handle or a lost allocation, so tests must track page identities.

Keep an incorrect proof example that fails for the expected reason. A missing tool or unrelated compiler error does not count. Record the commit, commands, GPU, driver, page size, and tool versions for each retained result.

These tests cover specific executions. Correctness and performance in an inference engine require the later experiments in [the project plan](../research/outline.md).
