# KV-cache manager design

This is the proposed manager design. Flux currently checks only the byte-count examples in `tests/flux/`. The manager, mapping proof, and inference adapter are not implemented.

## Contents

- [Memory layout and ownership](#memory-layout)
- [Proposed Rust types](#proposed-rust-types) and [operation contracts](#operations-and-errors)
- [What the Flux test checks](#the-existing-flux-example)
- [The first GPU test](#the-first-gpu-test)
- [Proof assumptions and remaining work](#what-still-needs-to-be-proved)
- [Implementation sequence](#implementation-sequence)
- [Evaluation and submission](#evaluation-and-submission)

## Memory layout

A request is one text-generation job. It reserves a range of virtual addresses without allocating physical pages for the whole range. CUDA mappings connect those addresses to physical GPU pages as the request grows.

The physical pages need not be next to each other. Their virtual addresses must cover consecutive bytes from the request's starting address, with no gaps. Adding a page must preserve that address and existing data. `MappedPrefix` is the proposed record of these mappings. Counting its entries does not prove the addresses are correct.

The first version is single-threaded and uses one CUDA stream, which orders GPU work. It waits for the required GPU work before returning success. Supporting an inference engine that continues GPU work after a function returns will need additional lifetime rules.

## Ownership and byte counts

`Cache` holds pages available for reuse. Each `Request` owns its address reservation and mappings. Both retain the CUDA context so dropping the cache cannot destroy state a request still needs. Each request records its cache identity, since two caches can use the same GPU.

Physical-page handles and raw GPU addresses stay private. Page owners are neither `Copy` nor `Clone`. A collection called `Quarantine` retains resources whose completion or cleanup is uncertain and cannot supply them for reuse.

`Lengths` distinguishes these limits:

| Field | Meaning |
|---|---|
| `reserved` | Size of the virtual address range set aside for the request. |
| `prepared` | Bytes backed by accessible pages, cleared before the request first receives access. |
| `valid` | Bytes containing data the request's writer has finished producing. |

Maintain `valid <= prepared <= reserved`. For example, a request might reserve 8 MiB, prepare 2 MiB, and have 1 MiB of valid data. It can read the first 1 MiB and write within the prepared 2 MiB. Additional space requires another page. Clearing spare space does not make it valid key-value data. Prepared pages may contain the current request's data after it writes them.

## Proposed Rust types

These are sketches, not executable definitions:

```rust
pub struct Cache {
    context: std::rc::Rc<ContextOwner>,
    pool: PagePool,
    quarantine: Quarantine,
}

pub struct Request {
    context: std::rc::Rc<ContextOwner>,
    cache_identity: CacheIdentity,
    reservation: Reservation,
    backing: MappedPrefix,
    lengths: Lengths,
}

impl Cache {
    pub fn reserve(&mut self, bytes: usize) -> Result<Request, Error>;
    pub fn grow_one(&mut self, request: &mut Request) -> Result<(), Error>;
    pub fn retire(&mut self, request: Request) -> Result<(), RetireError>;
}
```

`Rc` shares ownership of `ContextOwner`, which holds the actual CUDA context and shared health state. This keeps the context alive and the initial design single-threaded. It does not prove CUDA safety.

Requests do not borrow the cache for their entire lifetime, since that could prevent A and B from coexisting. Operations borrow the cache and request briefly. `retire` takes a request by value so callers cannot use that object afterward.

GPU read helpers borrow a request; writers require exclusive access. Trusted launch helpers extract addresses privately and wait before ending the borrow. A public raw address could escape the borrow and remain usable after retirement, so the safe interface must not expose one.

## Operations and errors

| Operation | On success | On failure |
|---|---|---|
| `reserve` | Create a request with reserved addresses and zero prepared or valid bytes. | Return no usable request. Retain ownership of resources needing cleanup. |
| `grow_one` | Map one page, set access, clear it, and wait before increasing `prepared`. Preserve valid data. | Expose no unfinished new page. Clean it up or retain it. |
| Test writer | Write within prepared space, wait, then increase `valid`. | Block affected requests if completion or existing data is uncertain. |
| Test reader | Read within `valid` and wait before returning the result. | Do not infer that GPU work stopped from an error. |
| `retire` | Wait for uses to finish, unmap, and return the pages for later reuse. | Keep uncertain resources out of circulation. |

A CUDA error does not prove queued work stopped. Uncertain completion sets the shared context-health state to block all affected requests. Normal destructors must not recycle pages or unmap memory still in use. If safe cleanup cannot be established, retain the resources rather than release them early. A failed `retire` must preserve their last owner in an error object or quarantine.

There must be no safe public `set_valid_len` that lets a caller claim unwritten data exists. Update `valid` only after writer completion. Convert tokens and each model layer's key and value buffers into byte counts with checked arithmetic when adding an engine adapter. The first test models one memory region.

## The existing Flux example

A contract states what a function requires and promises. Flux checks the Rust body against it, assuming the contracts of called functions. The [passing test](../tests/flux/pass/lengths.rs) is the complete executable example. It defines the `Lengths` fields and their Flux annotations in one place.

`v`, `p`, and `r` name the values of the concrete Rust fields for the checker. They add no runtime counters. The invariants require `valid <= prepared <= reserved`. `usize` excludes negative runtime values, but arithmetic must still handle overflow.

The constructor returns `Lengths[0, 0, r]`. The reader returns `usize[v]`, exactly the valid length. The update's contract is:

```rust
#[flux::sig(fn(s: &strg Lengths[@v, @p, @r],
              n: usize{v <= n && n <= p})
    ensures s: Lengths[n, p, r])]
```

`@v`, `@p`, and `@r` bind the old values. The new length `n` must be between the old valid length and prepared length. `&strg` allows the contract to describe a change to the borrowed object. `ensures` says the valid length becomes `n` while the other lengths stay unchanged.

The Rust body assigns `n` to `valid`. This proves the numeric update, not that a GPU writer ran. In the manager this helper must stay private and require a writer-completion contract. [invalid_length.rs](../tests/flux/fail/invalid_length.rs) deliberately returns `capacity + 1` despite promising a value within capacity. The check script requires the expected Flux refinement diagnostic, not an unrelated compiler or setup failure.

## The first GPU test

![A and B use separate physical pages. A adds a page as it grows. After A finishes, C gets page 0 after clearing; B keeps page 1 throughout.](assets/memory-reuse.svg)

1. Give A physical page P0 and B physical page P1. Write different patterns identifying each request and byte offset.
2. Map P2 immediately after P0 in A's virtual address range. Prepare it, write more data, and wait before increasing `valid`. Confirm A's existing data and B's data are unchanged.
3. Finish A, wait, and unmap P0 and P2. They still contain A's data.
4. Give C one of those exact allocations. Clear it through C's mapping and wait before C can access it.
5. Inspect the whole prepared page with a test-only trusted helper before C writes. Checking C's zero valid length would inspect nothing.
6. Write C's pattern and confirm B remains unchanged.

Also force growth to fail after mapping but before setting access permissions. The unfinished page must stay inaccessible through the manager. Existing valid data remains usable, or the context is blocked if its safety is uncertain. No unresolved page returns to the reusable collection.

## What still needs to be proved

Rust ownership should prevent duplicate handle ownership and use after `retire`. Flux should check access bounds and that each mapping begins exactly where the previous mapping ends. The proof must constrain the actual CUDA arguments. A vector length or a separate mathematical model is insufficient. Keep a wrong-address example that Flux rejects. Runtime page-size multiplication may be harder for the solver than adding byte lengths.

Track each physical allocation by identity while preparing it, using it, holding it for reuse, or quarantining it. Matching counts cannot detect a duplicated handle or a lost allocation. We still need to establish what Flux can express here and which rules require Rust ownership, runtime checks, or trusted contracts. Owned requests are the first design; a registry with generation-checked IDs is an alternative if the engine interface needs it.

The proof assumes the CUDA driver, wrapper bodies, launch helpers, GPU kernels, and cleared-page inspection behave as specified. Kernels must respect supplied ranges, and completion contracts must be accurate. List every trusted function and test its behavior where possible. Do not trust the entire mapping-update operation to bypass the main proof. A passed test covers its executions, not every possible execution.

## Implementation sequence

The [submitted proposal](proposal.pdf) defines the full scope: a Rust manager, meaningful Flux checking, one inference-engine integration, realistic bug injection, and a performance comparison. The first GPU test is an early result, not the final project.

We ask which ownership and address rules Rust and Flux can establish in the real CUDA-backed manager, and what overhead it introduces in an inference engine. A model that does not constrain the actual CUDA calls is insufficient.

| Step | Result needed before moving on | Current work |
|---|---|---|
| Agree on the interface | Byte units, alignment, cache identity, ownership, and the success and failure states of each operation. Trace zero length, wrong-cache use, partial failure, uncertain completion, and destruction order. | [Shared contracts](https://github.com/Pooshman/verified-kv-cache/issues/1) |
| Try one real page and one mapping proof | GPU allocation, mapping, clearing, readback, and cleanup; in parallel, Flux accepts a concrete mapping-address relation and rejects a wrong one. Inspect the engine's cache interface alongside these experiments. | [CUDA wrapper](https://github.com/Pooshman/verified-kv-cache/issues/2), [Flux mapping](https://github.com/Pooshman/verified-kv-cache/issues/3) |
| Join them in the manager | The A/B/C test above uses exact physical pages. Every allocation retains an owner during setup, use, reuse, and quarantine. | [GPU reuse test](https://github.com/Pooshman/verified-kv-cache/issues/4) |
| Cover error paths and misuse | Deterministic failures at allocation, mapping, access setup, clearing, completion, and cleanup. Test empty requests, exact capacity, capacity rejection, page boundaries, wrong-cache use, retirement orders, and repeated reuse. | [Failure tests](https://github.com/Pooshman/verified-kv-cache/issues/5) |
| Connect an inference engine | A pinned original-cache baseline and adapter that supports prompt processing, token generation, growth, and retirement. | [Engine integration](https://github.com/Pooshman/verified-kv-cache/issues/6) |

Keep unsafe CUDA calls in a small wrapper. Document each call's preconditions, result, failure meaning, and driver reference, including launch and wait helpers. Query page size on each GPU. The proposal's 2 MB observation and 300-line wrapper estimate are not implementation requirements.

Investigate overflow, alignment, bounded accesses, reservation overlap, and exact allocation ownership. Identify which rules come from Flux, Rust, runtime checks, or trusted allocator contracts. If Flux cannot express a relation, demonstrate the limitation before choosing a smaller experiment, another representation, or a documented change to the claim. Verus is a fallback to assess, not an automatic rewrite. Do not promise driver-mapping introspection without checking the API.

The first original-engine baseline is [Candle 0.11.1 with Qwen2.5-0.5B-Instruct](../experiments/candle-qwen/README.md). Its immutable source/model pins, dependency lock and reproduction command are retained beside the experiment. This selects the feasibility baseline; it does not establish that an adapter is feasible or satisfy the promised engine comparison. Record model weights/version, tokenizer, numeric format, prompts, decoding settings, device, and key/value layout. Convert each layer's buffers into checked byte ranges. If GPU work outlives a function call, design its completion lifetime before allowing it to outlive a request borrow.

The initial version excludes shared-prefix caching, multiple streams, background mapping, distributed serving, production deployment, and new attention kernels as a research contribution. Small test kernels are still needed. Related work and writing continue throughout implementation. Do not quietly remove promised integration or evaluation work if a feasibility experiment fails.

## Engine integration findings

**Source facts, inspected November 1, 2026.** At Candle commit `59f8e903ca80a32ea7f8514b39748fc979e69e82`, each Qwen2 attention layer owns an optional K/V tensor pair. Their logical shape is `[batch, KV heads, sequence length, head dimension]`. The first forward retains projected values and rotary-encoded keys. Later forwards concatenate old and new tensors along sequence dimension 2, allocating replacement storage and copying contents. Attention repeats KV heads and obtains contiguous tensors before matrix multiplication. Reset drops the layer's cache references. These are the candidate append, read and reset boundaries, not an implemented adapter.

**Source facts about ownership.** Candle tensor views retain shared storage. A remaining view can keep the underlying allocation alive after a model cache reference is cleared. Constructing a tensor from storage is public, but cudarc's `upgrade_device_ptr` creates an owning `CudaSlice` whose destructor uses ordinary CUDA freeing. A CUDA VMM reservation requires its own unmap, physical-handle release and address-release lifecycle. It cannot safely adopt that destructor unchanged. Candle exposes device synchronization and its CUDA stream. Recording an event alone is not host-observed completion.

**Inferred adapter requirements.** Preserve the manager's allocation owner through every tensor/view alias. Establish successful GPU completion before retiring mappings or reusing physical pages; retain uncertain resources on errors. The current single-stream manager contract does not automatically cover every engine operation. Packed `[B,H,T,D]` storage changes later heads' offsets when T grows, so a stable base address alone is insufficient. Token-major physical storage with a transposed consumer view, fixed maximum strides, and separate head planes are candidates to investigate. Do not choose a layout or expose a raw pointer until its owner, strides, consumer behavior and completion boundary are explicit.

**Inferred workload size.** The pinned model has 24 layers, two KV heads per layer and head dimension 64. BF16 K+V therefore consumes `24 * 2 * 2 * 64 * 2 = 12,288` bytes per token. Each layer's individual K or V buffer uses 256 bytes per token. A 2 MiB page holds 8192 such tokens; the short baseline does not exercise physical-page growth. Forty-eight independently rounded buffers would have a minimum 96 MiB footprint. First exercise page growth with the proposed small synthetic GPU test. Choose a realistic engine growth workload after establishing its layout and cost.

**Alternative inspected, not run.** mistral.rs commit `095991a7d680a6994e6f1554156ebef5d09db049` has both a normal cache with 512-token capacity growth and a paged-attention cache with scheduler-owned block tables. Its CUDA feature also builds paged-attention and quantization kernels. Engine paging blocks and CUDA physical mapping pages are different units. It adds scheduler, prefix-sharing and completion-worker concerns to the first adapter. Candle gives a smaller first cache boundary and uses the same cudarc version as this repository. This is a source-based complexity judgment, not a measured speed comparison. A Candle baseline does not establish parity with PagedAttention or discharge the proposal's evaluation promises.

Sources: [Qwen cache and attention](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/qwen2.rs#L115-L214), [tensor concatenation](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/tensor_cat.rs#L215-L237), [shared tensor storage](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/tensor.rs#L25-L70), [storage construction](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/tensor.rs#L3148-L3151), [device synchronization](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/device.rs#L511-L516), [cudarc pointer ownership](https://github.com/coreylowman/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/driver/safe/core.rs#L2590-L2619), [cudarc destructor](https://github.com/coreylowman/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/driver/safe/core.rs#L855-L873), [mistral.rs cache](https://github.com/EricLBuehler/mistral.rs/blob/095991a7d680a6994e6f1554156ebef5d09db049/mistralrs-core/src/kv_cache/mod.rs), and [pinned model config](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/config.json).

## Proposed first weekend, November 7–8

This split is a proposal for the two teammates to agree on. Roles and Abdulaziz's time remain unassigned. These are bounded human implementation experiments, not work already completed by an assistant.

1. Together, reproduce the existing pass/fail Flux checks, GPU capability probe and unchanged-engine baseline. Agree on byte units, actual mapped-address arguments, ownership and failure outcomes in [shared contracts](https://github.com/Pooshman/verified-kv-cache/issues/1).
2. Proposed Purush task: produce a minimal Flux mapping-address example that accepts the actual next-address relation and rejects a deliberately wrong CUDA address. Keep arithmetic and trusted contracts visible. Report a concrete expressiveness limit if it fails. This is the [mapping proof experiment](https://github.com/Pooshman/verified-kv-cache/issues/3), before the whole manager.
3. Proposed Abdulaziz task: establish his 5080's OS, driver, toolkit, probe result and supported kernel target in the [machine onboarding issue](https://github.com/Pooshman/verified-kv-cache/issues/7). Then implement the [one-page CUDA experiment](https://github.com/Pooshman/verified-kv-cache/issues/2): reserve, allocate, map, set access, clear, write/read back, wait and clean up, retaining the real page size and ownership on failure. DSMLP remains an available execution route if local setup consumes the session.
4. Together, explain both experiments to each other and inspect the engine's owner/layout boundary above. Agree on the smallest join. The weekend exit is two reproducible experiments and an explicit interface decision, not a claim of a verified manager. Keep any incomplete experiment on its existing issue.

## Evaluation and submission

Compare vAttention, Vosti, and Flux with the actual result. Recheck novelty and vulnerability claims from the proposal rather than reporting them as established facts.

| Question | Experiment and retained result |
|---|---|
| Does inference remain correct? | Compare the original and modified engine under controlled settings. Explain floating-point differences rather than silently weakening the correctness check. |
| What does Flux establish? | Checked manager code, rejected incorrect examples, and an inventory of trusted, ignored, and unchecked code. Distinguish code from any separate model. |
| Which bugs are caught? | Deliberately introduce a wrong address, oversized length, duplicate handle, skipped clearing, early validity update, early reuse, and lost allocation. Record Rust rejection, Flux rejection, runtime/test detection, or a missed bug. |
| What does the manager cost? | Compare inference time and memory use on the same GPU and workload. Measure relevant mapping, clearing, and waiting costs separately where possible. |

Use a deterministic backend to place failures, plus real GPU success tests. Do not destabilize hardware to force every driver error. Keep intentionally incorrect variants separate and distinguish expected rejection from unrelated build failures. Sanitizers provide additional checks where supported, with their limits recorded. Mutations in trusted code may bypass the proof.

For performance, specify warmup, repetitions, GPU completion boundaries, and variability. Include small, page-boundary, longer, and unfavorable workloads that the implementation supports. Choose final run sizes after feasibility experiments establish their cost. Comparing a 4060 with a 5080 cannot isolate manager overhead. No speedup or zero-slowdown result is assumed.

Save raw output with the source commit, exact command, inputs, configuration, versions, device, and seed where relevant. Generate figures and tables from those outputs. When runnable benchmarks exist, keep their reproduction commands beside the benchmark code. Report failed experiments and regressions too.

Write the report alongside implementation. Cover the problem, related work, design, guarantees and assumptions, evaluation, and limitations. Package source, proof checks, incorrect examples, small inputs, pinned engine configuration, analysis, and reproduction instructions. Both teammates must understand the technical argument. Have the other teammate rerun key results before submission.

### Course requirements checked November 1, 2026

**Confirmed source statements.** The current Fall 2026 course site links a slide deck whose internal title still says Fall 2025. Its course-overview slide states project weight 35%, teams of two or three, and a research project aimed at workshop publication or a contribution to a real system. That is a project ambition, not a requirement to have a paper accepted. A later slide says “No vibe coding. (mostly)”. It does not give a complete assistance policy.

**Coverage and unknowns.** The inspected public course site and linked slides do not establish the final deadline, report length/template, presentation duration, submission format or detailed assistance/disclosure rules. Native UCSD Canvas and Piazza inventories had no CSE 291Y course, and scoped UCSD mail did not supply project instructions. The slides mention Slack, but a course workspace was not located or inspected. Machine transcripts contain tentative assistance/disclosure discussion; recognition errors and conflicts make them leads, not settled policy. Keep the [requirements issue](https://github.com/Pooshman/verified-kv-cache/issues/8) open for an authoritative current staff answer. DSMLP access expiring December 12 is not a project deadline. No staff message has been sent.

Sources: [current course site](https://plsyssec.github.io/cse291y-fall26/), [linked overview slide](https://docs.google.com/presentation/d/1jcqrNQ-VHMS-sNvfiaF1Ghej96LPdemsnvjC8-wG8r0/edit#slide=id.g306e2bfff97_3_19), and [assistance-related slide](https://docs.google.com/presentation/d/1jcqrNQ-VHMS-sNvfiaF1Ghej96LPdemsnvjC8-wG8r0/edit#slide=id.g38767ba3d92_0_8). Confirm the precise assistance policy before assisted graded implementation. A public release or conference submission is a separate decision.

## References

[Submitted proposal](proposal.pdf), [vAttention](https://arxiv.org/abs/2405.04437), [Vosti](https://arxiv.org/html/2609.38981v1), [CUDA virtual-memory API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__VA.html), and [the pinned Flux source](https://github.com/flux-rs/flux/tree/1b04d5e6f8247766cfb0f9c6040c2944eb9c87c4).
