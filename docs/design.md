# Design

This is the proposed manager design. Only the byte-count examples in `proofs/` run today. The manager, mapping proof, and inference adapter are not implemented.

[Memory model](#memory-layout) · [Rust interface](#proposed-rust-types) · [Flux contracts](#the-existing-flux-example) · [GPU test](#the-first-gpu-test)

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

A contract states what a function requires and promises. Flux checks the Rust body against it, assuming the contracts of called functions. [lengths.rs](../proofs/lengths.rs) defines:

```rust
#[flux::refined_by(v: int, p: int, r: int)]
#[flux::invariant(v <= p)]
#[flux::invariant(p <= r)]
pub struct Lengths {
    #[flux::field(usize[v])]
    valid: usize,
    #[flux::field(usize[p])]
    prepared: usize,
    #[flux::field(usize[r])]
    reserved: usize,
}
```

`v`, `p`, and `r` name the values of the concrete Rust fields for the checker. They add no runtime counters. The invariants require `valid <= prepared <= reserved`. `usize` excludes negative runtime values, but arithmetic must still handle overflow.

The constructor returns `Lengths[0, 0, r]`. The reader returns `usize[v]`, exactly the valid length. The update's contract is:

```rust
#[flux::sig(fn(s: &strg Lengths[@v, @p, @r],
              n: usize{v <= n && n <= p})
    ensures s: Lengths[n, p, r])]
```

`@v`, `@p`, and `@r` bind the old values. The new length `n` must be between the old valid length and prepared length. `&strg` allows the contract to describe a change to the borrowed object. `ensures` says the valid length becomes `n` while the other lengths stay unchanged.

The Rust body assigns `n` to `valid`. This proves the numeric update, not that a GPU writer ran. In the manager this helper must stay private and require a writer-completion contract. [invalid_length.rs](../proofs/invalid_length.rs) deliberately returns `capacity + 1` despite promising a value within capacity. The check script requires the expected Flux refinement diagnostic, not an unrelated compiler or setup failure.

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

Sources: [submitted proposal](proposal.pdf), [vAttention](https://arxiv.org/abs/2405.04437), [Vosti](https://arxiv.org/html/2609.38981v1), [CUDA virtual-memory API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__VA.html), and [the pinned Flux source](https://github.com/flux-rs/flux/tree/1b04d5e6f8247766cfb0f9c6040c2944eb9c87c4).
