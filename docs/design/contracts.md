# Rust types and Flux contracts

The proposed Rust types below describe the memory operations in [the design](overview.md). They are sketches, not implemented code. The only executable Flux examples are currently `proofs/lengths.rs` and `proofs/invalid_length.rs`.

A contract states what a function requires and what it promises on return. Flux checks that the Rust body satisfies its stated contract, using the contracts of any functions it calls.

## Why requests own their memory

The first test needs A and B to exist at the same time. It also needs finishing A to prevent further access through A. We propose an owned `Request` object for each request, with `retire` consuming that object.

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

struct KernelView<'a> {
    request: &'a Request,
}
```

The fields have these jobs:

| Type | What it keeps track of |
|---|---|
| `ContextOwner` | The CUDA context and whether operations on it are still safe to attempt. |
| `PagePool` | Physical pages that a later request can reuse after clearing. |
| `Quarantine` | Resources that cannot be reused because safe completion or cleanup is uncertain. |
| `CacheIdentity` | Which cache created the request. Two caches can use the same GPU, so a device number is insufficient. |
| `Reservation` | The request's virtual starting address and reserved size. |
| `MappedPrefix` | The owned mappings that cover consecutive addresses from the start of the reservation. |
| `Lengths` | The valid, prepared, and reserved byte counts defined in [the design](overview.md#three-byte-counts). |

`Rc` lets `Cache` and its requests share ownership of the context. The context stays alive while a request needs it, even if the cache is dropped first. `Rc` keeps this initial design single-threaded. It does not establish CUDA safety by itself.

A request does not borrow the cache for its entire lifetime. That borrow could prevent the cache from creating or operating on another request. Instead, each operation briefly borrows the objects it needs.

Physical-page owners must be neither `Copy` nor `Clone`. Their handles, and the operations that create or duplicate them, stay private. That prevents callers from creating two independent owners for the same allocation through our interface.

## Operations on a request

```rust
impl Cache {
    pub fn reserve(&mut self, bytes: usize) -> Result<Request, Error>;
    pub fn grow_one(&mut self, request: &mut Request) -> Result<(), Error>;
    pub fn retire(&mut self, request: Request) -> Result<(), RetireError>;
}
```

`reserve` creates an empty request. `grow_one` adds one prepared page. Both check the relevant context health and cache identity. [The operation table](overview.md#operations-and-failures) gives their success and failure requirements.

`retire` takes the `Request` by value. Callers therefore cannot keep using that object after the call. If retirement fails, a returned error object or the quarantine must retain ownership of resources the GPU might still use. Returning an error must not destroy their last owner.

`KernelView` illustrates a view tied to a request borrow. A public, freely retained raw GPU address would defeat that lifetime, so trusted launch helpers extract addresses privately. Reads borrow the request, writes require exclusive access, and both wait for completion before their borrow ends in the first design.

The test reader and writer are helpers for the first GPU test. There must be no safe public `set_valid_len` that lets callers claim unwritten data exists. The manager increases `valid` only after the writer finishes.

Use bytes for these operations. An inference adapter will need checked arithmetic to convert token counts and each layer's key and value buffers into byte ranges. This first test models one region of memory.

## How Flux describes the byte counts

The existing example defines this type:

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

`v`, `p`, and `r` are names used by the checker for the values of the three Rust fields. They do not add runtime counters. Each `flux::field` annotation connects a field to the corresponding value. The two invariants require `valid <= prepared <= reserved`.

The fields use `usize`, so their runtime values cannot be negative. Arithmetic still needs to handle machine overflow.

The example's constructor returns `Lengths[0, 0, r]`. Its reader returns `usize[v]`, which means the returned value equals the stored valid length. Its update uses this contract:

```rust
#[flux::sig(fn(s: &strg Lengths[@v, @p, @r],
              n: usize{v <= n && n <= p})
    ensures s: Lengths[n, p, r])]
```

Read it as follows:

1. `@v`, `@p`, and `@r` name the values before the call.
2. `n` must be at least the old valid length and at most the prepared length.
3. `&strg` allows the contract to describe a change to the borrowed object's values.
4. `ensures` says the object has valid length `n` after the call. Its prepared and reserved lengths stay unchanged.

The body assigns `n` to `valid`. Flux checks that the numeric rule still holds. It does not check that a GPU writer produced those bytes. In the manager, this update must stay private and run only after a writer-completion operation whose contract justifies it.

The deliberately incorrect example promises a value within capacity, then returns `capacity + 1`. The check script counts rejection only when Flux reports the expected refinement error. Missing dependencies or ordinary Rust compiler errors do not count.

## The next proof experiment

Try adding one mapping at exactly the end of the current mapped range. The new record and the arguments passed to CUDA must use that address. Keep a version that deliberately uses the wrong address and make sure Flux rejects it.

This is harder than checking page counts. A vector with two entries could still record a gap or the same page twice. We need to investigate which address and identity relationships Flux can express. Runtime page-size multiplication may also be harder for the solver than adding a byte length.

Later contracts must cover clearing, completed writes, context health, and ownership after failures. Every allocation needs an owner while it is being prepared, used, held for reuse, or quarantined. Equal counts alone cannot detect lost or duplicated allocations.

## Why use owned requests

An alternative is to keep requests inside the cache and expose IDs with generation counters to detect stale IDs. Owned requests need fewer bookkeeping states and let Rust express retirement as a move. IDs may still help when connecting an inference engine, but that adapter is a later decision.

Sources: [the checked Flux file](../../proofs/lengths.rs), [the incorrect example](../../proofs/invalid_length.rs), and [the proposed memory operations](overview.md).
