# Why these Rust types and Flux contracts

This is the proposed type shape for discussion. Only `proofs/lengths.rs` and its negative control are executable Flux examples. The types below are design sketches, not an implemented manager.

## Start from use

The intended test reads as: create a cache; reserve A and B; prepare and write their first pages; grow A; read both patterns; retire A; reserve C; reuse and inspect a cleared page; write C; check B; retire the remaining requests.

Each operation returns a `Result`. A successful CPU return must have the documented GPU completion meaning. A CUDA error is not evidence that the GPU stopped.

## Keep ownership visible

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

struct Page { /* private allocation handle */ }
struct Reservation { /* private base and extent */ }
struct MappedPrefix { /* owned ordered mappings */ }
struct KernelView<'a> { request: &'a Request }
```

`Rc` retains a shared owner while keeping the first design single-threaded. It is not a CUDA safety proof. `ContextOwner` must own the actual context and its health. Every operation checks the shared health and correct cache identity. Context teardown must wait until resource lifetime rules permit it.

A live request does not borrow the cache for its whole lifetime. Otherwise an ordinary mutable borrow could prevent A and B from coexisting. Instead, operations briefly borrow the cache and request together.

`Page` is neither `Copy` nor `Clone`. This prevents duplication through our interface. CUDA can support aliases, so the wrapper must also keep handle creation, duplication, and mapping private. `CacheIdentity` distinguishes pools on the same device; a device number alone is insufficient.

`KernelView` does not expose a public raw `u64` address. Such an address could escape its borrow and be reused after retirement. Trusted launch code extracts it internally. Reads borrow a request; writes require exclusive use. Launch operations wait before their borrow ends. A later asynchronous adapter will need an explicit completion lifetime, not merely this synchronous view.

## Proposed operation signatures

```rust
impl Cache {
    pub fn reserve(&mut self, bytes: usize) -> Result<Request, Error>;
    pub fn grow_one(&mut self, request: &mut Request) -> Result<(), Error>;
    pub fn retire(&mut self, request: Request) -> Result<(), RetireError>;
}
```

`retire` consumes its argument, so ordinary code cannot ask the retired request for another view. Resource ownership after a failed retirement must remain in a returned error object or an explicitly retained quarantine owner. An error must not drop the last owner of resources the GPU might still access.

The test writer and reader belong to a separate testing boundary. Do not add a safe public `set_valid_len` method that lets callers assert unwritten KV data exists. Actual writer completion must justify that update.

Start with byte counts. Token count becomes a byte count separately for each layer's K and V region. That conversion needs checked arithmetic and the chosen layout. The first one-region test is not yet a complete model layout.

## What the first Flux file says

The checked example uses this shape:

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

`v`, `p`, and `r` are logical values describing the concrete fields. They are not three extra runtime counters. The field annotations connect each Rust field to its logical value. The invariants constrain every valid instance of this refined type. `usize` supplies nonnegative runtime values; machine overflow remains a separate obligation for arithmetic operations.

The constructor returns `Lengths[0, 0, r]`. The reader returns exactly `usize[v]`. The update has this contract:

```rust
#[flux::sig(fn(s: &strg Lengths[@v, @p, @r],
              n: usize{v <= n && n <= p})
    ensures s: Lengths[n, p, r])]
```

`@v` binds the old valid length. The input constraint prevents decreasing valid length or extending beyond prepared capacity. `&strg` lets the postcondition describe the changed referent. `ensures` states the new indices after return. The Rust body assigns `n` to `valid`.

This proves a numeric update. It does not prove a GPU writer ran. In the real manager, the helper must stay private and be called only through a boundary whose completed-writer contract supplies that evidence. The standalone example is an arithmetic lesson.

The negative control claims its result fits capacity, then returns `capacity + 1`. A working checker must reject it with a Flux refinement diagnostic. Compiler failure or missing dependencies do not count as rejection evidence.

## What remains genuinely open

We still need contracts for physical handle identity, actual mapping addresses, clearing completion, preservation of prior data, context health, and failure ownership. A refined vector length or `valid <= prepared` does not establish these facts.

The first mapping proof should append a fresh mapping exactly at the previous byte end and derive the extended prefix. Do not mark that whole append operation trusted to bypass the central proof. Runtime page size multiplied by runtime page count is not automatically linear arithmetic. Byte-prefix addition may give Flux a smaller first problem.

A failed multi-page growth may leave additional prepared capacity. We therefore start with one-page growth and specify each failure state explicitly. Global conservation eventually includes live, dirty, staged, and quarantined page identities; matching counts alone cannot rule out duplicates and missing pages.

## Why we chose this shape

We compared owned request objects with a manager registry accessed through generation-checked IDs. Owned requests have fewer states and let Rust express retirement through moves. The registry is a possible later engine adapter. From that candidate we kept shared context health and private proof helpers. Independent design review also required a retained context owner and a non-vacuous cleared-page test.
