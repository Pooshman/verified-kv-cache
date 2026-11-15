# Technical Design: Verified KV-Cache Manager

See the [submitted proposal](proposal.pdf) for motivation and related work ([PagedAttention](https://arxiv.org/abs/2309.06180), [vAttention](https://arxiv.org/abs/2405.04437), [Vosti](https://arxiv.org/html/2609.38981v1), and [Flux](https://arxiv.org/abs/2207.04034)).

## 1. Memory Model & Invariants

Each active LLM generation request reserves a contiguous virtual address range `[base, base + reserved)` via `cuMemAddressReserve` without allocating physical VRAM up front. As the sequence grows, physical GPU pages (`2 MiB` granularity on RTX 4060 / A5000 / A30) are allocated (`cuMemCreate`), mapped contiguously (`cuMemMap`), granted read-write access (`cuMemSetAccess`), and scrubbed (`cuMemMemsetD8_v2`) before use.

Each `Request` tracks three byte offsets refined in Flux (`valid <= prepared <= reserved`):

| Field | Meaning |
|---|---|
| `reserved` | Total virtual address range (`bytes`) reserved for the request. |
| `prepared` | Contiguous bytes `[0, prepared)` backed by mapped, scrubbed physical pages. |
| `valid` | Contiguous bytes `[0, valid)` containing written KV data ready for attention reads. |

### Division of Verification Between Rust and Flux

1. **Rust Ownership & Typestate (Resource Identity):**
   - `PhysicalPage<Dirty>` and `PhysicalPage<Clean>` wrap `CUmemGenericAllocationHandle` privately and implement neither `Copy` nor `Clone`.
   - `scrub_page(dirty: PhysicalPage<Dirty>) -> Result<PhysicalPage<Clean>, Error>` zeroes the page before returning a `Clean` handle.
   - `map_next_page` consumes a `PhysicalPage<Clean>`, preventing double-mapping across requests and preventing uninitialized page reuse.
2. **Flux Refinement Types (Address & Bounds Arithmetic):**
   - `Lengths[@v, @p, @r]` maintains `v <= p <= r` ([tests/flux/pass/lengths.rs](../tests/flux/pass/lengths.rs)).
   - `grow_one` maps the next page at exact virtual address `base + prepared` when `prepared + page_size <= reserved`, advancing `prepared` to `prepared + page_size`.
   - Writer slices are bounded by `prepared`; reader slices handed to kernels are bounded by `valid`.

## 2. Core Rust Interface

```rust
pub struct Cache {
    context: std::rc::Rc<ContextOwner>,
    pool: PagePool,
    quarantine: Quarantine,
}

pub struct Request {
    context: std::rc::Rc<ContextOwner>,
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

- **Single-stream synchronization:** Operations synchronize the stream before advancing `prepared` or `valid`, and before unmapping pages in `retire`.
- **Failure quarantine:** If a CUDA call fails mid-operation or during `retire`, any page or virtual range whose completion state is uncertain is moved into `Quarantine` rather than returned to `PagePool`.

## 3. Target GPU Verification Test (Request A / B / C Reuse)

![A and B use separate physical pages. A adds a page as it grows. After A finishes, C gets page 0 after clearing; B keeps page 1 throughout.](assets/memory-reuse.svg)

1. Allocate physical page `P0` for Request `A` and `P1` for Request `B`; write distinct patterns to each.
2. Grow Request `A` by mapping `P2` at `base_A + page_size`, scrub it, write new data, and verify `A`'s first page and `B`'s page are unchanged.
3. Retire `A` (unmapping `P0` and `P2` and returning them to the dirty pool).
4. Reserve Request `C` and call `grow_one`, which reuses `P0` only after scrubbing it to zero.
5. Verify via a trusted inspection read that `C`'s prepared page is all zeros before `C` writes, and that `B`'s data in `P1` remains untouched.

## 4. Candle `Qwen2.5-0.5B` Adapter Notes

In [Candle 0.11.1 (`59f8e90`)](../experiments/candle-qwen/README.md):
- Each `Qwen2` attention layer (`candle-transformers/src/models/qwen2.rs`) holds an optional `(K, V)` tensor pair of shape `[batch, kv_heads, seq_len, head_dim]`.
- For `Qwen2.5-0.5B-Instruct` (`24` layers, `2` KV heads, `head_dim = 64`, `BF16`), each token adds `256` bytes per buffer (`12,288` bytes across all 48 K/V buffers).
- Stock Candle appends tokens by calling `Tensor::cat` along dimension 2, allocating a new buffer and copying old KV states every step.
- Our adapter replaces that reallocation with a VMM-backed buffer whose device pointer remains stable as pages are mapped on demand, wrapped in a non-freeing view so `cudarc`'s standard `cuMemFree` destructor is not invoked on VMM ranges.
