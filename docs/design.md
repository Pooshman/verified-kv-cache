# KV-cache design

This is the target design. Only the [`Lengths` model](../src/lib.rs), [driver probe](../examples/driver_probe.rs), and [Candle baseline](../experiments/candle-qwen/README.md) exist today. The [proposal](proposal.pdf) covers motivation and related work; the [architecture diagram](assets/architecture.svg) shows the components and page flow.

## Memory and verification

Each request reserves `[base, base + reserved)` through CUDA Virtual Memory Management (VMM). Physical pages back a growing prefix of that range. The checked-in [probe result](../experiments/candle-qwen/results/2026-11-01/probe.txt) reports 2 MiB pages; query the device's granularity before reserving memory.

`Lengths` tracks byte offsets with `valid <= prepared <= reserved`:

| Offset | Prefix |
|---|---|
| `valid` | Written KV data ready for attention reads |
| `prepared` | Mapped, scrubbed bytes ready for writes |
| `reserved` | Entire virtual reservation, including unmapped space |

Rust ownership will track page identity. Private `PhysicalPage<Dirty>` and `PhysicalPage<Clean>` handles implement neither `Copy` nor `Clone`. Scrubbing consumes a dirty handle and returns a clean one; mapping consumes the clean handle. Unmapping returns it as dirty.

Flux will check that growth maps at `base + prepared`, fits within `reserved`, and does not overflow. Writer views must end within `prepared`; reader views must end within `valid`. The current `Lengths` model checks prefix updates, not CUDA mappings or resource ownership.

## Planned interface and trust boundary

| Operation | Effect |
|---|---|
| `Cache::reserve(bytes)` | Create a request with a virtual reservation and empty mapped prefix |
| `Cache::grow_one(&mut request)` | Map one clean page and advance `prepared` |
| `Cache::retire(request)` | Synchronize, unmap, and return pages to the dirty pool |

`Cache` owns the page pool and failure quarantine. Each `Request` owns its reservation, mapped prefix, and `Lengths`; both retain the CUDA context through `Rc<ContextOwner>`.

The trusted wrapper contains the unsafe CUDA calls for reservation, allocation, mapping, access, zeroing, synchronization, and unmapping. Flux checks callers against its contracts; it does not verify the driver or the wrapper's implementation. Under the initial single-stream design, operations synchronize before advancing `prepared` or `valid`, or retiring pages. An uncertain CUDA result quarantines the affected pages and ranges instead of recycling them.

## First GPU test

1. Give A page P0 and B page P1; write distinct patterns.
2. Grow A with a scrubbed P2 at `base_A + page_size`. Write it; check that P0 and P1 are unchanged.
3. Retire A, returning P0 and P2 to the dirty pool.
4. Give C the reused P0. A trusted inspection read must find zeros before C writes, and B's P1 must remain unchanged.

## Candle adapter

The baseline uses Candle 0.11.1 and `Qwen2.5-0.5B-Instruct` in BF16. Each attention layer holds K and V tensors shaped `[batch, kv_heads, seq_len, head_dim]`. With 24 layers, 2 KV heads, and head dimension 64, each token adds 256 bytes per buffer, or 12,288 bytes across all 48 buffers.

Stock Qwen2 appends with `Tensor::cat` along dimension 2, copying prior KV data each step. The adapter will write into VMM buffers with stable device pointers and hand attention kernels checked views. Those views must not invoke `cudarc`'s ordinary `cuMemFree` destructor on VMM reservations.
