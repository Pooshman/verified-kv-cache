# Verified KV-Cache (`verified-kv-cache`) — Living Design & Paper Log

> **How we use this file (the researcher habit):**
> Every time Deian, a classmate, a hardware probe, or a PR surfaces a design decision, TCB assumption, or reviewer objection, log it here in 3 lines (**Question/Decision → Resolution → Proof/Measurement needed**) and tag the target section of `docs/paper.tex`. Never leave paper-grade insights trapped in chat threads.

---

## 1. Core Thesis & Trusted Computing Base (TCB)

- **Core Claim:** The first verified `vAttention`-style GPU KV-cache manager in Rust. Instead of verifying a software `block_table` (as `Vosti` did for PagedAttention in Verus while trusting Python for GPU allocation), we verify down to the CUDA VMM (`cuMem*`) driver boundary by splitting the proof cleanly:
  1. **Plain Rust Ownership + Typestate** enforces resource identity and lifecycle (no double-mapping a physical page; no reusing a recycled page without zeroing).
  2. **Flux Refinement Types** enforce virtual address and bounds arithmetic (`0 <= valid <= prepared <= reserved`, contiguous linear page offsets `base + prepared`, reads `<= valid`).

### Explicit TCB Table *(Target: Paper §2 Threat Model & §3 Architecture)*

| Component | Status | Why Trusted / Exact Assumption | Target Size / Check |
|---|---|---|---|
| `src/vmm.rs` (CUDA VMM wrapper) | **Trusted (`#[flux::trusted]`)** | Thin `unsafe` wrapper around raw CUDA Driver API (`cuMem*`) implementing `PageBackend`. | `< 250` LOC; only file with `unsafe`. |
| NVIDIA CUDA Driver + GPU MMU/TLB | **Trusted** | We assume `cuMemAddressReserve` returns disjoint VA ranges, `cuMemMap`/`cuMemSetAccess` map the exact physical handle requested, and **`cuMemUnmap` synchronously shoots down stale GPU TLB entries** before returning. | Explicitly stated in Threat Model; empirical driver hazards probed in Motivation. |
| Attention Kernel (Candle / CUDA `.cu`) | **Trusted** | Because `cuMemSetAccess` is per-GPU (not per-tenant) and all tenants share one CUDA context, hardware does not stop a buggy kernel from reading outside `(ptr, len)`. We trust the kernel to stay within the `(ptr, valid)` slice handed to it. | Scoped by Rust borrow (`KvView<'a>`). |
| `src/cache/` (`CacheManager`, `PagePool`, `Lengths`) | **Verified (100% Safe Rust + Flux)** | `#![forbid(unsafe_code)]`; verified by Rust borrow/typestate checker + `cargo flux`. | All allocation, recycling, quarantine, and bounds logic. |
| Rustc, Flux, Liquid Fixpoint (Z3) | **Trusted** | Standard verification toolchain TCB. | Pinned via `rust-toolchain.toml`. |

---

## 2. Settled Design Decisions *(Backfilled Nov 15–23, 2026)*

| ID | Decision | Why (Hardware / Verification Reason) | Code / Paper Target |
|---|---|---|---|
| **D1** | **Track linear byte offsets (`Lengths[@v, @p, @r]`) instead of `page_idx * page_bytes`** | Flux's SMT solver (Liquid Fixpoint) decides linear addition (`base + p`, `p + page_bytes <= r`) automatically, whereas multiplying two runtime variables (`i * page_bytes`) is non-linear and causes SMT timeouts. | [src/cache/lengths.rs](file:///Users/poosh/Desktop/verified-kv-cache/src/cache/lengths.rs) · Paper §4 |
| **D2** | **Zero recycled pages inside `prepare()` right after `map()`, not in `PagePool`** | CUDA's `cuMemCreate` returns a physical `CUmemGenericAllocationHandle` with **no virtual address**, while `cuMemsetD8_v2` requires a virtual `CUdeviceptr`. Zeroing right after `map()` + `set_access()` (before `add_prepared()` makes the page visible) avoids a separate `scratch_va` map/unmap round trip. | [src/cache/manager/request.rs](file:///Users/poosh/Desktop/verified-kv-cache/src/cache/manager/request.rs) · Paper §3 |
| **D3** | **Explicit fallible teardown + quarantine (no silent `Drop` for GPU teardown)** | GPU `unmap`, `wait`, and `release` can fail. Mid-growth failures roll back before `prepared` advances; failed `unmap`/`release` moves handles into `cleanup_mappings` / `pool.quarantined` so uncertain/unwiped pages **never** re-enter `pool.free`. | [src/cache/manager/pool.rs](file:///Users/poosh/Desktop/verified-kv-cache/src/cache/manager/pool.rs), [request.rs](file:///Users/poosh/Desktop/verified-kv-cache/src/cache/manager/request.rs) · Paper §3 |
| **D4** | **Single shared CUDA context + disjoint VA ranges (no per-tenant `CR3`/context switching)** | Giving each tenant a separate CUDA context (the GPU analogue of x86 `CR3`/PCID) hits hardware context limits and kills batching; MIG caps out at 7 slices/GPU. All tenants share one CUDA context at disjoint VA ranges (`[base_A ..]` vs `[base_B ..]`). | Paper §2 (Threat Model) & §3 |
| **D5** | **Pack all K/V layers per request into 1 contiguous `VaReservation` (Candle Qwen2.5-0.5B)** | Qwen2.5-0.5B (BF16) uses `256 B/token` per individual K/V buffer (`12,288 B/token` across 24 layers × 2). Packing all 48 buffers into one reservation crosses a `2 MiB` page every **~170 tokens** (vs. 8,192) and cuts active GPU TLB entries per tenant by **~48×**. | Future `src/adapter.rs` · Paper §5 |
| **D6** | **Never let `cudarc::CudaSlice::drop` free a VMM pointer** | `cudarc`'s `upgrade_device_ptr` calls `cuMemFree_v2` on drop, which is invalid on `cuMemAddressReserve` ranges. All VMM teardown belongs solely to `src/vmm.rs`. | `src/vmm.rs` & `src/adapter.rs` · Paper §3 |

---

## 3. Reviewer Attacks & Open Engineering Questions

### A1 · GPU TLB, `CR3`/ASID/PCID, and Multi-Tenant Scalability *(Raised by Prof. Deian Stefan, Nov 23)*
- **The Reviewer Attack:** *"How many tenants can the GPU TLB take? On x86 (`CR3`/PCID), once you exceed hardware IDs you have to share/reuse IDs and flush the TLB to prevent stale hits. How does your GPU design handle TLB capacity and stale mappings?"*
- **Resolution:**
  1. **No ID/ASID exhaustion:** All tenants live inside **one CUDA context** (one GPU page table, no per-tenant `CR3` switching), separated by disjoint virtual ranges (D4).
  2. **Stale TLB prevention:** `CacheManager` enforces `wait()` (`cuStreamSynchronize`) + borrow-scoped `KvView<'a>` so no kernel is in-flight when `cuMemUnmap` runs; we explicitly place `cuMemUnmap`'s synchronous TLB shootdown in the TCB (Section 1).
  3. **TLB reach / thrashing:** Using `2 MiB` pages + packing all layers per request into 1 VA reservation (D5) minimizes TLB entries per tenant (~48× fewer than per-layer reservations).
- **Evidence Needed (`OPEN`):** Measure `cuMemUnmap` + `cuMemMap` latency (capturing NVIDIA's TLB shootdown cost) and attention/access latency as active tenant count / mapped `2 MiB` pages scales on RTX 4060 (and DSMLP GPU). → *Paper §2, §5, §6 (Discussion).*

### A2 · Closing the `clear()` Typestate Hole in `PageBackend` *(Code Audit, Nov 18–23)*
- **The Gap:** In [src/backend/mod.rs](file:///Users/poosh/Desktop/verified-kv-cache/src/backend/mod.rs) today, `map()`, `set_access()`, and `clear()` all use the same `Self::Mapping` type. If someone deletes `backend.clear(mapping)` in [request.rs:92–94](file:///Users/poosh/Desktop/verified-kv-cache/src/cache/manager/request.rs#L92-L94), Rust still compiles!
- **Resolution (`OPEN`):** Split `Mapping` into typestate transitions (e.g., `map() -> UninitMapping`, `set_access` + `clear` + `wait` consumes `UninitMapping -> Mapping`), so `request.mappings: Vec<Mapping>` rejects any uncleared page at **compile time**. → *Code + Paper §4 & Bug-Injection Table.*

### A3 · Omniglot-Style Scoped `(ptr, valid)` View (`KvView<'a>`) *(Code Audit + Proposal Fig. 1)*
- **The Gap:** [CacheManager](file:///Users/poosh/Desktop/verified-kv-cache/src/cache/manager.rs) currently only exposes CPU-copying `read()` / `write()`, not a zero-copy GPU device pointer view.
- **Resolution (`OPEN`):** Add `view_valid(&self, req_id) -> Result<KvView<'_>, CacheError>` returning `(base_ptr, valid_bytes)` borrowed from `&self` for one forward pass, so Rust's borrow checker forbids `release_request`/`unmap` (`&mut self`) while the view is live. *(Note for Paper §2: unlike Omniglot, we do not sandbox untrusted C/CUDA kernels; we borrow the lifetime-scoping pattern so the manager cannot yank mappings out from under the kernel.)* → *Code + Paper §3 & §4.*

### A4 · Lifting Flux Specs from `Lengths` into `CacheManager` Without `#[flux::trusted]` Bloat
- **The Gap:** Flux currently verifies [Lengths](file:///Users/poosh/Desktop/verified-kv-cache/src/cache/lengths.rs) (`0 <= v <= p <= r`), while [prepare.rs:31](file:///Users/poosh/Desktop/verified-kv-cache/src/cache/manager/prepare.rs#L31) still relies on `.expect(...)` and `CacheManager` methods lack Flux contracts.
- **Resolution (`OPEN`):** Lift Flux refinements into `prepare`, `write`, `read`, and `view_valid` (and trusted `#[flux::sig]` contracts on `src/vmm.rs`), while keeping `HashMap`/`Vec` per-page ownership invariants in plain Rust rather than marking large blocks `#[flux::trusted]`. → *Code + Paper §4 & §5.*

### A5 · Reproducible Empirical Proof of the 3 CUDA VMM Driver Hazards *(RTX 4060 Probe)*
- **Facts Already Probed on RTX 4060 (Driver `595.71.05`, `2 MiB` granularity):**
  1. Unmapped + remapped `2 MiB` pages retain the previous owner's bytes.
  2. Driver permits mapping one physical handle into two virtual address ranges simultaneously.
  3. `cuMemSetAccess` grants permissions per-GPU, not per-request.
- **Evidence Needed (`OPEN`):** Keep clean, runnable `#[ignore]` hardware tests in `src/vmm.rs` reproducing all 3 hazards + our end-to-end multi-request isolation & scrubbing test. → *Paper §2 (Motivation).*

### A6 · `2 MiB` Internal Fragmentation & Synchronous Zeroing Tail Latency
- **The Reviewer Attack:** *"Doesn't `2 MiB` waste VRAM on short prompts, and doesn't zeroing inside `prepare()` hurt decode tail latency?"*
- **Resolution (`Settled`):** `2 MiB` is NVIDIA's hardware minimum (`cuMemGetAllocationGranularity` on RTX 4060) — a known `vAttention` trade-off vs. small `PagedAttention` blocks, mitigated by layer packing (~170 tokens/page) and amortizing zeroing to once every ~170 tokens (async overlap is straightforward future work). → *Paper §6 (Discussion / Limitations).*

### A7 · Orthogonal ML-Theory Question: JL / QJL / TurboQuant KV Compression *(Classmate Q, Nov 19)*
- **Resolution (`Settled`):** Orthogonal to our layer. Our verified `vAttention` manager allocates, isolates, and scrubs raw `2 MiB` pages underneath the KV representation and works unchanged whether tokens are BF16, FP8, or JL-compressed. → *Optional 1-sentence note in Related Work.*

---

## 4. Paper Evaluation Checklist *(Maps to Proposal §5)*

| # | Claim to Prove | Concrete Artifact / Experiment | Status |
|---|---|---|---|
| **E1** | **Correctness** | Candle `Qwen2.5-0.5B-Instruct` (BF16) produces identical tokens before & after swapping `Tensor::cat` for our `CacheManager` + `vmm.rs`, crossing at least one `2 MiB` page boundary (~170+ tokens). | `TODO` (Week 10) |
| **E2** | **Verification & TCB** | `cargo flux` passes on `Lengths` + `CacheManager`; `src/vmm.rs` `< 250` LOC; zero `unsafe` in `src/cache/`. | `IN PROGRESS` (`Lengths` done) |
| **E3** | **5-Bug Injection Matrix** | Compile-fail tests for 5 planted bugs: **(Rust catches 2)** double-map a `Page`, skip `clear()`; **(Flux catches 3)** read past `valid`, map past `reserved`, wrong map offset leaving a `2 MiB` hole. | `TODO` (Week 9) |
| **E4** | **Performance & TLB/Unmap Cost** | Decode latency & VRAM vs. stock Candle `Tensor::cat`, plus `cuMemUnmap`/`cuMemMap` (TLB shootdown) latency and multi-tenant scaling on RTX 4060 / DSMLP. | `TODO` (Week 10) |
