# How a request gets, grows, and releases GPU memory

This is the proposed design for the first memory-reuse test. The manager is not implemented yet.

A request is one text-generation job. The final manager will store that job's key-value cache, the attention data saved from earlier tokens. Our first test uses small buffers filled with known patterns so we can check memory behavior without an inference engine.

## Addresses and physical pages

Each request reserves a range of virtual addresses. Reserving an address range does not allocate physical pages. CUDA mappings connect parts of the range to physical GPU pages as the request needs them.

A page is a fixed-size block of physical GPU memory. The pages for a request do not have to be next to each other physically. Their virtual addresses must form one continuous range from the request's starting address, with no gaps. Adding a page must not move that starting address or change existing data.

The design calls this continuous mapped range a `MappedPrefix`. Proving that the mappings really have these addresses is part of the project. Counting pages is not enough.

## What the Rust objects own

`Cache` manages pages that can be reused. Each `Request` owns its reserved address range and its current mappings. A request also records which cache created it, so operations can reject a request from a different cache.

Both objects keep the CUDA context alive. A context is the CUDA state used for the GPU operations. Dropping `Cache` must not destroy that state while a request still needs it. Page handles and raw GPU addresses remain private.

Pages whose safety is uncertain go into `Quarantine`, a collection that cannot supply pages for reuse. For example, a failed wait may leave us unable to tell whether GPU work still uses a page.

## Three byte counts

`Lengths` records three different limits:

| Field | Meaning |
|---|---|
| `reserved` | The size of the virtual address range set aside for this request. |
| `prepared` | Bytes backed by accessible pages, cleared before this request first receives access. |
| `valid` | Bytes containing data that the request's writer has finished producing. |

The rule is `valid <= prepared <= reserved`. For example, a request could reserve 8 MiB, prepare 2 MiB, and have 1 MiB of valid data. It can read the first 1 MiB and write more data within the prepared 2 MiB. More space needs another page.

Clearing a page makes space ready for a new request. It does not produce valid key-value data. After the request writes to that page, its prepared bytes can contain the request's data rather than zeros.

## Operations and failures

The first version uses one CUDA stream, which orders GPU work, and waits for each operation's required GPU work before returning success.

| Operation | On success | On failure |
|---|---|---|
| `reserve` | Create a request with reserved addresses and zero prepared or valid bytes. | Return no usable request. Keep ownership of anything that still needs cleanup. |
| `grow_one` | Add one mapped page, make it accessible, and complete clearing before increasing `prepared`. Preserve existing valid data. | Leave the unfinished new page inaccessible through the manager. Clean it up or retain it for later cleanup. |
| Test writer | Write within prepared space, wait for completion, then increase `valid`. | Stop affected requests if completion or existing data is uncertain. |
| Test reader | Read within `valid` and wait before returning the result. | Do not assume an error means GPU work has stopped. |
| `retire` | Take ownership of the request, wait for its uses to finish, unmap its pages, and return them for later reuse. | Keep uncertain resources out of circulation. |

A CUDA error does not prove that queued GPU work stopped. If completion is uncertain, a shared context-health flag blocks operations on all affected requests. Destructors must not recycle pages or unmap memory that the GPU might still use. If safe cleanup cannot be established, retaining resources is safer than releasing them early.

## The first GPU test, step by step

1. Give request A physical page P0 and request B physical page P1. Write patterns that identify the request and byte offset.
2. Grow A by mapping P2 immediately after P0 in A's virtual address range. Wait until the page is ready, then allow writes to it. Increase `valid` only after the writer finishes.
3. Check A's existing data and B's data. Finish A, wait, and unmap P0 and P2. The returned pages still contain A's data.
4. Give C one of those exact physical pages. Clear the page through C's mapping and wait before C can access it.
5. Use a test-only helper to inspect the whole cleared page before C writes. Checking C's valid data length would check zero bytes and miss stale contents.
6. Write C's pattern and confirm that B still contains its original pattern.

Also force growth to fail after mapping a page but before setting its access permissions. The manager must not expose that unfinished page. Existing valid data must remain usable, or the affected context must be blocked if its safety is uncertain. No unresolved page can return to the reusable collection.

## What comes after this test

Rust ownership should prevent callers from duplicating our page handles or using a request after `retire` consumes it. Flux should check byte bounds and the relationship between the mapping records and actual mapping addresses. These are intended guarantees. The [proof scope](trust-boundary.md) explains their assumptions and current evidence.

Connecting an inference engine requires handling every layer's key and value buffers. Multiple streams, shared prefixes, and work that continues after a function returns need further design. The first test does not implement those cases.
