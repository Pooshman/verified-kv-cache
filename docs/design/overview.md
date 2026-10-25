# The first lifecycle

Draft for joint review, October 24, 2026. This page proposes the first implementation boundary. It does not claim a completed proof.

## Outcome

A request receives GPU storage, grows without moving its starting address, and returns pages for reuse. Another request never receives its old contents through the supported interface. The claim assumes correct CUDA contracts and kernels that respect their supplied ranges.

## Objects

`Cache` owns the reusable page pool and quarantine. Each `Request` owns one reserved address range and its ordered mappings. Both retain a shared context owner, so dropping the cache cannot destroy a context that a live request still needs. Handles and addresses stay private.

`Lengths` records valid bytes, prepared bytes, and reserved bytes. Maintain `valid <= prepared <= reserved`. Prepared bytes have mappings, access, and completed clearing before exposure to a new owner. They may later contain that owner's data. Valid bytes contain completed writer output. Zeroed spare space is not valid KV data.

`MappedPrefix` means mappings cover the consecutive prefix of a reservation. A vector length alone does not establish that fact. Proving the actual address relation in Flux is an early feasibility task.

## Operations

| Operation | On success | On failure |
|---|---|---|
| `reserve` | Return a request with zero prepared and valid bytes. | Return no usable request; retain unresolved resources. |
| `grow_one` | Prepare one more physical page at the prefix end. Preserve valid data. | Expose no unfinished tail. Clean up or retain failed resources. |
| Test append | Write only the new tail, wait, then extend valid bytes. | Poison the context if completion or prior data is uncertain. |
| Test read | Read only valid bytes and wait before returning. | Do not infer completion from an error. |
| `retire` | Consume the request, wait, unmap, return dirty pages. | Keep uncertain resources unavailable. |

Use one stream and explicit completion boundaries first. A request must belong to the same context and cache that operates on it. A shared health state blocks all affected requests after uncertain GPU completion. Normal destructors cannot silently recycle uncertain resources. If safe teardown cannot be established, retain or conservatively leak them rather than unmap memory still in use.

## A/B/C demonstration

A gets P0; B gets P1. Write distinct request-and-offset patterns. Grow A by mapping P2 into its next virtual slot. Wait before publishing prepared capacity. The writer extends valid data separately.

Finish A and reclaim P0/P2 as dirty pages. Give one of those exact allocations to C. Clear it through C's unpublished mapping and wait before exposure. A test-only trusted inspection checks the whole prepared page before C writes. Checking C's zero valid length would prove nothing. Then write C's pattern and confirm B is unchanged.

Inject a failure after mapping but before access is ready. The old valid range stays accurate, or the context becomes unusable. No unresolved page returns to the pool.

## What establishes each rule

Rust ownership restricts handle transfer and supported use of views. Flux checks stated value relationships and transitions. CUDA tests check real wrapper behavior. The driver, wrapper bodies, completion assumptions, and test kernels remain explicit trusted components. Shared prefixes, multiple streams, background mapping, and engine integration follow the first lifecycle.
