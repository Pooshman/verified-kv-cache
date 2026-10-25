# Verification scope and trust boundary

The proposed manager connects request ownership, contiguous mappings, prepared capacity, and completed valid data. Those guarantees are research goals. The current repository checks only the files and observations listed in [environment evidence](../evidence/environment.md).

## Current checked scope

| Component | Current evidence | Limit |
|---|---|---|
| Rust package and driver probe | rustfmt, Cargo check, and Clippy | Compilation does not establish GPU behavior or manager correctness. |
| [Scalar length fixture](../../proofs/lengths.rs) | Flux accepts five functions with zero trusted and zero ignored | Numeric relationships do not prove mapping addresses, writer completion, or page identity. |
| [Negative control](../../proofs/invalid_length.rs) | Flux rejects its wrong postcondition | A missing tool or ordinary compiler error is not a successful negative control. |
| [CUDA probe](../../examples/driver_probe.rs) | Driver access and reported VMM capability | No physical page allocation, clearing, reuse, or attention execution. |

The [proof-fixture guide](../../proofs/README.md) names the executable inputs. The sketches in [contracts](contracts.md) are not additional checked source.

## Intended guarantees

Rust ownership should restrict supported handle transfer and views after retirement. Flux should check stated bounds and transitions, including the actual mapped-prefix relation. `valid <= prepared <= reserved` alone cannot prove a page was cleared or that GPU output completed.

The [first lifecycle](overview.md) requires stable virtual addresses, exclusive physical ownership, completed clearing before reuse, and preservation of other requests' data. Its failure cases must retain uncertain resources and block affected requests after uncertain GPU completion. Page identity matters; equal page counts cannot rule out duplicated or missing handles.

## Trusted components and assumptions

The CUDA driver, FFI wrapper bodies, context lifetime, and interpretation of completion errors need explicit contracts. Trusted kernel launch code must respect supplied ranges and wait before a borrow ends in the initial synchronous design. Test-only inspection of cleared pages is also trusted. Neither a successful CPU return nor a CUDA error establishes that outstanding GPU work stopped.

The wrapper and mapped-prefix proof remain unfinished. Do not mark the central mapping operation trusted just to bypass its proof. Record every trusted annotation beside its source, its reason, and the obligation that hardware tests can examine. A future asynchronous engine adapter needs an explicit completion lifetime.

## Evidence required for the first lifecycle

The A/B/C run must track exact physical allocations, inspect C's whole prepared page after clearing and before writing, and confirm B's pattern survives. Include failed growth after mapping but before access is ready. Pair the positive proof with a deliberate contract violation that the checker rejects.

Record the commit, commands, device, driver, queried page granularity, tool versions, and observed results. Separate proof acceptance from GPU execution. Engine correctness and performance require later experiments; the capability probe establishes neither.
