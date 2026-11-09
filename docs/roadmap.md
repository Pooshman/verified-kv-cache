# Project map

**Start with the [one-page trace](https://github.com/Pooshman/verified-kv-cache/issues/1).** Machine setup, course requirements, and the first Candle investigations can run alongside it.

Arrows show prerequisites. Open a task below for its starting file, estimate, and finish line. Update assignees and status on the [work board](https://github.com/users/Pooshman/projects/6/views/1).

```mermaid
flowchart LR
    T["#1 Trace"] --> C["#2 CUDA"]
    T --> F["#3 Flux"]
    C --> J["G6 Connect"]
    F --> J
    J --> R["#4 Reuse"]
    J --> X["#5 Failures"]
    R -. "growth works" .-> X
    L["A1 Layout"] --> O["A3 One layer"]
    V["A2 Ownership"] --> O
    J --> O
    O --> M["A4 Full model"]
    R --> M
    X --> M
    M --> G["A5 Page crossing"]
    L --> P["E1 Recipe"]
    M --> Q["E2 Correctness"]
    G --> Q
    P --> Q
    Q --> B["E3 Benchmark"]
    R --> U["E4 Guarantees"]
    X --> U
    H["#8 Course rules"] --> D["D1 Talk"]
    R --> D
    D --> S["D2 Package"]
    B --> S
    U --> S
    S --> Z["D3 Submit"]
```

## GPU

| Task | Needs |
| --- | --- |
| [#1 Trace one page](https://github.com/Pooshman/verified-kv-cache/issues/1) | — |
| [#7 Run setup checks](https://github.com/Pooshman/verified-kv-cache/issues/7) | — |
| [#8 Confirm course rules](https://github.com/Pooshman/verified-kv-cache/issues/8) | — |
| [#2 Map a page](https://github.com/Pooshman/verified-kv-cache/issues/2) | #1 |
| [#3 Check the address](https://github.com/Pooshman/verified-kv-cache/issues/3) | #1 |
| [G6 Connect Flux to CUDA](https://github.com/Pooshman/verified-kv-cache/issues/15) | #2, #3 |
| [#4 Show reuse](https://github.com/Pooshman/verified-kv-cache/issues/4) | G6 |
| [#5 Test failures](https://github.com/Pooshman/verified-kv-cache/issues/5) | G6 and growth working in #4 |

## Adapter

| Task | Needs |
| --- | --- |
| [A1 Pick a cache layout](https://github.com/Pooshman/verified-kv-cache/issues/16) | — |
| [A2 Test tensor ownership](https://github.com/Pooshman/verified-kv-cache/issues/17) | — |
| [A3 Adapt one layer](https://github.com/Pooshman/verified-kv-cache/issues/18) | A1, A2, G6 |
| [A4 Adapt the full model](https://github.com/Pooshman/verified-kv-cache/issues/19) | A3, #4, #5 |
| [A5 Cross a page boundary](https://github.com/Pooshman/verified-kv-cache/issues/20) | A4 |

## Evaluation

The [pinned baseline](../experiments/candle-qwen/README.md) already runs. These tasks compare it with the adapted engine.

| Task | Needs |
| --- | --- |
| [E1 Define the comparison](https://github.com/Pooshman/verified-kv-cache/issues/21) | A1 |
| [E2 Compare generated tokens](https://github.com/Pooshman/verified-kv-cache/issues/22) | A4, A5, E1 |
| [E3 Measure time and memory](https://github.com/Pooshman/verified-kv-cache/issues/23) | E2 |
| [E4 Audit the guarantees](https://github.com/Pooshman/verified-kv-cache/issues/24) | #4, #5 |

## Submission

| Task | Needs |
| --- | --- |
| [D1 Outline the talk](https://github.com/Pooshman/verified-kv-cache/issues/25) | #8, #4 |
| [D2 Assemble the submission](https://github.com/Pooshman/verified-kv-cache/issues/26) | D1, E2–E4 |
| [D3 Rehearse and submit](https://github.com/Pooshman/verified-kv-cache/issues/27) | D2 |
