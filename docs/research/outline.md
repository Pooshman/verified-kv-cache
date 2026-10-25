# Project plan

Proposed work for Purush and Abdulaziz, October 24, 2026. The manager is not implemented. Use GitHub Issues for assignments, progress, and agreed dates. The task IDs below let us refer to parts of the plan without duplicating task status.

## 1. What we are trying to deliver

Build a Rust manager for a language model's key-value cache on an NVIDIA GPU. The cache stores attention data from earlier tokens. Each text-generation request needs its own memory, which grows as the request produces tokens. The manager adds physical GPU pages without moving the request's starting virtual address, then makes the pages available for reuse after the request finishes.

The research question is whether Rust and Flux can check the ownership, address, and length rules in the actual manager. A proof of a separate model is insufficient if the real CUDA calls can use different addresses. The argument assumes that CUDA and the GPU kernels follow their stated contracts. It does not isolate requests from arbitrary GPU code that bypasses our interface.

The submitted proposal defines the promised work. Its final evaluation includes engine correctness, Flux checking, realistic bug injection, and performance comparison. Measure whether the manager slows inference down. Do not promise the outcome before running the comparison. The estimated 300-line wrapper is a starting estimate, not a size limit to satisfy by hiding trusted code elsewhere. Query page granularity on each device rather than hardcoding the proposal's observed 2 MB.

### What each stage demonstrates

| Stage | Result |
|---|---|
| Setup | Rust builds, the CUDA probe reports device capabilities, and Flux accepts the correct example and rejects the incorrect one. |
| First GPU memory-reuse test | A small real manager can allocate, grow, retire, clear, and reuse exact pages while preserving another request. |
| Full proposal target | The manager, meaningful proof coverage, failure tests, one engine adapter, and the four evaluation categories. |
| Possible later publication | A defensible contribution and related-work comparison, complete evidence, and venue-specific requirements. Publication is not guaranteed by completing the class project. |

The first memory-reuse test is only part of the project. Any reduction of proposal scope needs a joint decision and any necessary staff agreement.

## 2. How the pieces fit

A reservation sets aside virtual addresses without filling the range with physical memory. A mapping connects addresses to physical GPU storage. The mappings must cover consecutive addresses from the start, with no gaps. We call this a mapped prefix. GPU completion means queued work has actually finished. Quarantine is a collection for resources that are not yet known to be safe to reuse.

| Part | Job | Input and result |
|---|---|---|
| Engine adapter | Connect an inference engine to our manager. | Convert token and layer layouts into byte ranges, and route memory operations through the manager. |
| Request manager | Track which request owns each address range and page. | Create requests, add pages, allow access, and reclaim pages when requests finish. |
| CUDA wrapper | Call the GPU driver and keep resource handles private. | Allocate, map, clear, wait, unmap, and release. Specify what each call leaves behind if it fails. |
| Flux contracts | State rules that Flux checks in the Rust code. | Relate stored lengths and addresses to the arguments and results of operations. |
| Tests and experiments | Test behavior, insert deliberate bugs, and measure costs. | Save results with exact versions and commands so the other teammate can rerun them. |

A request uses virtual addresses. CUDA maps those addresses to physical allocations. The proof must connect the concrete addresses passed through the wrapper to the manager's refined records. A separate mathematical model that never constrains those arguments is insufficient.

Read [the proposed types](../design/contracts.md) and [the memory operations](../design/overview.md) alongside this plan.

## 3. Research questions

| ID | Target question | Required evidence |
|---|---|---|
| Q1 | Can two requests accidentally own the same page, or can a caller use a finished request? | Check the ownership rules, try incorrect uses, and track exact page handles in tests. Identify the assumptions about the CUDA wrapper. |
| Q2 | Can Flux check that mappings have no gaps and accesses stay within bounds? | Check the real stored addresses and CUDA arguments. Keep incorrect address and length examples that Flux rejects for the intended reason. |
| Q3 | Can C reuse A's page without seeing A's data? | Reuse the exact allocation, clear it and wait, inspect the whole page before C writes, and confirm B is unchanged. |
| Q4 | Does every allocation keep an owner when an operation fails partway through? | Describe each error state, force failures at specific steps, and check that no uncertain page becomes reusable. |
| Q5 | Does the manager work in an inference engine, and what does it cost? | Run the original and modified engine with the same versions, hardware, and workload. Compare correctness, time, and memory use. |

A compile check, GPU test, and trusted assumption provide different evidence. Keep those categories separate. A test can support a claim about its exercised cases without proving every execution safe.

The proposal's four evaluation promises map to the following work:

| Submitted evaluation | Outline coverage |
|---|---|
| Engine output correctness | H2 and H6 establish the controlled baseline and comparison; G tests memory behavior. |
| Flux accepts the manager | F2–F7 connect the real representation, transitions, and trusted contracts. |
| Realistic bug injection | G5–G6 classify detection by Rust, Flux, runtime checks, tests, or none. |
| Performance against the original engine cache | I2–I3 separate operation costs and matched engine comparisons. |

## 4. Tasks by part of the project

### A. Requirements, novelty, and scope

Confirm the course requirements and the research question before expanding the implementation.

- A1. Record staff requirements for the final date, report format, presentation, artifact, and assistance rules from current staff sources.
- A2. Trace each submitted promise to an implementation or evaluation result in this outline.
- A3. Read the relevant parts of vAttention, Vosti, and Flux. Record what they already establish, what they trust, and exactly what this project would add. Treat the proposal's novelty claims as claims to recheck.
- A4. Write the motivating failure example, supported interface, assumptions about kernels and CUDA, and excluded uses.
- A5. Agree on the minimum coherent contribution and the procedure for changing it if a feasibility experiment fails.

Output: a short research brief and related-work comparison. Finish when each proposed contribution has evidence planned for it and the team can explain the difference from prior work. Staff requirements may remain a named external dependency while technical exploration continues.

### B. Development and experiment environment

Make sure each teammate can run the required tools using their own account.

- B1. Complete independent repository access and a clone for each person.
- B2. Reproduce host and Flux checks on the chosen development route. Keep the accepted positive and rejected negative control.
- B3. Verify the selected GPU's driver, VMM capability, and allocation granularity. Check the partner server's OS and tool compatibility before treating it as available.
- B4. Resolve the DSMLP application if campus access is needed. Campus approval is a resource option, not a prerequisite for all work.
- B5. Agree on separate checkouts and shared GPU run times. Record the exact environment for retained experiments.

Output: runnable setup instructions and environment records. Existing evidence is in [environment evidence](../evidence/environment.md); do not repeat its status as another checklist here.

### C. Agree on operations and errors and data model

Agree on the types and operation contracts before working on the CUDA and proof code separately.

- C1. Agree on byte units, queried page size, alignment, and checked conversions. Model tokens, layers, and K/V regions separately from the initial one-region example.
- C2. Define ownership for context, cache, reservation, physical page, ordered mapping, and request. Keep addresses and transferable handles private.
- C3. Specify `reserve`, `grow_one`, writer completion, readable access, and consuming `retire`. State what each success and failure leaves owned and usable.
- C4. Maintain `valid <= prepared <= reserved`. Prepared space has completed mapping, access, and clearing before exposure to a new owner. Valid space has completed writer output.
- C5. Define shared context health and quarantine. Specify what uncertain completion does to every affected request.
- C6. Audit drops and failed retirement. Preserve the context and uncertain resources until safe teardown is established, or document conservative retention. A returned error must not destroy their last owner.

Output: reviewed types and an operation/error table. Check it against normal growth, zero length, wrong-cache use, mapping failure, uncertain completion, and cache/request destruction in different orders.

### D. Trusted CUDA resource layer

Keep the CUDA calls in a small wrapper that both teammates can inspect.

- D1. Implement private owners for the CUDA context, virtual reservation, physical allocation, and mapping.
- D2. Reserve and release virtual address space. Create and release physical allocations using queried constraints.
- D3. Map and set access for one page, clear it, and wait for completion before the request can access it.
- D4. Unmap and reclaim only after uses have completed. Keep ownership explicit during partial setup and cleanup.
- D5. Document each unsafe operation's preconditions, postconditions, failure meaning, and CUDA source. Include trusted launch and completion helpers in the inventory.
- D6. Run a minimal real write/readback experiment across a page boundary and verify controlled teardown.

Output: an audited wrapper with a real allocation experiment. Finish when its contracts match its observed call sequence and every resource has an owner on each error path. A capability query does not finish this package.

### E. Request manager and page reuse

Use the CUDA wrapper to create, grow, and finish requests, then reuse their pages.

- E1. Create empty requests with separate reservations and retained context ownership.
- E2. Grow one page at a time. Keep the new page unavailable to callers until mapping, access setup, and clearing have completed. Then increase `prepared`.
- E3. Maintain the ordered mapping prefix while preserving existing valid data.
- E4. Hand bounded access to trusted writer/read helpers. Extend valid data only after writer completion. Do not expose a public setter that can claim unwritten data exists.
- E5. Retire requests, return known-safe pages as dirty, and clear reused pages before exposing them to a new owner.
- E6. Account for each physical allocation by identity across staged, live, dirty, and quarantined states. Matching counts cannot detect duplicate identities.
- E7. Define resource exhaustion, invalid sizes, unhealthy contexts, and failed cleanup without making incomplete resources reusable.

Output: the GPU memory-reuse test and a record of which object owns each allocation. The initial manager is single-threaded, uses one stream, and waits at access boundaries. More concurrency is a separate design change.

### F. Flux verification

Investigate which length and mapping rules Flux can check in the manager implementation.

- F1. Prove address and byte arithmetic cannot overflow, and sizes obey capacity and alignment constraints. Handle zero and boundary cases deliberately.
- F2. Start with a tiny experiment that adds one mapping. Relate its next mapping address to the end of the current mapped range, extend the prefix, and reject a wrong-address mutation.
- F3. Connect the accepted representation to the real fields and wrapper-call arguments. Do not trust the entire append to bypass this central obligation.
- F4. Prove readable and writable ranges stay within their permitted prefix and completed valid data as appropriate.
- F5. Investigate reservation non-overlap. State which part follows from the trusted allocator contract and which relations Flux checks in manager code.
- F6. Investigate identity conservation across the pool and requests. If global uniqueness or conservation exceeds the chosen Flux representation, isolate that limitation and identify the actual Rust, runtime, or trusted mechanism covering it.
- F7. Recheck transitions for growth, completion, retirement, and partial failure. Inventory ignored, trusted, or unchecked code, including proof assumptions.
- F8. Keep deliberately invalid programs and verify that their expected Rust or Flux diagnostics remain present.

Output: a coverage table and checked manager code, not just accepted scalar examples. At the first feasibility checkpoint, choose a smaller experiment, another representation, or a clearly recorded revision of the claim. Verus is a proposal fallback to assess, not an automatic rewrite. A runtime fallback must establish what the driver actually allows us to observe; do not promise a general driver-mapping introspection API without checking it.

### G. Correctness and bug experiments

Test memory behavior on the GPU and check which deliberate bugs the tools catch.

- G1. Build deterministic request-and-offset writers/readers with known expected results. Audit the kernels and helpers separately from the manager proof.
- G2. Exercise A and B with distinct physical allocations, grow A across a page boundary, retire A, and give C one of A's exact allocations. Inspect the full prepared reused page before C writes, then verify B again.
- G3. Exercise empty requests, exact capacity, boundary crossing, capacity rejection, several growth/retirement orders, wrong-cache use, and long reuse sequences.
- G4. Inject failures after allocation and mapping, during access/clearing/completion, and during cleanup. Use a deterministic test backend for failure placement alongside the real GPU success path. Do not deliberately destabilize hardware to force every driver error.
- G5. Plant plausible mutations such as a wrong address, oversized length, duplicate handle path, skipped clearing, marking bytes valid before the writer finishes, early reuse, and lost resource identity.
- G6. For each mutation, record Rust rejection, Flux rejection, runtime/test detection, or not detected. A mutation inside trusted code may bypass static checks; report that honestly.
- G7. Run relevant sanitizer checks where supported and record what they can and cannot observe.

Output: rerunnable correctness and mutation results linked to Q1–Q4. A mutation may be intentionally wrong, so isolate it from the main implementation and distinguish intended rejection from unrelated build failure.

### H. Engine baseline and adapter

Connect an inference engine after the small memory test works. Check the engine's requirements early so the manager can support it.

- H1. Inspect candidate engines early. Select and pin one engine/model configuration that runs on available hardware. Existing suggestions are mistral.rs and a Candle route; neither is selected yet.
- H2. Reproduce the original-cache baseline before replacing it. Record model weights/version, layout, numeric format, device, tokenizer, prompts, and decoding settings.
- H3. Identify cache creation, growth, kernel-view construction, completion, and retirement hooks. Map tokens to bytes for every relevant layer and K/V region with checked arithmetic.
- H4. Decide whether the engine can use the synchronous first interface. If it requires asynchronous use, design an explicit completion lifetime before allowing engine work to outlive a request borrow. Record synchronization cost.
- H5. Implement the adapter and demonstrate prompt processing, token-by-token generation, growth, and retirement without modifying unrelated engine behavior.
- H6. Compare outputs under controlled deterministic conditions. If floating-point paths differ, explain the difference and choose a justified comparison rather than silently weakening the proposal's correctness target.

Output: a reproducible baseline and adapter run. The early feasibility inspection can happen beside D/F. Full integration follows the small memory-reuse test and agreement on buffer layouts and completion lifetimes.

### I. Evaluation and reproducibility

Collect measurements that answer the research questions and can be rerun.

- I1. Define each experiment's question, workload, expected check, comparison, and limitations before collecting final numbers.
- I2. Measure manager operations, memory use, and clearing/synchronization costs. Separate these from attention-kernel work where the experiment allows it.
- I3. Measure the chosen engine baseline and candidate on the same hardware and workload. Record warmup, repetitions, completion boundaries, and variability. A 4060-versus-5080 comparison cannot isolate manager overhead.
- I4. Include small and page-boundary workloads, several request lengths and concurrency patterns supported by the selected implementation, and unfavorable cases. Choose the final matrix after feasibility and runtime costs are known.
- I5. Save raw outputs with commit, command, toolchain, driver, GPU, configuration, seed where relevant, and interpretation. Generate tables and plots from those outputs.
- I6. Summarize proof coverage, trusted code, injected-bug outcomes, correctness, and performance without treating one as a substitute for another.
- I7. Have the other teammate reproduce the key results from the instructions. A second GPU is a portability check, not a prerequisite for every experiment.

Output: retained experiment records, analysis scripts, and a claim-to-result table. Report regressions and failed experiments. No speedup or no-slowdown conclusion is assumed.

### J. Report, demonstration, and final artifact

Write the report and prepare the code, results, and instructions for submission.

- J1. Start an outline now with the problem, motivating example, contribution, design, guarantees, trusted boundary, evaluation, related work, limitations, and conclusion.
- J2. Develop figures for virtual versus physical storage, request transitions, and the trust boundary. Add measured plots only from retained outputs.
- J3. Update proposed claims after each meaningful result. Explain which assumptions and failures would invalidate them.
- J4. Agree on one manuscript and feedback method. Both authors contribute technical explanation and review the whole argument.
- J5. Package source, proof checks, negative controls, small test inputs, baseline/adapter configuration, and reproduction instructions. Separate large external artifacts from Git and document how they are obtained.
- J6. Prepare the required demonstration or presentation once staff requirements are confirmed. Include the memory-reuse test, a rejected bug, measured results, and limits that can be explained without an agent.
- J7. Reproduce the final artifact and reconcile every claimed result with the submitted version. Confirm assistance disclosure, licensing, and any publication/archival requirements before release.

Output: the staff-required submission and a coherent, reproducible account. A later public release or conference submission is a separate team decision.

## 5. What depends on what

```mermaid
flowchart TD
    A[Choose research question] --> C[Agree on operations and errors]
    B[Set up both machines] --> D[CUDA page experiment]
    B --> F[Mapping proof experiment]
    C --> D
    C --> F
    A --> H[Inspect engine cache interface]
    D --> L[First GPU memory-reuse test]
    F --> L
    L --> R[Test failures and check manager proof]
    H --> I[Engine adapter]
    R --> I
    I --> E[Measure correctness and performance]
    R --> E
    E --> S[Rerun results and submit]
    A --> W[Write report and compare prior work]
    W --> S
```

Use these results to decide when to move on. Agree on dates in GitHub Issues.

| Next result | What to check | Related issues |
|---|---|---|
| Decide whether the design is feasible | Allocate and use a real page. Check a mapping-address rule with Flux. Inspect how the engine uses its cache. Agree on changes if an experiment fails. | Issues 1, 2, 3, and 6. Setup is in 7 and 9. |
| First GPU memory-reuse test | Grow A, finish it, clear one of its exact pages for C, and confirm B is unchanged. Test failed growth and a wrong mapping contract. | Milestone 1 and issues 1 through 5. |
| Complete the manager checks | Check page ownership, error handling, lengths, and mapping addresses. List code the proof assumes is correct. | Add detail to the relevant issues after the early experiments. |
| Run the engine and evaluation | Compare the original and modified engine, record deliberate-bug outcomes, and save raw measurements. | Issue 6 covers the adapter. Define evaluation issues once the engine is selected. |
| Submit the project | Meet staff requirements, make the report match the results, and have the other teammate rerun the key experiments. | Issue 8 covers course requirements. |

Related work, baseline feasibility, and writing begin early. They are not a final sequential phase. The tiny mapping proof is a dependency of any later strong mapping claim; an accepted arithmetic example does not remove it.

## 6. Team split and immediate work

Use the [team workflow](../../CONTRIBUTING.md). Agree on one owner for each task. Review together when useful, without a required approval step. An initial option is Purush leading D and Abdulaziz leading F, with C, integration, and claims jointly reviewed. These are role suggestions, not assignments. Either person may lead a different package after discussing experience and interest.

Use the reported five-hour baseline per person, with five to ten as a flexible range. Meetings, setup, review, experiments, and writing count within it. Confirm Abdulaziz's capacity and review windows. Forecast later milestones after the first bounded tasks produce effort evidence and the staff deadline is confirmed.

The first planning session should produce these decisions:

1. The main research question and the first claim we will investigate.
2. The first operation/error contract, including prepared versus valid bytes and uncertain completion.
3. One small CUDA experiment and one small Flux experiment with their exact completion checks.
4. Agreed owners, review windows, effort budgets, and a checkpoint for each.
5. Who performs the inspection of the engine's cache interface and how it fits within that person's hours. Do not add it as unbudgeted third work.

Use the first work session for the small CUDA and Flux experiments, rather than trying to finish the manager at once. If tools or setup consume the budget, count that work. At the checkpoint, continue, narrow the experiment, change representation, or explicitly revise the contribution. Do not quietly remove the engine or proof deliverables.

## 7. Scope limits and decisions still open

The first version excludes shared-prefix caching, multiple streams, background mapping, distributed serving, custom attention kernels as a research contribution, and production deployment. Those are possible later extensions, not required to answer the first questions. Test kernels remain necessary experimental tools.

Open decisions include the final engine/model, model memory layout, feasible Flux representation and proof coverage, any asynchronous adapter contract, the agreed team split, and actual milestone dates. Staff final requirements remain [the existing requirements issue](https://github.com/Pooshman/verified-kv-cache/issues/8). Capability and access checks remain with their existing setup issues. No automatic schedules or new implementation assignments are created by this document.

## 8. Sources and confidence

Measured current preparation is recorded in [environment evidence](../evidence/environment.md). The full manager and its proposed guarantees are not implemented or established by this outline.

The plan is based on the unchanged [submitted proposal](proposal.pdf), sections 1–7, linked to its [Gradescope submission](https://www.gradescope.com/courses/1433758/assignments/8890649/submissions/438353110). Existing [design](../design/overview.md), [type walkthrough](../design/contracts.md), [planning research](planning-method.md), and [technical sources](sources.md) supply the agreed discussion context. The course's Rust and secure-systems questions are on its [official page](https://plsyssec.github.io/cse291y-fall26/).

The decomposition and dependency order are inferred design choices. Effort budgets and any future dates are forecasts to revise with evidence. Engine selection, what Flux can express, and tracking every physical allocation exactly once remain research questions. The proposal's benchmark, driver-gap, vulnerability, and novelty statements are prior source claims; this outline does not newly reproduce or verify them.
