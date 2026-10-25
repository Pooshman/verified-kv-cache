# Research plan

The submitted [proposal](proposal.pdf) commits us to a Rust KV-cache manager, meaningful Flux checking, an inference-engine integration, bug-injection experiments, and performance comparison. The first memory-reuse test is an early step, not the full project.

We ask which ownership and address rules Rust and Flux can establish in a real CUDA-backed cache, and what overhead the manager adds in an inference engine.

Start by agreeing on [the shared operations](https://github.com/Pooshman/verified-kv-cache/issues/1). Then try [one CUDA page](https://github.com/Pooshman/verified-kv-cache/issues/2) and [one mapping proof](https://github.com/Pooshman/verified-kv-cache/issues/3) in parallel, while inspecting the engine cache interface. These experiments determine whether the design is feasible.

Assignments and current progress belong in [GitHub Issues](https://github.com/Pooshman/verified-kv-cache/issues). The tasks below describe the work, not a second status tracker. Suggested roles and dates remain for the team to agree.

## 1. Confirm requirements and research question

- Confirm the final deadline, report format, presentation, required submission files, and assistance rules from staff. [The requirements issue](https://github.com/Pooshman/verified-kv-cache/issues/8) tracks this. These details are not confirmed yet.
- Compare vAttention, Vosti, and Flux with our proposed work. Recheck novelty and vulnerability claims from the proposal before repeating them as results.
- State the claim we want to establish about real ownership, mapping addresses, bounds, and reuse, with the assumptions about CUDA and kernels. A separate model that the real implementation can ignore is insufficient.
- If a feasibility experiment fails, agree on a smaller experiment, another representation, or a documented scope change. Do not quietly drop promised evaluation work.

## 2. Set up both teammates

Use [setup](setup.md). Each person needs their own repository access, clone, host check, Flux check route, and GPU capability result. [Onboarding](https://github.com/Pooshman/verified-kv-cache/issues/7) tracks Abdulaziz's RTX 5080 setup. [DSMLP access](https://github.com/Pooshman/verified-kv-cache/issues/9) is a second GPU option, pending approval.

Agree on shared-GPU run times. Save tool and device versions with experiment results. Run benchmarks one at a time on shared hardware.

## 3. Agree on operations and error handling

Work from [the design](design.md) and [the shared-contract issue](https://github.com/Pooshman/verified-kv-cache/issues/1).

- Define byte units, page size, alignment, checked arithmetic, context ownership, cache identity, and private handles.
- Specify what `reserve`, `grow_one`, read, write completion, and consuming `retire` leave owned and usable on success and failure.
- Keep `valid <= prepared <= reserved`, while distinguishing cleared space from completed writer output.
- Trace zero length, normal growth, wrong-cache use, partial mapping failure, uncertain completion, and dropping cache and requests in different orders.

## 4. Build the CUDA wrapper and try the mapping proof

These can run separately after the contracts agree:

| Work | First result | Issue |
|---|---|---|
| CUDA wrapper | Reserve addresses, allocate and map a page, set access, clear, write, read back, wait, unmap, and release on a real GPU. Preserve an owner on every error path. | [CUDA page wrapper](https://github.com/Pooshman/verified-kv-cache/issues/2) |
| Flux experiment | Add one mapping at the end of an existing mapped range. Constrain actual fields and CUDA arguments. Reject an example with the wrong address or length. | [Mapping proof](https://github.com/Pooshman/verified-kv-cache/issues/3) |

Keep unsafe CUDA calls in a small wrapper. Document each call's preconditions, result, error meaning, and driver reference, including launch and wait helpers. Query page size on each device. The proposal's 2 MB observation and 300-line wrapper estimate are not implementation requirements.

Investigate overflow, alignment, bounded accesses, reservation overlap, and ownership of each allocation. Say which facts follow from Flux, Rust, runtime checks, or trusted allocator contracts. A passed scalar example does not prove mappings. If Flux cannot express a relation, demonstrate the exact limitation. Verus is a possible fallback to assess, not an automatic rewrite. Do not promise driver-mapping introspection without checking the available API.

## 5. Implement growth, completion, and reuse

Use owned requests, one stream, one-page growth, and waits at access boundaries first. Keep addresses private, update `valid` only after writing completes, and retain uncertain resources rather than recycle them.

Run the [A/B/C test in the design](design.md#the-first-gpu-test) on the GPU. Track exact page identities, inspect the whole cleared page before C writes, and confirm B's data is unchanged. [The first milestone](https://github.com/Pooshman/verified-kv-cache/milestone/1) groups this work.

Test empty requests, exact capacity, page-boundary growth, capacity rejection, wrong-cache use, different retirement orders, and repeated reuse. Every allocation must retain exactly one owner, including pages being prepared, waiting for reuse, or quarantined.

## 6. Test failures and deliberate bugs

[The failure-testing issue](https://github.com/Pooshman/verified-kv-cache/issues/5) covers failures after allocation and mapping, during access setup, clearing, completion, and cleanup. Use a deterministic test backend for failure placement alongside real GPU success tests. Do not destabilize the GPU to force every driver error.

Insert plausible bugs such as a wrong mapping address, oversized length, duplicate handle, skipped clearing, early valid-length update, early reuse, and lost allocation. Record whether Rust, Flux, runtime checks, or tests catch each one, or whether it is missed. Bugs inside trusted code may bypass proof checks. Keep incorrect variants separate from the normal implementation and distinguish expected rejection from unrelated failures. Run relevant sanitizer checks where supported and report their limits.

## 7. Connect one inference engine

[The engine issue](https://github.com/Pooshman/verified-kv-cache/issues/6) tracks selection and integration. mistral.rs and Candle are candidates, not settled choices.

- Inspect the engine's cache interface early, alongside the CUDA and Flux experiments. Confirm it can use the proposed memory layout and completion rules.
- Pin one engine and model that run on available hardware. Run its original cache before replacing it. Record weights, tokenizer, numeric format, prompts, decoding settings, and device.
- Map each layer's key and value buffers into checked byte ranges. Identify creation, growth, kernel access, completion, and retirement calls. If work outlives a function call, design its completion lifetime before integration.
- Demonstrate prompt processing, token generation, growth, and retirement. Compare outputs under controlled conditions. Explain floating-point differences rather than silently weakening the correctness check.

## 8. Evaluate and write the report

The final evaluation needs these results:

| Question | Result to retain |
|---|---|
| Does inference remain correct? | Controlled output comparisons between the original and modified engine. |
| What does Flux establish? | Checked manager code, rejected incorrect examples, and a list of trusted, ignored, or unchecked code. |
| Which realistic bugs are caught? | A table of deliberate bugs and the mechanism that catches or misses each one. |
| What does the manager cost? | Matched measurements of inference time, memory use, and relevant mapping, clearing, and waiting costs. |

Use the same GPU and workload for a baseline comparison. A 4060-versus-5080 comparison cannot isolate manager overhead. Specify warmup, repetitions, completion boundaries, and variability. Include small, page-boundary, longer, and unfavorable workloads supported by the implementation. Choose the final workload set after early experiments establish run costs.

Save raw output with the source commit, command, configuration, versions, device, and seed where relevant. Generate figures and tables from it. Report failed experiments and regressions. No speedup or zero-slowdown result is assumed.

Write the report alongside implementation. Cover the problem, related work, design, guarantees and assumptions, evaluation, and limitations. Both teammates should explain and review its technical argument. Package the source, proof checks, incorrect examples, small inputs, pinned engine configuration, analysis, and reproduction instructions. Have the other teammate rerun the key results before submitting. Confirm assistance disclosure and any licensing or publication requirements. A public release or conference submission is a separate decision.

## Order and limits

Start with setup and shared contracts. Try the CUDA page operation and Flux mapping experiment next, while checking engine compatibility. Join them in the memory-reuse test, add failure coverage, then complete the engine comparison. Related work and writing continue throughout.

Agree on one owner for each next task and a time to compare results. Use the reported five hours per person per week as a provisional budget, with five to ten available depending on deadlines. Confirm Abdulaziz's own capacity. Meetings, setup, review, experiments, and writing count within that budget. Set later dates after the staff deadline and early effort are known.

The first version excludes shared-prefix caching, multiple streams, background mapping, distributed serving, production deployment, and new attention kernels as a research contribution. Small test kernels are still needed. Final engine selection, model layout, proof coverage, and any asynchronous interface remain open.

Sources: [submitted proposal](proposal.pdf), [design](design.md), [vAttention](https://arxiv.org/abs/2405.04437), [Vosti](https://arxiv.org/html/2609.38981v1), and [the course page](https://plsyssec.github.io/cse291y-fall26/). The task order is a proposed plan. Research claims and future timings still need evidence.
