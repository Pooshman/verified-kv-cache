# Planning a two-person research software project

Research-backed proposal for discussion, October 24, 2026. This is a proposed way of working, not agreed teammate assignments, course requirements, or promised delivery dates.

## Recommendation

Use the existing GitHub repository, Issues, milestones, and short reviewed changes. Plan the whole project at the level of claims, evidence, components, and dependencies. Detail only the next week of executable work. Choose the next work by the largest unresolved dependency. Each week, demonstrate the strongest new evidence: an integrated lifecycle, an isolated executable result, or a reproducible feasibility failure. Keep a short written account. Start the report outline immediately and revise its claims when experiments disagree.

This is a fit judgment for two students building a Rust/CUDA/Flux research artifact. The opened sources support the individual practices. They do not establish a universally optimal package, meeting frequency, task duration, or schedule for this exact team.

## Start from what success means

The course asks how Rust's guarantees help secure systems and where those guarantees break down in low-level code. The submitted proposal adds a VMM-backed KV-cache manager, Flux specifications, a trusted CUDA boundary, an engine integration, correctness tests, and evaluation. A working allocator alone would not answer the whole research question.

Separate the course delivery, the scientific argument, and a later publication. Confirm the staff's final date and format in the existing delivery-requirements issue. No conference venue or deadline has been selected. A publication-ready result may need further work after the class. Changing a proposal commitment requires an explicit scope decision and any necessary staff agreement.

Write a one-page project brief. State the motivating bug, the proposed contribution, the minimum coherent result, the intended evaluation, assumptions, and open feasibility questions. The current one-page design explains implementation behavior; this brief explains why that behavior matters and what evidence would establish the contribution.

## Make claims lead to work

Use a small claim-to-evidence table. These are target questions, not established results.

| Question | Evidence needed | What does not suffice |
|---|---|---|
| Can supported requests avoid overlapping physical ownership? | Ownership design, trusted-wrapper audit, appropriate static checks, alias and page-identity tests | A successful allocation |
| Can Flux establish the actual mapped byte prefix? | Executable representation, positive proofs, deliberately broken mapping rejected, explicit assumptions | Only proving valid <= prepared <= reserved |
| Can a later request avoid observing prior contents? | Exact physical-page reuse, completed clearing before exposure, inspection before the new writer, unaffected concurrent request | Reading an empty valid range |
| What does failure leave owned and usable? | Failure at each wrapper boundary, retained/quarantined resources, shared health rules | Happy-path tests |
| Does the manager work in the promised engine setting, and what does it cost? | A pinned adapter and baseline, output correctness, comparable per-machine runs and scripts | Comparing a 4060 time directly with a 5080 time |

For each row, identify the implementation, proof or test, report section, and unresolved assumption. This connects software work to the eventual paper without deciding the outcome in advance. Document failures and scope limits as findings. Do not make a performance win or broad security theorem a required conclusion.

## Make a complete map, then detail the near work

The high-level map should cover the full proposal:

1. Requirements and related work. State the contribution and how it differs from vAttention and the closest verified-cache work. Confirm deliverables and baseline availability.
2. CUDA resource layer. Context, reservations, physical pages, mapping, access, clearing, synchronization, and error ownership.
3. Request manager. Request creation, growth, valid and prepared ranges, retirement, pool reuse, and context-wide failure behavior.
4. Flux specification. Real mapping representation, bounds, transitions, negative examples, and the trusted boundary.
5. Test apparatus. Synthetic writer and reader, page-identity inspection, A/B/C reuse, failure injection, and sanitizer runs where supported.
6. Engine adapter. Select one version, inspect its integration contract early, then implement the smallest meaningful connection.
7. Evaluation. Correctness, rejected bug classes, retained resources under failure, memory usage, operation costs, and engine results.
8. Report and artifact. Argument, related work, methods, figures, limitations, reproducible commands, and demo.

Do not turn every conceivable method into an issue now. Keep later work as outcomes and dependencies. Detail the next cycle until each task has one owner, a concrete output, and an agreed check. A preliminary target is one or two focused work sessions per task. Larger items need another split. This size is a starting heuristic to calibrate against actual work.

Two task shapes are useful. An implementation task promises observable behavior. A research task promises an answer or a documented boundary after an agreed effort budget. For example, investigate whether the pinned Flux can prove next_page_address = base + prepared for a tiny mapped prefix. Finish with an accepted example and a rejected wrong address, or a minimal counterexample and a recommendation. Reaching the time limit does not prove impossibility. It triggers a joint decision about the next experiment or a changed claim.

## Order the dependencies

First agree on request ownership, byte units, prepared versus valid, and error semantics. Then the CUDA wrapper and mapping-proof experiment can proceed in parallel against that contract. Join them in a small real lifecycle before building a large manager.

The initial lifecycle is one page for A and one for B, growth of A, retirement of A, reuse of A's exact allocation for C after clearing, and verification that B is unchanged. Add the first growth failure path and a deliberately broken proof. Extend failure coverage after this small case works.

Inspect the engine boundary during this first cycle rather than discovering an incompatible engine after the manager is finished. That inspection is not permission to expand the first lifecycle into a full inference system. Baseline feasibility and closest-related-work checks are early research tasks, not final writing chores.

## Divide ownership without dividing understanding

Use one implementation owner and one reviewer per task. A possible initial split is Purush on CUDA resource semantics and Abdulaziz on the mapped-prefix Flux experiment, if both agree. These are temporary leads. Both jointly own interface changes, safety claims, integration, and the final explanation.

At each handoff, the author demonstrates the result and its limits. The reviewer should be able to explain the contract and rerun the check. Pair on the first shared interface, an unclear failure path, or an integration blocker. Independent work is appropriate once the boundary is clear. Neither person should become only the writer or only the tester.

Use separate clones and short branches. Make the smallest useful reviewed changes that leave the shared branch working. Agree on review availability and publish work before the other person's planned integration session. Record contract changes with their callers, proofs, and tests.

## A small operating routine

Proposed trial for the first week, to revise after observing its cost:

- One 30-minute weekly planning and demonstration meeting. Show current evidence, resolve blockers, choose the next shared result, and accept each person's capacity.
- One 15-minute midweek integration checkpoint. Exercise the shared contract early enough to fix a mismatch.
- A short issue update after a work session that changes status. State the result and its link, the next action, and any blocker. Daily meetings are optional if you are not working daily.
- Raise a dependency blocker before the teammate's next planned session. Do not wait for the weekly meeting.
- Keep at most two implementation or research tasks active across the team. Review and integration also consume capacity. If both slots are waiting for review, finish reviews before starting more work. Mark genuinely waiting external access work separately.

These durations and the work limit are proposed starting values, not research-derived optima. If review delays are the main bottleneck, reduce simultaneous work or pair. If meetings repeat issue text, shorten them.

## Use tools that preserve one shared record

GitHub Issues own tasks, owners, blockers, target dates, and progress. Milestones group integrated results. Pull requests carry code, proof, document changes, and review. Git holds the design. Jointly choose one authoritative manuscript and feedback method before writing. LaTeX in the repository fits a software team if both authors are comfortable with it. A shared online master is also valid. Link the selected manuscript from the repository and avoid independently editable copies. Store experiment outputs in a deliberate artifact location and link them from the relevant issue. Chat handles quick coordination. Move a settled technical decision out of chat into the appropriate design document.

A board is an optional view over these same issues. Suggested states are Backlog, Ready, In progress, In review, and Done. A blocked flag stays visible on the current state. Ready means that the input contract, owner, and completion check are clear. Done means the appropriate check passed, the result is shared, and its limits are recorded. A research task can finish with an unsuccessful approach and useful evidence.

The current CLI lacks Projects access. Issues and milestones already work. Adding a visual board is reasonable if both teammates want it, but it is not a prerequisite. Full Scrum defines additional accountabilities and events. Borrow its regular inspection without claiming this lighter routine is Scrum. No source shows that adopting the whole framework would improve this specific two-person effort.

## Set dates from evidence and available hours

Use three different dates. The staff deadline is externally fixed when confirmed. An internal milestone date targets a demonstrable result. A research checkpoint date limits how long to investigate before deciding again. Keep these meanings clear.

Purush reported an approximate range of five to ten hours per week on October 24, adjustable for project needs and deadlines. Use five hours per person as the provisional scheduling baseline and treat additional hours as optional capacity, not assumed availability. Abdulaziz must still agree to his own hours and review windows. This gives a provisional baseline of ten team-hours per week, not ten hours of parallel work for each person.

A trial five-hour budget per person is 45 minutes of shared planning and integration, 30 minutes of teammate review, three hours for the main task and its written evidence, and 45 minutes held for unexpected work. This is a proposed allocation, not a time log. At this capacity, the first week's target is one bounded, checked result per person and a shared interface check. Completing the entire A/B/C lifecycle in that week is not yet a credible forecast. If setup consumes the task budget, record that result and replan rather than treating setup as free.

At planning time, each person states available focused hours after other coursework. Count review, meetings, documentation, setup, experiments, and writing within those hours. Plan only part of that capacity initially, for example about two-thirds, and leave the rest for debugging and integration. This fraction is a heuristic, not an empirical guarantee. Track elapsed effort and revise after the first cycle.

Work backward from the real submission date. Reserve the final period for a complete draft, teammate reproduction, missing evidence, presentation, and packaging. Aim for a full rough draft before the final week if the remaining calendar allows. Put the first integrated lifecycle much earlier. Do not use December 12, the DSMLP access estimate, as the course due date.

A provisional first cycle has four checkpoints, whose dates require the team's capacity agreement:

| Checkpoint | Result to inspect |
|---|---|
| End of the planning session | Agreed first claim, lifecycle contract, next tasks, owners, review times, and planned hours |
| After the first one or two work sessions | Minimal mapping proof result and minimal real CUDA page experiment, with failures recorded |
| Mid-cycle | Joint interface check, early engine-boundary feasibility, and a decision about blockers |
| End of the cycle | Integrated lifecycle evidence if achieved, report outline update, and an honest revised forecast |

A missed checkpoint triggers a decision. Diagnose whether the blocker is unknown research, capacity, an interface mismatch, or avoidable scope. For a failed Flux checkpoint, choose a specified smaller experiment, a different mapping representation, or explicit renegotiation of the affected proof claim. For an incompatible engine, choose a supported boundary or explicitly renegotiate the integration deliverable. Record the evidence, decision, and next check. Remove optional work where that preserves the agreed outcome. Do not silently delete proposal deliverables or keep moving every date. The tiny proof is on the critical path because later verification claims depend on it.

The remaining milestone sequence is a dependency map, not a duration forecast:

| Milestone | Finish line |
|---|---|
| Feasibility | A meaningful mapping-proof result, CUDA allocation experiment, and plausible pinned engine boundary |
| Core lifecycle | A/B/C exact-page reuse and the corresponding stated contracts exercised together |
| Robustness | Growth and completion failure cases retain ownership, with proof negative controls |
| Integration and evaluation | Pinned engine correctness, comparable baseline runs, and scripts for the retained results |
| Delivery | Coherent report, artifact instructions, teammate reproduction, and presentation if required |

Writing and related-work updates occur throughout. Attach dates only after capacity and staff requirements are known. If only a subset fits, agree on the revised contribution and course scope rather than hiding the missing work.

## Keep experiments and writing connected

Start a shared report outline now. Draft the problem, proposed contribution, mechanism, trusted assumptions, evaluation questions, related work, and limitations. Empty figure descriptions state the comparison and needed data, without invented curves or desired outcomes. For every proposed claim, name a test or result that would weaken it. Revise the claim if that result occurs. Update the text after each meaningful result.

For each retained experiment, record its question, Git commit, command, hardware, driver and tool versions, workload, parameters or seed, raw output location, and interpretation. Distinguish a passed test from a proved property. Use the same baseline and candidate on the same machine for an overhead comparison. Reproduce key results on another machine as a separate portability check. Keep negative results and failed runs with their causes rather than selecting only favorable numbers.

The first planning meeting should produce a small set of decisions, not a giant final task tree. Settle the main question, the first claim and evidence, both people's capacity, and the shared interface. Then create only the next actionable tasks in the existing issues. The report argument, component map, and task list should agree, but they answer different questions.

## Evidence and limits

The source register below distinguishes direct reading from inference. The workflow recommendation is inferred for this project. Task duration, meeting lengths, capacity reserve, and the two-task work limit are guesses to test in a short trial. Measured current state comes from the repository and setup evidence in [environment evidence](../evidence/environment.md). No comparative trial of this team's productivity has been run.

| Opened primary source | Finding used and limit |
|---|---|
| [Course website](https://plsyssec.github.io/cse291y-fall26/) and [submitted proposal](proposal.pdf) | The course asks about Rust secure-system guarantees and low-level limits. The proposal fixes the starting scope. Final delivery details remain unknown. The live course page was read through Cortex after the web reader failed. |
| [Wilson et al. 2017](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1005510), collaboration, organization, changes, manuscript sections | Guidance explicitly targets individuals and small groups over days to months. Shared tasks, explicit communication, frequent small changes, and an agreed manuscript method fit this scale. It offers both online and version-controlled writing. This is practitioner guidance rather than a controlled comparison. |
| [Wilson et al. 2014](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.1001745), practices and collaboration sections | Supports incremental work, pre-merge review, selective pairing, and issue tracking. It does not determine this team's roles. |
| [Simon Peyton Jones slides](https://www.microsoft.com/en-us/research/wp-content/uploads/2015/02/simon-peyton-jones_paper.pdf), full extracted slide text | Recommends early writing, refutable contributions, and evidence for each claim. Expert advice, not a workflow trial. |
| [DARPA Heilmeier Catechism](https://www.darpa.mil/about/heilmeier-catechism), full question list | Objectives, alternatives, novelty, risks, resources, duration, and interim success checks support the project brief. |
| [Kanban Guide, May 2025](https://kanbanguides.org/the-kanban-guide/), workflow, active management, and metrics sections | Explicit workflow, work-in-progress control, and feedback support visible task policies. This proposal borrows ideas without implementing every formal requirement. |
| [Scrum Guide, November 2020](https://scrumguides.org/scrum-guide.html), framework and events sections | Iterations and inspection support regular replanning. Full Scrum includes accountabilities and events that this proposal does not adopt. |
| [GitHub planning guide](https://docs.github.com/en/issues/tracking-your-work-with-issues/learning-about-issues/planning-and-tracking-work-for-your-team-or-project), task breakdown, dependencies, and Projects sections | Issues and optional Projects can hold tasks and views. Tool documentation does not establish improved productivity. |
| [ACM CCS 2026 artifact call](https://sigsac.org/ccs/CCS2026/call-for/call-for-artifacts.html), evaluation and packaging sections | A real security venue asks for documented, consistent, complete, exercisable artifacts and support for the paper's claims. This is a useful quality reference, not a selected venue or course requirement. |

Nine external primary documents were opened, plus the local proposal and project records. Recommendations do not depend on unverified search snippets. The initial Google AI Mode scout was used for vocabulary and leads only. Its unsupported claims about an ideal six-week schedule were not accepted. A second challenger request failed with “AI Mode ask failed (stage unknown).” It was not retried. An independent reader critiqued the draft and checked four primary anchors. The draft was corrected to accept negative results at weekly checkpoints, specify feasibility decisions, and leave manuscript tooling to team agreement.

The central ACM policy URL returned HTTP 403 both in the web reader and Cortex's personal fetch. The directly opened CCS artifact call supplied the needed criteria instead. There is no resulting gap in the recommendation. No source supplies an optimal meeting length, task count, or schedule for this exact team.

Current gaps that affect dates are staff delivery requirements, tracked in the [existing issue](https://github.com/Pooshman/verified-kv-cache/issues/8), and Abdulaziz's agreement to his hours and both teammates' review windows. Purush's reported range is recorded above. Research and implementation feasibility remain early tasks, not assumed successes. Nothing here changes issue ownership, creates meetings, schedules reminders, or changes the agreed scope.

The Anchor before you generate principle led us to retain the submitted proposal and course questions as the planning boundary. Sequence work into verifiable units led us to use checked lifecycle milestones instead of module-completion percentages.
