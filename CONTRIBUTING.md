# Contribute

Use this repository for code and design, GitHub Issues for work, milestones for shared finish lines, and pull requests for review. Start with those four tools. No separate task database is needed.

## One task, one owner, one result

Each issue states the problem, the next concrete result, its dependencies, and how the team will check completion. Assign one owner after both people agree. Suggested systems/proof roles are proposals, not assignments.

Take one active implementation issue per person. Put a short update on the issue when starting, getting blocked, or handing it over. Include the next action and an exact file or result. Chat handles quick discussion; record a lasting decision in the relevant design document through the pull request.

A task is ready when its interface and dependencies are clear. It is in progress when its owner starts. It is in review when its pull request and check evidence are ready. It is done when the change is merged and its promised behavior has been checked. Closed issues are the completion record.

GitHub Projects can display these same issues as Ready, In progress, In review, and Done. It adds a visual view, not another task list. The current CLI token lacks `read:project`; no token scopes were changed. The Issues and milestone views work now. Add a Projects view later only if both people want it and access is available.

The teammates are Purush (`Pooshman`) and Abdulaziz (`abdulaziz1928`). Repository access and machine onboarding are tracked in the [onboarding issue](https://github.com/Pooshman/verified-kv-cache/issues/7).

## Choose the first division of work

One proposed split is Purush leading the CUDA wrapper, driver semantics, and GPU tests, with Abdulaziz leading the Flux experiment and proof representation. These roles remain unassigned. Choose roles together and exchange reviews. Both people define the wrapper contracts, lifecycle, failure states, and eventual engine boundary.

Begin with the design issue. Then the wrapper and proof experiments can run independently against the same proposed interfaces. The A/B/C demonstration joins them. Failure injection tests the assumptions. Do not leave verification until after the full manager exists.

## Branches and review

Use a branch per issue, for example `gpu/page-wrapper` or `proof/byte-prefix`. Keep one pull request to one understandable result. Link its issue and give the exact command, observed output summary, and limits of the claim. The other person reads it and explains any shared contract change before merge.

No hosted CI or self-hosted runner was enabled. Run the checked scripts locally or on Cortex and attach a short result summary to the pull request. GPU profiling and benchmarks must run one at a time on shared hardware. Coordinate the reserved run in the issue; do not change a shared checkout beneath the other person. Each person uses their own clone and branch.

## Run checks and report evidence

Run commands from the repository root. [Setup](docs/setup.md) owns prerequisites and expected outcomes.

```sh
bash scripts/check-host.sh
python3 scripts/check-docs.py
```

Run `bash scripts/check-flux.sh` on the pinned Linux installation when changing proof fixtures or their checking scripts. Run `bash scripts/check-gpu.sh` on an NVIDIA host when changing the capability probe. These checks have distinct scopes; none establishes the unimplemented manager. Do not add a CI badge or required job until that job actually runs under a verified resource arrangement.

For a retained experiment, record its question, source commit, configuration, commands, tool and device versions, outputs, and interpretation. Preserve raw results with their analysis when the first real experiment exists. Keep large data, weights, caches, and machine-specific files out of Git. Name trusted or unproved assumptions in the pull request and update [environment evidence](docs/evidence/environment.md) only with observed results.

The submitted proposal is frozen. If a shared path moves, update all owned links and retain a link-only compatibility note. `python3 scripts/check-docs.py --self-test` exercises link-checker fixtures.

## Meetings

Open the first-lifecycle milestone. Examine blocked work first, then demonstrate the latest working change. Choose each person's next result and settle at most the decisions needed for those tasks. Record the decision in source and update the issues before leaving. No meeting cadence or deadlines have been invented.

## Learning and assistance

Both people should be able to explain the data model, trusted boundary, and their own implementation. Setup helpers and worked examples are preparation. Do not present generated code or a passed smoke check as personal understanding or a verified manager. Keep a brief assistance note for material adopted from tools, and follow any more specific instructor directions.
