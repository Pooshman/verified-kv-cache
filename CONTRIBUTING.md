# Working together

Use GitHub Issues to decide who is doing what, branches to make changes, and pull requests to review them. Keep design decisions in the docs so both teammates can find them after a conversation.

## Pick a task

Each issue needs a concrete result, one agreed owner, its dependencies, and a way to check completion. For example, "map one GPU page, write a known pattern, and read it back" is small enough to demonstrate and review.

Take one implementation task at a time. Update its issue when you start, need help, or hand it over. Say what works, what is blocked, and what you will try next. Close it after the change is merged and its promised result has been checked.

GitHub milestones group related issues. The [first milestone](https://github.com/Pooshman/verified-kv-cache/milestone/1) covers the test where A grows, finishes, and gives up a page that C then reuses while B's data stays unchanged. It is a step toward the full project, not the final submission.

A GitHub Projects board could display the same issues in Ready, In progress, In review, and Done columns. We do not currently have one. Issues and milestones are enough to start, and avoid maintaining a second task list.

## Agree on the first tasks

Purush and Abdulaziz should agree on the [memory operations and error handling](docs/design/overview.md) before implementing them separately. One possible split is the CUDA wrapper for one person and the Flux mapping experiment for the other. Neither role is assigned yet. Both people need to understand the shared contracts and review changes to them.

The [onboarding issue](https://github.com/Pooshman/verified-kv-cache/issues/7) tracks Abdulaziz's setup. His GitHub account is `abdulaziz1928`.

## Make and review a change

1. Create a branch for the issue, such as `gpu/page-wrapper` or `proof/byte-prefix`.
2. Make one change that the other person can understand and check.
3. Run the checks relevant to that change.
4. Open a pull request linked to the issue. Describe what changed, how you checked it, and what remains untested.
5. Review the diff and check results before merging. Discuss shared-contract changes with the other teammate when needed.

Pull requests do not require a GitHub approval to merge. Use them to inspect changes and keep a record of checks. Review with the other teammate when useful. See [repository settings](docs/evidence/repository-settings.md) for the full rules.

## Run checks

From the repository root, run:

```sh
bash scripts/check-host.sh
python3 scripts/check-docs.py
```

[Setup](docs/setup.md) gives prerequisites and expected results. Run `bash scripts/check-flux.sh` on the pinned Linux installation when changing proof examples or their scripts. Run `bash scripts/check-gpu.sh` on an NVIDIA machine when changing the capability probe.

Hosted CI is inactive. Record a short summary of local or Cortex check results in the pull request. Keep compilation, proof results, and GPU execution separate. A successful build does not prove that the manager handles memory correctly.

The submitted proposal is frozen. When moving a shared document, update its links and leave a link at the old path. Run `python3 scripts/check-docs.py --self-test` when changing the documentation checker.

## Share hardware and record experiments

Use separate accounts, clones, and branches. Agree on GPU run times in the issue. Run profiling and benchmarks one at a time on a shared GPU so other work does not distort the measurements.

For each experiment you keep, record its question, source commit, commands, configuration, tool and device versions, output, and interpretation. Save raw measurements with the code that analyzes them. Keep model weights, caches, large data, and machine-specific files out of Git.

## Meet and choose the next work

Open the issues for the first memory-reuse test. Show the latest working result, discuss blocked work, and choose each person's next task. Record decisions in the relevant issue or design document. Agree on dates together rather than treating an old estimate as a deadline.

Both teammates should be able to explain the code and proof they submit. Record material help from tools and follow the instructor's assistance rules. Setup examples and generated code do not replace that understanding.
