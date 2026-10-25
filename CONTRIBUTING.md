# Working together

Use GitHub Issues for tasks and commits for change history. Branches and pull requests are optional. Both teammates can push directly to `main`; no approval is required. Force pushes and deletion of `main` are blocked.

## Choose work

Agree on one owner and a concrete result for each issue. Include dependencies and how to check completion. Keep one implementation task active per person. Update the issue when starting, getting blocked, or handing it over. Close it when the result is on `main` and checked.

Agree on [the memory operations](docs/design.md) before splitting the CUDA wrapper and Flux experiment between you. Neither role is assigned yet. Coordinate changes to shared types and contracts so the implementations fit together. The [first milestone](https://github.com/Pooshman/verified-kv-cache/milestone/1) groups the memory-reuse test tasks.

## Make a change

Pull the latest commits, make a focused change, run the relevant checks, then commit and push. Say what changed in the commit message. Record check commands and results in the commit or issue.

From the repository root:

```sh
bash scripts/check-host.sh
python3 scripts/check-docs.py
```

Use [setup](docs/setup.md) for prerequisites. Run Flux checks when changing proof code or scripts, and the NVIDIA probe when changing that example. Keep build results, Flux results, and GPU execution claims separate. Hosted CI is inactive because included usage and no-overage limits are unverified. No workflow or runner is configured.

## Keep records in one place

Keep setup in `docs/setup.md`, design in `docs/design.md`, and project scope in `docs/plan.md`. Put assignments, application status, and temporary progress in the existing issues. Keep the original proposal unchanged. Update links when moving files.

For each retained experiment, save the question, source commit, commands, configuration, tool and device versions, raw output, analysis, and limits. Keep weights, caches, large data, and machine-specific files out of Git. Record material assistance and follow the instructor's rules. Both teammates should be able to explain the submitted code and proof.

Use separate accounts, clones, and branches on shared hardware. Agree on GPU run times and run benchmarks one at a time. In meetings, show the latest result, resolve blocked work, and agree on each person's next task. Record decisions in the issue or relevant design section.
