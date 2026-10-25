# Repository design from research references

Research and redesign proposal, October 24, 2026. This document proposes the replacement organization, README, documentation ownership, development checks, and GitHub settings. It does not activate settings or CI, change licensing or visibility, or implement the manager.

## Implementation note

The repository reorganization was implemented on October 24, 2026. This document preserves the research and proposed settings as historical context. Its fenced README and tree examples describe the proposal, not a live inventory. Use the [documentation index](../README.md), [contributor guide](../../CONTRIBUTING.md), and [current environment evidence](../evidence/environment.md) for current instructions and observations. GitHub settings and hosted-CI eligibility are separate from the source migration.

## The recommended direction

Make this a small, polished research artifact that a teammate, instructor, or future reviewer can understand and exercise. Its front page should answer what the project investigates, what exists today, how the pieces connect, how to run an available check, and where to go next. Its internal structure should make the claims easy to inspect.

Use one Rust crate, a compact README, a documentation index, distinct CPU/proof/GPU checks, and reproducible experiment records. Keep the full project plan accessible without making it the first thing every reader must study. This is an inferred fit for two students with a provisional five-hour weekly baseline each. It is not a measured optimum.

The current documents were created to preserve a planning conversation. That explains the flat reading order, internal host details in onboarding, and overlap between planning prose and workflow instructions. The redesign should organize around readers' jobs instead.

## What the references teach us

Eight repositories were inspected through their actual files, not only search summaries. Default-branch commits and the exact files read are recorded below. Source-reading does not establish that their software or CI ran correctly.

| Reference | Observed pattern | What transfers here |
|---|---|---|
| vAttention | Plain README, explicit prototype/tested-environment statements, component map, smoke/full benchmark routes, and artifact scripts mapped to paper figures. | Reproducibility and a clear research story can carry the presentation without a large brand. |
| FlashInfer | Branded header, compact navigation, hardware table, minimal example, and contributor requirements for correctness and measured optimizations. | Deliberate visual hierarchy, direct reader routes, and evidence in review. Its GPU CI infrastructure does not fit our scale. |
| vLLM | Compact front page with most advanced content behind canonical documentation links. | A README is an entrance, not the whole manual. |
| Flux | Short website-oriented README, documentation index, positive/negative regression cases, and distinct checker/lint work. | Make proof scope and expected failures visible. Its tiny README works because an external manual already exists. |
| Verus | Honest development status and contributor guidance that distinguishes proved properties, assumptions, and unproved behavior. | State exactly what verification means for this artifact. |
| Asterinas | A directory-to-purpose map and explicit safe/unsafe architecture boundaries. | Explain responsibilities and the trusted boundary. Do not imitate a many-crate operating system. |
| Candle | A small usage example with expected output, component map, and separate ordinary Rust and GPU workflows. | Give a real first result and distinguish build evidence from hardware evidence. |
| cudarc | A concise capability/design explanation and separate wrapper layers; compile/lint workflows can run without GPU execution. | Describe what the CUDA wrapper guarantees and what still requires hardware testing. |

Rendered FlashInfer README inspection confirms the centered logo, navigation row, and readable section hierarchy. Rendered vAttention inspection confirms its plain introduction and component list. The repository files, rather than image appearance, establish the substantive practices. Logos, news walls, release badges, and community links are choices these projects made for their own audiences, not universal requirements.

## What exists here today

Measured from the initial checkout at commit `5e7dadb74b77c567c368db784c69052f6484e6a1` and live GitHub API reads on October 24:

- One Cargo package, an empty manager scaffold, a driver capability example, scalar Flux positive/negative fixtures, five shell files, and ten files directly under docs.
- A README that leads with the course, design/planning links, preparation status, and check commands. There is no central docs index or contributor entry point.
- A private repository on main, Issues/Wiki/Projects enabled, Discussions disabled, no topics or homepage, and no selected license.
- No workflows and no repository rulesets. The classic protection endpoint explicitly returned "Branch not protected."
- Merge commits, squash, and rebase all allowed. Automatic branch deletion and the always-update-branch suggestion are off. Auto-merge is off.
- Actions is enabled with all actions allowed, read-only default workflow permissions, no workflow PR-approval permission, and no enforced action-SHA pinning. Read-only permission is already a useful default.
- GitHub now reports abdulaziz1928 with Write access and no pending invitation. His actual machine setup, hours, and review availability remain separate questions.
- The GitHub account-plan field was unavailable. Private-branch enforcement eligibility and remaining hosted-runner allowance have not been established. Null security metadata is unknown, not evidence that a feature is disabled.

Issue and pull-request templates already exist; the redesign consolidates and improves them. The existing Mac host command was rerun successfully. The pinned Cortex Flux check again checked five functions with zero trusted/ignored and rejected the intended negative control. These are environment/fixture checks, not verification of the manager.

## Target organization

Create or move only material that actually exists. The proposed immediate tree is:

```text
verified-kv-cache/
  README.md
  CONTRIBUTING.md
  AGENTS.md
  Cargo.toml
  Cargo.lock
  rust-toolchain.toml
  .editorconfig
  .gitattributes
  .gitignore
  .github/
    ISSUE_TEMPLATE/
    pull_request_template.md
  src/
    lib.rs
  examples/
    driver_probe.rs
  proofs/
    README.md
    lengths.rs
    invalid_length.rs
  scripts/
    env.sh
    check-host.sh
    check-gpu.sh
    setup-flux.sh
    check-flux.sh
  docs/
    README.md
    setup.md
    design/
      overview.md
      contracts.md
      trust-boundary.md
    research/
      outline.md
      planning-method.md
      sources.md
      proposal.pdf
      repository-design.md
    development/
      hosts.md
      dsmlp.md
    evidence/
      environment.md
```

This is a proposed tree, not the current one. The script names remain stable. Keep one package until real reuse or incompatible build requirements justify another. Actual Flux annotations belong with the real source they constrain. The proofs directory initially contains executable learning/regression fixtures, clearly identified as such, not a separate model advertised as the manager proof.

Later, add manager modules, test targets, experiment scripts, adapter code, and manuscript source when they exist. A CUDA wrapper and manager boundary may eventually justify separate crates, but directory appearance alone is not a reason. Avoid empty allocator/engine/kernel crates, a placeholder paper directory, or benchmark folders without runnable experiments.

## README design

Use a plain project title, one descriptive line, a compact row of useful links, and an honest stage statement near the top. Follow with the problem and proposed mechanism, one small labeled architecture diagram, a runnable first check, a short evidence summary, and a repository map. End with contribution and research-source routes.

The architecture diagram should communicate request records, virtual ranges, physical pages, and the trusted CUDA boundary. Label it as proposed until implemented. Use a readable Mermaid diagram initially or an original SVG with a text equivalent. Check light/dark rendering and narrow screens. Keep any brand mark modest and give the technical explanation the visual space.

Show a CI badge only after that named workflow runs. No package/release/download badge without a release, no "formally verified" shield covering unimplemented properties, and no invented citation for a paper. A short research-stage label is sufficient now. The working project title can remain unchanged while its subtitle makes scope clear.

### Proposed README copy

The following is a draft for the target layout. Links are target paths, not links to files already moved.

````markdown
# Verified KV-cache

A research prototype exploring Rust ownership and Flux verification for CUDA virtual-memory KV-cache management.

[Get started](docs/setup.md) · [Design](docs/design/overview.md) · [Verification scope](docs/design/trust-boundary.md) · [Research plan](docs/research/outline.md) · [Contribute](CONTRIBUTING.md)

> Early development. The repository currently contains a CUDA capability probe and small Flux examples. The request manager, mapped-prefix proof, and inference-engine adapter are planned work.

## What we investigate

An inference request needs private GPU storage that can grow and later be reused. We are investigating how Rust and Flux can connect request ownership and byte bounds to the CUDA mapping operations that provide that storage.

The planned manager reserves contiguous virtual address ranges and adds physical pages on demand. Reused pages must be cleared before exposure to a new owner. CUDA calls and kernel/completion assumptions remain explicit trusted boundaries.

## Proposed architecture

```mermaid
flowchart TB
    E[Engine request and model layout] --> M[Request ownership and byte bounds]
    F[Flux contracts] -. check manager relationships .-> M
    M --> V[Contiguous virtual address ranges]
    V --> W[Trusted CUDA VMM wrapper]
    W --> G[Physical GPU pages]
```

This diagram describes the intended system. The manager and adapter are not implemented yet. Flux checks stated manager contracts; the CUDA wrapper and kernel/completion assumptions remain trusted.

The [first lifecycle milestone](https://github.com/Pooshman/verified-kv-cache/milestone/1) is A and B growing independently, then C reusing A's exact physical pages after completed clearing while B stays correct. It includes a failed growth case and a deliberately broken proof.

## Run the available checks

With Git, repository access, and Rust installed through rustup:

```sh
git clone https://github.com/Pooshman/verified-kv-cache.git
cd verified-kv-cache
bash scripts/check-host.sh
```

This checks formatting, compilation, and Clippy for the current scaffold. It runs no GPU workload.

For the Linux Flux examples and NVIDIA capability probe, follow [setup](../docs/setup.md). A successful Flux run accepts the length example and rejects the deliberately invalid contract. A successful capability probe establishes driver access and reported VMM support.

## Evidence and limits

| Area | Current evidence |
|---|---|
| CPU development | Host checks pass for the scaffold. |
| Flux | Scalar length example accepted; deliberate violation rejected. |
| GPU | Capability discovery checked on Cortex's RTX 4060. |
| Manager and inference | Implementation, proof, lifecycle tests, and engine evaluation remain planned. |

Exact versions, dated observations, and limits are in [environment evidence](../docs/evidence/environment.md). See [verification scope](../docs/design/trust-boundary.md) for the guarantees we intend to investigate.

## Find your way around

- src contains the Rust package.
- examples contains runnable examples and probes.
- proofs contains small verification fixtures.
- scripts contains repeatable setup and checking commands.
- docs separates setup, design, research, development, and evidence.

## Development and research

Use [CONTRIBUTING](../CONTRIBUTING.md) for branches, review, checks, and recording results. Issues own active work; milestones group demonstrable outcomes.

This is a CSE 291Y research project inspired by vAttention. The [submitted proposal](../docs/research/proposal.pdf) and [sources](../docs/research/sources.md) describe its research context. No software license has been selected.
````

The diagram is part of the proposed README, rather than a future branding task. Check its rendered labels and narrow-screen behavior during migration. Do not add nonworking manager API examples to make the page appear more complete.

## Documentation responsibilities

| Reader question | Canonical owner |
|---|---|
| What is this, and where do I start? | Root README. |
| Which document answers my question? | docs/README, organized by reader task. |
| How do I run the available checks? | docs/setup, portable prerequisites and expected outcomes. |
| How does the lifecycle work, and why these types? | Design overview and contracts. |
| What is checked, trusted, tested, or still open? | Trust-boundary reference, linked to source and evidence. |
| What exactly did a machine run? | Dated environment/evaluation evidence. |
| What are we researching and delivering? | Research outline and original proposal. |
| How do we contribute and review? | CONTRIBUTING, with a concise agent-specific supplement in AGENTS. |
| How does Purush's Cortex route work? | Development host notes, separate from general onboarding. |
| Who is doing what now? | GitHub Issues and milestones, not another Markdown task list. |

Apply Diataxis's distinction between instructions, explanation, reference, and tutorials within these documents. It is a writing aid, not a requirement to create four empty documentation hierarchies. Generate eventual API reference from source rather than maintaining a second handwritten API inventory.

One topic should have one owner. Trust-boundary docs explain guarantees and assumptions; evidence records concrete runs; the README summarizes and links. Keep course proposals unchanged as provenance, not as a second live specification. The existing long planning research stays available as background rather than mandatory onboarding.

## Development and research machinery

Keep existing script entry points and use them from both local development and any eventual CI. One documented command should not secretly mean different checks locally and remotely.

The first check lanes should be distinct:

| Lane | What it does | Suitable initial execution |
|---|---|---|
| CPU | Format, compile, lint, and real CPU tests as they are added. | Local plus a small Linux CI job when its resource arrangement is verified. |
| Documentation | Check owned relative links and required navigation. | A small local check, then CI. Avoid a flaky full-internet crawler as a merge gate. |
| Flux fixtures | Accept positive cases and reject intended negative cases with correct diagnostics. | Existing pinned Linux route. Automate only after measuring clean setup time and cache needs. |
| Manager proof | Check actual annotated source and its explicit assumptions. | Add when that source exists. Never rename the fixture check to imply this result. |
| GPU | Real allocation/lifecycle tests and recorded environment. | Deliberate hardware runs initially; separate scarce GPU evidence from ordinary compilation. |

Proposed human review requires the problem, changed behavior, affected contracts/trust assumptions, actual commands and observed results, and remaining limits. Use a short PR template and a small number of issue templates for implementation tasks, bugs, or experiments. An experiment issue names its question, method, output, and decision checkpoint. Keep important results with the code commit and artifact link rather than burying them in chat.

CONTRIBUTING should own the shared workflow. AGENTS should point to it and add only coursework scope, proof-claim discipline, and relevant code constraints. Do not import LIFE OS-specific agent commands into a teammate's portable repository instructions. Editor settings should cover UTF-8, LF endings, final newline, and existing formatter conventions, without imposing an IDE.

For retained experiments, pair a small runnable case with full runs, preserve configuration and raw outputs, and provide an analysis command that produces the reported result. Create that structure with the first real experiment. Future paper figures should be traceable to scripts and pinned data. Keep large weights, build caches, and machine-specific data out of Git.

## Repository settings proposal

These targets are recommendations. No GitHub settings were changed during this research.

| Setting | Observed now | Proposed target and reason |
|---|---|---|
| Visibility/default branch | Private/main | Keep both. Public release is a later team/course decision. |
| About description | Course plus verification-oriented description | State that this is a research prototype investigating Rust, CUDA VMM, and Flux. |
| Topics | None | rust, cuda, kv-cache, formal-verification, refinement-types, llm-inference. |
| Homepage | Empty | Keep empty until there is a maintained page worth linking. |
| Wiki | Enabled | Disable after the docs index owns the manual. |
| Issues | Enabled | Keep as the work owner. |
| Projects | Enabled | Keep available as an optional view over issues; its access scope remains unresolved. |
| Discussions | Disabled | Keep disabled for this two-person stage. |
| Merge methods | All three | Squash only for a simple one-result-per-PR history. |
| Squash message | Commit-derived defaults | PR title and reviewed PR body so history explains the result. |
| Automatic branch deletion | Off | On for merged working branches. No history rewriting or deletion of active work. |
| Update-branch suggestion | Off | On to make synchronization easier. |
| Main branch rules | None | Once eligibility and review availability are confirmed, require a PR, one peer approval, conversation resolution, and block force pushes/deletion. See the final-change rules below. |
| Required checks | None | Add only checks that have successfully run on this repository; use stable names. Do not require a nonexistent GPU or proof job. |
| Auto-merge | Off | Keep off until real checks and review rules work, then it can implement those rules. |
| Workflow token permissions | Read; cannot approve PRs | Keep. Give an individual job extra rights only for a concrete need. |
| Allowed actions | All | Constrain to the actions actually needed and pin reviewed action commits when workflows are introduced. |
| Runner registration | No project runner configured | Keep deliberate local GPU runs. Do not register personal/server runners as an incidental formatting change. |
| Dependency maintenance | No configuration file | Keep pins deliberate initially. Evaluate grouped, limited update PRs once checks cover upgrades; no automatic merging or automatic Flux nightly drift. |
| Security/analysis metadata | API returned null | Treat availability as unknown. Inspect relevant dependency/secret-protection features separately before choosing settings; do not call a green generic scan a CUDA proof. |
| CODEOWNERS | Absent | Add only if agreed file ownership and review routing make it useful. One peer review already covers a two-person team. |
| License/citation | Unselected/no citation metadata | Agree authorship, provenance, and release/license choices before adding them. No fictitious publication or borrowed license decision. |
| Social preview | Not inspected | Optional original project diagram/title image at public release. It is not a functional prerequisite. |

The final-change review rules should dismiss approvals after changed code, require approval of the most recent reviewable push by someone other than its pusher, and apply to administrators without a standing broad bypass. With two people, agree on a review window before enforcement. Once the cheap required checks work, require the branch to be current with main before merge and rerun on that state. Use stable unique check names. No merge queue is needed initially. Treat a maintainer's exceptional change to these policies as a visible, explained event rather than silently bypassing them.

Private-repository rules depend on GitHub plan eligibility. The API did not reveal the plan, so do not promise enforcement or upgrade an account. GitHub-hosted private CI consumes an included allowance and can incur charges beyond it. The existing no-spending constraint remains. Verify entitlement and a no-overage arrangement before enabling hosted runs. The project can use its existing local checks meanwhile.

When creating required checks, avoid skipping the entire required workflow for documentation-only changes. GitHub documents that filtered/skipped workflows can leave required checks pending. A job should report an honest result for the intended scope. Do not make a skipped GPU test look like passed GPU evidence.

A social preview image is normally useful when the repository is public. GitHub recommends 1280 by 640 for best display, under 1 MB. That presentation task does not justify changing repository visibility.

## What belongs later

A hosted documentation site becomes useful when Markdown navigation and generated API docs no longer serve readers. A container becomes useful when a tested, unprivileged image actually makes setup reproducible; it is not automatically portable across GPU drivers. Keep those as implementation choices supported by a real need.

Before a public release, agree on licensing, contributor credits, a monitored security-reporting/contact route, and any needed code-of-conduct or support policy. Only promise maintenance the team can provide. Add software citation metadata when authorship and the cited artifact are settled. A paper citation waits for a real paper. Add release notes, immutable version tags, and archived reproducibility artifacts when there is a version worth releasing. Cargo's current version field is not a published release.

We should not add funding links, governance boards, automatic stale-issue closure, a broad compatibility claim, a package-publishing pipeline, or a release bot to fill out a professional-looking checklist.

## Migration that preserves the project

1. Rewrite the README and create the docs index against existing capabilities. Add the original architecture diagram and check its rendering.
2. Move the current design, type explanation, research outline, proposal, sources, planning background, setup host notes, DSMLP notes, and dated environment record into their stated owners. Consolidate team workflow into CONTRIBUTING.
3. Update scripts only if their input paths change. Keep pinned tool versions and the unchanged proposal hash. Check links in source documents and existing issue bodies. Use link-only compatibility notes where already-shared paths would otherwise break. Do not rewrite Git history.
4. Add the small contributor/editor/template changes. Run the same host, Flux, and GPU capability checks appropriate to touched behavior, and validate documentation links.
5. Prepare and validate CI separately against its cost and platform requirements. Run it successfully before making its names required or displaying badges.
6. Apply eligible settings and read them back. Test the chosen review/check requirements with a small real PR rather than assuming the settings page proves enforcement.
7. Recheck a new teammate's path from README to a real result and the reviewer path from research claim to source/proof/experiment.

This order keeps appearance, source organization, enforcement, and measured evidence consistent. It does not implement the research manager or silently change the selected scope. License, public release, manuscript tooling, and actual peer-review availability remain team decisions. The layout and small tooling choices can be resolved during the redesign implementation.

## Sources and confidence

Observed repo files and settings are measurements of current state. Reference findings are opened source facts. Their proposed application is inferred. Faster onboarding, fewer mistakes, and an ideal amount of automation are benefits to test, not measured results here.

The eight repository snapshots are:

- [vAttention](https://github.com/microsoft/vattention/tree/71a0e91aa46ff8fa985bcca3327efe0ab9929a39), README and [artifact guide](https://github.com/microsoft/vattention/blob/71a0e91aa46ff8fa985bcca3327efe0ab9929a39/scripts/artifact_asplos25/README.md).
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer/tree/e734816171909b755ed1a9a510b7178d23bdf692), README, [contributor guide](https://github.com/flashinfer-ai/flashinfer/blob/e734816171909b755ed1a9a510b7178d23bdf692/CONTRIBUTING.md), docs index, and rendered README inspection.
- [vLLM](https://github.com/vllm-project/vllm/tree/71a82756040a31849623e720e039a83857b4b562), README, contributor guide, and benchmark index.
- [Flux](https://github.com/flux-rs/flux/tree/1b04d5e6f8247766cfb0f9c6040c2944eb9c87c4), README, book index, developer guide, and CI file.
- [Verus](https://github.com/verus-lang/verus/tree/e3a3958d869a21b57f5659d1afa19bf546ffbde1), README, [contributor guide](https://github.com/verus-lang/verus/blob/e3a3958d869a21b57f5659d1afa19bf546ffbde1/CONTRIBUTING.md), and workflow documentation.
- [Asterinas](https://github.com/asterinas/asterinas/tree/ceb65e3f850096d30283137845ac01ad51dfcdaf), README, agent/component map, and hardware contribution guideline index.
- [Candle](https://github.com/huggingface/candle/tree/12bb5d1f6350f4ea9827d9086f213feec1f0af6a), README and separate CPU/CUDA workflows.
- [cudarc](https://github.com/chelsea0x3b/cudarc/tree/ec1cac71dab29498240704a9e4a264fbbec19495), README and compile/lint workflows. The former owner path redirected to this current repository.

All eight root inventories and full READMEs were read. Additional inspection was limited to the stated files, not full codebases or every documentation page. Their actual enforced branch settings and passing CI were not audited. The initial AI search was only a scout; none of its output is used as evidence without an opened source. A challenger request returned "AI Mode ask failed (stage unknown)." It was not retried. An independent reader critiqued the draft against the actual project files and source reports. The revision adds the concrete README diagram and first-lifecycle target, corrects the shell-file count, and specifies final-change review behavior. The reviewer did not independently reopen the reference repositories.

Primary guidance used for the target includes [Diataxis](https://www.diataxis.fr/start-here/), GitHub's [ruleset availability](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets/about-rulesets), [protected branch behavior](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches), [Actions permissions and hardening](https://docs.github.com/en/actions/security-for-github-actions/security-guides/security-hardening-for-github-actions), [private Actions billing](https://docs.github.com/en/billing/concepts/product-billing/github-actions), [required-check skipping](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/skip-workflow-runs), [branch deletion](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/configuring-pull-request-merges/managing-the-automatic-deletion-of-branches), [branch updates](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/configuring-pull-request-merges/managing-suggestions-to-update-pull-request-branches), [CODEOWNERS](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-code-owners), [licensing](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository), [Dependabot options](https://docs.github.com/en/code-security/reference/supply-chain-security/dependabot-options-reference), and [social previews](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/customizing-your-repositorys-social-media-preview). Only relevant sections were read.

No essential source remained blocked. Wrong guessed documentation paths were resolved to the correct owner pages. One connector rejected cudarc's numeric redirect URL; the canonical repository was resolved and read successfully. API plan/security fields were unavailable and remain unknown. The Anchor before you generate principle selected actual adjacent research artifacts; Build, buy, modify led us to adapt their mechanisms without importing their infrastructure.
