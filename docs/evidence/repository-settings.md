# Repository settings

GitHub owns the live settings. This document explains the chosen policy; [the redesign issue](https://github.com/Pooshman/verified-kv-cache/issues/10) records its application and checks.

## Collaboration

The repository stays private. Issues and Projects remain available; Issues and milestones are the working task views. The wiki and Discussions are disabled so design and task records have one home. No license or public-release decision was made.

Pull requests merge by squash, use the pull request title and body for the commit, and delete their source branch after merging. GitHub can suggest updating a branch. Automatic merging is disabled while checks run locally.

The [main review rule](https://github.com/Pooshman/verified-kv-cache/rules/25807328) requires one approving peer review, dismisses stale approvals after new commits, requires someone other than the latest pusher to approve, and requires review conversations to be resolved. It requires linear history and blocks force pushes and branch deletion, with no bypass actors. It is activated after the independently reviewed bootstrap redesign merges. Its enforcement test is recorded in the redesign issue. Each teammate reviews the other's future changes.

There are no required status-check names: no hosted job currently produces one. Local check evidence belongs in the pull request; a fabricated green status would provide no protection.

## Actions

No workflow or runner was added. Default workflow permissions are read-only, and workflows cannot approve pull requests. The allowed-actions policy permits GitHub-owned actions only, with full commit-SHA pinning required; other action sources need a deliberate policy change when a real workflow is introduced.

Hosted CI remains inactive. On October 24, 2026, the billing usage API returned HTTP 404 and reported that this operation needs the `user` scope. No account scope or billing setting was changed. There were zero registered repository runners. Available included minutes and a no-overage arrangement remain unverified. Use the local scripts in [setup](../setup.md) meanwhile.

Sources: GitHub repository, Actions permissions, runner, and ruleset API readbacks; [GitHub Actions permission API](https://docs.github.com/en/rest/actions/permissions); [GitHub rulesets API](https://docs.github.com/en/rest/repos/rules).
