# Repository settings

This page explains the repository settings. [The redesign issue](https://github.com/Pooshman/verified-kv-cache/issues/10) records their application and enforcement test. GitHub shows their current values.

## Collaboration

The repository stays private. Use Issues for tasks and milestones to group them. Projects is available but no board is configured. The wiki and Discussions are disabled. Keep design documents in the repository and task discussions in Issues. No license or public-release decision was made.

Pull requests merge by squash, use the pull request title and body for the commit, and delete their source branch after merging. GitHub can suggest updating a branch. Automatic merging is disabled while checks run locally.

The [main branch rule](https://github.com/Pooshman/verified-kv-cache/rules/25807328) requires pull requests and resolved review conversations. It does not require a GitHub approval or approval from someone other than the latest pusher. Changes can merge after their checks and source review without waiting for another GitHub account. The rule keeps linear history and blocks force pushes and branch deletion.

The original one-peer approval requirement blocked repository setup. It was removed on October 24, 2026, following Purush's correction. Teammate review is useful for collaboration, but it is not a mandatory merge gate.

No automated status checks are required because no hosted job currently runs. Record local check commands and results in each pull request.

## Actions

No workflow or runner was added. Default workflow permissions are read-only, and workflows cannot approve pull requests. The allowed-actions policy permits GitHub-owned actions only, with full commit-SHA pinning required; other action sources need a deliberate policy change when a real workflow is introduced.

Hosted CI remains inactive. On October 24, 2026, the billing usage API returned HTTP 404 and reported that this operation needs the `user` scope. No account scope or billing setting was changed. There were zero registered repository runners. Available included minutes and a no-overage arrangement remain unverified. Use the local scripts in [setup](../setup.md) meanwhile.

Sources: GitHub repository, Actions permissions, runner, and ruleset API readbacks; [GitHub Actions permission API](https://docs.github.com/en/rest/actions/permissions); [GitHub rulesets API](https://docs.github.com/en/rest/repos/rules).
