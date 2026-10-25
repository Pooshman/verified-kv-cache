# Documentation

If you are new to the project, read [the README](../README.md), then [how a request gets, grows, and releases memory](design/overview.md). The manager is still a proposed design.

## Understand what we are building

- [Memory operations](design/overview.md) explains the first GPU test and what happens when an operation fails.
- [Rust types and Flux contracts](design/contracts.md) explains the proposed types and the existing byte-count example.
- [What the proof can cover](design/trust-boundary.md) separates the rules we want to verify from assumptions about CUDA and GPU code.
- [Full project plan](research/outline.md) lists the implementation, experiments, and report work.

## Set up and work together

- [Setup](setup.md) gives prerequisites, commands, and expected check results.
- [Working together](../CONTRIBUTING.md) explains task ownership, branches, and review.
- [Development machines](development/hosts.md) covers Cortex and the proposed RTX 5080 setup.
- [DSMLP request](development/dsmlp.md) records the campus access application.
- [Repository settings](evidence/repository-settings.md) explains merge and review rules and why hosted CI is inactive.
- [Recorded check results](evidence/environment.md) lists what has actually run.

## Read the background

- [Submitted proposal](research/proposal.pdf) is the unchanged course submission.
- [Sources](research/sources.md) links technical references.
- [Planning research](research/planning-method.md) records the earlier discussion of team workflow.
- [Repository design research](research/repository-design.md) records the earlier comparison of repository layouts.

Use GitHub Issues for current assignments and progress. The research notes preserve earlier reasoning and proposals, so they may describe choices that have since been made.
