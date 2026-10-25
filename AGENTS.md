# Project assistance

Read [README](README.md), [the development guide](CONTRIBUTING.md), and [the manager design and evaluation](docs/design.md) first. Follow the latest teammate instructions. Setup, probes, and requested examples are allowed. A design discussion does not authorize implementing the whole manager.

Keep code and proof claims separate. Name the files Rust compiled, the files Flux checked, the negative controls rejected, and the behavior run on an NVIDIA GPU. The [trust boundary](docs/design.md#what-still-needs-to-be-proved) owns the guarantee and assumption reference. A smoke test is not a verified manager.

Keep handles private. Preserve ownership through partial failure and distinguish prepared capacity from completed valid data. Uncertain GPU completion cannot justify reuse. The CUDA wrapper and mapped-prefix proof are unfinished work.

Use Issues for work and commits for change history. Pull requests and teammate approvals are optional. Agree on ownership together. Do not invent deadlines, authorship, licensing, or evidence. Change access or enable CI and runners only within explicit authorization and a verified resource arrangement. Do not spend money or share credentials.
