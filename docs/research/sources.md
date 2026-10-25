# Sources

The submitted proposal is the project starting point: [Gradescope submission](https://www.gradescope.com/courses/1433758/assignments/8890649/submissions/438353110). The unchanged PDF is [proposal.pdf](proposal.pdf). Its SHA-256 is `e04572ff25c49e8d73a735460cf433e362f3197b54063e8e59834a38befc06f3`.

Primary technical sources:

- [vAttention](https://arxiv.org/abs/2405.04437), contiguous virtual KV storage with physical backing on demand.
- [Vosti](https://arxiv.org/html/2609.38981v1), deterministic inference and the closest verified KV-cache work discussed in the proposal.
- [CUDA VMM API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__VA.html), reservation, allocation, mapping, access, and unmapping contracts.
- [Pinned Flux source](https://github.com/flux-rs/flux/tree/1b04d5e6f8247766cfb0f9c6040c2944eb9c87c4), [installation guide](https://github.com/flux-rs/flux/blob/1b04d5e6f8247766cfb0f9c6040c2944eb9c87c4/book/src/guide/install.md), and its struct-invariant and strong-update regression examples.
- [GitHub team planning](https://docs.github.com/en/issues/tracking-your-work-with-issues/learning-about-issues/planning-and-tracking-work-for-your-team-or-project), Issues, milestones, and optional Projects.

The submitted proposal reports earlier GPU experiments. The setup probe reruns only capability discovery. Earlier benchmark numbers and novelty claims are not newly reproduced by this repository preparation.

Course deliverable details still needing a current staff source are the final deadline, report format, presentation length, and artifact expectations. The introductory course material describes groups of two or three and a substantial research or implementation project. Do not turn the old assistant's suggested schedule into a course requirement.

## Frozen proposal provenance

`docs/research/proposal.pdf` is the canonical submitted artifact. The identical `docs/proposal.pdf` is retained only to preserve shared GitHub PDF links. Both are frozen copies of the submission, not independently maintained documents. The documentation check rejects a change to either copy or a mismatch with the recorded SHA-256. Revise research in Markdown rather than editing the submitted PDF.
