# Project roadmap

Use this checklist for project milestones. Use GitHub Issues to assign, discuss, and close individual tasks. Tick a milestone here when its result is checked and the evidence is linked from the relevant issue or experiment.

- [x] **Establish a reference run.** Reproduce the pinned Candle and Qwen run on an NVIDIA GPU and save the setup and outputs. [Baseline experiment](../experiments/candle-qwen/README.md)
- [ ] **Allocate, grow, and reuse GPU memory.** Show that A can grow without moving its starting address, C receives an exact page from A after it is cleared, and B’s data stays intact. Show that failed growth keeps unfinished memory out of use and that Flux rejects a wrong mapping address. [Live milestone and task status](https://github.com/Pooshman/verified-kv-cache/milestone/1)
- [ ] **Connect the manager to inference.** Document Candle’s cache interface and completion rules, then run a pinned prompt through the original and adapted paths. Show that the adapted path uses the manager for growth and retirement. [Baseline and adapter boundary](https://github.com/Pooshman/verified-kv-cache/issues/6) · [Engine integration findings](design.md#engine-integration-findings)
- [ ] **Evaluate and submit.** Record correctness results, compare memory use and runtime against the original engine under the same conditions, and explain which guarantees were checked and which assumptions remain. Confirm the submission requirements with staff. [Evaluation plan](design.md#evaluation-and-submission) · [Delivery requirements](https://github.com/Pooshman/verified-kv-cache/issues/8)

## Order of work for the GPU milestone

1. Agree on how one request gets a usable page and who keeps ownership if setup fails. [Shared contracts](https://github.com/Pooshman/verified-kv-cache/issues/1)
2. Use that contract to try a real one-page mapping and readback, and to check the address rule in Flux. Compare results before joining the two pieces. [CUDA wrapper](https://github.com/Pooshman/verified-kv-cache/issues/2) · [Flux mapping](https://github.com/Pooshman/verified-kv-cache/issues/3)
3. Run the A, B, and C test on the combined manager. [GPU reuse test](https://github.com/Pooshman/verified-kv-cache/issues/4)
4. Force growth and completion failures and check that affected pages retain an owner and stay out of the reuse pool. [Failure tests](https://github.com/Pooshman/verified-kv-cache/issues/5)
