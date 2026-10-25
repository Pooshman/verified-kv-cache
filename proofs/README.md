# Flux examples

These two programs check byte-count rules. They are small examples for learning Flux and checking the setup, not a proof of the manager.

- [lengths.rs](lengths.rs) defines `valid`, `prepared`, and `reserved` fields and checks that updates preserve `valid <= prepared <= reserved`.
- [invalid_length.rs](invalid_length.rs) promises a value within capacity, then deliberately returns a larger value.

Follow the [Linux Flux setup](../docs/setup.md#flux-on-linux-x86_64), then run `bash scripts/check-flux.sh` from the repository root. The command succeeds only if Flux accepts the first file and rejects the second with the expected refinement error and unproved-postcondition diagnostic. It saves local outputs under ignored `.tools/proof-results`.

Neither program allocates GPU memory or checks CUDA mappings, clearing, or completed GPU work. [The proof-scope guide](../docs/design/trust-boundary.md) explains the intended manager proof.
