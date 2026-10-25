# Flux fixtures

These are executable learning and regression examples, not the manager proof.

- [lengths.rs](lengths.rs) connects concrete scalar fields to `valid <= prepared <= reserved` and checks numeric updates.
- [invalid_length.rs](invalid_length.rs) deliberately returns a value beyond its declared capacity.

Use the pinned Linux installation in [setup](../docs/setup.md#flux-on-linux-x86_64), then run `bash scripts/check-flux.sh` from the repository root. Success requires acceptance of the positive file and rejection of the negative file with both the refinement error and unproved-postcondition diagnostic. The script stores local outputs under ignored `.tools/proof-results`.

The examples establish no CUDA mapping, clearing, completion, or request-ownership guarantee. See [verification scope](../docs/design/trust-boundary.md).
