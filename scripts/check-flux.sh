#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$kv_repo_root"
mkdir -p .tools/proof-results
flux --crate-type=lib tests/flux/pass/lengths.rs --out-dir .tools/proof-results
set +e
flux --crate-type=lib tests/flux/fail/invalid_length.rs --out-dir .tools/proof-results > .tools/proof-results/negative.txt 2>&1
status=$?
set -e
if [ "$status" -eq 0 ]; then
    echo 'The deliberately invalid length contract was accepted.' >&2
    exit 1
fi
if ! grep -Fq 'error[E0999]: refinement type error' .tools/proof-results/negative.txt || ! grep -Fq 'a postcondition cannot be proved' .tools/proof-results/negative.txt; then
    echo 'The invalid example failed before a Flux refinement diagnostic.' >&2
    cat .tools/proof-results/negative.txt >&2
    exit 1
fi
printf '%s\n' 'PASS: length example accepted; deliberately invalid contract rejected by Flux.'
