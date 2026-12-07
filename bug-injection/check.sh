#!/usr/bin/env bash
# Plants each bug in this folder on a copy of the source, one at a time, runs
# Flux on the copy, and compares the outcome with the folder the bug is in:
#   flux/        Flux rejects it
#   rust/        the Rust compiler rejects it, with the error its first line names
#   not-caught/  Flux accepts it
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
root="$(dirname "$here")"

# The copy is built in the target directory the repo already uses, so the
# dependencies are compiled once.
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$root/target}"

copy="$(mktemp -d)"
trap 'rm -rf "$copy"' EXIT
# Everything cargo reads to build the crate.
for entry in Cargo.toml Cargo.lock rust-toolchain.toml src examples; do
    if [[ -e "$root/$entry" ]]; then
        cp -r "$root/$entry" "$copy"
    fi
done
# A Windows checkout has CRLF line endings and the patches have LF.
find "$copy" -type f -exec sed -i 's/\r$//' {} +
cd "$copy"

# Prints what Flux and the Rust compiler say about the copy as it is now.
outcome() {
    local output
    if output="$(cargo flux 2>&1)"; then
        echo "accepted by Flux"
        return
    fi
    if grep -q '^error\[E0999\]' <<< "$output"; then
        echo "rejected by Flux"
        return
    fi
    local code
    code="$(grep -m1 -oE '^error\[E[0-9]{4}\]' <<< "$output" | grep -oE 'E[0-9]{4}' || true)"
    echo "rejected by Rust (${code:-no error code})"
}

unchanged="$(outcome)"
if [[ "$unchanged" != "accepted by Flux" ]]; then
    echo "the unchanged source is $unchanged, so no bug can be checked"
    exit 1
fi

total=0
unexpected=0
for patch in "$here"/flux/*.patch "$here"/rust/*.patch "$here"/not-caught/*.patch; do
    folder="$(basename "$(dirname "$patch")")"
    bug="$folder/$(basename "$patch" .patch)"
    total=$((total + 1))

    expected="accepted by Flux"
    if [[ "$folder" == flux ]]; then
        expected="rejected by Flux"
    fi
    if [[ "$folder" == rust ]]; then
        code="$(head -1 "$patch" | grep -oE 'E[0-9]{4}' || true)"
        expected="rejected by Rust (${code:-no error code named})"
    fi

    if ! git apply "$patch" 2> /dev/null; then
        echo "$bug: the patch no longer applies"
        unexpected=$((unexpected + 1))
        continue
    fi
    actual="$(outcome)"
    git apply -R "$patch"

    if [[ "$actual" == "$expected" ]]; then
        echo "$bug: $actual"
    else
        echo "$bug: expected \"$expected\", got \"$actual\""
        unexpected=$((unexpected + 1))
    fi
done

echo "$total bugs, $unexpected not as expected"
if [[ "$unexpected" -gt 0 ]]; then
    exit 1
fi
