#!/usr/bin/env bash
# Installs Flux with fixpoint and Z3. Flux is built at the revision that
# Cargo.toml pins for flux-rs, unless a cache already restored it.
set -euo pipefail

Z3_VERSION=5.3.1
bin="$HOME/.cargo/bin"

revision=$(grep -m1 'flux.git' Cargo.toml | grep -oE '[0-9a-f]{40}')

# Flux runs on its own nightly compiler, named in its rust-toolchain.toml.
git init --quiet /tmp/flux
cd /tmp/flux
git fetch --quiet --depth 1 https://github.com/flux-rs/flux.git "$revision"
git checkout --quiet FETCH_HEAD
rustup toolchain install

if [[ -x "$bin/cargo-flux" ]]; then
    echo "Flux was restored from the cache."
    exit 0
fi

curl -fsSL https://github.com/ucsd-progsys/liquid-fixpoint/releases/download/nightly/fixpoint-x86_64-linux-gnu.tar.gz \
    | tar -xz -C "$bin" fixpoint

wheel="z3_solver-$Z3_VERSION.0-py3-none-manylinux_2_27_x86_64.whl"
curl -fsSL -o "/tmp/$wheel" "https://github.com/Z3Prover/z3/releases/download/z3-$Z3_VERSION/$wheel"
unzip -q -j "/tmp/$wheel" "z3_solver-$Z3_VERSION.0.data/data/bin/z3" -d "$bin"
chmod +x "$bin/fixpoint" "$bin/z3"

cargo xtask install
