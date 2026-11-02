#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$kv_repo_root"
if [ "$(uname -s)-$(uname -m)" != Linux-x86_64 ]; then
    echo 'This pinned installer targets Linux x86_64. Use Cortex for Flux; host Rust checks also work on macOS.' >&2
    exit 1
fi
command -v rustup >/dev/null
mkdir -p .tools/downloads .tools/toolchain/bin
flux_revision=1b04d5e6f8247766cfb0f9c6040c2944eb9c87c4
if [ ! -d .tools/flux-src/.git ]; then
    git clone https://github.com/flux-rs/flux.git .tools/flux-src
fi
if [ -n "$(git -C .tools/flux-src status --porcelain)" ]; then
    echo 'Flux source has local changes; preserve them before setup.' >&2
    exit 1
fi
git -C .tools/flux-src checkout --detach "$flux_revision"
curl --fail --location --retry 2 https://github.com/Z3Prover/z3/releases/download/z3-5.3.1/z3_solver-5.3.1.0-py3-none-manylinux_2_27_x86_64.whl -o .tools/downloads/z3.whl
printf '%s\n' '3e2e00bc80e776849d917daa194f33759ffa61d6528a859cfc4923ee3277a386  .tools/downloads/z3.whl' | sha256sum -c -
curl --fail --location --retry 2 https://github.com/ucsd-progsys/liquid-fixpoint/releases/download/nightly/fixpoint-x86_64-linux-gnu.tar.gz -o .tools/downloads/fixpoint.tar.gz
printf '%s\n' '7f23b085b848d42ce91618c722cf867ca16e2b570d5d2427138ed80a99d80f9a  .tools/downloads/fixpoint.tar.gz' | sha256sum -c -
python3 - <<'Z3PY'
from pathlib import Path
from zipfile import ZipFile
with ZipFile('.tools/downloads/z3.whl') as archive:
    members = [name for name in archive.namelist() if name.endswith('/bin/z3')]
    assert len(members) == 1, 'Expected one Z3 executable in the pinned wheel'
    target = Path('.tools/toolchain/bin/z3')
    target.write_bytes(archive.read(members[0]))
    target.chmod(0o755)
Z3PY
tar xzf .tools/downloads/fixpoint.tar.gz -C .tools/toolchain/bin
chmod +x .tools/toolchain/bin/fixpoint
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
export CARGO_PROFILE_DEV_DEBUG=0
cd .tools/flux-src
cargo xtask build-sysroot
cargo install --locked --debug --path crates/flux-bin --root "$kv_repo_root/.tools/toolchain"
printf 'Flux source: %s\n' "$(git rev-parse HEAD)"
flux --version
z3 --version
