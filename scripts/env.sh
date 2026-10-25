#!/usr/bin/env bash
kv_repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [ -f "$kv_repo_root/.tools/cortex-env.sh" ]; then
    source "$kv_repo_root/.tools/cortex-env.sh"
fi
export PATH="$kv_repo_root/.tools/toolchain/bin:${CARGO_HOME:-$HOME/.cargo}/bin:$PATH"
export FLUX_SYSROOT="$kv_repo_root/.tools/flux-src/sysroot"
