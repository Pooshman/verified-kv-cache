#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$kv_repo_root"
cargo run --locked --features cuda --example driver_probe
