# Start development

The GitHub repository is private. Each teammate needs their own GitHub access and their own clone. A Write-access invitation was sent to `abdulaziz1928` on October 24, 2026 with Purush's explicit approval; acceptance is still pending. No shared login or SSH key was created.

## Mac or another CPU development machine

Install Rust through its official rustup owner if it is not already present. Clone this repository with your own GitHub sign-in. Run `bash scripts/check-host.sh` from the clone. `rust-toolchain.toml` selects Rust 1.98.0, rustfmt, and clippy. `Cargo.lock` pins package dependencies. This check needs no GPU.

The repository contains a source scaffold and a setup probe. There is no manager implementation to run yet.

## Cortex from Purush's Mac

The checkout is `/home/pooshman/src/verified-kv-cache`. The ignored `.tools/cortex-env.sh` points to Cortex's existing Rust installation. It contains tool paths, not credentials, and is specific to this host.

Run host checks through the existing Mac launcher:

```sh
node ~/.life-os-client/current/tools/cortex-run/cortex-run.mjs 'cd /home/pooshman/src/verified-kv-cache && source scripts/env.sh && bash scripts/check-host.sh'
```

Replace the final script with `scripts/check-gpu.sh` or `scripts/check-flux.sh` for the other checks. The GPU probe reports the device, VMM capability, and minimum page size. It allocates no KV pages and runs no attention kernel.

## Flux on Linux x86_64

With rustup, git, curl, unzip, tar, and a C/C++ build environment available, run `bash scripts/setup-flux.sh`. Then run `bash scripts/check-flux.sh`.

Flux is pinned to commit `1b04d5e6f8247766cfb0f9c6040c2944eb9c87c4` and its own `nightly-2026-10-22` toolchain. It builds in `.tools/flux-src`; its sysroot and commands remain project-local. `scripts/env.sh` selects those commands without changing your global default toolchain. Rustup may install the additional pinned compiler in its existing toolchain store.

Z3 5.3.1 and the Linux liquid-fixpoint binary are downloaded from upstream and checked against pinned SHA-256 digests. The fixpoint upstream URL is called `nightly` and can change; a changed asset fails the digest check. Do not remove that check to make setup continue. Update and reverify the pin deliberately if upstream retires the asset. The Z3 binary targets glibc 2.39; older Linux systems need a separately checked solver build. Cortex is the tested Linux target.

Mac development uses the host checks and Cortex Flux route initially. Native Mac Flux installation is not included in this pinned installer.

## Teammate GPU work

Purush reports that Abdulaziz has an RTX 5080 in a home server. Its operating system, driver, CUDA tools, and VMM capability have not been checked. The instructions below assume Linux; confirm that before installing anything.

After accepting the [repository invitation](https://github.com/Pooshman/verified-kv-cache/invitations), Abdulaziz should use his own GitHub sign-in and clone:

```sh
git clone https://github.com/Pooshman/verified-kv-cache.git
cd verified-kv-cache
bash scripts/check-host.sh
nvidia-smi
bash scripts/check-gpu.sh
```

Install Rust through rustup first if needed. Record the GPU probe's device, driver API version, VMM support, and queried granularity in the onboarding issue. Do not hardcode Cortex's page size. Then use the Linux Flux instructions above if the server meets their platform requirements. Keep setup diagnostics in the issue without credentials or unrelated logs.

The RTX 5080 is Blackwell, compute capability 12.0. Cortex's RTX 4060 is compute capability 8.9. The current probe queries the driver and runs no kernels, so it does not establish that a kernel build or an engine binary will work on both. When adding kernels, select a toolkit and native/PTX targets that support the actual GPUs. The `cuda12000` driver-binding feature in Cargo is not an instruction to install CUDA 12.0 on the 5080. See [NVIDIA's GPU table](https://developer.nvidia.com/cuda/gpus) and [Blackwell compatibility guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html).

Purush's [DSMLP request](dsmlp.md) was submitted October 24; no allocation has been confirmed. Each teammate needing access must submit their own form. Use separate accounts, clones, and branches on any shared server; agree on access before connecting to Abdulaziz's machine. Do not share Purush's Cortex login or personal stores.

## Troubleshooting boundaries

A successful host check does not establish GPU access. A successful driver probe does not establish correct mapping or clearing. A positive Flux example plus rejected negative control establishes checker operation for those files, not the full proof. See the verification page for the exact measured scope.
