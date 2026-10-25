# Development hosts

Host-specific routes and observations, October 24, 2026. For portable prerequisites, use [setup](../setup.md).

## Cortex from Purush's Mac

The checkout is `/home/pooshman/src/verified-kv-cache`. The ignored `.tools/cortex-env.sh` points to Cortex's existing Rust installation. It contains tool paths, not credentials, and is specific to this host.

Run host checks through the existing Mac launcher:

```sh
node ~/.life-os-client/current/tools/cortex-run/cortex-run.mjs 'cd /home/pooshman/src/verified-kv-cache && source scripts/env.sh && bash scripts/check-host.sh'
```

Replace the final script with `scripts/check-gpu.sh` or `scripts/check-flux.sh` for the other checks. The GPU probe reports the device, VMM capability, and minimum page size. It allocates no KV pages and runs no attention kernel.

## Teammate GPU work

Purush reports that Abdulaziz has an RTX 5080 in a home server. Its operating system, driver, CUDA tools, and VMM capability have not been checked. The instructions below assume Linux; confirm that before installing anything.

With [repository access](https://github.com/Pooshman/verified-kv-cache) active, Abdulaziz should use his own GitHub sign-in and clone:

```sh
git clone https://github.com/Pooshman/verified-kv-cache.git
cd verified-kv-cache
bash scripts/check-host.sh
nvidia-smi
bash scripts/check-gpu.sh
```

Install Rust through rustup first if needed. Record the GPU probe's device, driver API version, VMM support, and queried granularity in the onboarding issue. Do not hardcode Cortex's page size. Then use the [Linux Flux instructions](../setup.md#flux-on-linux-x86_64) if the server meets their platform requirements. Keep setup diagnostics in the issue without credentials or unrelated logs.

The RTX 5080 is Blackwell, compute capability 12.0. Cortex's RTX 4060 is compute capability 8.9. The current probe queries the driver and runs no kernels, so it does not establish that a kernel build or an engine binary will work on both. When adding kernels, select a toolkit and native/PTX targets that support the actual GPUs. The `cuda12000` driver-binding feature in Cargo is not an instruction to install CUDA 12.0 on the 5080. See [NVIDIA's GPU table](https://developer.nvidia.com/cuda/gpus) and [Blackwell compatibility guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html).

Purush's [DSMLP request](dsmlp.md) was submitted October 24; no allocation has been confirmed. Each teammate needing access must submit their own form. Use separate accounts, clones, and branches on any shared server; agree on access before connecting to Abdulaziz's machine. Do not share Purush's Cortex login or personal stores.

