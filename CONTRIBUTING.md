# Development guide

Choose the checks your machine supports. The Rust package and documentation checks need no GPU.

| Check | Requirements | Command |
|---|---|---|
| Rust | Git, rustup | `bash scripts/check-host.sh` |
| Documentation | Python 3.10 or later | `python3 scripts/check-docs.py` |
| Flux | Linux x86_64, rustup, C/C++ build tools, curl, unzip, tar | `bash scripts/check-flux.sh` after installation below |
| NVIDIA capability | Linux, NVIDIA GPU and driver | `bash scripts/check-gpu.sh` |

## Clone and check

Use your own GitHub access to this private repository:

```sh
git clone https://github.com/Pooshman/verified-kv-cache.git
cd verified-kv-cache
bash scripts/check-host.sh
python3 scripts/check-docs.py
```

The Rust check runs rustfmt, Cargo check, and Clippy using `rust-toolchain.toml` and `Cargo.lock`. The documentation check prints `PASS` after checking local links, heading anchors, SVG syntax, and the original proposal's hash. It does not crawl external websites. Run `python3 scripts/check-docs.py --self-test` when changing that checker.

## Flux on Linux x86_64

Install and run the pinned tools from the repository root:

```sh
bash scripts/setup-flux.sh
bash scripts/check-flux.sh
```

Flux must accept [the passing test](tests/flux/pass/lengths.rs) and reject [the failing test](tests/flux/fail/invalid_length.rs) with the expected refinement error. The script returns success only after both results. An ordinary compiler error or missing tool does not count as expected rejection. Outputs stay under ignored `.tools/proof-results`.

The downloaded Z3 binary requires glibc 2.39 or later. Older Linux systems need a separately checked solver build. On macOS, use the host checks locally and run Flux on Cortex.

<details>
<summary>Toolchain versions and installation details</summary>

The Rust package uses Rust 1.98.0. Flux is pinned to commit `1b04d5e6f8247766cfb0f9c6040c2944eb9c87c4` and uses nightly-2026-10-22. Flux builds under `.tools/flux-src`; `scripts/env.sh` selects its project-local commands and sysroot without changing your default toolchain. Rustup may add the pinned compiler to its existing toolchain store.

Z3 5.3.1 and liquid-fixpoint downloads have pinned SHA-256 checks in `scripts/setup-flux.sh`. The fixpoint asset URL is named `nightly` and can change. A changed download must fail its hash check. Update and reverify the pin deliberately if upstream replaces it. Native macOS Flux installation is not included in this installer.

</details>

## NVIDIA capability probe

On a Linux machine with a working NVIDIA driver:

```sh
nvidia-smi
bash scripts/check-gpu.sh
```

The probe prints `device`, `driver_api`, `vmm_supported`, and `minimum_page_bytes`. It queries the driver, allocates no pages, and runs no kernels. Compiling this probe needs no CUDA toolkit. A zero `vmm_supported` means the GPU does not report the virtual-memory capability the manager needs. Use the page size reported by each device.

<details>
<summary>RTX 4060 and RTX 5080 compatibility</summary>

Cortex's RTX 4060 has compute capability 8.9. Abdulaziz's reported RTX 5080 is Blackwell, compute capability 12.0. Passing the driver probe does not establish that an engine or kernel binary runs on both GPUs. When adding kernels, use toolkit and compilation targets that support the actual devices. The Cargo `cuda12000` driver-binding feature is not an instruction to install CUDA 12.0 on the 5080.

References: [NVIDIA GPU table](https://developer.nvidia.com/cuda/gpus), [Blackwell compatibility guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html).

</details>

## Development machines

| Machine | State | Follow-up |
|---|---|---|
| Cortex, RTX 4060 Laptop | Host, Flux, and capability checks have passed. | Commands below. |
| Abdulaziz's RTX 5080 server | GPU is reported; OS, driver, and tools are unverified. GitHub Write access is active as `abdulaziz1928`. | [Onboarding issue](https://github.com/Pooshman/verified-kv-cache/issues/7). |
| DSMLP | Application submitted; allocation pending. | [Access issue](https://github.com/Pooshman/verified-kv-cache/issues/9). |

Use separate accounts and clones on shared hardware. Agree on access to Abdulaziz's server with him. DSMLP application details stay in its issue; each teammate needing access submits their own request.

<details>
<summary>Run Cortex checks from Purush's Mac</summary>

```sh
node ~/.life-os-client/current/tools/cortex-run/cortex-run.mjs 'cd /home/pooshman/src/verified-kv-cache && bash scripts/check-host.sh'
```

Replace the final script with `scripts/check-flux.sh` or `scripts/check-gpu.sh`. The ignored `.tools/cortex-env.sh` selects Cortex's existing Rust paths and is specific to that machine.

</details>

## Recorded results

Observed October 24, 2026. These are tool and example checks, not a verified manager.

| Check | Result |
|---|---|
| Rust, Mac and Cortex | Formatting, Cargo check, and Clippy passed with Rust 1.98.0. |
| Flux, Cortex | Five functions checked, zero trusted, zero ignored. The incorrect example produced `E0999`, a refinement error and unproved postcondition. Flux reported `1b04d5e6f8 (2026-10-23)`. |
| NVIDIA probe, Cortex | RTX 4060 Laptop, driver API 13020, VMM supported, minimum page 2,097,152 bytes. No allocation or kernel ran. |

The original proposal's SHA-256 is `e04572ff25c49e8d73a735460cf433e362f3197b54063e8e59834a38befc06f3`. The documentation checker enforces it. The [design](docs/design.md) distinguishes proposed guarantees from the example checks above.

## Change and coordinate work

Both teammates can push normal commits directly to `main`. Pull requests and teammate approvals are optional. Force pushes and deletion of `main` are blocked.

Use [Issues](https://github.com/Pooshman/verified-kv-cache/issues) for assignments and progress. Agree on one owner and a concrete result for each task, then coordinate changes to shared types and contracts. Update its issue when starting, blocked, or handing it over. Close it when the result is on `main` and checked. Roles remain unassigned.

Pull the latest commits before starting. Make a focused change, run the relevant checks, commit with a message explaining it, and push. Record exact commands and observed results in the commit or issue. Run the host and documentation checks for ordinary changes, Flux for its test cases or scripts, and the NVIDIA probe for changes to that example. Hosted CI is inactive; no workflow or runner is configured.

Treat five hours per person per week as a provisional planning budget, with five to ten depending on deadlines. Confirm Abdulaziz's own capacity. Setup, meetings, checks, experiments, and writing count within it. Choose the next bounded task and a time to compare results. The staff deadline is not confirmed.

## Where changes belong

| Path | Responsibility |
|---|---|
| `src/` | Manager implementation when it exists. Keep one Rust package until a real dependency boundary needs another. |
| `examples/driver_probe.rs` | Standalone CUDA capability query. |
| `tests/flux/pass/` | Cases Flux must accept. These are byte-count examples until they exercise the manager. |
| `tests/flux/fail/` | Deliberately incorrect cases that must produce the expected refinement diagnostic. |
| `scripts/` | Repeatable setup and check commands, including the pass/fail driver. |
| `docs/design.md` | Proposed memory model, contracts, implementation sequence, proof limits, and evaluation. |
| `docs/proposal.pdf` | Frozen original submission. Do not edit it. |

Keep current assignments, campus applications, and temporary progress in their existing issues. Add benchmark and reproduction instructions beside runnable experiments when those experiments exist. Do not add empty subsystem directories or copy setup into additional guides. Update owned links when moving files.

For retained experiments, save the question, commit, commands, inputs, configuration, versions, GPU, seed where relevant, raw output, analysis, and limits. Keep model weights, caches, large data, and machine-specific files out of Git. Run benchmarks one at a time on a shared GPU. Keep build, proof, and GPU claims separate. Record material tool assistance and follow the instructor's rules. Both teammates need to understand the submitted work.
