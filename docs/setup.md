# Run the available checks

The repository is private. Use your own GitHub access and clone. GitHub confirmed Abdulaziz's active Write access on October 24, 2026. Machine-specific instructions are below.

## Check Rust on a CPU machine

Install Git and Rust through rustup, then run:

```sh
git clone https://github.com/Pooshman/verified-kv-cache.git
cd verified-kv-cache
bash scripts/check-host.sh
```

The command exits successfully after rustfmt, Cargo check, and Clippy finish. It uses Rust 1.98.0 with rustfmt and Clippy from `rust-toolchain.toml`, and dependencies from `Cargo.lock`. It needs no GPU. The manager is not implemented, so this check confirms that the Rust tools can build the current package.

## Check documentation

Install Python 3.10 or later. From the clone, run:

```sh
python3 scripts/check-docs.py
```

Expect `PASS` and the number of Markdown files checked. This checks repository-relative links, heading anchors, referenced files, SVG syntax, and the original proposal hash. It does not check external websites or how a page looks. To exercise the checker's positive and negative fixtures, run `python3 scripts/check-docs.py --self-test`.

## Flux on Linux x86_64

With rustup, git, curl, unzip, tar, and a C/C++ build environment available, run `bash scripts/setup-flux.sh`. Then run `bash scripts/check-flux.sh`.

Flux is pinned to commit `1b04d5e6f8247766cfb0f9c6040c2944eb9c87c4` and its own `nightly-2026-10-22` toolchain. It builds in `.tools/flux-src`; its sysroot and commands remain project-local. `scripts/env.sh` selects those commands without changing your global default toolchain. Rustup may install the additional pinned compiler in its existing toolchain store.

Z3 5.3.1 and the Linux liquid-fixpoint binary are downloaded from upstream and checked against pinned SHA-256 digests. The fixpoint upstream URL is called `nightly` and can change; a changed asset fails the digest check. Do not remove that check to make setup continue. Update and reverify the pin deliberately if upstream retires the asset. The Z3 binary targets glibc 2.39; older Linux systems need a separately checked solver build. Cortex is the tested Linux target.

On a Mac, run the Rust checks locally and use Cortex for Flux. Native Mac Flux installation is not included in this pinned installer.

## Query an NVIDIA GPU

On Linux with an NVIDIA GPU and a working CUDA driver, run:

```sh
nvidia-smi
bash scripts/check-gpu.sh
```

The probe prints the device, driver API version, VMM support, and minimum allocation granularity. It uses dynamic driver loading and does not require a CUDA toolkit to compile this probe. It allocates no KV pages and runs no kernel. If `vmm_supported` is zero, this GPU does not report the virtual-memory support the manager needs. Use the page size reported by the current GPU, rather than copying another machine's value.

Record the actual device result in the [onboarding issue](https://github.com/Pooshman/verified-kv-cache/issues/7). Campus access is tracked in the [DSMLP issue](https://github.com/Pooshman/verified-kv-cache/issues/9).

## Interpret results

The Rust check builds the package. Flux checks the example's byte-count rules. The CUDA probe queries device capabilities. None of these checks allocates or reuses memory for a request. The observations below record the current results. [The design](design.md) explains the intended proof and its assumptions.

## Development machines

Purush uses Cortex at `/home/pooshman/src/verified-kv-cache`. From his Mac, run:

```sh
node ~/.life-os-client/current/tools/cortex-run/cortex-run.mjs 'cd /home/pooshman/src/verified-kv-cache && bash scripts/check-host.sh'
```

Replace the final script with `scripts/check-gpu.sh` or `scripts/check-flux.sh` for those checks. The ignored `.tools/cortex-env.sh` selects Cortex's existing Rust paths. It is specific to that machine.

Abdulaziz has repository Write access as `abdulaziz1928` and reports an RTX 5080 home server. Its OS, driver, and tools remain unverified. If it runs Linux, use your own clone and the host, GPU, and Flux commands above. Record OS, driver API version, VMM support, and page size in the onboarding issue. Use separate accounts, clones, and branches on shared hardware. Access to Abdulaziz's machine must be agreed with him.

The RTX 5080 is Blackwell, compute capability 12.0. Cortex's RTX 4060 is compute capability 8.9. The probe runs no kernels, so passing it does not establish that an engine binary will run on both GPUs. When adding kernels, use toolkit and compilation targets that support the actual devices. The `cuda12000` driver-binding feature is not an instruction to install CUDA 12.0 on the 5080. See [NVIDIA's GPU table](https://developer.nvidia.com/cuda/gpus) and [Blackwell compatibility guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html).

Follow the DSMLP issue for application details and allocation status. Each teammate needing campus access must submit their own request.

## Recorded results

Observed October 24, 2026. These checks establish tool operation, not a verified manager.

| Check | Result |
|---|---|
| `bash scripts/check-host.sh` on Mac and Cortex | rustfmt, Cargo check, and Clippy passed with Rust 1.98.0. |
| Cortex `bash scripts/check-flux.sh` | Five functions checked, zero trusted, zero ignored. The incorrect example was rejected with `E0999`, a refinement type error and unproved postcondition. |
| Cortex `bash scripts/check-gpu.sh` | RTX 4060 Laptop, driver API 13020, VMM supported, minimum page 2,097,152 bytes. No allocation or kernel ran. |

Flux reported `flux 1b04d5e6f8 (2026-10-23)` with nightly-2026-10-22 and Z3 5.3.1. The script requires the expected refinement diagnostic. Ordinary compiler errors do not count as expected rejection. The current script saves outputs under ignored `.tools/proof-results`.

Only `proofs/lengths.rs` and `proofs/invalid_length.rs` are executable Flux examples. Mapping addresses, allocation ownership, clearing, completion, failure recovery, and engine behavior remain unimplemented or unproved. [The design](design.md) contains the proposed types.

The doc checker checks local links and anchors, parses the SVG, and verifies the proposal's original SHA-256, `e04572ff25c49e8d73a735460cf433e362f3197b54063e8e59834a38befc06f3`.
