# Run the available checks

The repository is private. Use your own GitHub access and clone. GitHub confirmed Abdulaziz's active Write access on October 24, 2026. For machine-specific instructions, see [development machines](development/hosts.md).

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

Expect `PASS` and the number of Markdown files checked. This checks repository-relative links, heading anchors, referenced files, SVG syntax, and the frozen proposal hashes. It does not check external websites or how a page looks. To exercise the checker's positive and negative fixtures, run `python3 scripts/check-docs.py --self-test`.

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

For the unverified RTX 5080 host and pending campus allocation, see [host notes](development/hosts.md) and [DSMLP request](development/dsmlp.md).

## Interpret results

The Rust check builds the package. Flux checks the example's byte-count rules. The CUDA probe queries device capabilities. None of these checks allocates or reuses memory for a request. See [recorded results](evidence/environment.md) and [what the proof can cover](design/trust-boundary.md).
