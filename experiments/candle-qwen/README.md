# Candle Qwen baseline

This runs the unchanged Candle 0.11.1 Qwen CUDA example at commit `59f8e903ca80a32ea7f8514b39748fc979e69e82`, using Qwen2.5-0.5B-Instruct. It establishes original-engine inference before a manager adapter exists. It checks repeated printed text, not token-ID equality or numerical equivalence to another engine.

## Reproduce on DSMLP

Use the fixed DSMLP image selected by `scripts/dsmlp.py`, Rust 1.98.0 installed through rustup, and the campus checkout at `~/verified-kv-cache`. From your controlling checkout:

```sh
python3 scripts/dsmlp.py connect
python3 scripts/dsmlp.py start --cpu
python3 scripts/dsmlp.py sync
python3 scripts/dsmlp.py run -- python3 /home/puram/verified-kv-cache/experiments/candle-qwen/baseline.py build
python3 scripts/dsmlp.py run -- python3 /home/puram/verified-kv-cache/experiments/candle-qwen/baseline.py download
python3 scripts/dsmlp.py stop
python3 scripts/dsmlp.py start
python3 scripts/dsmlp.py run -- python3 /home/puram/verified-kv-cache/experiments/candle-qwen/baseline.py run --output /home/puram/verified-kv-cache/.tools/inference/new-run
python3 scripts/dsmlp.py stop
```

These paths select Purush's campus account. For another account, replace `/home/puram` with its campus home. Choose a new output directory on each run. A failed run keeps its output for inspection. Stop the pod after failures too.

The build compiles for SM80 with four workers, using the retained Cargo.lock, cudarc 0.19.10 and cudaforge 0.1.2. Source, Cargo downloads and build products use pod `/tmp`; only the binary, build metadata and about 1 GB of model files persist under ignored `.tools/inference`. No third-party source or weights are committed. The build needs network access to public GitHub and crates.io; download needs public Hugging Face access. No model token is required.

The script verifies every model file against [model.json](model.json), supplies an explicit ChatML prompt, selects BF16 on CUDA, omits temperature for greedy sampling, disables repetition penalty, fixes seed 299792458, and caps generation at 128 tokens. It retains both complete stdout/stderr files, GPU/driver output, build hash, lock hash, model pins, command, project commit and repeated-text comparison in the output directory. Upstream timing is retained as raw output; this is not a controlled performance benchmark.

## Limits and next experiment

There is no memory-manager adapter, mapped-address proof, injected failure, or original-versus-modified comparison here. For this model, inferred K+V storage is 12,288 bytes/token across 24 layers in BF16. Each layer's K or V buffer uses 256 bytes/token. An independently paged buffer needs more than 8192 tokens to cross a 2 MiB physical page. This short smoke test does not test physical page growth. Forty-eight independently rounded buffers would already occupy 96 MiB.

The current image/toolchain and target are a DSMLP recipe. Abdulaziz's reported RTX 5080 needs its own driver/toolkit/kernel check. A Blackwell GPU run on DSMLP cannot establish his server's configuration. See NVIDIA's [Blackwell compatibility guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html).

Tool assistance selected and pinned this baseline, wrote the reproduction wrapper, ran setup/inference, and inspected integration sources. The original engine is unchanged. The teammates still own the manager implementation, proofs, adapter and interpretation, subject to the instructor's assistance policy.

## Recorded run, November 1, 2026

**Measured.** The pinned unchanged example built on a CPU-only DSMLP pod with CUDA 12.0.76 and Rust 1.98.0. The medium GPU request then supplied an RTX PRO 6000 Blackwell Max-Q **MIG 1g.24gb** device. Both fixed-prompt runs generated 26 tokens with identical printed prompt/completion text. The [result record](results/2026-11-01/result.json) names the executed recipe commit and binary/lock hashes; [first output](results/2026-11-01/run-1.txt) and [second output](results/2026-11-01/run-2.txt) retain upstream timing without a performance claim. Device capability results are in [the probe output](results/2026-11-01/probe.txt). The NVIDIA management query could not report parent-GPU memory; this allocation is a MIG slice, not the entire physical GPU.

This establishes this binary/model combination on that DSMLP Blackwell allocation. It does not prove RTX 5080 compatibility or manager correctness.

**Reproduced from the saved recipe.** A fresh CPU-only pod built successfully with the retained lock and `baseline.py build`. The rebuilt binary then passed both GPU runs on the same Blackwell MIG device class, again producing 26 tokens each with matching printed text. Its [separate result record](results/2026-11-01-reproduced/result.json) identifies recipe commit `ca2bfa7` and the new binary hash. This is a successful build-and-run reproduction, not a claim of byte-identical binaries or a performance comparison.
