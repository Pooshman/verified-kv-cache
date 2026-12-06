# Benchmarks

GPU benchmarks comparing `verified-kv-cache` against Static 4K, vLLM-style PagedAttention (16-token blocks, unscrubbed and scrubbed), and Microsoft `vattention` (2 MiB CUDA VMM) on `Qwen/Qwen2.5-0.5B-Instruct` (BF16).

## Layout

- `rust-bridge/`: minimal `cdylib` C ABI wrapping `CacheManager<VmmContext>` from the root crate.
- `vmm_tensor_ext.cpp`: PyTorch C++ extension wrapping reserved VMM device pointers as zero-copy CUDA tensors.
- `qwen_kv_bench.py`: unified Triton online-softmax GQA benchmark covering:
  - end-to-end `Qwen2.5-0.5B-Instruct` decode at `B = 1, 8, 16` (500 generated tokens)
  - physical VRAM fragmentation sweep (`B = 8`, `seq = 32..2048`) and recycled-block leak check
  - 48-request mixed-length (`64..960` tokens) continuous-batching churn trace (`B = 8`)
- `plot.py`: regenerates the evaluation PDFs from the CSV/JSON files in `results/`.
- `results/`: measured RTX 4060 (AD107M, 8 GiB, driver `595.71.05`) outputs used in the paper.

## Measured Results (RTX 4060)

All numbers below come directly from `results/` on an NVIDIA RTX 4060 Laptop GPU (`AD107M`, 8,188 MiB VRAM, driver `595.71.05`, 2 MiB VMM page granularity).

### `Qwen2.5-0.5B-Instruct` Decode (500 generated tokens, unified Triton GQA)

| Backend | B=1 (tok/s) | B=8 (tok/s) | B=16 (tok/s) | Ctrl @ B=16 (ms) | Peak KV @ B=16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Static 4K | 113.5 | 880.8 | 1,163.8 | 0.00 | 768.0 MiB |
| Paged16 (unscrubbed) | 116.5 | 845.2 | 1,392.9 | 3.65 | 99.0 MiB |
| Paged16 (scrubbed) | 113.1 | 751.8 | 1,375.0 | 14.12 | 99.0 MiB |
| Microsoft `vattention` | 116.9 | 884.7 | 1,356.8 | 5.67 | 128.0 MiB |
| `verified-kv-cache` | **116.4** | **878.3** | **1,431.6** | **2.42** | **128.0 MiB** |

### 48-Request Continuous-Batching Churn (`B = 8`, 2,712 steps, `results/churn_b8.json`)

| Backend | Step p50 | Step p99 | Step max | Peak KV | Recycled Units Leaked |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paged16 (unscrubbed) | 1.00 ms | 2.36 ms | 23.98 ms | 51.6 MiB | **882 / 882** (165.4 MiB) |
| Paged16 (scrubbed) | 0.90 ms | 2.33 ms | 10.11 ms | 51.6 MiB | 0 / 882 |
| Microsoft `vattention` | 0.88 ms | 2.64 ms | 6.13 ms | 68.0 MiB | **54 / 68** (272.0 MiB) |
| `verified-kv-cache` | 1.16 ms | **1.82 ms** | **2.21 ms** | 58.0 MiB | **0 / 99** (198.0 MiB) |

### Key Microbenchmark & Memory Takeaways

- **TLB shootdowns & bandwidth (`results/tlb_scaling.csv`):** Hot-TLB `cuMemUnmap` stays flat at `8.6–9.0 µs` p50 from 1 to 2,048 active 2 MiB pages (4 GiB / 16 tenants). `cuMemSetAccess` (`33–36 µs`) dominates `prepare()` over 2 MiB scrubbing (`6.7–7.2 µs`). Beyond the 32 MiB L2, PTX stream reads sustain `249–250 GB/s` (98% of RTX 4060 GDDR6 peak).
- **Physical VRAM trade-off (`results/fragmentation.json`, `B = 8`):** 2 MiB page granularity costs `5.33×` at 32 tokens (`16` vs `3 MiB`), then reaches `1.00×` exact parity with Paged16 at `512–2,048` tokens (`48–192 MiB`, 16–32 MiB lower than `vattention`).
- **Recycled-block leak check (`results/fragmentation.json`):** Unscrubbed Paged16 leaks `100%` (`1,572,864 / 1,572,864 B`); `verified-kv-cache` leaks `0 B`.

## Running

1. Rust CUDA examples (from repo root):

```sh
cargo run --release --features cuda --example vmm_hazards
cargo run --release --features cuda --example tlb_scaling > benchmarks/results/tlb_scaling.csv
```

2. Build the Rust C-ABI bridge:

```sh
cargo build --release --manifest-path benchmarks/rust-bridge/Cargo.toml
```

3. Run the `Qwen2.5-0.5B-Instruct` Triton benchmark (requires PyTorch + CUDA, Triton, `transformers`, compiled `vmm_tensor_ext`, and Microsoft `vattention`):

```sh
python3 benchmarks/qwen_kv_bench.py --mode all --out-dir benchmarks/results
```

Note: compiling upstream `microsoft/vattention`'s `vattention.cu` under GCC C++20 `-O3` requires changing the non-owning `at::IntArrayRef shape;` temporary at `vattention.cu:148` to `std::vector<int64_t> shape;`.

4. Regenerate plots from saved results (CPU-only, requires `matplotlib`, `numpy`, `pandas`):

```sh
python3 benchmarks/plot.py --results-dir benchmarks/results --out-dir benchmarks/results
```
