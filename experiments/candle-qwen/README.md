# Candle Qwen2 Baseline

Reproducible CUDA baseline running stock [Candle 0.11.1 (`59f8e90`)](https://github.com/huggingface/candle/tree/59f8e903ca80a32ea7f8514b39748fc979e69e82) with [`Qwen/Qwen2.5-0.5B-Instruct`](model.json) in BF16 greedy decoding (`seed = 299792458`).

## Run on UCSD DSMLP

```sh
python3 scripts/dsmlp.py connect
python3 scripts/dsmlp.py start --cpu
python3 scripts/dsmlp.py sync
python3 scripts/dsmlp.py run -- python3 ~/verified-kv-cache/experiments/candle-qwen/baseline.py build
python3 scripts/dsmlp.py run -- python3 ~/verified-kv-cache/experiments/candle-qwen/baseline.py download
python3 scripts/dsmlp.py stop

python3 scripts/dsmlp.py start
python3 scripts/dsmlp.py run -- python3 ~/verified-kv-cache/experiments/candle-qwen/baseline.py run --output ~/verified-kv-cache/.tools/inference/run
python3 scripts/dsmlp.py stop
```

## Baseline Output

- [`results/2026-11-01/probe.txt`](results/2026-11-01/probe.txt) — CUDA VMM capability & `2 MiB` page granularity probe
- [`results/2026-11-01/result.json`](results/2026-11-01/result.json) — Build provenance, model SHA-256 pins, and greedy token counts (`26` tokens)
- [`results/2026-11-01/run-1.txt`](results/2026-11-01/run-1.txt), [`run-2.txt`](results/2026-11-01/run-2.txt) — Repeated deterministic generation outputs
