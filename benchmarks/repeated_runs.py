#!/usr/bin/env python3
"""
Repeated decode and churn measurements on top of qwen_kv_bench.py.

qwen_kv_bench.py measures each backend once, all in one process and in a fixed order.
This script measures each backend in its own process, in random order, several times,
so the spread between runs of one backend can be compared with the gap between backends.

It adds two configurations to the five in qwen_kv_bench.py:
  - verified_full: verified-kv-cache with commit called and the view read again after
    every decode step, which is how the cache API is meant to be used
  - static_same_kernel: a plain preallocated buffer per request, driven by the same
    pointer-table kernel as verified-kv-cache, so its tokens must equal ours exactly

Modes:
  - run: all measurements, saved to repeated_decode.json and repeated_churn.json
  - summary: medians, spread, and token checks from those two files
  - one: a single decode measurement (started by run)
"""

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

import torch

import qwen_kv_bench as qb

GEN_STEPS = 500
WARMUP_STEPS = 10
MAX_CTX = 4096
MIB = 1024 * 1024
TIMED_BACKENDS = [
    "static_4k",
    "paged16_unscrubbed",
    "paged16_scrubbed",
    "ms_vattention",
    "verified_kv_cache",
    "verified_full",
]
CONTROL_BACKEND = "static_same_kernel"
DECODE_FILE = "repeated_decode.json"
CHURN_FILE = "repeated_churn.json"
RESULT_PREFIX = "RESULT "
QWEN_BENCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen_kv_bench.py")


class CommittingRustCache(qb.TritonVerifiedRustCache):
    """verified-kv-cache with commit and a fresh view after every decode step."""

    def __init__(self, mgr, batch_size: int, num_layers: int, num_kv_heads: int, max_ctx: int, head_dim: int):
        super().__init__(mgr, batch_size, num_layers, num_kv_heads, max_ctx, head_dim)
        self.view_ptrs = self.base_ptrs_t.tolist()

    def end_step(self) -> None:
        # Wait for the step's GPU work first, so the timer covers the two calls only.
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        committed = self.seq_len * self.bytes_per_token
        for i, h in enumerate(self.handles):
            assert int(self.mgr.lib.kv_commit(self.mgr.ptr, h, committed)) == 0
            assert self.mgr.view_ptr(h) == self.view_ptrs[i]
        self.ctrl_ms += (time.perf_counter() - t0) * 1000.0


class CommitEveryStep:
    """Calls the model, then lets the cache commit the step it just wrote."""

    def __init__(self, model):
        self.model = model

    def __call__(self, **kwargs):
        out = self.model(**kwargs)
        kwargs["past_key_values"].end_step()
        return out


class PlainBufferCache(qb.TritonVerifiedRustCache):
    """One preallocated buffer per request, with the layout and kernel of verified-kv-cache."""

    def __init__(self, batch_size: int, num_layers: int, num_kv_heads: int, max_ctx: int, head_dim: int):
        qb.Cache.__init__(self, layers=[])
        self.mgr = None
        self._bsz = batch_size
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.max_ctx = max_ctx
        self.bytes_per_token = 2 * num_layers * num_kv_heads * head_dim * 2

        self.handles: list[int] = []
        self.bufs: list[torch.Tensor] = []
        raw_ptrs: list[int] = []
        for _ in range(batch_size):
            t = torch.zeros((max_ctx, 2, num_layers, num_kv_heads, head_dim), dtype=torch.bfloat16, device="cuda")
            self.bufs.append(t)
            raw_ptrs.append(t.data_ptr())

        self.base_ptrs_t = torch.tensor(raw_ptrs, dtype=torch.int64, device="cuda")
        self.pos_t = torch.zeros((batch_size,), dtype=torch.int32, device="cuda")
        self.seqlens_t = torch.zeros((batch_size,), dtype=torch.int32, device="cuda")
        self.seq_len = 0
        self.fast_decode = False
        self.ctrl_ms = 0.0

        self.stride_layer = num_kv_heads * head_dim
        self.stride_kv = num_layers * self.stride_layer
        self.stride_tok = 2 * self.stride_kv

    def ensure_prepared(self, target_seq: int) -> None:
        return


def measure_one(backend: str, batch_size: int) -> dict[str, Any]:
    """One timed 500-token decode of one backend, set up the way run_exp1_batch does it."""
    torch.backends.cuda.matmul.allow_tf32 = True
    tokenizer = qb.AutoTokenizer.from_pretrained(qb.MODEL_ID)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = qb.AutoModelForCausalLM.from_pretrained(qb.MODEL_ID, dtype=torch.bfloat16, attn_implementation="triton_kv").to("cuda").eval()
    cfg = model.config
    num_layers, num_kv_heads = cfg.num_hidden_layers, cfg.num_key_value_heads
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)

    enc = tokenizer(qb.PROMPTS_16[:batch_size], return_tensors="pt", padding=True).to("cuda")
    input_ids = enc["input_ids"]
    prompt_len = int(input_ids.shape[1])
    total_seq = prompt_len + GEN_STEPS

    # Every backend first compiles its kernels on a throwaway cache, then gets a fresh one for the timed run.
    runner = model
    mgr = None
    peak_kv_mib = 0.0
    if backend == "static_4k":
        qb.run_decode(model, input_ids, qb.TritonStaticCache(num_layers, batch_size, num_kv_heads, MAX_CTX, head_dim), WARMUP_STEPS)
        torch.cuda.empty_cache()
        cache = qb.TritonStaticCache(num_layers, batch_size, num_kv_heads, MAX_CTX, head_dim)
    elif backend == "paged16_unscrubbed" or backend == "paged16_scrubbed":
        scrub = backend == "paged16_scrubbed"
        need_blks = batch_size * ((total_seq + qb.BLOCK_TOKENS - 1) // qb.BLOCK_TOKENS) + 16
        qb.run_decode(model, input_ids, qb.TritonPagedAttentionCache(num_layers, batch_size, num_kv_heads, MAX_CTX, head_dim, need_blks, scrub_on_alloc=scrub), WARMUP_STEPS)
        torch.cuda.empty_cache()
        cache = qb.TritonPagedAttentionCache(num_layers, batch_size, num_kv_heads, MAX_CTX, head_dim, need_blks, scrub_on_alloc=scrub)
    elif backend == "ms_vattention":
        import vattention

        # vAttention uses the contiguous kernels, so a static buffer compiles them.
        qb.run_decode(model, input_ids, qb.TritonStaticCache(num_layers, batch_size, num_kv_heads, MAX_CTX, head_dim), WARMUP_STEPS)
        torch.cuda.empty_cache()
        vattention.set_verbose(False)
        tensors = vattention.init_kvcache(num_layers, num_kv_heads, head_dim, batch_size, MAX_CTX, 0, torch.bfloat16, qb.PAGE_BYTES, True)
        need_vatt_blks = math.ceil(total_seq / 341)
        min_unit = 2 * num_layers * qb.PAGE_BYTES
        pool_raw = batch_size * need_vatt_blks * 2 * qb.PAGE_BYTES
        pool_bytes = ((pool_raw + min_unit - 1) // min_unit) * min_unit
        vattention.reserve_physical_pages(pool_bytes)
        req_ids = [vattention.alloc_new_batch_idx(1) for _ in range(batch_size)]
        cache = qb.TritonVAttentionCache(vattention, tensors[0], tensors[1], req_ids, batch_size, num_layers, num_kv_heads, MAX_CTX, head_dim)
        peak_kv_mib = pool_raw / MIB
    elif backend == "verified_kv_cache" or backend == "verified_full":
        mgr = qb.RustKvManager(qb.load_rust_bridge(), 0)
        need_pages = math.ceil((total_seq * 12288) / qb.PAGE_BYTES)
        wh = mgr.create_request(batch_size * need_pages * qb.PAGE_BYTES)
        mgr.prepare(wh, batch_size * need_pages * qb.PAGE_BYTES)
        mgr.release_request(wh)
        if backend == "verified_full":
            runner = CommitEveryStep(model)
            warm = CommittingRustCache(mgr, batch_size, num_layers, num_kv_heads, MAX_CTX, head_dim)
        else:
            warm = qb.TritonVerifiedRustCache(mgr, batch_size, num_layers, num_kv_heads, MAX_CTX, head_dim)
        qb.run_decode(runner, input_ids, warm, WARMUP_STEPS)
        warm.release_all()
        if backend == "verified_full":
            cache = CommittingRustCache(mgr, batch_size, num_layers, num_kv_heads, MAX_CTX, head_dim)
        else:
            cache = qb.TritonVerifiedRustCache(mgr, batch_size, num_layers, num_kv_heads, MAX_CTX, head_dim)
    elif backend == CONTROL_BACKEND:
        qb.run_decode(model, input_ids, PlainBufferCache(batch_size, num_layers, num_kv_heads, MAX_CTX, head_dim), WARMUP_STEPS)
        torch.cuda.empty_cache()
        cache = PlainBufferCache(batch_size, num_layers, num_kv_heads, MAX_CTX, head_dim)
    else:
        raise SystemExit(f"unknown backend {backend}")

    toks, ms, tot = qb.run_decode(runner, input_ids, cache, GEN_STEPS)

    if backend == "static_4k" or backend == "paged16_unscrubbed" or backend == "paged16_scrubbed":
        peak_kv_mib = cache.peak_kv_mib()
    if mgr is not None:
        peak_kv_mib = mgr.prepared_bytes() / MIB
        cache.release_all()
        mgr.close()

    return {
        "backend": backend,
        "batch_size": batch_size,
        "total_s": round(tot, 3),
        "tok_per_s": round((batch_size * GEN_STEPS) / tot, 1),
        "step_p50_ms": round(qb.pct(ms, 50), 3),
        "step_p99_ms": round(qb.pct(ms, 99), 3),
        "peak_kv_mib": round(peak_kv_mib, 2),
        "ctrl_ms": round(cache.ctrl_ms, 3),
        "tokens_sha256": hashlib.sha256(toks.contiguous().numpy().tobytes()).hexdigest(),
    }


def load_runs(path: str) -> list[dict[str, Any]]:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return json.load(f)


def save_runs(path: str, runs: list[dict[str, Any]]) -> None:
    with open(path, "w") as f:
        json.dump(runs, f, indent=2)


def run_all(out_dir: str, repeats: int, batches: list[int], churn_runs: int) -> None:
    """Runs what is still missing from the two result files, so an interrupted run can be continued."""
    decode_path = os.path.join(out_dir, DECODE_FILE)
    runs = load_runs(decode_path)

    # The control's tokens do not vary, so one run per batch size is enough.
    plan = [(CONTROL_BACKEND, b, 0) for b in batches]
    rng = random.Random(0)
    for repeat in range(repeats):
        block = [(backend, b, repeat) for backend in TIMED_BACKENDS for b in batches]
        rng.shuffle(block)
        plan += block

    for n, (backend, batch_size, repeat) in enumerate(plan):
        done = False
        for r in runs:
            if r["backend"] == backend and r["batch_size"] == batch_size and r["repeat"] == repeat:
                done = True
        if done:
            continue
        proc = subprocess.run(
            [sys.executable, "-u", __file__, "--mode", "one", "--backend", backend, "--batch", str(batch_size)],
            capture_output=True,
            text=True,
        )
        lines = [line for line in proc.stdout.splitlines() if line.startswith(RESULT_PREFIX)]
        if not lines:
            print(f"[{n + 1}/{len(plan)}] {backend:22s} B={batch_size:2d} FAILED: {proc.stderr.strip()[-300:]}", flush=True)
            continue
        r = json.loads(lines[-1][len(RESULT_PREFIX):])
        r["repeat"] = repeat
        runs.append(r)
        save_runs(decode_path, runs)
        print(f"[{n + 1}/{len(plan)}] {backend:22s} B={batch_size:2d}: {r['tok_per_s']:6.1f} tok/s | p50={r['step_p50_ms']:.3f}ms | ctrl={r['ctrl_ms']:6.3f}ms", flush=True)

    churn_path = os.path.join(out_dir, CHURN_FILE)
    churn = load_runs(churn_path)
    while len(churn) < churn_runs:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, "-u", QWEN_BENCH, "--mode", "churn", "--out-dir", tmp], check=True, stdout=subprocess.DEVNULL)
            with open(os.path.join(tmp, "churn_b8.json")) as f:
                churn.append(json.load(f))
        save_runs(churn_path, churn)
        print(f"churn run {len(churn)}/{churn_runs} done", flush=True)


def tokens_agree(rows: list[dict[str, Any]], backends: list[str]) -> str:
    hashes = set()
    for backend in backends:
        found = [r["tokens_sha256"] for r in rows if r["backend"] == backend]
        if not found:
            return "not measured"
        hashes.update(found)
    if len(hashes) == 1:
        return "yes"
    return "NO"


def summarize(out_dir: str) -> None:
    runs = load_runs(os.path.join(out_dir, DECODE_FILE))
    batches = sorted({r["batch_size"] for r in runs})
    for batch_size in batches:
        rows = [r for r in runs if r["batch_size"] == batch_size]
        print(f"\nB={batch_size}: tokens/s over repeated runs")
        print(f"  {'backend':22s} {'runs':>4s} {'median':>8s} {'min':>8s} {'max':>8s} {'spread':>7s} {'p50 ms':>8s} {'p99 ms':>8s} {'ctrl ms':>8s} {'ctrl %':>7s} {'KV MiB':>7s}")
        medians = []
        for backend in TIMED_BACKENDS:
            mine = [r for r in rows if r["backend"] == backend]
            if not mine:
                continue
            speeds = [r["tok_per_s"] for r in mine]
            median = statistics.median(speeds)
            spread = 100.0 * (max(speeds) - min(speeds)) / median
            ctrl_ms = statistics.median(r["ctrl_ms"] for r in mine)
            total_ms = statistics.median(r["total_s"] for r in mine) * 1000.0
            p50 = statistics.median(r["step_p50_ms"] for r in mine)
            p99 = statistics.median(r["step_p99_ms"] for r in mine)
            medians.append(median)
            print(f"  {backend:22s} {len(mine):4d} {median:8.1f} {min(speeds):8.1f} {max(speeds):8.1f} {spread:6.1f}% {p50:8.3f} {p99:8.3f} {ctrl_ms:8.3f} {100.0 * ctrl_ms / total_ms:6.3f}% {mine[0]['peak_kv_mib']:7.2f}")
        if medians:
            print(f"  gap between the fastest and the slowest median: {100.0 * (max(medians) - min(medians)) / min(medians):.1f}%")
        print(f"  verified-kv-cache tokens identical in every run:     {tokens_agree(rows, ['verified_kv_cache'])}")
        print(f"  equal to a plain buffer with the same kernel:        {tokens_agree(rows, ['verified_kv_cache', CONTROL_BACKEND])}")
        print(f"  equal with commit after every step:                  {tokens_agree(rows, ['verified_kv_cache', 'verified_full'])}")
        print(f"  static, paged and vAttention tokens equal each other: {tokens_agree(rows, ['static_4k', 'paged16_unscrubbed', 'paged16_scrubbed', 'ms_vattention'])}")

    churn = load_runs(os.path.join(out_dir, CHURN_FILE))
    if not churn:
        return
    print(f"\nchurn over {len(churn)} runs")
    print(f"  {'backend':22s} {'p50 us':>8s} {'p99 us':>8s}  dirty / recycled units in each run")
    for backend in churn[0]:
        p50 = statistics.median(run[backend]["step_p50_us"] for run in churn)
        p99 = statistics.median(run[backend]["step_p99_us"] for run in churn)
        dirty = ", ".join(f"{run[backend]['leaked_recycled_units']}/{run[backend]['recycled_units']}" for run in churn)
        print(f"  {backend:22s} {p50:8.1f} {p99:8.1f}  {dirty}")


def main():
    default_out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["run", "summary", "one"], default="run")
    ap.add_argument("--out-dir", default=default_out)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--batches", default="1,8,16")
    ap.add_argument("--churn-runs", type=int, default=3)
    ap.add_argument("--backend", choices=TIMED_BACKENDS + [CONTROL_BACKEND])
    ap.add_argument("--batch", type=int)
    args = ap.parse_args()

    if args.mode == "one":
        print(RESULT_PREFIX + json.dumps(measure_one(args.backend, args.batch)), flush=True)
        return
    if args.mode == "summary":
        summarize(args.out_dir)
        return
    os.makedirs(args.out_dir, exist_ok=True)
    run_all(args.out_dir, args.repeats, [int(b) for b in args.batches.split(",")], args.churn_runs)
    summarize(args.out_dir)


if __name__ == "__main__":
    main()
