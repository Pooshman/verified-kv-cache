#!/usr/bin/env python3
"""Generate evaluation plots from saved CSV/JSON results in benchmarks/results/."""

import argparse
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedFormatter, FixedLocator

mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 8.4,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.4,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "grid.linewidth": 0.5,
        "grid.alpha": 0.35,
    }
)

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_GRAY = "#555555"
C_SKY = "#56B4E9"
C_AMBER = "#E69F00"


def plot_tlb_scaling(results_dir: str, out_dir: str) -> None:
    df = pd.read_csv(os.path.join(results_dir, "tlb_scaling.csv"))
    grid = df[df["sweep"] == "grid"].copy()
    agg = (
        grid.groupby("total_active_pages")
        .agg(
            {
                "access_p50_us": "median",
                "access_p99_us": "max",
                "unmap_p50_us": "median",
                "unmap_p99_us": "max",
                "scrub_p50_us": "median",
                "scrub_p99_us": "max",
                "create_p50_us": "median",
                "map_p50_us": "median",
                "kernel_read_gbps": "median",
                "dtod_rw_gbps": "median",
            }
        )
        .reset_index()
        .sort_values("total_active_pages")
    )

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.8, 3.25), dpi=300)
    x = agg["total_active_pages"].values

    ax1.plot(x, agg["access_p50_us"], "-o", color=C_BLUE, lw=1.6, ms=3.5, label="cuMemSetAccess")
    ax1.fill_between(x, agg["access_p50_us"], agg["access_p99_us"], color=C_BLUE, alpha=0.14)
    ax1.plot(x, agg["unmap_p50_us"], "-s", color=C_ORANGE, lw=1.8, ms=3.8, label="cuMemUnmap (TLB)")
    ax1.fill_between(x, agg["unmap_p50_us"], agg["unmap_p99_us"], color=C_ORANGE, alpha=0.18)
    ax1.plot(x, agg["scrub_p50_us"], "-^", color=C_TEAL, lw=1.5, ms=3.5, label="cuMemsetD8Async+sync")
    ax1.fill_between(x, agg["scrub_p50_us"], agg["scrub_p99_us"], color=C_TEAL, alpha=0.14)
    ax1.plot(x, agg["create_p50_us"], "--d", color=C_PURPLE, lw=1.2, ms=3.0, label="cuMemCreate (2 MiB)")
    ax1.plot(x, agg["map_p50_us"], ":v", color=C_GRAY, lw=1.2, ms=3.0, label="cuMemMap")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks([1, 4, 16, 64, 256, 2048])
    ax1.set_xticklabels(["1\n(2M)", "4\n(8M)", "16\n(32M)", "64\n(128M)", "256\n(512M)", "2048\n(4G)"])
    ax1.set_ylim(0, 52)
    ax1.set_xlabel("Active Mapped 2 MiB Pages (VRAM)")
    ax1.set_ylabel("Latency per 2 MiB Page (µs)")
    ax1.set_title("(a) VMM Op & TLB Shootdown Scaling")
    ax1.grid(True, axis="y", linestyle="--")
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=6.4)

    fixed = df[(df["sweep"] == "fixed_total") & (df["total_active_pages"] == 128)].sort_values("tenants")
    idx = np.arange(len(fixed))
    w = 0.26
    ax2.bar(idx - w, fixed["access_p50_us"], w, color=C_BLUE, label="SetAccess", yerr=fixed["access_p99_us"] - fixed["access_p50_us"], capsize=2)
    ax2.bar(idx, fixed["unmap_p50_us"], w, color=C_ORANGE, label="Unmap", yerr=fixed["unmap_p99_us"] - fixed["unmap_p50_us"], capsize=2)
    ax2.bar(idx + w, fixed["scrub_p50_us"], w, color=C_TEAL, label="Scrub+sync", yerr=fixed["scrub_p99_us"] - fixed["scrub_p50_us"], capsize=2)
    ax2.set_xticks(idx)
    ax2.set_xticklabels([f"{t}\n({128 // t}p/t)" for t in fixed["tenants"]])
    ax2.set_ylim(0, 52)
    ax2.set_xlabel("Concurrent Tenants (Pages / Tenant)")
    ax2.set_ylabel("Latency (µs, bar=p50, cap=p99)")
    ax2.set_title("(b) Multi-Tenant Split (Fixed 256 MiB)")
    ax2.grid(True, axis="y", linestyle="--")
    ax2.legend(loc="upper right", ncol=3, frameon=True, framealpha=0.92, fontsize=6.5)

    ax3.plot(x, agg["kernel_read_gbps"], "-o", color=C_BLUE, lw=1.8, ms=3.8, label="PTX Stream Read")
    ax3.plot(x, agg["dtod_rw_gbps"], "-s", color=C_AMBER, lw=1.6, ms=3.5, label="cuMemcpyDtoD (64 MiB sink)")
    ax3.axhline(256.0, color=C_GRAY, linestyle=":", lw=1.2, label="RTX 4060 GDDR6 Peak (256 GB/s)")
    ax3.set_xscale("log", base=2)
    ax3.set_yscale("log")
    ax3.set_xticks([1, 4, 16, 64, 256, 2048])
    ax3.set_xticklabels(["1\n(2M)", "4\n(8M)", "16\n(32M)", "64\n(128M)", "256\n(512M)", "2048\n(4G)"])
    ax3.yaxis.set_major_locator(FixedLocator([200, 256, 500, 1000, 2000]))
    ax3.yaxis.set_major_formatter(FixedFormatter(["200", "256", "500", "1000", "2000"]))
    ax3.set_ylim(180, 2600)
    ax3.set_xlabel("Active Mapped 2 MiB Pages (VRAM)")
    ax3.set_ylabel("GPU Memory Bandwidth (GB/s)")
    ax3.set_title("(c) Memory Throughput & TLB Reach")
    ax3.grid(True, axis="y", linestyle="--")
    ax3.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.5)

    fig.tight_layout()
    out_pdf = os.path.join(out_dir, "tlb_scaling.pdf")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_pdf}")


def plot_qwen_eval(results_dir: str, out_dir: str) -> None:
    b1 = json.load(open(os.path.join(results_dir, "qwen_decode_b1.json")))["backends"]
    b8 = json.load(open(os.path.join(results_dir, "qwen_decode_b8.json")))["backends"]
    b16 = json.load(open(os.path.join(results_dir, "qwen_decode_b16.json")))["backends"]
    frag = json.load(open(os.path.join(results_dir, "fragmentation.json")))["fragmentation_b8"]
    churn = json.load(open(os.path.join(results_dir, "churn_b8.json")))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.8, 3.0), dpi=300)

    # Panel (a): Qwen2.5-0.5B decode throughput across B=1, 8, 16
    x = np.arange(3)
    w = 0.16
    series = [
        ("Static 4K", "static_4k", C_GRAY),
        ("Paged16 (unscrub)", "paged16_unscrubbed", C_AMBER),
        ("Paged16 (scrub)", "paged16_scrubbed", C_PURPLE),
        ("MS vAttention", "ms_vattention", C_ORANGE),
        ("verified-kv-cache", "verified_kv_cache", C_BLUE),
    ]
    for (lbl, key, col), off in zip(series, np.linspace(-2 * w, 2 * w, len(series))):
        vals = [b1[key]["tok_per_s"], b8[key]["tok_per_s"], b16[key]["tok_per_s"]]
        bars = ax1.bar(x + off, vals, w, color=col, edgecolor="black", linewidth=0.45, label=lbl)
        if key == "verified_kv_cache":
            for bar, v in zip(bars, vals):
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 28,
                    f"{v:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.3,
                    fontweight="bold",
                    color=C_BLUE,
                )
    ax1.set_xticks(x)
    ax1.set_xticklabels(["B=1\n(500 tok)", "B=8\n(4,000 tok)", "B=16\n(8,000 tok)"])
    ax1.set_ylim(0, 1680)
    ax1.set_ylabel("Decode Throughput (tok/s)")
    ax1.set_title("(a) Qwen2.5-0.5B (Zero-Copy Triton GQA)")
    ax1.grid(True, axis="y", linestyle="--")
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=5.8)

    # Panel (b): Memory fragmentation trade-off (B=8, seq=32..2048)
    seqs = [r["seq_len"] for r in frag]
    sx = np.arange(len(seqs))
    ax2.plot(sx, [r["static_4k_mib"] for r in frag], "--", color=C_GRAY, lw=1.2, label="Static 4K (384 MiB)")
    ax2.plot(sx, [r["ms_vattention_mib"] for r in frag], "-s", color=C_ORANGE, lw=1.4, ms=3.5, label="MS vAttention (4M blk)")
    ax2.plot(sx, [r["verified_vmm_mib"] for r in frag], "-o", color=C_BLUE, lw=1.8, ms=4.0, label="verified-kv-cache (2M)")
    ax2.plot(sx, [r["paged16_mib"] for r in frag], "-^", color=C_TEAL, lw=1.5, ms=3.8, label="PagedAttention (16-tok)")
    ax2.set_xticks(sx)
    ax2.set_xticklabels([str(s) for s in seqs])
    ax2.set_ylim(0, 425)
    ax2.set_xlabel("Sequence Length per Tenant (B=8)")
    ax2.set_ylabel("Physical KV VRAM (MiB)")
    ax2.set_title("(b) Memory Fragmentation Trade-Off")
    ax2.grid(True, axis="y", linestyle="--")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.0)

    # Panel (c): 48-request mixed-length churn (B=8, 2,712 steps)
    keys = ["paged16_unscrubbed", "paged16_scrubbed", "ms_vattention", "verified_kv_cache"]
    labels = ["Paged16\n(unscrub)", "Paged16\n(scrub)", "MS\nvAttention", "verified-\nkv-cache"]
    cols = [C_AMBER, C_PURPLE, C_ORANGE, C_BLUE]
    cx = np.arange(len(keys))
    cw = 0.34
    p50s = [churn[k]["step_p50_us"] / 1000.0 for k in keys]
    p99s = [churn[k]["step_p99_us"] / 1000.0 for k in keys]
    ax3.bar(cx - cw / 2, p50s, cw, color=cols, edgecolor="black", linewidth=0.45, label="Step p50 (ms)")
    ax3.bar(cx + cw / 2, p99s, cw, color=cols, alpha=0.45, edgecolor="black", linewidth=0.45, hatch="///", label="Step p99 (ms)")
    for i, k in enumerate(keys):
        leaked = churn[k]["leaked_recycled_units"]
        total = churn[k]["recycled_units"]
        badge = f"LEAKS\n{leaked}/{total}" if leaked > 0 else f"0% leak\n({total} unit)"
        color = "#B91C1C" if leaked > 0 else "#0F766E"
        ax3.text(i, max(p50s[i], p99s[i]) + 0.08, badge, ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=color)
    ax3.set_xticks(cx)
    ax3.set_xticklabels(labels, fontsize=6.8)
    ax3.set_ylim(0, max(p99s) * 1.45)
    ax3.set_ylabel("Churn Step Latency (ms)")
    ax3.set_title("(c) 48-Req Churn (B=8, 2,712 steps)")
    ax3.grid(True, axis="y", linestyle="--")
    ax3.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.0)

    fig.tight_layout()
    out_pdf = os.path.join(out_dir, "qwen_bench.pdf")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_pdf}")


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=os.path.join(here, "results"))
    ap.add_argument("--out-dir", default=os.path.join(here, "results"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    plot_tlb_scaling(args.results_dir, args.out_dir)
    plot_qwen_eval(args.results_dir, args.out_dir)


if __name__ == "__main__":
    main()
