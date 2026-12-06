"""Render benchmark results as a Markdown report and a recall-vs-QPS plot."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Categorical slots 1-2 of the validated default palette, assigned in fixed order.
SERIES = {"hnsw-f32": "#257de0", "hnsw-int8": "#f47230"}
LABELS = {"hnsw-f32": "HNSW float32", "hnsw-int8": "HNSW int8 (SQ)"}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def write_markdown(results: dict[str, Any], path: Path) -> None:
    env = results["environment"]
    k = results["k"]
    lines = [
        "# Benchmark results",
        "",
        f"Measured {env['date_utc']} on {env['system']} ({env['machine']}), "
        f"Python {env['python']}, NumPy {env['numpy']}. Single-threaded, sequential "
        "in-process queries; regenerate with `make bench`.",
        "",
        "Datasets: " + "; ".join(results["datasets"]) + ".",
        "",
        "## Build",
        "",
        "| dataset | index | build (s) | inserts/s | vector memory |",
        "|---|---|---:|---:|---:|",
    ]
    lines += [
        f"| {b['dataset']} | {b['index']} | {b['build_s']} | {b['inserts_per_s']:,.0f} "
        f"| {b['vector_bytes'] / 2**20:.2f} MiB |"
        for b in results["builds"]
    ]
    lines += [
        "",
        f"## Recall@{k} vs throughput",
        "",
        f"| dataset | index | efSearch | recall@{k} | QPS | p50 (ms) | p99 (ms) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {s['dataset']} | {s['index']} | {s['ef'] if s['ef'] is not None else '-'} "
        f"| {s['recall']:.4f} | {s['qps']:,.0f} | {s['p50_ms']} | {s['p99_ms']} |"
        for s in results["sweeps"]
    ]
    if results["filters"]:
        lines += [
            "",
            f"## Filtered search (recall@{k} against exact filtered ground truth)",
            "",
            "| dataset | matching | strategy | recall | QPS | avg results returned |",
            "|---|---:|---|---:|---:|---:|",
        ]
        lines += [
            f"| {f['dataset']} | {f['selectivity_pct']}% | {f['strategy']} | {f['recall']:.4f} "
            f"| {f['qps']:,.0f} | {f['avg_results']} |"
            for f in results["filters"]
        ]
    path.write_text("\n".join(lines) + "\n")


def write_plot(results: dict[str, Any], path: Path) -> None:
    datasets = sorted({s["dataset"] for s in results["sweeps"]})
    fig, axes = plt.subplots(1, len(datasets), figsize=(6.2 * len(datasets), 4.6), squeeze=False)
    for ax, name in zip(axes[0], datasets, strict=True):
        rows = [s for s in results["sweeps"] if s["dataset"] == name]
        _panel(ax, name, rows, results["k"])
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, labelcolor=INK)
    machine = results["environment"]["machine"]
    fig.suptitle(
        f"Recall@{results['k']} vs queries/second (single thread, {machine})",
        color=INK,
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _panel(ax: Any, name: str, rows: list[dict[str, Any]], k: int) -> None:
    for index, color in SERIES.items():
        series = [r for r in rows if r["index"] == index]
        if not series:
            continue
        x, y = [r["recall"] for r in series], [r["qps"] for r in series]
        ax.plot(
            x,
            y,
            color=color,
            linewidth=2,
            marker="o",
            markersize=7,
            label=LABELS[index],
            markeredgecolor="white",
            markeredgewidth=1.5,
        )
        if index == "hnsw-f32":
            for r in series:
                ax.annotate(
                    f"ef={r['ef']}",
                    (r["recall"], r["qps"]),
                    textcoords="offset points",
                    xytext=(6, 4),
                    fontsize=8,
                    color=MUTED,
                )
    flat = next((r for r in rows if r["index"] == "flat"), None)
    if flat:
        ax.axhline(
            flat["qps"], color=MUTED, linestyle="--", linewidth=1.2, label="brute force (exact)"
        )
    ax.set_yscale("log")
    ax.set_title(name, color=INK, fontsize=11)
    ax.set_xlabel(f"recall@{k}", color=INK)
    ax.set_ylabel("queries / second (log)", color=INK)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(MUTED)
    ax.tick_params(colors=MUTED)
