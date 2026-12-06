"""Reproducible benchmark: recall@k vs QPS vs efSearch, quantisation and filtered search.

    python -m benchmarks.run                       # synthetic + SIFT-small (if downloaded)
    python -m benchmarks.run --quick               # tiny smoke run (used in CI)

All timings are single-threaded, in-process engine calls (``Collection.search``),
sequential queries, no HTTP. Writes results.json, RESULTS.md and recall_vs_qps.png.
"""

import argparse
import json
import platform
import tempfile
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.datasets import Dataset, sift_small, synthetic
from benchmarks.report import write_markdown, write_plot
from quiver import Collection, CollectionConfig, FilterStrategy, FlatIndex, Point, Quantization

EF_SWEEP = (10, 20, 40, 80, 160, 320)
SELECTIVITIES = (1, 10, 50)  # percent of points matching the filter
BUCKETS = 100


@dataclass(frozen=True)
class BuildRow:
    dataset: str
    index: str
    build_s: float
    inserts_per_s: float
    vector_bytes: int


@dataclass(frozen=True)
class SweepRow:
    dataset: str
    index: str
    ef: int | None
    recall: float
    qps: float
    p50_ms: float
    p99_ms: float


@dataclass(frozen=True)
class FilterRow:
    dataset: str
    selectivity_pct: int
    strategy: str
    recall: float
    qps: float
    avg_results: float


def build(ds: Dataset, quantization: Quantization, root: Path) -> tuple[Collection, BuildRow]:
    dim = ds.base.shape[1]
    config = CollectionConfig(
        name=f"{ds.name}-{quantization}",
        dim=dim,
        metric=ds.metric,
        m=16,
        ef_construction=200,
        quantization=quantization,
    )
    coll = Collection.create(root / config.name, config, sync="none", snapshot_every=10**9)
    started = time.perf_counter()
    for lo in range(0, len(ds.base), 1000):
        coll.upsert(
            [
                Point(str(i), ds.base[i], {"bucket": i % BUCKETS})
                for i in range(lo, min(lo + 1000, len(ds.base)))
            ]
        )
    elapsed = time.perf_counter() - started
    label = "hnsw-int8" if quantization is Quantization.INT8 else "hnsw-f32"
    row = BuildRow(
        ds.name,
        label,
        round(elapsed, 2),
        round(len(ds.base) / elapsed, 1),
        coll.stats()["vector_bytes"],
    )
    return coll, row


def _recall(found: Sequence[Sequence[int]], truth: np.ndarray, k: int) -> float:
    hits = sum(len(set(f) & set(t[:k].tolist())) for f, t in zip(found, truth, strict=True))
    return hits / (k * len(found))


def _timed(fn: Any, queries: np.ndarray) -> tuple[list[list[int]], np.ndarray]:
    results, latencies = [], []
    for q in queries:
        t0 = time.perf_counter()
        results.append(fn(q))
        latencies.append(time.perf_counter() - t0)
    return results, np.asarray(latencies)


def _row(
    ds: Dataset, index: str, *, ef: int | None, found: Any, lat: np.ndarray, k: int
) -> SweepRow:
    return SweepRow(
        ds.name,
        index,
        ef,
        round(_recall(found, ds.ground_truth, k), 4),
        round(len(lat) / lat.sum(), 1),
        round(float(np.percentile(lat, 50)) * 1000, 3),
        round(float(np.percentile(lat, 99)) * 1000, 3),
    )


def sweep(coll: Collection, ds: Dataset, label: str, k: int) -> list[SweepRow]:
    rows = []
    for ef in EF_SWEEP:
        found, lat = _timed(
            lambda q, ef=ef: [int(h.id) for h in coll.search(q, k, ef=ef)], ds.queries
        )
        rows.append(_row(ds, label, ef=ef, found=found, lat=lat, k=k))
        print(f"  {label:10s} ef={ef:<4d} recall={rows[-1].recall:.4f} qps={rows[-1].qps:,.0f}")
    return rows


def flat_baseline(ds: Dataset, k: int) -> SweepRow:
    flat = FlatIndex(ds.base.shape[1], ds.metric)
    flat.add_batch(ds.base)
    found, lat = _timed(lambda q: flat.search(q, k)[0].tolist(), ds.queries)
    row = _row(ds, "flat", ef=None, found=found, lat=lat, k=k)
    print(f"  flat              recall={row.recall:.4f} qps={row.qps:,.0f}")
    return row


def filter_bench(coll: Collection, ds: Dataset, k: int, n_queries: int) -> list[FilterRow]:
    flat = FlatIndex(ds.base.shape[1], ds.metric)
    flat.add_batch(ds.base)
    buckets = np.arange(len(ds.base)) % BUCKETS
    queries = ds.queries[:n_queries]
    rows = []
    for pct in SELECTIVITIES:
        allowed = buckets < pct
        truth = np.stack([flat.search(q, k, allowed=allowed)[0] for q in queries])
        flt = {"bucket": {"$lt": pct}}
        for strategy in (FilterStrategy.EXACT, FilterStrategy.IN_GRAPH, FilterStrategy.POST):
            found, lat = _timed(
                lambda q, s=strategy, f=flt: [
                    int(h.id) for h in coll.search(q, k, filter=f, strategy=s)
                ],
                queries,
            )
            rows.append(
                FilterRow(
                    ds.name,
                    pct,
                    str(strategy),
                    round(_recall(found, truth, k), 4),
                    round(len(lat) / lat.sum(), 1),
                    round(float(np.mean([len(f) for f in found])), 2),
                )
            )
            r = rows[-1]
            print(f"  filter {pct:>2d}% {r.strategy:9s} recall={r.recall:.4f} qps={r.qps:,.0f}")
    return rows


def environment() -> dict[str, str]:
    return {
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "system": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "date_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="tiny smoke run, no SIFT")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path("docs/benchmarks"))
    args = parser.parse_args(argv)

    datasets = [synthetic(n=2_000, n_queries=50) if args.quick else synthetic()]
    if not args.quick:
        try:
            datasets.append(sift_small())
        except FileNotFoundError as exc:
            print(f"skipping SIFT-small: {exc}")

    builds: list[BuildRow] = []
    sweeps: list[SweepRow] = []
    filters: list[FilterRow] = []
    with tempfile.TemporaryDirectory() as tmp:
        for ds in datasets:
            print(ds.description)
            sweeps.append(flat_baseline(ds, args.k))
            for quantization in (Quantization.NONE, Quantization.INT8):
                coll, build_row = build(ds, quantization, Path(tmp))
                print(f"  built {build_row.index} in {build_row.build_s}s")
                builds.append(build_row)
                sweeps.extend(sweep(coll, ds, build_row.index, args.k))
                if quantization is Quantization.NONE and ds.name.startswith("synthetic"):
                    filters.extend(filter_bench(coll, ds, args.k, n_queries=200))
                coll.close()

    results = {
        "environment": environment(),
        "k": args.k,
        "datasets": [ds.description for ds in datasets],
        "builds": [asdict(b) for b in builds],
        "sweeps": [asdict(s) for s in sweeps],
        "filters": [asdict(f) for f in filters],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    write_markdown(results, args.out / "RESULTS.md")
    write_plot(results, args.out / "recall_vs_qps.png")
    print(f"wrote {args.out}/results.json, RESULTS.md, recall_vs_qps.png")


if __name__ == "__main__":
    main()
