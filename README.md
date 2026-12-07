# quiver

**An embeddable vector database written from scratch in Python and NumPy: an HNSW index, hybrid BM25 + vector search, and a crash-safe write-ahead log.**

[![CI](https://github.com/insertfahim/quiver/actions/workflows/ci.yml/badge.svg)](https://github.com/insertfahim/quiver/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Checked with mypy](https://img.shields.io/badge/mypy-strict-informational.svg)](pyproject.toml)

**▶ Live API:** [quiver-3i48.onrender.com/docs](https://quiver-3i48.onrender.com/docs) (interactive OpenAPI docs; free tier, so the first request after idle can take ~50s, and data resets when the instance restarts)

quiver implements the core parts of a modern vector database itself, rather than wrapping
FAISS or hnswlib. It measures every approximate component against an exact one, and tests
durability by actually killing the process mid-write.

## Features

- **HNSW from scratch.** Multi-layer graph, configurable `M` / `efConstruction` / `efSearch`,
  the paper's heuristic neighbour selection, and vectorised NumPy distances.
- **Cosine, L2 and inner-product metrics.** A brute-force `FlatIndex` serves as ground truth.
- **Deletes** via tombstones plus batched graph repair (2-hop rewiring and entry-point
  re-election).
- **Int8 scalar quantisation.** 4x less vector memory, with the recall cost measured.
- **Metadata filtering** with a Mongo-style filter language (`$and/$or/$not/$in/$gt...`) and
  four strategies: `exact`, `in_graph`, `post`, `auto`. Their trade-offs are measured.
- **Hybrid search.** A BM25 inverted index (written from scratch) fused with vector results
  via Reciprocal Rank Fusion.
- **Durability.** CRC-framed write-ahead log with fsync before acknowledgement, atomic
  snapshots, and torn-tail truncation on recovery.
- **Concurrency.** A writer-preferring readers-writer lock, so concurrent searches don't block
  each other.
- **Service.** FastAPI REST server, typed Python SDK, CLI, Prometheus `/metrics`, JSON
  structured logs with request IDs.
- **Quality.** 117 tests including Hypothesis property tests, a SIGKILL crash test, `ruff`,
  `mypy --strict`, Docker and GitHub Actions.

## Architecture

```mermaid
flowchart LR
    SDK[Python SDK] -->|HTTP| API
    CLI[CLI] -->|HTTP| API
    API[FastAPI server<br/>metrics + JSON logs] --> DB
    APP[Your app<br/>embedded] --> DB
    DB[Database] --> COL[Collection<br/>RWLock]
    COL --> HNSW[HNSW graph<br/>+ tombstones]
    COL --> BM25[BM25<br/>inverted index]
    COL --> PAY[Payloads<br/>+ filters]
    HNSW --> VS[(float32 / int8<br/>vector store)]
    COL -->|1. append + fsync| WAL[(write-ahead log)]
    COL -->|periodic| SNAP[(atomic snapshot)]
```

A write is **validated, appended to the WAL and fsync'ed, applied in memory, and only then
acknowledged**. Recovery loads the latest snapshot and replays WAL records newer than it.
See [docs/DESIGN.md](docs/DESIGN.md) for the full design.

## Quickstart

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/quiver serve --data-dir ./data          # http://127.0.0.1:8000/docs
make check                                        # lint + mypy + tests
```

Or with Docker: `docker build -t quiver . && docker run -p 8000:8000 quiver`.

## Usage

### Embedded

```python
import numpy as np
from quiver import CollectionConfig, Database, Point

with Database("./data") as db:
    docs = db.create_collection(CollectionConfig(name="docs", dim=384, metric="cosine"))
    docs.upsert(
        [
            Point(
                "a", np.random.rand(384), {"lang": "en", "year": 2024}, "HNSW graphs for ANN search"
            ),
            Point("b", np.random.rand(384), {"lang": "de", "year": 2021}, "Volltextsuche mit BM25"),
        ]
    )
    q = np.random.rand(384)
    docs.search(q, k=5, filter={"lang": "en", "year": {"$gte": 2022}})
    docs.hybrid_search(q, "hnsw search", k=5)  # vector + BM25, fused with RRF
```

### REST API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/healthz`, `/metrics` | Liveness, Prometheus metrics |
| `GET` / `POST` | `/collections` | List / create collections |
| `GET` / `DELETE` | `/collections/{name}` | Stats / drop |
| `PUT` | `/collections/{name}/points` | Batch upsert (atomic per batch) |
| `POST` | `/collections/{name}/points/delete` | Batch delete |
| `GET` | `/collections/{name}/points/{id}` | Fetch a point |
| `POST` | `/collections/{name}/search` | Vector search (+ filter, `ef`, `strategy`) |
| `POST` | `/collections/{name}/text-search` | BM25 search |
| `POST` | `/collections/{name}/hybrid-search` | Vector + BM25 with RRF |
| `POST` | `/collections/{name}/snapshot` | Force a snapshot |

```bash
curl -X POST localhost:8000/collections -H 'content-type: application/json' \
  -d '{"name": "docs", "dim": 3, "metric": "l2"}'
curl -X PUT localhost:8000/collections/docs/points -H 'content-type: application/json' \
  -d '{"points": [{"id": "a", "vector": [0, 0, 1], "payload": {"tag": "x"}, "text": "red apple"}]}'
curl -X POST localhost:8000/collections/docs/search -H 'content-type: application/json' \
  -d '{"vector": [0, 0, 0.9], "k": 5, "filter": {"tag": "x"}, "strategy": "auto"}'
```

### Python SDK

```python
from quiver import Point
from quiver.client import QuiverClient

with QuiverClient("http://127.0.0.1:8000") as qc:
    qc.create_collection("docs", dim=3, metric="l2", ef_search=64)
    qc.upsert("docs", [Point("a", [0, 0, 1], {"tag": "x"}, "red apple")])
    result = qc.hybrid_search("docs", [0, 0, 0.9], "apple", k=5)
    print(result.took_ms, [(h.id, h.score) for h in result.hits])
```

### CLI

```bash
quiver create docs --dim 3 --metric l2
quiver upsert docs points.jsonl            # {"id", "vector", "payload"?, "text"?} per line
quiver search docs --vector '[0, 0, 0.9]' -k 5 --filter '{"tag": "x"}'
quiver search docs --vector '[0, 0, 0.9]' --text 'apple'   # hybrid
```

## Benchmarks

All numbers were measured on an Apple M4 laptop (macOS, Python 3.12, NumPy 2.5).
Queries are single-threaded, sequential and in-process (`Collection.search`, no HTTP), with
`M=16` and `efConstruction=200`. Two datasets: **SIFT-small** (the real TEXMEX corpus, 10k ×
128-d, L2, official ground truth) and a **synthetic** 20k × 128-d Gaussian mixture (cosine,
ground truth from brute force). The full tables are in
[docs/benchmarks/RESULTS.md](docs/benchmarks/RESULTS.md). Reproduce with `make bench`.

![recall vs QPS](docs/benchmarks/recall_vs_qps.png)

| dataset | index | efSearch | recall@10 | QPS | p50 latency |
|---|---|---:|---:|---:|---:|
| SIFT-small 10k | brute force | – | 1.000 | 796 | 1.18 ms |
| SIFT-small 10k | HNSW f32 | 20 | 0.980 | 3,033 | 0.32 ms |
| SIFT-small 10k | HNSW f32 | 40 | 0.996 | 1,751 | 0.55 ms |
| SIFT-small 10k | HNSW f32 | 160 | 1.000 | 587 | 1.74 ms |
| SIFT-small 10k | HNSW int8 | 40 | 0.969 | 1,302 | 0.77 ms |
| synthetic 20k | brute force | – | 1.000 | 2,450 | 0.41 ms |
| synthetic 20k | HNSW f32 | 20 | 0.987 | 3,028 | 0.32 ms |
| synthetic 20k | HNSW f32 | 40 | 0.999 | 1,934 | 0.50 ms |
| synthetic 20k | HNSW int8 | 40 | 0.951 | 1,313 | 0.75 ms |

**Build:** 369-388 inserts/s for float32. **Int8 memory:** 2.44 MiB vs 9.77 MiB of vectors on
synthetic-20k (4x less), with recall plateauing at 0.951 (synthetic) and 0.973 (SIFT) because
there is no re-ranking.

**Filtered search** (synthetic-20k, recall@10 against exact filtered ground truth):

| matching | exact | in_graph | post |
|---:|---|---|---|
| 1% | 1.000 @ 99 QPS | 1.000 @ 20 QPS | **0.041** @ 1,938 QPS |
| 10% | 1.000 @ 99 QPS | 0.9995 @ 61 QPS | **0.387** @ 1,821 QPS |
| 50% | 1.000 @ 91 QPS | 1.000 @ 89 QPS | 0.999 @ 1,682 QPS |

**How to read these numbers.**

- At 10-20k vectors, NumPy brute force (one BLAS matmul) is fast. HNSW beats it only at
  moderate `ef`, because every graph hop pays Python overhead.
- Post-filtering is fast but returns wrong results for selective filters.
- Pre-filtered QPS is capped by the O(N) Python filter evaluation, not by the distance math.
  Payload indexes are the fix (see Roadmap).

## Design decisions and trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| HNSW over IVF/PQ | Incremental inserts with no training, best recall per query at this scale | Graph memory, sequential build |
| Heuristic neighbour pruning | Keeps clustered data navigable (edges to other clusters survive) | One pairwise matrix per prune |
| Tombstones + batched repair | O(1) delete. A repair needs a full scan because the graph stores no reverse edges | Slots aren't reclaimed until compaction |
| Distances only (smaller is better) | One code path for all metrics. Cosine is normalised on write, so a query is `1 - dot` | Inner product isn't a metric and needs a larger `ef` (tested) |
| WAL fsync before ack, one record per batch | Acknowledged means durable. Batches are atomic | One fsync per batch (no group commit yet) |
| Truncate the torn WAL tail | Otherwise new appends land behind garbage and are lost on the *next* crash | Mid-log corruption is treated as end of log |
| Snapshot under a *read* lock | Searches keep running during snapshots | Writes wait. Snapshots are full rewrites |
| RRF for hybrid | Rank-only, so no normalisation between cosine and BM25 scores | Ignores how confident each ranker is |
| `auto` filter strategy | Exact scan when ≤ 5k points match, otherwise in-graph | A constant threshold, not a cost model |
| Sync endpoints on the thread pool | Concurrent searches share the read lock. The event loop never blocks | The GIL limits CPU parallelism |

More detail, including alternatives (IVF-PQ, DiskANN, LSH), is in [docs/DESIGN.md](docs/DESIGN.md).
Interview-style talking points are in [docs/INTERVIEW_NOTES.md](docs/INTERVIEW_NOTES.md).

## Testing strategy

- **Recall against brute force.** HNSW recall@10 must be ≥ 0.95 for cosine and L2 at ef=64,
  must increase with ef, must stay ≥ 0.93 after 30% of points are deleted and repaired, and
  must stay ≥ 0.9 for int8. Inner product gets its own documented threshold.
- **Property tests (Hypothesis).**
  - Random upsert/delete/snapshot sequences followed by a simulated crash must recover the
    exact acknowledged state.
  - A WAL truncated at any byte offset must recover the state after some prefix of the
    operations.
  - Random torn or bit-flipped WAL tails must be truncated, and later appends must stay
    readable.
  - The filter language is checked against an independent reference interpreter.
  - Filtered search is checked against a brute-force oracle under every strategy.
- **Real crash.** A child process writing batches is `SIGKILL`ed. Every acknowledged batch
  must be present and no partial batch may appear.
- **Concurrency.** Reader threads search while a writer upserts, deletes and auto-snapshots.
- **API, SDK and CLI** tests run against the FastAPI app in-process.
- CI runs `ruff`, `mypy --strict`, the test suite, a quick benchmark smoke run, and a Docker
  build plus container smoke test.

## Roadmap and known limitations

- **Python performance ceiling.** About 370 inserts/s and around 1 ms queries. A Rust/C++ core
  (flat `int32` link arrays, SIMD distances, a visited-list pool) is the obvious next step.
- **No payload indexes.** Filter evaluation is O(N) per query. Next: inverted/range indexes
  producing bitmaps.
- **Tombstone slots aren't reclaimed.** Next: compaction that rewrites the store and graph.
- **Quantised search has no re-ranking.** Next: over-fetch and re-rank with float32 vectors
  kept on disk, then product quantisation.
- **Durability.** Full-rewrite snapshots and no group commit. Mid-log corruption is not told
  apart from a torn tail.
- **Single node and in-memory.** There is no replication or sharding. The sharding design is
  sketched in the interview notes.
- **No auth or rate limiting** on the API. Run it behind a gateway.

## License

[MIT](LICENSE)
