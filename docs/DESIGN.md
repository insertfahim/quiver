# quiver design

## Goals

1. **Implement the core algorithms from scratch, readably.** HNSW, BM25, Reciprocal Rank
   Fusion, scalar quantisation, the WAL and the readers-writer lock are all in this repository.
   NumPy is the only runtime dependency of the engine.
2. **Correctness you can check.** Every approximate component is measured against an exact
   one: HNSW against a brute-force `FlatIndex`, filtered search against a brute-force filtered
   oracle, recovery against an in-memory model of the acknowledged writes.
3. **Real durability semantics.** An acknowledged write survives `kill -9`. A torn write is
   detected and discarded, never half-applied.
4. **Embeddable first, server second.** `Database` and `Collection` are plain Python objects.
   The FastAPI server, SDK and CLI are thin layers over them.

## Non-goals

- **Competing with FAISS, hnswlib or Qdrant on raw speed.** The hot loop is Python, so a
  query costs roughly 10-100x what a C++ implementation would (see Limitations).
- **Distribution.** There is one process and one node, with no replication or sharding. The
  INTERVIEW_NOTES describe how to scale it out.
- **Datasets larger than memory.** All vectors and graphs live in RAM.
- **Multi-statement transactions.** The atomic unit is one upsert batch or one delete batch.

## Architecture

```mermaid
flowchart TB
    subgraph Clients
        SDK[Python SDK<br/>quiver.client]
        CLI[CLI<br/>quiver ...]
        EMB[Embedded use<br/>quiver.Database]
    end
    SDK -->|HTTP/JSON| API
    CLI -->|HTTP/JSON| API
    subgraph Server [FastAPI server]
        API[REST endpoints<br/>pydantic validation]
        OBS[JSON logs + Prometheus /metrics]
    end
    API --> DB
    EMB --> DB
    DB[Database<br/>collection registry] --> C1[Collection]
    subgraph Collection internals
        C1 --> LOCK[RWLock<br/>shared reads / exclusive writes]
        LOCK --> HNSW[HNSWIndex<br/>graph + tombstones]
        LOCK --> BM25[BM25Index<br/>inverted index]
        LOCK --> PAY[payloads + id maps]
        HNSW --> STORE[(VectorStore<br/>float32 or int8)]
        C1 --> WAL[(wal.log<br/>CRC-framed records)]
        C1 --> SNAP[(snapshot.npz<br/>atomic rename)]
    end
```

### Module map

| Module | Responsibility |
|---|---|
| `distance.py` | Metric definitions, validation and normalisation at the boundary, vectorised distances |
| `flat.py` | Exact brute-force index, used as ground truth |
| `vectors.py` / `quantization.py` | Growable float32 store and int8 scalar-quantised store |
| `hnsw.py` | The HNSW graph: insert, search, heuristic pruning, tombstones and repair, (de)serialisation |
| `filters.py` | Filter language parsed into an immutable predicate tree |
| `bm25.py` / `fusion.py` | Inverted index with Okapi BM25, and RRF |
| `wal.py` / `snapshot.py` | Durability primitives |
| `collection.py` | Ties everything together: write path, recovery, filter strategies, hybrid search |
| `database.py` | Directory of collections |
| `server/`, `client.py`, `cli.py` | Service layer |

## HNSW

- **Levels.** Each node draws its level as `floor(-ln(U) * mL)` with `mL = 1/ln(M)`, so each
  layer has about `1/M` of the nodes of the layer below. The RNG is seeded, so builds are
  reproducible.
- **Degree.** Up to `M` out-edges per node on levels ≥ 1 and `2M` on level 0, the same
  defaults hnswlib uses. Level 0 holds every node and carries most of the recall, so it gets
  more edges.
- **Neighbour selection** uses the paper's heuristic (Algorithm 4). Candidates are walked
  nearest-first, and a candidate is kept only if it is closer to the base node than to every
  neighbour already kept. The candidates' pairwise distance matrix comes from one NumPy
  matmul. The heuristic produces edges that point in different directions, which keeps
  clustered data navigable. A "keep the M closest" rule would spend every edge inside the
  local cluster.
- **Back-links.** When a neighbour's list overflows, it is re-pruned with the same heuristic.
- **Search.** Greedy `ef=1` descent through the upper layers, then a beam search on level 0
  with two heaps: a min-heap of candidates to expand and a max-heap of the best `ef` results.
  All unvisited neighbours of an expanded node are scored with one vectorised NumPy call.
- **Deletes.** `mark_deleted` sets a tombstone. Tombstoned nodes are still traversed, so the
  graph stays connected, but they never enter the result heap. When pending tombstones exceed
  `repair_threshold` (10%) of live nodes, `repair()` makes one pass over the graph. Any live
  node that links to a tombstone gets a new neighbour list, chosen by the heuristic from its
  live neighbours plus the tombstone's live neighbours (a 2-hop patch). The tombstone is then
  isolated. If the entry point was deleted, the highest-level live node becomes the new entry
  point. Measured with 30% of the points deleted: recall@10 stays ≥ 0.93 (asserted in
  `test_hnsw.py`).
- **Upsert of an existing id** is a delete plus an insert. Internal ids are never reused.

## Metrics

All three metrics are expressed as distances (smaller means closer), so the graph code does
not depend on the metric. Cosine vectors are normalised once on write, so a cosine query is
`1 - dot`. Squared L2 skips the `sqrt`, which does not change the ranking. Inner product uses
`-dot`. It is not a true metric (a point is not necessarily its own nearest neighbour), and
greedy routing over it needs a larger `ef`. The tests document this: recall@10 is about 0.85
at ef=64 and about 0.94 at ef=200 on the same data where cosine and L2 exceed 0.95 at ef=64.

## Scalar quantisation (int8)

Each dimension is mapped affinely from its `[min, max]` (calibrated on the first batch) onto
256 codes. Only the int8 codes are stored, which uses 4x less vector memory. Distances are
computed on dequantised rows. There is no full-precision re-ranking, so the recall loss shows
up in full in the benchmark (see `docs/benchmarks/RESULTS.md`). Values outside the calibrated
range are clipped. That is the main risk with a non-stationary data stream, and a production
version would recalibrate or re-rank against float32 vectors kept on disk.

## Metadata filtering: the trade-off

A filter is parsed once into a predicate tree, then evaluated over the payloads to produce a
boolean mask. Four strategies are available (`FilterStrategy`):

| Strategy | How | Good when | Failure mode |
|---|---|---|---|
| `exact` (pre-filter + scan) | Brute-force distances over the matching subset only | Few points match | Cost grows linearly with the number of matches |
| `in_graph` (pre-filter mask) | HNSW traverses every node but only matching nodes enter the result heap | Many points match | With rare matches the beam fills slowly and the search visits much of the graph. Matching nodes can also be cut off when non-matching neighbours dominate |
| `post` (post-filter) | Unfiltered ANN with `4k` results, then drop non-matching | Most points match | Returns fewer than k (often zero) results for selective filters |
| `auto` (default) | `exact` if ≤ 5,000 points match, else `in_graph` | Most workloads | The threshold is a constant, not a cost model |

The benchmark measures all three explicit strategies at 1%, 10% and 50% selectivity on
synthetic-20k (`docs/benchmarks/RESULTS.md`):

- `post` recall@10 is 0.04 at 1% selectivity and 0.39 at 10%, which shows the under-fill
  problem. That result is why the default is `auto`.
- `in_graph` stays exact-quality (≥ 0.999) but runs at 20 QPS at 1% selectivity and 89 QPS
  at 50%. A rare filter forces a near-full traversal.
- `exact` is perfect, and its QPS (about 90-100) is almost flat across selectivities, because
  the cost is dominated by building the filter mask: an O(N) Python predicate evaluation over
  20k payloads, about 10 ms. The distance scan over the matches is cheap. `post` skips the
  mask and runs at about 1.9k QPS. **Payload indexes are therefore the highest-leverage
  improvement for filtered search** (see Roadmap).

## Hybrid search

The vector search and BM25 each produce a top-`max(4k, 50)` list under the same filter mask.
**Reciprocal Rank Fusion**, `Σ wᵢ / (60 + rankᵢ)`, then merges the two lists. RRF uses only
ranks, so cosine similarities and BM25 scores never need normalising onto a common scale,
which is the hard part of score-based fusion. Per-list weights allow tilting towards either
signal.

BM25 follows Okapi with `k1 = 1.2` and `b = 0.75`, plus Lucene's `ln(1 + ...)` idf, which keeps
idf positive for very common terms. N, df and avgdl are maintained incrementally, so removing
a document updates them correctly (tested against a freshly built index).

## Durability

**Write path** (under the collection's exclusive lock):

1. Validate the vectors, ids and payloads. Nothing invalid reaches the log, so replay never
   fails on a bad record.
2. Append one record per batch to `wal.log`: `[len][crc32][seq|op|header JSON|float32 vectors]`.
   With `sync="always"` (the default) the append is followed by `fsync`.
3. Apply the batch in memory.
4. Return to the caller. **The write is acknowledged only after it is durable.**
5. Every `snapshot_every` records, write a snapshot.

**Snapshot:** serialise the vectors, the graph (CSR-style arrays), the id maps, payloads and
texts into one `.npz` file. The file is written to a temp path, fsync'ed, `os.replace`d over
the old snapshot, and then the directory is fsync'ed so the rename itself is durable. After
that the WAL is truncated. Manual snapshots hold only the *read* lock, so searches keep
running during them while writes wait.

**Recovery:** load the snapshot, then replay WAL records with `seq > snapshot.last_seq`. The
sequence numbers make the "snapshot written, WAL not yet truncated" crash window harmless,
because those records are simply skipped.

**Torn writes:** replay stops at the first record that is short, has a CRC mismatch or fails
to decode, and the file is **truncated** at that point. Truncation matters. If new records
were appended after the garbage, every later replay would stop at the garbage and never
reach them.

### Failure modes

| Failure | Outcome |
|---|---|
| `kill -9` / power loss during a WAL append | The partial record fails its CRC and is truncated. The batch was never acknowledged, and none of it is applied |
| Crash after the append, before the in-memory apply | The record is replayed on restart. The client may not have seen the ack, so retrying the upsert is idempotent, because upsert is keyed by id |
| Crash during snapshot write | The temp file is ignored. The old snapshot plus the full WAL are still intact |
| Crash between snapshot rename and WAL truncation | WAL records with `seq <= last_seq` are skipped |
| Corruption in the *middle* of the WAL | Everything after the corruption is discarded, the same "tolerate a corrupt tail" policy as LevelDB. Not distinguishing mid-log corruption from a torn tail is a known limitation |
| Disk full | `write`/`fsync` raises, the write is not applied, and the client sees an error |
| `sync="none"` | Faster. A process crash loses nothing (the data is in the OS page cache), but an OS crash can lose recent acknowledged writes |

These behaviours are covered by tests. Hypothesis generates random operation sequences
followed by a simulated crash. It also truncates the WAL at random byte offsets and checks
that recovery yields the state after some prefix of the operations. A separate test SIGKILLs
a writer subprocess mid-stream (`tests/test_recovery.py`).

## Concurrency model

- Each collection has a **writer-preferring readers-writer lock**. Searches, gets and stats
  share it. Upserts, deletes and close take it exclusively. A waiting writer blocks new
  readers, so a steady stream of queries cannot starve writes.
- Server endpoints are synchronous functions that FastAPI runs on its thread pool, so several
  searches hold the read lock at once. The GIL serialises Python bytecode, but NumPy releases
  it inside matmuls and large array operations, so concurrent queries overlap partly rather
  than fully. Real CPU parallelism would need processes or a native core (see Roadmap).
- The `Database` registry has its own mutex. Collections are independent of each other.

## Alternatives considered

| Option | Why not (here) |
|---|---|
| **IVF-Flat / IVF-PQ** (FAISS) | IVF needs a training step (k-means) and degrades when the data drifts away from its centroids. PQ compresses memory 16-64x but needs codebook training and asymmetric distance tables. Both are excellent at billion scale. HNSW gives better recall per query at this scale, supports incremental inserts without retraining, and is the better learning artefact. PQ would be the next memory step after int8 (see Roadmap) |
| **DiskANN / Vamana** | A flat graph with long-range edges (via the α parameter), designed to serve from SSD with compressed vectors in RAM. It is the right design for datasets larger than memory. It needs a batch build (two passes) and careful I/O scheduling, which this in-memory scope does not need |
| **LSH** | Simple, with theoretical guarantees, but needs many hash tables to reach high recall. Graph methods dominate it on recall/QPS benchmarks |
| **Annoy (random-projection trees)** | Static index that must be rebuilt to add points |
| **Score-based hybrid fusion (e.g. `α·cos + (1-α)·bm25`)** | Needs per-query score normalisation, and BM25 scores are unbounded. RRF is robust without tuning |
| **SQLite/RocksDB for payload storage** | A real engine would use one. JSON inside the snapshot keeps the durability story self-contained and inspectable |
| **Rust/C++ core via PyO3** | It would make the project 10-100x faster but would hide the algorithms. It is the obvious next step (see README Roadmap) |

## Limitations (honest list)

- **Python performance ceiling.** Heap bookkeeping and the per-hop loop are interpreted.
  Build rate is a few hundred inserts/s at 128-d with `efConstruction=200`, and query latency
  is about a millisecond. At small N, NumPy brute force is *faster* than this HNSW (see
  RESULTS.md). The graph pays off as N grows, but the crossover point is far higher than it
  would be in C++.
- **Filter evaluation is O(N)** in Python per filtered query. There are no payload indexes yet.
- **Tombstone slots are never reclaimed.** After repair a deleted node is unreachable, but its
  vector slot remains until a future compaction feature rewrites the store.
- **Snapshots are full rewrites**, O(collection size) per snapshot, not incremental.
- **WAL appends are not group-committed.** Every batch pays its own `fsync`.
- **Single node, everything in RAM.**
