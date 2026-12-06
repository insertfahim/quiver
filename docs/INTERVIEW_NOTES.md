# Interview notes

Talking points for walking through quiver. Every number quoted here comes from
`docs/benchmarks/RESULTS.md` or a test assertion. Nothing is extrapolated.

## The 60-second pitch

"quiver is an embeddable vector database I wrote from scratch in Python and NumPy. It has an
HNSW index with heuristic neighbour pruning and tombstone deletes, a BM25 inverted index
fused with vector results through Reciprocal Rank Fusion, metadata filtering with four
strategies, and durability through a CRC-framed write-ahead log plus atomic snapshots. I test
recovery by SIGKILLing a writer and by truncating the WAL at random byte offsets with
Hypothesis. I measure recall against brute force on synthetic data and on SIFT-small. It's
served over FastAPI with a typed SDK, a CLI and Prometheus metrics. The interesting parts are
the trade-offs: ef against latency, filter strategy against selectivity, and fsync against
throughput."

## Why HNSW works

- **Navigable small-world graphs.** If every node links to its near neighbours *and* there are
  some long-range links, greedy routing reaches any target in a small number of hops. A plain
  kNN graph has only short links, so greedy routing gets stuck in local minima and needs many
  hops.
- **The hierarchy is a skip list for graphs.** Upper layers are sparse (each holds about `1/M`
  of the nodes below), so their edges are long. The search drops down a layer whenever it
  stops improving. That gives roughly logarithmic hops: coarse routing on top, fine search on
  level 0.
- **The pruning heuristic is the underrated part.** A candidate is kept only if it is closer
  to the base node than to every neighbour already kept. That removes redundant edges that
  point the same way and keeps the "bridge" edges between clusters. Without it, clustered
  data such as real embeddings ends up with every edge inside one cluster, and the graph
  splits into islands.
- **Complexity.** A search is roughly `O(log N)` hops × `O(M · dim)` work per hop. Memory is
  `N · (dim · 4 + ~2M · 8)` bytes, which is vectors plus links (Python lists cost more).

## M / efConstruction / efSearch

| Knob | Increase it and... | Cost |
|---|---|---|
| `M` | better recall, especially at high dims and on clustered data | memory (links), slower build, more distances per hop |
| `efConstruction` | better graph quality, diminishing beyond about 200 | build time (roughly linear) |
| `efSearch` | higher recall | latency (roughly linear in ef) |

- `efSearch` is the only knob you can change at query time, so it is the recall/latency dial
  per request. `ef >= k` always holds.
- Measured on synthetic-20k (see RESULTS.md): recall@10 rises from ef=10 to ef=320 while QPS
  falls by more than an order of magnitude. Read the curve, not a single point.
- Rule of thumb: tune `M` for the dataset's intrinsic dimensionality, set `efConstruction` high
  once, and tune `efSearch` per latency budget.

## Filtered search pitfalls

1. **Post-filtering silently under-fills.** If 1% of points match and you ask for 4k
   candidates, you expect 0.04k matches. In the benchmark at 1% selectivity, post-filter
   recall collapses (see RESULTS.md). Fixing it by oversampling makes the cost depend on
   selectivity, which you don't know in advance.
2. **In-graph filtering breaks down at low selectivity.** The beam only collects matching
   nodes, so with rare matches it expands much of the graph before filling, and the latency
   approaches brute force. Worse, the paths to matching nodes may run only through
   non-matching ones. If traversal skipped non-matching nodes, the graph would disconnect,
   which is why quiver still *traverses* them.
3. **Pre-filtering plus brute force is exact**, and it is cheap exactly when in-graph search
   is expensive: when few points match.
4. **So choose per query based on estimated selectivity.** quiver's `auto` uses the exact match
   count, which it can afford because it builds the mask anyway. Production systems (Qdrant,
   Weaviate, Milvus) estimate cardinality from payload indexes and switch between brute force
   and filtered HNSW. Some add extra edges per filter value, as in Filtered-DiskANN.
5. **Filter evaluation cost.** quiver evaluates the predicate on every payload, O(N) Python.
   The fix is inverted/B-tree payload indexes producing roaring bitmaps, with the bitmap used
   as the mask.

## WAL ordering, and why each step matters

1. **Validate before logging.** A record that fails during replay would brick recovery.
2. **Append, then fsync, then apply in memory, then ack.** If you acknowledge before the fsync,
   a power loss loses acknowledged writes. If you apply before logging, a reader can see a
   write that then disappears after a crash (a "phantom" read).
3. **One record per batch** makes batches atomic. The CRC covers the whole batch, so a torn
   batch is discarded entirely. The SIGKILL test asserts that the point count is always a
   multiple of the batch size.
4. **Truncate the torn tail during recovery.** Otherwise new appends land after the garbage
   and a later replay stops before reaching them, so you lose data on the *second* crash.
5. **Sequence numbers in records and in the snapshot** make "snapshot written, WAL not
   truncated" idempotent.
6. **Atomic snapshot**: write the temp file, fsync it, rename it, then fsync the *directory*.
   The rename itself lives in directory metadata, so it is not durable without the directory
   fsync.
7. Trade-off: `fsync` per batch caps write throughput. The standard fix is **group commit**
   (batch fsyncs across concurrent writers), and the cheaper option is `sync="none"`, which
   survives process crashes but not OS crashes.

## Concurrency

- Writer-preferring RW lock: concurrent readers, exclusive writers, and no writer starvation.
- The GIL is the honest caveat. NumPy releases it inside BLAS and large array operations, so
  searches overlap partly. For true parallelism: multiple processes (shard by collection or
  by id range), or a native core that releases the GIL for the whole search.
- What a production system does instead: lock-free reads through immutable segments, as in
  Lucene/Qdrant. Writes go to a small mutable segment, which is sealed and merged in the
  background. Readers take a snapshot of the segment list and never block.

## Scaling to billions of vectors

Back-of-envelope: 1B × 768-d float32 vectors take about 3 TB for vectors alone, plus about
100+ GB for an M=16 graph. That does not fit on one machine, so:

1. **Compress.** Product Quantization (e.g. 96 bytes per vector), or int8 plus re-ranking. Keep
   compressed codes in RAM and full vectors on SSD for re-ranking the top candidates.
2. **Go to disk.** DiskANN/Vamana keeps the graph and full vectors on NVMe and PQ codes in RAM,
   with about one SSD read per hop. That serves around 1B vectors per node at high recall.
3. **Shard.** Partition by hash (even load, but every query fans out to every shard) or by
   IVF-style clustering (route each query to a few shards, which is cheaper but costs recall
   at partition boundaries). Scatter-gather: each shard returns a local top-k, and the
   coordinator merges them. Merging is exact for top-k when every shard returns k.
4. **Replicate** each shard for read QPS and availability. The WAL becomes a replicated log
   (Raft, or Kafka as the log), and replicas apply it.
5. **Segment architecture** for writes: an append-only mutable segment, immutable HNSW
   segments built in the background, merges with tombstone compaction, and a per-shard
   segment list swapped atomically.
6. **Tail latency** with fan-out: hedged requests, partial results with a deadline, and
   co-locating hot shards.

## Likely questions (with short answers)

**Why not just use FAISS?** For production I would. This project is about understanding what
FAISS and hnswlib do, and about measuring the trade-offs myself.

**How do you know your HNSW is correct?** Recall is tested against brute force for every
metric, there are degree-bound and self-match tests, recall must improve as ef grows,
deleted points are never returned, and recall must survive deleting 30% of the points.

**What happens on delete?** A tombstone is set immediately, and traversal still passes through
the node. A batched repair then rewires every in-neighbour to the deleted node's live
neighbours using the pruning heuristic, and isolates the node. I batch it because finding
in-neighbours needs a full scan (the graph is directed and stores no reverse edges).

**Why does inner product need a larger ef?** IP is not a metric. There is no triangle
inequality, and large-norm vectors are close to everything (hubs). Greedy routing needs a
wider beam. The test shows recall@10 of about 0.85 at ef=64 and about 0.94 at ef=200. The
alternative is the MIPS-to-L2 reduction: add a dimension `sqrt(max_norm² - |x|²)`. That needs
the maximum norm up front, which conflicts with incremental inserts.

**Why RRF rather than a weighted score sum?** BM25 scores are unbounded and their distribution
depends on the query. Cosine similarity lives in [-1, 1]. A weighted sum needs normalisation,
and the normalisation itself has to be tuned. RRF uses ranks only, needs no tuning, and is
robust. The cost is that it ignores how confident each ranker is.

**What is the cost of int8 quantisation?** 4x less vector memory, with recall measured per ef
in RESULTS.md. Without re-ranking, recall plateaus below float32's ceiling because
quantisation error reorders near-ties. The fix is to over-fetch and re-rank with full
vectors.

**How would you make it 50x faster?** Move `search_layer` and the distance kernels to Rust or
C++ with SIMD, store links in a flat `int32[N, 2M]` array instead of Python lists, use a
visited-list pool (epoch-tagged arrays, not a Python set), batch queries, and prefetch.
That is what hnswlib does.

**How are torn writes detected?** Length prefix plus CRC-32 over the payload. Replay stops at
the first invalid frame and truncates there. A property test truncates or bit-flips at every
kind of offset.

**Brute force is faster than your HNSW at 2k points. Why?** A brute-force scan is one BLAS
matmul, while HNSW does hundreds of tiny NumPy calls with Python overhead between them. The
graph wins once N is large enough that touching about `ef · M` vectors beats touching all N.
In Python that crossover point is much further out than in C++. Being able to explain that
is more useful than hiding it.

**What would you change for production?** Payload indexes, segment-based storage with
compaction, group commit, re-ranking for quantised vectors, a native core, auth and quotas
on the API, and replication.
