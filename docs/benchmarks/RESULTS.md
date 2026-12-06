# Benchmark results

Measured 2026-12-06 22:22 UTC on Darwin 25.2.0 (arm64), Python 3.12.10, NumPy 2.5.5. Single-threaded, sequential in-process queries; regenerate with `make bench`.

Datasets: synthetic-20k: 20,000 x 128-d, 500 queries, cosine; sift-small-10k: 10,000 x 128-d, 100 queries, l2.

## Build

| dataset | index | build (s) | inserts/s | vector memory |
|---|---|---:|---:|---:|
| synthetic-20k | hnsw-f32 | 54.24 | 369 | 9.77 MiB |
| synthetic-20k | hnsw-int8 | 76.66 | 261 | 2.44 MiB |
| sift-small-10k | hnsw-f32 | 25.76 | 388 | 4.88 MiB |
| sift-small-10k | hnsw-int8 | 33.54 | 298 | 1.22 MiB |

## Recall@10 vs throughput

| dataset | index | efSearch | recall@10 | QPS | p50 (ms) | p99 (ms) |
|---|---|---:|---:|---:|---:|---:|
| synthetic-20k | flat | - | 1.0000 | 2,450 | 0.41 | 0.654 |
| synthetic-20k | hnsw-f32 | 10 | 0.9192 | 4,477 | 0.219 | 0.357 |
| synthetic-20k | hnsw-f32 | 20 | 0.9866 | 3,028 | 0.318 | 0.563 |
| synthetic-20k | hnsw-f32 | 40 | 0.9990 | 1,934 | 0.504 | 0.811 |
| synthetic-20k | hnsw-f32 | 80 | 1.0000 | 1,174 | 0.843 | 1.063 |
| synthetic-20k | hnsw-f32 | 160 | 1.0000 | 577 | 1.691 | 2.546 |
| synthetic-20k | hnsw-f32 | 320 | 1.0000 | 303 | 3.282 | 3.846 |
| synthetic-20k | hnsw-int8 | 10 | 0.8868 | 2,971 | 0.323 | 0.636 |
| synthetic-20k | hnsw-int8 | 20 | 0.9410 | 2,096 | 0.467 | 0.647 |
| synthetic-20k | hnsw-int8 | 40 | 0.9506 | 1,313 | 0.751 | 0.929 |
| synthetic-20k | hnsw-int8 | 80 | 0.9508 | 768 | 1.286 | 1.608 |
| synthetic-20k | hnsw-int8 | 160 | 0.9508 | 388 | 2.555 | 3.084 |
| synthetic-20k | hnsw-int8 | 320 | 0.9508 | 187 | 5.146 | 8.457 |
| sift-small-10k | flat | - | 1.0000 | 796 | 1.183 | 1.961 |
| sift-small-10k | hnsw-f32 | 10 | 0.9370 | 4,300 | 0.225 | 0.43 |
| sift-small-10k | hnsw-f32 | 20 | 0.9800 | 3,033 | 0.324 | 0.456 |
| sift-small-10k | hnsw-f32 | 40 | 0.9960 | 1,751 | 0.552 | 0.807 |
| sift-small-10k | hnsw-f32 | 80 | 0.9980 | 1,011 | 0.981 | 1.345 |
| sift-small-10k | hnsw-f32 | 160 | 1.0000 | 587 | 1.735 | 2.352 |
| sift-small-10k | hnsw-f32 | 320 | 1.0000 | 322 | 3.159 | 3.776 |
| sift-small-10k | hnsw-int8 | 10 | 0.9190 | 3,153 | 0.312 | 0.468 |
| sift-small-10k | hnsw-int8 | 20 | 0.9550 | 2,140 | 0.459 | 0.586 |
| sift-small-10k | hnsw-int8 | 40 | 0.9690 | 1,302 | 0.765 | 0.992 |
| sift-small-10k | hnsw-int8 | 80 | 0.9720 | 731 | 1.38 | 1.573 |
| sift-small-10k | hnsw-int8 | 160 | 0.9730 | 414 | 2.451 | 2.827 |
| sift-small-10k | hnsw-int8 | 320 | 0.9730 | 226 | 4.508 | 5.26 |

## Filtered search (recall@10 against exact filtered ground truth)

| dataset | matching | strategy | recall | QPS | avg results returned |
|---|---:|---|---:|---:|---:|
| synthetic-20k | 1% | exact | 1.0000 | 99 | 10.0 |
| synthetic-20k | 1% | in_graph | 1.0000 | 20 | 10.0 |
| synthetic-20k | 1% | post | 0.0405 | 1,938 | 0.41 |
| synthetic-20k | 10% | exact | 1.0000 | 99 | 10.0 |
| synthetic-20k | 10% | in_graph | 0.9995 | 61 | 10.0 |
| synthetic-20k | 10% | post | 0.3865 | 1,821 | 3.87 |
| synthetic-20k | 50% | exact | 1.0000 | 91 | 10.0 |
| synthetic-20k | 50% | in_graph | 1.0000 | 89 | 10.0 |
| synthetic-20k | 50% | post | 0.9990 | 1,682 | 9.99 |
