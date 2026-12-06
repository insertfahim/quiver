"""Property: filtered search agrees with a brute-force oracle for arbitrary filters."""

import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from quiver import CollectionConfig, FilterStrategy, Metric, Point
from quiver.collection import Collection
from quiver.filters import parse_filter
from tests.test_filters import filters, payloads

N, DIM, K = 120, 8, 10


@settings(max_examples=50, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    docs=st.lists(payloads, min_size=N, max_size=N),
    expr=filters,
    seed=st.integers(0, 2**16),
)
def test_filtered_search_matches_oracle(
    docs: list[dict[str, Any]], expr: dict[str, Any], seed: int
) -> None:
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(N, DIM)).astype(np.float32)
    query = rng.normal(size=DIM).astype(np.float32)
    flt = parse_filter(expr)
    matching = [i for i in range(N) if flt.matches(docs[i])]
    oracle = sorted(matching, key=lambda i: (float(((vectors[i] - query) ** 2).sum()), i))[:K]

    with tempfile.TemporaryDirectory() as tmp:
        cfg = CollectionConfig(name="f", dim=DIM, metric=Metric.L2, ef_construction=32)
        coll = Collection.create(Path(tmp) / "f", cfg)
        coll.upsert([Point(str(i), vectors[i], docs[i]) for i in range(N)])

        exact = coll.search(query, K, filter=expr, strategy=FilterStrategy.EXACT)
        assert [int(h.id) for h in exact] == oracle

        for strategy in (FilterStrategy.IN_GRAPH, FilterStrategy.POST, FilterStrategy.AUTO):
            hits = coll.search(query, K, filter=expr, strategy=strategy, ef=N)
            assert all(flt.matches(h.payload) for h in hits)
            assert len(hits) <= min(K, len(matching))
        # with ef >= N the in-graph search visits every reachable node: exact on small data
        in_graph = coll.search(query, K, filter=expr, strategy=FilterStrategy.IN_GRAPH, ef=N)
        assert len(in_graph) == len(oracle)
