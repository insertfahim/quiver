import numpy as np
import pytest

from quiver.distance import Metric
from quiver.errors import InvalidConfigError, PointNotFoundError
from quiver.flat import FlatIndex
from quiver.hnsw import HNSWIndex, HNSWParams
from tests.conftest import clustered, recall_at_k

N, DIM, K = 3000, 32, 10


def _build(metric: Metric, n: int = N, **params: int) -> tuple[HNSWIndex, FlatIndex]:
    data = clustered(n, DIM, seed=7)
    hnsw = HNSWIndex(DIM, metric, HNSWParams(ef_construction=100, **params))
    flat = FlatIndex(DIM, metric)
    hnsw.add_batch(data)
    flat.add_batch(data)
    return hnsw, flat


def _recall(hnsw: HNSWIndex, flat: FlatIndex, queries: np.ndarray, ef: int) -> float:
    found = [set(hnsw.search(q, K, ef=ef)[0].tolist()) for q in queries]
    truth = [set(flat.search(q, K)[0].tolist()) for q in queries]
    return recall_at_k(found, truth)


@pytest.mark.parametrize("metric", [Metric.COSINE, Metric.L2])
def test_recall_vs_brute_force_meets_threshold(metric: Metric) -> None:
    hnsw, flat = _build(metric)
    queries = clustered(100, DIM, seed=99)
    assert _recall(hnsw, flat, queries, ef=64) >= 0.95


def test_inner_product_recall_needs_a_wider_beam() -> None:
    # Inner product is not a metric (no triangle inequality, a point is not its own
    # nearest neighbour), so high-norm "hub" vectors dominate every result list and
    # greedy routing needs a wider beam. Measured: ef=64 -> ~0.85, ef=200 -> ~0.94.
    hnsw, flat = _build(Metric.IP)
    queries = clustered(100, DIM, seed=99)
    assert _recall(hnsw, flat, queries, ef=64) < _recall(hnsw, flat, queries, ef=200)
    assert _recall(hnsw, flat, queries, ef=200) >= 0.92


def test_recall_increases_with_ef() -> None:
    hnsw, flat = _build(Metric.L2, m=4)
    queries = clustered(100, DIM, seed=5)
    low, high = _recall(hnsw, flat, queries, ef=10), _recall(hnsw, flat, queries, ef=200)
    assert high >= low
    assert high >= 0.9


def test_search_returns_sorted_distances_and_self_match() -> None:
    hnsw, _ = _build(Metric.COSINE, n=500)
    ids, dists = hnsw.search(hnsw.vector(42), K)
    assert ids[0] == 42
    assert np.all(np.diff(dists) >= 0)


def test_degree_bounds_are_respected() -> None:
    hnsw, _ = _build(Metric.L2, n=1000, m=8)
    arrays = hnsw.graph_arrays()
    levels = arrays["levels"]
    counts = arrays["link_counts"].tolist()
    pos = 0
    for level in levels:
        for layer in range(int(level) + 1):
            assert counts[pos] <= (16 if layer == 0 else 8)
            pos += 1


def test_empty_index_and_k_larger_than_size() -> None:
    hnsw = HNSWIndex(4, Metric.L2)
    assert hnsw.search([0, 0, 0, 1], 5)[0].size == 0
    hnsw.add_batch(np.eye(4))
    assert len(hnsw.search([0, 0, 0, 1], 10)[0]) == 4


def test_deleted_nodes_are_never_returned_and_recall_survives_repair() -> None:
    hnsw, flat = _build(Metric.L2, n=2000)
    rng = np.random.default_rng(3)
    doomed = rng.choice(2000, size=600, replace=False)
    for node in doomed:
        hnsw.mark_deleted(int(node))
    hnsw.repair()
    assert len(hnsw) == 1400
    assert hnsw.pending_repairs == 0
    allowed = np.ones(2000, dtype=bool)
    allowed[doomed] = False
    queries = clustered(100, DIM, seed=11)
    found = [set(hnsw.search(q, K, ef=64)[0].tolist()) for q in queries]
    truth = [set(flat.search(q, K, allowed=allowed)[0].tolist()) for q in queries]
    assert all(not (f & set(doomed.tolist())) for f in found)
    assert recall_at_k(found, truth) >= 0.93


def test_deleting_entry_point_and_everything() -> None:
    hnsw = HNSWIndex(3, Metric.L2, HNSWParams(repair_threshold=1.0))
    hnsw.add_batch(np.random.default_rng(0).normal(size=(50, 3)))
    for node in range(50):
        hnsw.mark_deleted(node)
    hnsw.repair()
    assert len(hnsw) == 0
    assert hnsw.search([0, 0, 0], 3)[0].size == 0
    new = hnsw.add([1, 1, 1])
    assert hnsw.search([1, 1, 1], 1)[0].tolist() == [new]


def test_double_delete_raises() -> None:
    hnsw = HNSWIndex(2, Metric.L2)
    hnsw.add([1, 2])
    hnsw.mark_deleted(0)
    with pytest.raises(PointNotFoundError):
        hnsw.mark_deleted(0)


def test_in_graph_filter_only_returns_allowed() -> None:
    hnsw, flat = _build(Metric.COSINE, n=2000)
    allowed = np.zeros(2000, dtype=bool)
    allowed[::3] = True
    queries = clustered(50, DIM, seed=8)
    found = [set(hnsw.search(q, K, ef=128, allowed=allowed)[0].tolist()) for q in queries]
    truth = [set(flat.search(q, K, allowed=allowed)[0].tolist()) for q in queries]
    assert all(allowed[list(f)].all() for f in found)
    assert recall_at_k(found, truth) >= 0.9


def test_graph_round_trips_through_arrays() -> None:
    hnsw, _ = _build(Metric.L2, n=500)
    hnsw.mark_deleted(3)
    clone = HNSWIndex(DIM, Metric.L2, hnsw.params, store=hnsw.store)
    clone.load_graph(hnsw.graph_arrays())
    q = clustered(1, DIM, seed=1)[0]
    assert clone.search(q, K)[0].tolist() == hnsw.search(q, K)[0].tolist()
    assert len(clone) == len(hnsw)


@pytest.mark.parametrize("kwargs", [{"m": 1}, {"ef_search": 0}, {"repair_threshold": 0.0}])
def test_invalid_params(kwargs: dict[str, float]) -> None:
    with pytest.raises(InvalidConfigError):
        HNSWParams(**kwargs)  # type: ignore[arg-type]
