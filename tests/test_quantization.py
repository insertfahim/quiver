import numpy as np

from quiver.distance import Metric
from quiver.flat import FlatIndex
from quiver.hnsw import HNSWIndex, HNSWParams
from quiver.quantization import Int8Store, ScalarQuantizer
from tests.conftest import clustered, recall_at_k


def test_round_trip_error_is_bounded_by_half_a_step() -> None:
    data = clustered(500, 16, seed=1)
    sq = ScalarQuantizer.fit(data)
    err = np.abs(sq.decode(sq.encode(data)) - data)
    assert (err <= sq.scale / 2 + 1e-5).all()


def test_out_of_range_values_are_clipped() -> None:
    sq = ScalarQuantizer.fit(np.array([[0.0], [1.0]], dtype=np.float32))
    codes = sq.encode(np.array([[-5.0], [5.0]], dtype=np.float32))
    assert codes.ravel().tolist() == [-128, 127]


def test_int8_store_uses_a_quarter_of_the_memory() -> None:
    data = clustered(1000, 64, seed=2)
    store = Int8Store(64)
    store.prepare(data)
    store.append(data)
    assert store.nbytes < data.nbytes / 3.9


def test_quantised_hnsw_keeps_high_recall() -> None:
    data = clustered(2000, 32, seed=3)
    queries = clustered(100, 32, seed=4)
    index = HNSWIndex(32, Metric.L2, HNSWParams(ef_construction=100), store=Int8Store(32))
    index.add_batch(data)
    flat = FlatIndex(32, Metric.L2)
    flat.add_batch(data)
    found = [set(index.search(q, 10, ef=64)[0].tolist()) for q in queries]
    truth = [set(flat.search(q, 10)[0].tolist()) for q in queries]
    assert recall_at_k(found, truth) >= 0.9


def test_store_round_trips_through_arrays() -> None:
    data = clustered(10, 8, seed=5)
    store = Int8Store(8)
    store.append(data)
    clone = Int8Store.from_arrays(8, store.to_arrays())
    np.testing.assert_array_equal(clone.get([0, 9]), store.get([0, 9]))
