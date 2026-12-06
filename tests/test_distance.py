import numpy as np
import pytest

from quiver.distance import Metric, as_matrix, distances, pairwise, top_k
from quiver.errors import InvalidVectorError


def test_cosine_vectors_are_normalised_at_the_boundary() -> None:
    m = as_matrix([[3.0, 4.0]], 2, Metric.COSINE)
    np.testing.assert_allclose(np.linalg.norm(m, axis=1), [1.0], rtol=1e-6)


@pytest.mark.parametrize("bad", [[[1.0, np.nan]], [[np.inf, 1.0]], [[1.0, 2.0, 3.0]], "abc"])
def test_invalid_vectors_are_rejected(bad: object) -> None:
    with pytest.raises(InvalidVectorError):
        as_matrix(bad, 2, Metric.L2)  # type: ignore[arg-type]


def test_zero_vector_rejected_for_cosine_only() -> None:
    as_matrix([[0.0, 0.0]], 2, Metric.L2)
    with pytest.raises(InvalidVectorError):
        as_matrix([[0.0, 0.0]], 2, Metric.COSINE)


@pytest.mark.parametrize("metric", list(Metric))
def test_distances_match_naive_definitions(metric: Metric, rng: np.random.Generator) -> None:
    pts = as_matrix(rng.normal(size=(20, 8)), 8, metric)
    q = pts[0]
    got = distances(q, pts, metric)
    if metric is Metric.L2:
        want = ((pts - q) ** 2).sum(axis=1)
    elif metric is Metric.COSINE:
        want = 1 - pts @ q
    else:
        want = -(pts @ q)
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
    full = pairwise(pts, metric)
    np.testing.assert_allclose(full[0], want, rtol=1e-4, atol=1e-4)


def test_top_k_returns_sorted_smallest() -> None:
    d = np.array([5, 1, 4, 2, 3], dtype=np.float32)
    assert top_k(d, 3).tolist() == [1, 3, 4]
    assert top_k(d, 10).tolist() == [1, 3, 4, 2, 0]
