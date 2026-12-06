"""Distance metrics, vectorised with NumPy.

Every metric is expressed as a *distance* where smaller means more similar, so the
index code never needs to know which metric it is using:

* ``l2``     squared Euclidean distance (monotonic in true L2, avoids a sqrt).
* ``cosine`` ``1 - <a, b>`` on vectors normalised at write time, so a cosine search
  costs exactly one dot product per candidate.
* ``ip``     negative inner product (maximum inner product search).
"""

from enum import StrEnum

import numpy as np
import numpy.typing as npt

from quiver.errors import InvalidVectorError

FloatArray = npt.NDArray[np.float32]


class Metric(StrEnum):
    COSINE = "cosine"
    L2 = "l2"
    IP = "ip"


def as_matrix(vectors: npt.ArrayLike, dim: int, metric: Metric) -> FloatArray:
    """Validate a batch of vectors and return a C-contiguous float32 (n, dim) matrix.

    Cosine vectors are L2-normalised here, once, at the system boundary.
    """
    try:
        matrix = np.asarray(vectors, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise InvalidVectorError(f"vectors are not numeric: {exc}") from exc
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2 or matrix.shape[1] != dim:
        raise InvalidVectorError(f"expected vectors of dimension {dim}, got shape {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise InvalidVectorError("vectors must not contain NaN or infinity")
    if metric is Metric.COSINE:
        matrix = _normalize(matrix)
    return np.ascontiguousarray(matrix)


def as_vector(vector: npt.ArrayLike, dim: int, metric: Metric) -> FloatArray:
    """Validate a single vector; returns a 1-D float32 array."""
    row: FloatArray = as_matrix(vector, dim, metric)[0]
    return row


def _normalize(matrix: FloatArray) -> FloatArray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if (norms == 0).any():
        raise InvalidVectorError("zero vector has no direction under the cosine metric")
    normalized: FloatArray = (matrix / norms).astype(np.float32)
    return normalized


def distances(query: FloatArray, points: FloatArray, metric: Metric) -> FloatArray:
    """Distance from one ``query`` (dim,) to every row of ``points`` (n, dim)."""
    if metric is Metric.L2:
        diff = points - query
        sq: FloatArray = np.einsum("ij,ij->i", diff, diff)
        return sq
    dots: FloatArray = points @ query
    if metric is Metric.COSINE:
        return 1.0 - dots
    return -dots


def pairwise(points: FloatArray, metric: Metric) -> FloatArray:
    """Full (n, n) distance matrix between the rows of ``points``."""
    gram: FloatArray = points @ points.T
    if metric is Metric.L2:
        sq = np.diag(gram)
        return np.maximum(sq[:, None] + sq[None, :] - 2.0 * gram, 0.0)
    if metric is Metric.COSINE:
        return 1.0 - gram
    return -gram


def top_k(dists: FloatArray, k: int) -> npt.NDArray[np.intp]:
    """Indices of the ``k`` smallest distances, sorted ascending. O(n + k log k)."""
    n = dists.shape[0]
    if k >= n:
        return np.argsort(dists, kind="stable")
    part = np.argpartition(dists, k)[:k]
    return part[np.argsort(dists[part], kind="stable")]
