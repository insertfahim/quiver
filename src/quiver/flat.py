"""Exact brute-force index. Ground truth for recall measurement and tests."""

import numpy as np
import numpy.typing as npt

from quiver.distance import FloatArray, Metric, as_matrix, as_vector, distances, top_k


class FlatIndex:
    """Stores every vector and scans all of them per query: exact, O(n * dim)."""

    def __init__(self, dim: int, metric: Metric = Metric.COSINE) -> None:
        self.dim = dim
        self.metric = metric
        self._vectors: FloatArray = np.empty((0, dim), dtype=np.float32)

    def __len__(self) -> int:
        return int(self._vectors.shape[0])

    def add_batch(self, vectors: npt.ArrayLike) -> list[int]:
        matrix = as_matrix(vectors, self.dim, self.metric)
        start = len(self)
        self._vectors = np.vstack([self._vectors, matrix])
        return list(range(start, start + matrix.shape[0]))

    def search(
        self,
        query: npt.ArrayLike,
        k: int,
        allowed: npt.NDArray[np.bool_] | None = None,
    ) -> tuple[npt.NDArray[np.intp], FloatArray]:
        """Return (ids, distances) of the ``k`` nearest vectors, optionally restricted
        to ids where ``allowed`` is True."""
        q = as_vector(query, self.dim, self.metric)
        dists = distances(q, self._vectors, self.metric)
        if allowed is not None:
            dists = np.where(allowed[: len(self)], dists, np.inf).astype(np.float32)
            k = min(k, int(allowed[: len(self)].sum()))
        order = top_k(dists, k)
        return order, dists[order]
