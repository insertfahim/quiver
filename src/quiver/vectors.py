"""Growable in-memory vector storage addressed by dense internal ids."""

from typing import Protocol

import numpy as np
import numpy.typing as npt

from quiver.distance import FloatArray

IdArray = npt.NDArray[np.intp] | list[int]


class VectorStore(Protocol):
    """Storage backend used by the HNSW graph. Ids are assigned densely from 0."""

    def __len__(self) -> int: ...

    def prepare(self, vectors: FloatArray) -> None:
        """Called with each batch before its rows are appended one at a time
        (lets stores pre-allocate or, for quantised stores, calibrate)."""
        ...

    def append(self, vectors: FloatArray) -> int:
        """Append rows; return the id of the first appended row."""
        ...

    def get(self, ids: IdArray) -> FloatArray:
        """Return float32 rows for ``ids`` (dequantised if necessary)."""
        ...

    @property
    def nbytes(self) -> int:
        """Bytes used by the stored vectors (excluding spare capacity)."""
        ...

    def to_arrays(self) -> dict[str, npt.NDArray[np.generic]]: ...


class Float32Store:
    """Full-precision storage in a capacity-doubling NumPy buffer (amortised O(1) append)."""

    def __init__(self, dim: int, initial_capacity: int = 1024) -> None:
        self.dim = dim
        self._data: FloatArray = np.empty((initial_capacity, dim), dtype=np.float32)
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def prepare(self, vectors: FloatArray) -> None:
        self._reserve(self._size + vectors.shape[0])

    def append(self, vectors: FloatArray) -> int:
        start = self._size
        self._reserve(start + vectors.shape[0])
        self._data[start : start + vectors.shape[0]] = vectors
        self._size += vectors.shape[0]
        return start

    def get(self, ids: IdArray) -> FloatArray:
        return self._data[ids]

    @property
    def nbytes(self) -> int:
        return self._size * self.dim * 4

    def to_arrays(self) -> dict[str, npt.NDArray[np.generic]]:
        return {"vectors": self._data[: self._size].copy()}

    @classmethod
    def from_arrays(cls, dim: int, arrays: dict[str, npt.NDArray[np.generic]]) -> "Float32Store":
        vectors = np.asarray(arrays["vectors"], dtype=np.float32)
        store = cls(dim, initial_capacity=max(1024, vectors.shape[0]))
        store.append(vectors)
        return store

    def _reserve(self, needed: int) -> None:
        capacity = self._data.shape[0]
        if needed <= capacity:
            return
        while capacity < needed:
            capacity *= 2
        grown = np.empty((capacity, self.dim), dtype=np.float32)
        grown[: self._size] = self._data[: self._size]
        self._data = grown
