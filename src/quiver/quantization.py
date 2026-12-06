"""Int8 scalar quantisation: 4x less vector memory for a small recall cost.

Each dimension ``j`` is mapped affinely from ``[lo_j, hi_j]`` onto the 256 int8 codes:

    code = round((x - lo) / scale) - 128,  scale = (hi - lo) / 255
    x'   = (code + 128) * scale + lo

The per-dimension range is calibrated from the first batch written to the store; later
values outside that range are clipped. Only the int8 codes are kept (the original
float32 vectors are discarded), so distances are computed on dequantised vectors and
there is no exact re-ranking stage. See docs/DESIGN.md for the recall/memory numbers.
"""

import numpy as np
import numpy.typing as npt

from quiver.distance import FloatArray
from quiver.vectors import IdArray

Int8Array = npt.NDArray[np.int8]


class ScalarQuantizer:
    def __init__(self, lo: FloatArray, scale: FloatArray) -> None:
        self.lo = lo.astype(np.float32)
        self.scale = scale.astype(np.float32)

    @classmethod
    def fit(cls, sample: FloatArray) -> "ScalarQuantizer":
        lo = sample.min(axis=0)
        hi = sample.max(axis=0)
        scale = (hi - lo) / 255.0
        return cls(lo, np.where(scale > 0, scale, 1.0))

    def encode(self, vectors: FloatArray) -> Int8Array:
        codes = np.rint((vectors - self.lo) / self.scale) - 128
        clipped: Int8Array = np.clip(codes, -128, 127).astype(np.int8)
        return clipped

    def decode(self, codes: Int8Array) -> FloatArray:
        decoded: FloatArray = (codes.astype(np.float32) + 128.0) * self.scale + self.lo
        return decoded


class Int8Store:
    """VectorStore holding int8 codes; :meth:`get` returns dequantised float32 rows."""

    def __init__(self, dim: int, initial_capacity: int = 1024) -> None:
        self.dim = dim
        self.quantizer: ScalarQuantizer | None = None
        self._codes: Int8Array = np.empty((initial_capacity, dim), dtype=np.int8)
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def prepare(self, vectors: FloatArray) -> None:
        if self.quantizer is None:
            self.quantizer = ScalarQuantizer.fit(vectors)
        self._reserve(self._size + vectors.shape[0])

    def append(self, vectors: FloatArray) -> int:
        if self.quantizer is None:
            self.prepare(vectors)
        assert self.quantizer is not None
        start = self._size
        self._reserve(start + vectors.shape[0])
        self._codes[start : start + vectors.shape[0]] = self.quantizer.encode(vectors)
        self._size += vectors.shape[0]
        return start

    def get(self, ids: IdArray) -> FloatArray:
        assert self.quantizer is not None, "get() before any vector was stored"
        return self.quantizer.decode(self._codes[ids])

    @property
    def nbytes(self) -> int:
        return self._size * self.dim + (2 * self.dim * 4 if self.quantizer else 0)

    def to_arrays(self) -> dict[str, npt.NDArray[np.generic]]:
        arrays: dict[str, npt.NDArray[np.generic]] = {"codes": self._codes[: self._size].copy()}
        if self.quantizer is not None:
            arrays["sq_lo"] = self.quantizer.lo
            arrays["sq_scale"] = self.quantizer.scale
        return arrays

    @classmethod
    def from_arrays(cls, dim: int, arrays: dict[str, npt.NDArray[np.generic]]) -> "Int8Store":
        codes = np.asarray(arrays["codes"], dtype=np.int8)
        store = cls(dim, initial_capacity=max(1024, codes.shape[0]))
        if "sq_lo" in arrays:
            store.quantizer = ScalarQuantizer(
                np.asarray(arrays["sq_lo"], dtype=np.float32),
                np.asarray(arrays["sq_scale"], dtype=np.float32),
            )
        store._codes[: codes.shape[0]] = codes
        store._size = codes.shape[0]
        return store

    def _reserve(self, needed: int) -> None:
        capacity = self._codes.shape[0]
        if needed <= capacity:
            return
        while capacity < needed:
            capacity *= 2
        grown = np.empty((capacity, self.dim), dtype=np.int8)
        grown[: self._size] = self._codes[: self._size]
        self._codes = grown
