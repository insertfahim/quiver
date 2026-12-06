"""Public data types shared by the engine, the server and the client."""

import re
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

import numpy.typing as npt

from quiver.distance import Metric
from quiver.errors import InvalidConfigError
from quiver.hnsw import HNSWParams

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


class Quantization(StrEnum):
    NONE = "none"
    INT8 = "int8"


class FilterStrategy(StrEnum):
    """How a metadata filter is combined with the ANN search (see docs/DESIGN.md).

    AUTO:      EXACT when few points match, IN_GRAPH otherwise.
    EXACT:     pre-filter, then brute-force scan the matching subset. Exact, O(matches).
    IN_GRAPH:  pre-filter into a mask; HNSW traverses everything but only collects
               matching nodes. Degrades when matches are rare.
    POST:      unfiltered ANN with an oversampled k, then drop non-matching hits.
               Cheapest, but can return fewer than k results for selective filters.
    """

    AUTO = "auto"
    EXACT = "exact"
    IN_GRAPH = "in_graph"
    POST = "post"


@dataclass(frozen=True)
class CollectionConfig:
    name: str
    dim: int
    metric: Metric = Metric.COSINE
    m: int = 16
    ef_construction: int = 200
    ef_search: int = 64
    quantization: Quantization = Quantization.NONE

    def __post_init__(self) -> None:
        if not _NAME.match(self.name):
            raise InvalidConfigError(
                "collection name must be 1-64 chars of letters, digits, '_' or '-'"
            )
        if not 1 <= self.dim <= 65_536:
            raise InvalidConfigError("dim must be between 1 and 65536")
        object.__setattr__(self, "metric", Metric(self.metric))
        object.__setattr__(self, "quantization", Quantization(self.quantization))
        self.hnsw_params()  # validates m / ef values

    def hnsw_params(self) -> HNSWParams:
        return HNSWParams(m=self.m, ef_construction=self.ef_construction, ef_search=self.ef_search)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "metric": str(self.metric), "quantization": str(self.quantization)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CollectionConfig":
        return cls(**data)


@dataclass(frozen=True)
class Point:
    id: str
    vector: npt.ArrayLike
    payload: dict[str, Any] = field(default_factory=dict)
    text: str | None = None


@dataclass(frozen=True)
class StoredPoint:
    id: str
    vector: list[float]
    payload: dict[str, Any]
    text: str | None


@dataclass(frozen=True)
class SearchHit:
    """``score`` is always higher-is-better: cosine similarity, inner product or
    negative squared L2 for vector search; BM25 for text; RRF for hybrid."""

    id: str
    score: float
    payload: dict[str, Any]
    text: str | None = None
