"""Request/response models for the REST API (validated by pydantic at the boundary)."""

from typing import Any

from pydantic import BaseModel, Field

from quiver.distance import Metric
from quiver.models import FilterStrategy, Quantization

MAX_BATCH = 10_000


class CreateCollection(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    dim: int = Field(ge=1, le=65_536)
    metric: Metric = Metric.COSINE
    m: int = Field(default=16, ge=2, le=128)
    ef_construction: int = Field(default=200, ge=1, le=4096)
    ef_search: int = Field(default=64, ge=1, le=4096)
    quantization: Quantization = Quantization.NONE


class CollectionInfo(BaseModel):
    name: str
    count: int
    tombstones: int
    pending_repairs: int
    vector_bytes: int
    last_seq: int
    wal_records_since_snapshot: int
    config: dict[str, Any]


class PointIn(BaseModel):
    id: str = Field(min_length=1, max_length=256)
    vector: list[float]
    payload: dict[str, Any] = Field(default_factory=dict)
    text: str | None = None


class PointOut(PointIn):
    pass


class UpsertRequest(BaseModel):
    points: list[PointIn] = Field(min_length=1, max_length=MAX_BATCH)


class DeleteRequest(BaseModel):
    ids: list[str] = Field(min_length=1, max_length=MAX_BATCH)


class WriteResult(BaseModel):
    count: int


class _SearchBase(BaseModel):
    k: int = Field(default=10, ge=1, le=10_000)
    filter: dict[str, Any] | None = None


class SearchRequest(_SearchBase):
    vector: list[float]
    ef: int | None = Field(default=None, ge=1, le=10_000)
    strategy: FilterStrategy = FilterStrategy.AUTO


class TextSearchRequest(_SearchBase):
    query: str = Field(min_length=1)


class HybridSearchRequest(_SearchBase):
    vector: list[float]
    query: str = Field(min_length=1)
    ef: int | None = Field(default=None, ge=1, le=10_000)
    rrf_k: int = Field(default=60, ge=1)
    vector_weight: float = Field(default=1.0, ge=0)
    text_weight: float = Field(default=1.0, ge=0)


class Hit(BaseModel):
    id: str
    score: float
    payload: dict[str, Any]
    text: str | None = None


class SearchResponse(BaseModel):
    hits: list[Hit]
    took_ms: float
