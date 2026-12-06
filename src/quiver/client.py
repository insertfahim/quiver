"""Typed HTTP client for a quiver server.

from quiver.client import QuiverClient
with QuiverClient("http://localhost:8000") as qc:
    qc.create_collection("docs", dim=384)
    qc.upsert("docs", [Point("a", vec, {"lang": "en"}, "some text")])
    hits = qc.search("docs", vec, k=5, filter={"lang": "en"})
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Self

import httpx
import numpy as np
import numpy.typing as npt

from quiver.distance import Metric
from quiver.errors import QuiverError
from quiver.models import FilterStrategy, Point, Quantization, SearchHit, StoredPoint


class QuiverAPIError(QuiverError):
    """The server answered with a non-2xx status."""

    def __init__(self, status_code: int, error: str, detail: Any) -> None:
        super().__init__(f"{status_code} {error}: {detail}")
        self.status_code = status_code
        self.error = error
        self.detail = detail


@dataclass(frozen=True)
class CollectionInfo:
    name: str
    count: int
    tombstones: int
    pending_repairs: int
    vector_bytes: int
    last_seq: int
    wal_records_since_snapshot: int
    config: dict[str, Any]


@dataclass(frozen=True)
class SearchResult:
    hits: list[SearchHit]
    took_ms: float


class QuiverClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        *,
        timeout: float = 30.0,
        http: httpx.Client | None = None,
    ) -> None:
        self._owns_http = http is None
        self._http = http or httpx.Client(base_url=base_url, timeout=timeout)

    def close(self) -> None:
        """Close the underlying connection pool, unless it was passed in by the caller."""
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ collections
    def health(self) -> dict[str, str]:
        result: dict[str, str] = self._request("GET", "/healthz")
        return result

    def list_collections(self) -> list[str]:
        result: list[str] = self._request("GET", "/collections")
        return result

    def create_collection(
        self,
        name: str,
        dim: int,
        *,
        metric: Metric | str = Metric.COSINE,
        m: int = 16,
        ef_construction: int = 200,
        ef_search: int = 64,
        quantization: Quantization | str = Quantization.NONE,
    ) -> CollectionInfo:
        body = {
            "name": name,
            "dim": dim,
            "metric": str(metric),
            "m": m,
            "ef_construction": ef_construction,
            "ef_search": ef_search,
            "quantization": str(quantization),
        }
        return CollectionInfo(**self._request("POST", "/collections", json=body))

    def get_collection(self, name: str) -> CollectionInfo:
        return CollectionInfo(**self._request("GET", f"/collections/{name}"))

    def drop_collection(self, name: str) -> None:
        self._request("DELETE", f"/collections/{name}")

    def snapshot(self, name: str) -> None:
        self._request("POST", f"/collections/{name}/snapshot")

    # ------------------------------------------------------------------ points
    def upsert(self, name: str, points: Sequence[Point]) -> int:
        body = {
            "points": [
                {"id": p.id, "vector": _as_list(p.vector), "payload": p.payload, "text": p.text}
                for p in points
            ]
        }
        count: int = self._request("PUT", f"/collections/{name}/points", json=body)["count"]
        return count

    def delete(self, name: str, ids: Sequence[str]) -> int:
        body = {"ids": list(ids)}
        count: int = self._request("POST", f"/collections/{name}/points/delete", json=body)["count"]
        return count

    def get(self, name: str, point_id: str) -> StoredPoint:
        return StoredPoint(**self._request("GET", f"/collections/{name}/points/{point_id}"))

    # ------------------------------------------------------------------ search
    def search(
        self,
        name: str,
        vector: npt.ArrayLike,
        k: int = 10,
        *,
        filter: dict[str, Any] | None = None,
        ef: int | None = None,
        strategy: FilterStrategy = FilterStrategy.AUTO,
    ) -> SearchResult:
        body = {
            "vector": _as_list(vector),
            "k": k,
            "filter": filter,
            "ef": ef,
            "strategy": str(strategy),
        }
        return self._search(f"/collections/{name}/search", body)

    def text_search(
        self, name: str, query: str, k: int = 10, *, filter: dict[str, Any] | None = None
    ) -> SearchResult:
        return self._search(
            f"/collections/{name}/text-search", {"query": query, "k": k, "filter": filter}
        )

    def hybrid_search(
        self,
        name: str,
        vector: npt.ArrayLike,
        query: str,
        k: int = 10,
        *,
        filter: dict[str, Any] | None = None,
        rrf_k: int = 60,
        vector_weight: float = 1.0,
        text_weight: float = 1.0,
    ) -> SearchResult:
        body = {
            "vector": _as_list(vector),
            "query": query,
            "k": k,
            "filter": filter,
            "rrf_k": rrf_k,
            "vector_weight": vector_weight,
            "text_weight": text_weight,
        }
        return self._search(f"/collections/{name}/hybrid-search", body)

    # ------------------------------------------------------------------ plumbing
    def _search(self, path: str, body: dict[str, Any]) -> SearchResult:
        data = self._request("POST", path, json=body)
        return SearchResult(hits=[SearchHit(**h) for h in data["hits"]], took_ms=data["took_ms"])

    def _request(self, method: str, path: str, json: Any = None) -> Any:
        response = self._http.request(method, path, json=json)
        if response.is_success:
            return response.json() if response.content else None
        try:
            data = response.json()
        except ValueError:
            data = {"detail": response.text}
        error = data.get("error", "HTTPError") if isinstance(data, dict) else "HTTPError"
        detail = data.get("detail", data) if isinstance(data, dict) else data
        raise QuiverAPIError(response.status_code, error, detail)


def _as_list(vector: npt.ArrayLike) -> list[float]:
    values: list[float] = np.asarray(vector, dtype=np.float32).ravel().tolist()
    return values
