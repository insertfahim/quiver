"""A durable collection: HNSW + BM25 + payloads, guarded by a WAL and snapshots.

Directory layout::

    <collection>/config.json    immutable collection config (written once, atomically)
    <collection>/snapshot.npz   last snapshot: vectors, graph, ids, payloads, texts
    <collection>/wal.log        mutations after the snapshot

Write path (under the exclusive lock): validate -> append to WAL (+fsync) -> apply in
memory -> maybe snapshot. Validation happens *before* logging so the WAL never holds a
record that cannot be applied during replay.

Recovery: load the snapshot (if any), then replay WAL records whose sequence number is
greater than the snapshot's ``last_seq``. Sequence numbers make the snapshot-then-reset
step idempotent: a crash between writing the snapshot and truncating the WAL just
re-reads records that are skipped.
"""

import json
import logging
import threading
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from quiver.bm25 import BM25Index
from quiver.distance import FloatArray, Metric, as_matrix
from quiver.errors import (
    InvalidConfigError,
    InvalidPointError,
    InvalidRequestError,
    PointNotFoundError,
    QuiverError,
)
from quiver.filters import Filter, parse_filter
from quiver.fusion import reciprocal_rank_fusion
from quiver.hnsw import BoolArray, HNSWIndex, IntArray
from quiver.models import (
    CollectionConfig,
    FilterStrategy,
    Point,
    Quantization,
    SearchHit,
    StoredPoint,
)
from quiver.quantization import Int8Store
from quiver.rwlock import RWLock
from quiver.snapshot import Arrays, load_snapshot, save_snapshot, write_atomic
from quiver.vectors import Float32Store, VectorStore
from quiver.wal import Op, SyncMode, WalRecord, WriteAheadLog

log = logging.getLogger(__name__)

CONFIG_FILE = "config.json"
SNAPSHOT_FILE = "snapshot.npz"
WAL_FILE = "wal.log"
SNAPSHOT_FORMAT = 1

EXACT_SCAN_THRESHOLD = 5_000  # AUTO strategy brute-forces filters matching <= this many
POST_FILTER_OVERSAMPLE = 4
HYBRID_MIN_CANDIDATES = 50
MAX_ID_LENGTH = 256
MAX_K = 10_000


class Collection:
    """Use :meth:`create` or :meth:`open`; the constructor does not touch disk."""

    def __init__(
        self,
        path: Path,
        config: CollectionConfig,
        *,
        sync: SyncMode = "always",
        snapshot_every: int = 10_000,
    ) -> None:
        if snapshot_every < 1:
            raise InvalidConfigError("snapshot_every must be >= 1")
        self.path = path
        self.config = config
        self.snapshot_every = snapshot_every
        self._lock = RWLock()
        self._snapshot_mutex = threading.Lock()
        self._index = HNSWIndex(config.dim, config.metric, config.hnsw_params(), _new_store(config))
        self._bm25 = BM25Index()
        self._ext_to_int: dict[str, int] = {}
        self._int_to_ext: list[str | None] = []
        self._payloads: list[dict[str, Any] | None] = []
        self._texts: list[str | None] = []
        self._last_seq = 0
        self._ops_since_snapshot = 0
        self._wal = WriteAheadLog(path / WAL_FILE, sync)
        self._closed = False

    # ------------------------------------------------------------------ lifecycle
    @classmethod
    def create(cls, path: Path, config: CollectionConfig, **options: Any) -> "Collection":
        path.mkdir(parents=True, exist_ok=False)
        write_atomic(path / CONFIG_FILE, json.dumps(config.to_dict()).encode())
        collection = cls(path, config, **options)
        collection._wal.recover()
        return collection

    @classmethod
    def open(cls, path: Path, **options: Any) -> "Collection":
        config = CollectionConfig.from_dict(json.loads((path / CONFIG_FILE).read_text()))
        collection = cls(path, config, **options)
        collection._recover()
        return collection

    def close(self) -> None:
        """Snapshot outstanding WAL records and release the log file."""
        with self._lock.write():
            if self._closed:
                return
            if self._ops_since_snapshot:
                self._write_snapshot()
            self._wal.close()
            self._closed = True

    def snapshot(self) -> None:
        """Persist a snapshot and truncate the WAL. Concurrent searches keep running."""
        with self._lock.read():
            self._check_open()
            self._write_snapshot()

    # ------------------------------------------------------------------ writes
    def upsert(self, points: Sequence[Point]) -> int:
        """Insert or replace points atomically (one WAL record per batch)."""
        unique = list({p.id: p for p in points}.values())  # last write wins in a batch
        if not unique:
            return 0
        header = {
            "ids": [_validate_id(p.id) for p in unique],
            "payloads": [_validate_payload(p.payload) for p in unique],
            "texts": [_validate_text(p.text) for p in unique],
            "dim": self.config.dim,
        }
        vectors: list[Any] = [p.vector for p in unique]
        matrix = as_matrix(vectors, self.config.dim, self.config.metric)
        with self._lock.write():
            self._check_open()
            self._log_and_apply(Op.UPSERT, header, matrix)
        return len(unique)

    def delete(self, ids: Iterable[str]) -> int:
        """Delete points by id; unknown ids are ignored. Returns the number deleted."""
        wanted = list(dict.fromkeys(ids))
        with self._lock.write():
            self._check_open()
            present = [i for i in wanted if i in self._ext_to_int]
            if present:
                self._log_and_apply(Op.DELETE, {"ids": present}, None)
        return len(present)

    def _log_and_apply(self, op: Op, header: dict[str, Any], vectors: FloatArray | None) -> None:
        record = WalRecord(self._last_seq + 1, op, header, vectors)
        self._wal.append(record)  # durable before it is visible
        self._apply(record)
        self._ops_since_snapshot += 1
        if self._ops_since_snapshot >= self.snapshot_every:
            self._write_snapshot()

    def _apply(self, record: WalRecord) -> None:
        ids: list[str] = record.header["ids"]
        if record.op is Op.UPSERT:
            assert record.vectors is not None
            self._apply_upsert(
                ids, record.vectors, record.header["payloads"], record.header["texts"]
            )
        else:
            for ext_id in ids:
                self._remove(ext_id)
        self._last_seq = record.seq

    def _apply_upsert(
        self,
        ids: list[str],
        vectors: FloatArray,
        payloads: list[dict[str, Any]],
        texts: list[str | None],
    ) -> None:
        for ext_id in ids:
            if ext_id in self._ext_to_int:
                self._remove(ext_id)
        internal_ids = self._index.add_batch(vectors)
        for ext_id, node, payload, text in zip(ids, internal_ids, payloads, texts, strict=True):
            self._ext_to_int[ext_id] = node
            self._int_to_ext.append(ext_id)
            self._payloads.append(payload)
            self._texts.append(text)
            if text:
                self._bm25.add(node, text)

    def _remove(self, ext_id: str) -> None:
        node = self._ext_to_int.pop(ext_id)
        self._index.mark_deleted(node)
        self._bm25.remove(node)
        self._int_to_ext[node] = None
        self._payloads[node] = None
        self._texts[node] = None

    # ------------------------------------------------------------------ reads
    def __len__(self) -> int:
        with self._lock.read():
            return len(self._ext_to_int)

    def get(self, ext_id: str) -> StoredPoint:
        with self._lock.read():
            node = self._ext_to_int.get(ext_id)
            if node is None:
                raise PointNotFoundError(f"point {ext_id!r} not found")
            return StoredPoint(
                id=ext_id,
                vector=self._index.vector(node).tolist(),
                payload=dict(self._payloads[node] or {}),
                text=self._texts[node],
            )

    def search(
        self,
        vector: npt.ArrayLike,
        k: int = 10,
        *,
        filter: dict[str, Any] | None = None,
        ef: int | None = None,
        strategy: FilterStrategy = FilterStrategy.AUTO,
    ) -> list[SearchHit]:
        _validate_k(k)
        flt = None if filter is None else parse_filter(filter)
        with self._lock.read():
            mask = None if flt is None or strategy is FilterStrategy.POST else self._mask(flt)
            ids, dists = self._vector_candidates(
                vector, k, flt=flt, mask=mask, ef=ef, strategy=strategy
            )
            return [
                self._hit(int(i), self._similarity(float(d)))
                for i, d in zip(ids, dists, strict=True)
            ]

    def text_search(
        self, query: str, k: int = 10, *, filter: dict[str, Any] | None = None
    ) -> list[SearchHit]:
        _validate_k(k)
        flt = None if filter is None else parse_filter(filter)
        with self._lock.read():
            mask = None if flt is None else self._mask(flt)
            return [self._hit(i, s) for i, s in self._bm25.search(query, k, mask)]

    def hybrid_search(
        self,
        vector: npt.ArrayLike,
        query: str,
        k: int = 10,
        *,
        filter: dict[str, Any] | None = None,
        ef: int | None = None,
        rrf_k: int = 60,
        vector_weight: float = 1.0,
        text_weight: float = 1.0,
    ) -> list[SearchHit]:
        """Vector top-N and BM25 top-N, fused with Reciprocal Rank Fusion."""
        _validate_k(k)
        flt = None if filter is None else parse_filter(filter)
        depth = max(POST_FILTER_OVERSAMPLE * k, HYBRID_MIN_CANDIDATES)
        with self._lock.read():
            mask = None if flt is None else self._mask(flt)
            vec_ids, _ = self._vector_candidates(
                vector, depth, flt=flt, mask=mask, ef=ef, strategy=FilterStrategy.AUTO
            )
            text_ids = [doc for doc, _ in self._bm25.search(query, depth, mask)]
            fused = reciprocal_rank_fusion(
                [vec_ids.tolist(), text_ids], k=rrf_k, weights=[vector_weight, text_weight]
            )
            return [self._hit(node, score) for node, score in fused[:k]]

    def stats(self) -> dict[str, Any]:
        with self._lock.read():
            return {
                "name": self.config.name,
                "count": len(self._ext_to_int),
                "tombstones": self._index.capacity_used - len(self._index),
                "pending_repairs": self._index.pending_repairs,
                "vector_bytes": self._index.store.nbytes,
                "last_seq": self._last_seq,
                "wal_records_since_snapshot": self._ops_since_snapshot,
                "config": self.config.to_dict(),
            }

    def _vector_candidates(
        self,
        vector: npt.ArrayLike,
        k: int,
        *,
        flt: Filter | None,
        mask: BoolArray | None,
        ef: int | None,
        strategy: FilterStrategy,
    ) -> tuple[IntArray, FloatArray]:
        if flt is None:
            return self._index.search(vector, k, ef)
        if strategy is FilterStrategy.POST:
            wide = k * POST_FILTER_OVERSAMPLE
            ids, dists = self._index.search(vector, wide, max(ef or 0, wide))
            keep = [j for j, node in enumerate(ids) if flt.matches(self._payloads[node] or {})]
            return ids[keep[:k]], dists[keep[:k]]
        assert mask is not None
        small = int(mask.sum()) <= EXACT_SCAN_THRESHOLD
        if strategy is FilterStrategy.EXACT or (strategy is FilterStrategy.AUTO and small):
            return self._index.exact_search(vector, k, mask)
        return self._index.search(vector, k, ef, allowed=mask)

    def _mask(self, flt: Filter) -> BoolArray:
        """Evaluate the filter over every payload: O(n) Python, see known limitations."""
        return np.fromiter(
            (p is not None and flt.matches(p) for p in self._payloads),
            dtype=np.bool_,
            count=len(self._payloads),
        )

    def _similarity(self, distance: float) -> float:
        return 1.0 - distance if self.config.metric is Metric.COSINE else -distance

    def _hit(self, node: int, score: float) -> SearchHit:
        ext_id = self._int_to_ext[node]
        assert ext_id is not None, "search returned a deleted node"
        return SearchHit(ext_id, score, dict(self._payloads[node] or {}), self._texts[node])

    def _check_open(self) -> None:
        if self._closed:
            raise QuiverError(f"collection {self.config.name!r} is closed")

    # ------------------------------------------------------------------ persistence
    def _write_snapshot(self) -> None:
        with self._snapshot_mutex:
            meta = {
                "format": SNAPSHOT_FORMAT,
                "last_seq": self._last_seq,
                "ids": self._int_to_ext,
                "payloads": self._payloads,
                "texts": self._texts,
            }
            arrays: Arrays = {f"store_{k}": v for k, v in self._index.store.to_arrays().items()}
            arrays.update({f"graph_{k}": v for k, v in self._index.graph_arrays().items()})
            save_snapshot(self.path / SNAPSHOT_FILE, meta, arrays)
            self._wal.reset()
            self._ops_since_snapshot = 0
        log.info("snapshot_written", extra={"collection": self.config.name, "seq": self._last_seq})

    def _recover(self) -> None:
        snapshot = self.path / SNAPSHOT_FILE
        if snapshot.exists():
            self._load_snapshot(snapshot)
        replayed = 0
        for record in self._wal.recover():
            if record.seq > self._last_seq:
                self._apply(record)
                replayed += 1
        self._ops_since_snapshot = replayed
        log.info(
            "collection_recovered",
            extra={"collection": self.config.name, "replayed": replayed, "seq": self._last_seq},
        )

    def _load_snapshot(self, path: Path) -> None:
        meta, arrays = load_snapshot(path)
        store_arrays = _strip_prefix(arrays, "store_")
        store: VectorStore
        if self.config.quantization is Quantization.INT8:
            store = Int8Store.from_arrays(self.config.dim, store_arrays)
        else:
            store = Float32Store.from_arrays(self.config.dim, store_arrays)
        self._index = HNSWIndex(
            self.config.dim, self.config.metric, self.config.hnsw_params(), store
        )
        self._index.load_graph(_strip_prefix(arrays, "graph_"))
        self._int_to_ext, self._payloads, self._texts = meta["ids"], meta["payloads"], meta["texts"]
        self._ext_to_int = {e: n for n, e in enumerate(self._int_to_ext) if e is not None}
        for node, text in enumerate(self._texts):
            if text:
                self._bm25.add(node, text)
        self._last_seq = int(meta["last_seq"])


def _new_store(config: CollectionConfig) -> VectorStore:
    if config.quantization is Quantization.INT8:
        return Int8Store(config.dim)
    return Float32Store(config.dim)


def _strip_prefix(arrays: Arrays, prefix: str) -> Arrays:
    return {k[len(prefix) :]: v for k, v in arrays.items() if k.startswith(prefix)}


def _validate_id(ext_id: Any) -> str:
    if not isinstance(ext_id, str) or not 0 < len(ext_id) <= MAX_ID_LENGTH:
        raise InvalidPointError(f"point ids must be strings of 1-{MAX_ID_LENGTH} characters")
    return ext_id


def _validate_payload(payload: Any) -> dict[str, Any]:
    """Deep-copy through JSON so stored payloads are plain JSON and caller-independent."""
    if not isinstance(payload, dict):
        raise InvalidPointError("payload must be a JSON object")
    try:
        copied: dict[str, Any] = json.loads(json.dumps(payload, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise InvalidPointError(f"payload is not JSON-serialisable: {exc}") from exc
    return copied


def _validate_text(text: Any) -> str | None:
    if text is not None and not isinstance(text, str):
        raise InvalidPointError("text must be a string or null")
    return text


def _validate_k(k: int) -> None:
    if not 1 <= k <= MAX_K:
        raise InvalidRequestError(f"k must be between 1 and {MAX_K}")
