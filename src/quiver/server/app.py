"""FastAPI application factory.

Endpoints are plain ``def`` (not ``async def``): FastAPI runs them in its worker
thread pool, so concurrent searches take the collection's *shared* read lock in
parallel while writes take the exclusive lock. Engine calls never block the event loop.
"""

import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import asdict

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from quiver import __version__
from quiver.database import Database
from quiver.errors import (
    CollectionExistsError,
    CollectionNotFoundError,
    InvalidConfigError,
    InvalidFilterError,
    InvalidRequestError,
    InvalidVectorError,
    PointNotFoundError,
    QuiverError,
)
from quiver.models import CollectionConfig, Point, SearchHit
from quiver.server.observability import Metrics
from quiver.server.schemas import (
    CollectionInfo,
    CreateCollection,
    DeleteRequest,
    Hit,
    HybridSearchRequest,
    PointOut,
    SearchRequest,
    SearchResponse,
    TextSearchRequest,
    UpsertRequest,
    WriteResult,
)

log = logging.getLogger("quiver.http")

_STATUS: list[tuple[type[QuiverError], int]] = [
    (CollectionNotFoundError, 404),
    (PointNotFoundError, 404),
    (CollectionExistsError, 409),
    (InvalidVectorError, 400),
    (InvalidFilterError, 400),
    (InvalidConfigError, 400),
    (InvalidRequestError, 400),
]


def _status_for(exc: QuiverError) -> int:
    return next((code for kind, code in _STATUS if isinstance(exc, kind)), 500)


def create_app(db: Database) -> FastAPI:
    """Build the app around an open database. The caller owns (and closes) ``db``."""
    app = FastAPI(title="quiver", version=__version__)
    metrics = Metrics(db)
    _install_middleware(app, metrics)

    @app.exception_handler(QuiverError)
    def _domain_error(request: Request, exc: QuiverError) -> JSONResponse:
        status = _status_for(exc)
        if status >= 500:
            log.exception("unhandled_engine_error", extra={"path": request.url.path})
        message = exc.args[0] if exc.args else type(exc).__name__
        return JSONResponse({"error": type(exc).__name__, "detail": message}, status_code=status)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/metrics")
    def prometheus() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/collections")
    def list_collections() -> list[str]:
        return db.list_collections()

    @app.post("/collections", status_code=201)
    def create_collection(body: CreateCollection) -> CollectionInfo:
        coll = db.create_collection(CollectionConfig(**body.model_dump()))
        return CollectionInfo(**coll.stats())

    @app.get("/collections/{name}")
    def get_collection(name: str) -> CollectionInfo:
        return CollectionInfo(**db.get_collection(name).stats())

    @app.delete("/collections/{name}", status_code=204)
    def drop_collection(name: str) -> Response:
        db.drop_collection(name)
        return Response(status_code=204)

    @app.post("/collections/{name}/snapshot", status_code=204)
    def snapshot(name: str) -> Response:
        db.get_collection(name).snapshot()
        return Response(status_code=204)

    @app.put("/collections/{name}/points")
    def upsert(name: str, body: UpsertRequest) -> WriteResult:
        points = [Point(p.id, p.vector, p.payload, p.text) for p in body.points]
        return WriteResult(count=db.get_collection(name).upsert(points))

    @app.post("/collections/{name}/points/delete")
    def delete(name: str, body: DeleteRequest) -> WriteResult:
        return WriteResult(count=db.get_collection(name).delete(body.ids))

    @app.get("/collections/{name}/points/{point_id}")
    def get_point(name: str, point_id: str) -> PointOut:
        return PointOut(**asdict(db.get_collection(name).get(point_id)))

    @app.post("/collections/{name}/search")
    def search(name: str, body: SearchRequest) -> SearchResponse:
        coll, started = db.get_collection(name), time.perf_counter()
        hits = coll.search(
            body.vector, body.k, filter=body.filter, ef=body.ef, strategy=body.strategy
        )
        return _respond(hits, started, metrics, "vector")

    @app.post("/collections/{name}/text-search")
    def text_search(name: str, body: TextSearchRequest) -> SearchResponse:
        coll, started = db.get_collection(name), time.perf_counter()
        hits = coll.text_search(body.query, body.k, filter=body.filter)
        return _respond(hits, started, metrics, "text")

    @app.post("/collections/{name}/hybrid-search")
    def hybrid_search(name: str, body: HybridSearchRequest) -> SearchResponse:
        coll, started = db.get_collection(name), time.perf_counter()
        hits = coll.hybrid_search(
            body.vector,
            body.query,
            body.k,
            filter=body.filter,
            ef=body.ef,
            rrf_k=body.rrf_k,
            vector_weight=body.vector_weight,
            text_weight=body.text_weight,
        )
        return _respond(hits, started, metrics, "hybrid")

    return app


def _respond(hits: list[SearchHit], started: float, metrics: Metrics, kind: str) -> SearchResponse:
    took = time.perf_counter() - started
    metrics.search_latency.labels(kind=kind).observe(took)
    return SearchResponse(hits=[Hit(**asdict(h)) for h in hits], took_ms=round(took * 1000, 3))


def _install_middleware(app: FastAPI, metrics: Metrics) -> None:
    @app.middleware("http")
    async def observe(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["x-request-id"] = request_id
            return response
        finally:
            elapsed = time.perf_counter() - start
            route = request.scope.get("route")
            template = getattr(route, "path", "unmatched")
            metrics.requests.labels(request.method, template, str(status)).inc()
            metrics.latency.labels(request.method, template).observe(elapsed)
            log.info(
                "http_request",
                extra={
                    "request_id": request_id,
                    "method": request.method,
                    "route": template,
                    "status": status,
                    "duration_ms": round(elapsed * 1000, 3),
                },
            )
