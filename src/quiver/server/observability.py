"""Structured JSON logging and Prometheus metrics."""

import json
import logging
import sys
import time
from collections.abc import Iterator
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Histogram
from prometheus_client.core import GaugeMetricFamily
from prometheus_client.registry import Collector

from quiver.database import Database

_RESERVED = set(vars(logging.makeLogRecord({}))) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    """One JSON object per line; ``extra=`` fields become top-level keys."""

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created))
            + f".{int(record.msecs):03d}Z",
            "level": record.levelname.lower(),
            "logger": record.name,
            "event": record.getMessage(),
        }
        entry.update({k: v for k, v in vars(record).items() if k not in _RESERVED})
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())


class _CollectionCollector(Collector):
    """Reads collection sizes at scrape time, so gauges can never drift."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def collect(self) -> Iterator[GaugeMetricFamily]:
        points = GaugeMetricFamily(
            "quiver_points", "Live points per collection", labels=["collection"]
        )
        tombstones = GaugeMetricFamily(
            "quiver_tombstones", "Deleted-but-unreclaimed slots", labels=["collection"]
        )
        vector_bytes = GaugeMetricFamily(
            "quiver_vector_bytes", "Bytes used by stored vectors", labels=["collection"]
        )
        for name in self._db.list_collections():
            stats = self._db.get_collection(name).stats()
            points.add_metric([name], stats["count"])
            tombstones.add_metric([name], stats["tombstones"])
            vector_bytes.add_metric([name], stats["vector_bytes"])
        yield from (points, tombstones, vector_bytes)


class Metrics:
    def __init__(self, db: Database) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "quiver_http_requests_total",
            "HTTP requests",
            ["method", "route", "status"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "quiver_http_request_duration_seconds",
            "HTTP request latency",
            ["method", "route"],
            registry=self.registry,
        )
        self.search_latency = Histogram(
            "quiver_search_duration_seconds",
            "Engine time per search",
            ["kind"],
            buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 1.0),
            registry=self.registry,
        )
        self.registry.register(_CollectionCollector(db))
