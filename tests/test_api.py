import logging
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from quiver import Database
from quiver.server import create_app
from quiver.server.observability import JsonFormatter


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    db = Database(tmp_path / "data")
    with TestClient(create_app(db)) as c:
        yield c
    db.close()


def _seed(client: TestClient) -> None:
    r = client.post("/collections", json={"name": "docs", "dim": 3, "metric": "l2"})
    assert r.status_code == 201, r.text
    points = [
        {"id": "a", "vector": [0, 0, 0], "payload": {"tag": "x"}, "text": "red apple pie"},
        {"id": "b", "vector": [1, 0, 0], "payload": {"tag": "y"}, "text": "green apple"},
        {"id": "c", "vector": [5, 5, 5], "payload": {"tag": "x"}, "text": "blue sky"},
    ]
    r = client.put("/collections/docs/points", json={"points": points})
    assert r.json() == {"count": 3}


def test_health(client: TestClient) -> None:
    assert client.get("/healthz").json()["status"] == "ok"


def test_collection_crud(client: TestClient) -> None:
    _seed(client)
    assert client.get("/collections").json() == ["docs"]
    info = client.get("/collections/docs").json()
    assert info["count"] == 3 and info["config"]["metric"] == "l2"
    assert client.post("/collections", json={"name": "docs", "dim": 3}).status_code == 409
    assert client.delete("/collections/docs").status_code == 204
    assert client.get("/collections/docs").status_code == 404


def test_points_and_search(client: TestClient) -> None:
    _seed(client)
    assert client.get("/collections/docs/points/b").json()["payload"] == {"tag": "y"}
    r = client.post("/collections/docs/search", json={"vector": [0.9, 0, 0], "k": 2})
    body = r.json()
    assert [h["id"] for h in body["hits"]] == ["b", "a"]
    assert body["took_ms"] >= 0
    r = client.post(
        "/collections/docs/search",
        json={"vector": [0.9, 0, 0], "k": 2, "filter": {"tag": "x"}, "strategy": "in_graph"},
    )
    assert [h["id"] for h in r.json()["hits"]] == ["a", "c"]
    r = client.post("/collections/docs/points/delete", json={"ids": ["a", "zzz"]})
    assert r.json() == {"count": 1}
    assert client.get("/collections/docs/points/a").status_code == 404


def test_text_and_hybrid_search(client: TestClient) -> None:
    _seed(client)
    r = client.post("/collections/docs/text-search", json={"query": "apple", "k": 5})
    assert {h["id"] for h in r.json()["hits"]} == {"a", "b"}
    r = client.post(
        "/collections/docs/hybrid-search", json={"vector": [5, 5, 5], "query": "apple", "k": 3}
    )
    ids = [h["id"] for h in r.json()["hits"]]
    assert sorted(ids) == ["a", "b", "c"]


def test_snapshot_endpoint(client: TestClient) -> None:
    _seed(client)
    assert client.post("/collections/docs/snapshot").status_code == 204
    assert client.get("/collections/docs").json()["wal_records_since_snapshot"] == 0


@pytest.mark.parametrize(
    ("method", "path", "body", "status"),
    [
        ("post", "/collections", {"name": "../x", "dim": 3}, 422),
        ("post", "/collections", {"name": "ok", "dim": 0}, 422),
        ("post", "/collections/missing/search", {"vector": [1, 2, 3]}, 404),
        ("post", "/collections/docs/search", {"vector": [1, 2]}, 400),
        ("post", "/collections/docs/search", {"vector": [1, 2, 3], "filter": {"$x": 1}}, 400),
        ("post", "/collections/docs/search", {"vector": [1, 2, 3], "k": 0}, 422),
        ("put", "/collections/docs/points", {"points": []}, 422),
    ],
)
def test_errors(
    client: TestClient, method: str, path: str, body: dict[str, object], status: int
) -> None:
    _seed(client)
    r = getattr(client, method)(path, json=body)
    assert r.status_code == status, r.text


def test_metrics_and_request_id(client: TestClient) -> None:
    _seed(client)
    r = client.post(
        "/collections/docs/search", json={"vector": [0, 0, 0]}, headers={"x-request-id": "abc"}
    )
    assert r.headers["x-request-id"] == "abc"
    text = client.get("/metrics").text
    assert 'quiver_points{collection="docs"} 3.0' in text
    assert 'route="/collections/{name}/search"' in text
    assert 'quiver_search_duration_seconds_count{kind="vector"} 1.0' in text


def test_json_log_formatter_includes_extra_fields() -> None:
    record = logging.makeLogRecord({"msg": "http_request", "levelname": "INFO", "status": 200})
    line = JsonFormatter().format(record)
    assert '"event": "http_request"' in line and '"status": 200' in line
