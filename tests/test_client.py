from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from quiver import Database, Point
from quiver.client import QuiverAPIError, QuiverClient
from quiver.server import create_app


@pytest.fixture
def qc(tmp_path: Path) -> Iterator[QuiverClient]:
    db = Database(tmp_path / "data")
    with TestClient(create_app(db)) as http, QuiverClient(http=http) as client:
        yield client
    db.close()


def test_sdk_round_trip(qc: QuiverClient) -> None:
    assert qc.health()["status"] == "ok"
    info = qc.create_collection("docs", dim=2, metric="l2", quantization="none")
    assert info.config["metric"] == "l2"
    points = [
        Point("a", [0, 0], {"lang": "en"}, "vector search"),
        Point("b", [1, 1], {"lang": "de"}, "volltext suche"),
    ]
    assert qc.upsert("docs", points) == 2
    assert qc.list_collections() == ["docs"]
    assert qc.get("docs", "b").payload == {"lang": "de"}

    result = qc.search("docs", [0.9, 0.9], k=1)
    assert result.hits[0].id == "b"
    assert qc.search("docs", [0.9, 0.9], k=1, filter={"lang": "en"}).hits[0].id == "a"
    assert qc.text_search("docs", "vector").hits[0].id == "a"
    assert {h.id for h in qc.hybrid_search("docs", [1, 1], "vector", k=2).hits} == {"a", "b"}

    assert qc.delete("docs", ["a"]) == 1
    qc.snapshot("docs")
    assert qc.get_collection("docs").count == 1
    qc.drop_collection("docs")
    assert qc.list_collections() == []


def test_sdk_raises_typed_errors(qc: QuiverClient) -> None:
    with pytest.raises(QuiverAPIError) as err:
        qc.get_collection("nope")
    assert err.value.status_code == 404
    assert err.value.error == "CollectionNotFoundError"
