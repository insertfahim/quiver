import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from quiver import Database, cli
from quiver.client import QuiverClient
from quiver.server import create_app


@pytest.fixture
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    db = Database(tmp_path / "data")
    with TestClient(create_app(db)) as http:
        monkeypatch.setattr(cli, "_client", lambda _args: QuiverClient(http=http))
        yield
    db.close()


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> object:
    assert cli.main(list(argv)) == 0
    return json.loads(capsys.readouterr().out or "null")


def test_cli_end_to_end(server: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _run(capsys, "create", "docs", "--dim", "2", "--metric", "l2")
    jsonl = tmp_path / "points.jsonl"
    rows = [
        {"id": "a", "vector": [0, 0], "payload": {"t": 1}, "text": "alpha"},
        {"id": "b", "vector": [3, 3], "text": "beta"},
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n")
    assert _run(capsys, "upsert", "docs", str(jsonl), "--batch-size", "1") == {"upserted": 2}
    assert _run(capsys, "list") == ["docs"]
    result = _run(capsys, "search", "docs", "--vector", "[2.5, 2.5]", "-k", "1")
    assert isinstance(result, dict) and result["hits"][0]["id"] == "b"
    hybrid = _run(capsys, "search", "docs", "--vector", "[2.5, 2.5]", "--text", "alpha", "-k", "2")
    assert isinstance(hybrid, dict) and len(hybrid["hits"]) == 2
    info = _run(capsys, "info", "docs")
    assert isinstance(info, dict) and info["count"] == 2
    _run(capsys, "drop", "docs")


def test_cli_reports_errors(server: None, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["info", "missing"]) == 1
    assert "404" in capsys.readouterr().err


def test_read_points_rejects_bad_lines() -> None:
    with pytest.raises(ValueError, match="line 2"):
        list(cli.read_points(iter(['{"id": "a", "vector": [1]}', '{"vector": [1]}'])))
