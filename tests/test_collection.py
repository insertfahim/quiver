from pathlib import Path

import numpy as np
import pytest

from quiver import CollectionConfig, Database, FilterStrategy, Metric, Point, Quantization
from quiver.collection import Collection
from quiver.errors import (
    CollectionExistsError,
    CollectionNotFoundError,
    InvalidConfigError,
    InvalidFilterError,
    InvalidPointError,
    InvalidRequestError,
    InvalidVectorError,
    PointNotFoundError,
)
from tests.conftest import clustered

DIM = 16


def _points(n: int, seed: int = 0) -> list[Point]:
    vectors = clustered(n, DIM, seed=seed)
    return [
        Point(
            id=f"p{i}",
            vector=vectors[i],
            payload={"group": i % 5, "even": i % 2 == 0},
            text=f"document number {i} about {'cats' if i % 3 == 0 else 'dogs'}",
        )
        for i in range(n)
    ]


@pytest.fixture
def coll(tmp_path: Path) -> Collection:
    c = Collection.create(tmp_path / "c", CollectionConfig(name="c", dim=DIM))
    c.upsert(_points(300))
    return c


def test_upsert_get_and_count(coll: Collection) -> None:
    assert len(coll) == 300
    got = coll.get("p7")
    assert got.payload == {"group": 2, "even": False}
    assert np.linalg.norm(got.vector) == pytest.approx(1.0, rel=1e-5)  # cosine-normalised


def test_upsert_replaces_existing_point(coll: Collection) -> None:
    target = coll.get("p0").vector
    coll.upsert([Point("p1", target, {"replaced": True})])
    assert len(coll) == 300
    hits = coll.search(target, k=2)
    assert {h.id for h in hits} == {"p0", "p1"}
    assert coll.get("p1").payload == {"replaced": True}


def test_duplicate_ids_in_one_batch_keep_the_last(tmp_path: Path) -> None:
    c = Collection.create(tmp_path / "d", CollectionConfig(name="d", dim=2, metric=Metric.L2))
    assert c.upsert([Point("a", [0, 0], {"v": 1}), Point("a", [1, 1], {"v": 2})]) == 1
    assert len(c) == 1
    assert c.get("a").payload == {"v": 2}


def test_delete(coll: Collection) -> None:
    assert coll.delete(["p1", "p2", "nope", "p1"]) == 2
    assert len(coll) == 298
    with pytest.raises(PointNotFoundError):
        coll.get("p1")
    assert all(h.id not in {"p1", "p2"} for h in coll.search(coll.get("p3").vector, k=50))


def test_search_scores_are_higher_is_better(coll: Collection) -> None:
    hits = coll.search(coll.get("p10").vector, k=5)
    assert hits[0].id == "p10"
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


@pytest.mark.parametrize("strategy", list(FilterStrategy))
def test_every_filter_strategy_returns_only_matches(
    coll: Collection, strategy: FilterStrategy
) -> None:
    flt = {"group": {"$in": [1, 3]}, "even": True}
    hits = coll.search(coll.get("p0").vector, k=10, filter=flt, strategy=strategy)
    assert hits
    assert all(h.payload["group"] in (1, 3) and h.payload["even"] for h in hits)


def test_exact_filtered_search_matches_brute_force(coll: Collection) -> None:
    q = coll.get("p4").vector
    flt = {"group": 4}
    got = [h.id for h in coll.search(q, k=10, filter=flt, strategy=FilterStrategy.EXACT)]
    candidates = [f"p{i}" for i in range(300) if i % 5 == 4]
    sims = {pid: float(np.dot(q, coll.get(pid).vector)) for pid in candidates}
    want = sorted(sims, key=lambda pid: -sims[pid])[:10]
    assert got == want


def test_post_filter_can_under_fill_for_selective_filters(coll: Collection) -> None:
    coll.upsert([Point("rare", clustered(1, DIM, seed=123)[0], {"group": 99})])
    far_query = coll.get("p0").vector
    post = coll.search(far_query, k=5, filter={"group": 99}, strategy=FilterStrategy.POST)
    exact = coll.search(far_query, k=5, filter={"group": 99}, strategy=FilterStrategy.EXACT)
    assert [h.id for h in exact] == ["rare"]
    assert len(post) <= 1  # documented trade-off: post-filtering may miss rare matches


def test_text_search_and_filter(coll: Collection) -> None:
    hits = coll.text_search("cats", k=5)
    assert len(hits) == 5
    assert all("cats" in (h.text or "") for h in hits)
    filtered = coll.text_search("cats", k=50, filter={"group": 0})
    assert filtered and all(h.payload["group"] == 0 for h in filtered)


def test_hybrid_search_fuses_both_signals(coll: Collection) -> None:
    q = coll.get("p9").vector  # p9 is about cats
    hits = coll.hybrid_search(q, "cats", k=10)
    assert hits[0].id == "p9"  # top of both lists
    assert len(hits) == 10
    assert all(h.score > 0 for h in hits)
    text_only = coll.hybrid_search(q, "cats", k=10, vector_weight=0.0)
    assert all("cats" in (h.text or "") for h in text_only)


def test_int8_collection_round_trips(tmp_path: Path) -> None:
    cfg = CollectionConfig(name="q", dim=DIM, quantization=Quantization.INT8)
    c = Collection.create(tmp_path / "q", cfg)
    c.upsert(_points(200))
    c.close()
    reopened = Collection.open(tmp_path / "q")
    assert reopened.search(reopened.get("p5").vector, k=1)[0].id == "p5"
    assert reopened.stats()["vector_bytes"] < 200 * DIM * 4 / 2


def test_snapshot_then_reopen_preserves_everything(coll: Collection) -> None:
    coll.delete(["p3"])
    coll.snapshot()
    assert coll.stats()["wal_records_since_snapshot"] == 0
    coll.upsert([Point("late", np.ones(DIM), {"x": 1}, "late arrival")])
    before = [h.id for h in coll.search(np.ones(DIM), k=10)]
    coll.close()
    reopened = Collection.open(coll.path)
    assert len(reopened) == 300
    assert [h.id for h in reopened.search(np.ones(DIM), k=10)] == before
    assert reopened.text_search("arrival", k=1)[0].id == "late"


@pytest.mark.parametrize(
    ("point", "error"),
    [
        (Point("", [0.0] * DIM), InvalidPointError),
        (Point("a", [0.0] * (DIM - 1)), InvalidVectorError),
        (Point("a", [float("nan")] * DIM), InvalidVectorError),
        (Point("a", [1.0] * DIM, {"bad": object()}), InvalidPointError),
        (Point("a", [1.0] * DIM, text=5), InvalidPointError),  # type: ignore[arg-type]
    ],
)
def test_invalid_points_are_rejected_before_logging(
    coll: Collection, point: Point, error: type[Exception]
) -> None:
    seq = coll.stats()["last_seq"]
    with pytest.raises(error):
        coll.upsert([point])
    assert coll.stats()["last_seq"] == seq


def test_invalid_requests(coll: Collection) -> None:
    with pytest.raises(InvalidRequestError):
        coll.search(np.ones(DIM), k=0)
    with pytest.raises(InvalidFilterError):
        coll.search(np.ones(DIM), filter={"$bogus": 1})
    with pytest.raises(InvalidConfigError):
        CollectionConfig(name="../escape", dim=4)


def test_database_lifecycle(tmp_path: Path) -> None:
    with Database(tmp_path / "db") as db:
        db.create_collection(CollectionConfig(name="a", dim=4))
        db.create_collection(CollectionConfig(name="b", dim=4, metric=Metric.L2))
        with pytest.raises(CollectionExistsError):
            db.create_collection(CollectionConfig(name="a", dim=4))
        db.get_collection("a").upsert([Point("x", [1, 2, 3, 4])])
        db.drop_collection("b")
        with pytest.raises(CollectionNotFoundError):
            db.get_collection("b")
    with Database(tmp_path / "db") as db:
        assert db.list_collections() == ["a"]
        assert db.get_collection("a").get("x").id == "x"
