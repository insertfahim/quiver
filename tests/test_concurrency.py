"""Readers and writers hammering one collection must never observe torn state."""

import threading
from pathlib import Path

import numpy as np

from quiver import CollectionConfig, Point
from quiver.collection import Collection
from tests.conftest import clustered

DIM = 16


def test_concurrent_searches_and_writes(tmp_path: Path) -> None:
    coll = Collection.create(
        tmp_path / "c", CollectionConfig(name="c", dim=DIM, ef_construction=32), snapshot_every=25
    )
    base = clustered(500, DIM, seed=1)
    coll.upsert([Point(f"base{i}", base[i], {"kind": "base"}) for i in range(500)])
    errors: list[BaseException] = []
    stop = threading.Event()

    def reader(seed: int) -> None:
        rng = np.random.default_rng(seed)
        try:
            while not stop.is_set():
                q = base[rng.integers(0, 500)]
                hits = coll.search(q, k=10, filter={"kind": "base"})
                assert len(hits) == 10
                assert all(h.payload["kind"] == "base" for h in hits)
                coll.hybrid_search(q, "extra point", k=5)
        except BaseException as exc:
            errors.append(exc)

    def writer() -> None:
        try:
            extra = clustered(200, DIM, seed=2)
            for i in range(200):
                coll.upsert([Point(f"x{i}", extra[i], {"kind": "extra"}, f"extra point {i}")])
                if i % 3 == 0:
                    coll.delete([f"x{i}"])
        except BaseException as exc:
            errors.append(exc)
        finally:
            stop.set()

    threads = [threading.Thread(target=reader, args=(s,)) for s in range(4)]
    threads.append(threading.Thread(target=writer))
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)

    assert not errors, errors
    assert len(coll) == 500 + 200 - 67
    coll.close()
    assert len(Collection.open(tmp_path / "c")) == 633
