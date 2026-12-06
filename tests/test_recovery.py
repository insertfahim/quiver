"""Crash-recovery tests.

* Property: any sequence of upserts/deletes/snapshots, followed by a crash (the process
  state is dropped without close()), recovers to exactly the acknowledged state.
* Property: truncating the WAL at an arbitrary byte recovers the state after some
  prefix of the operations - never a partial batch.
* Real crash: a child process is SIGKILLed mid-write; every acknowledged batch survives.
"""

import os
import signal
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from quiver import CollectionConfig, Metric, Point
from quiver.collection import WAL_FILE, Collection

DIM = 4
State = dict[str, tuple[tuple[float, ...], dict[str, Any]]]

ids = st.sampled_from([f"id{i}" for i in range(12)])
vectors = st.lists(st.floats(-10, 10, allow_nan=False, width=32), min_size=DIM, max_size=DIM)
payloads = st.fixed_dictionaries({"n": st.integers(0, 3)})
upsert_op = st.tuples(
    st.just("upsert"), st.lists(st.tuples(ids, vectors, payloads), min_size=1, max_size=4)
)
delete_op = st.tuples(st.just("delete"), st.lists(ids, min_size=1, max_size=3))
snapshot_op = st.tuples(st.just("snapshot"), st.none())
operations = st.lists(st.one_of(upsert_op, upsert_op, delete_op, snapshot_op), max_size=25)


def _apply(coll: Collection, model: State, op: tuple[str, Any]) -> None:
    kind, arg = op
    if kind == "upsert":
        coll.upsert([Point(i, v, p) for i, v, p in arg])
        for i, v, p in arg:
            model[i] = (tuple(np.float32(x) for x in v), p)
    elif kind == "delete":
        coll.delete(arg)
        for i in arg:
            model.pop(i, None)
    else:
        coll.snapshot()


def _assert_state(coll: Collection, model: State) -> None:
    assert len(coll) == len(model)
    for pid, (vector, payload) in model.items():
        stored = coll.get(pid)
        assert stored.payload == payload
        np.testing.assert_allclose(stored.vector, vector, rtol=1e-6)


def _config() -> CollectionConfig:
    return CollectionConfig(name="r", dim=DIM, metric=Metric.L2, ef_construction=16)


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(ops=operations, snapshot_every=st.integers(1, 6))
def test_crash_after_any_sequence_recovers_acknowledged_state(
    ops: list[tuple[str, Any]], snapshot_every: int
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "r"
        coll = Collection.create(path, _config(), snapshot_every=snapshot_every)
        model: State = {}
        for op in ops:
            _apply(coll, model, op)
        del coll  # crash: no close(), no final snapshot
        recovered = Collection.open(path, snapshot_every=snapshot_every)
        _assert_state(recovered, model)
        # the recovered collection keeps working and survives a second crash
        recovered.upsert([Point("after", [1, 2, 3, 4], {"n": 9})])
        model["after"] = ((1.0, 2.0, 3.0, 4.0), {"n": 9})
        _assert_state(Collection.open(path), model)


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    ops=st.lists(st.one_of(upsert_op, delete_op), min_size=1, max_size=12),
    cut_fraction=st.floats(0, 1),
)
def test_truncated_wal_recovers_a_prefix_of_operations(
    ops: list[tuple[str, Any]], cut_fraction: float
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "r"
        coll = Collection.create(path, _config(), snapshot_every=10_000)
        model: State = {}
        history: list[tuple[int, State]] = [(0, {})]
        for op in ops:
            _apply(coll, model, op)
            history.append(((path / WAL_FILE).stat().st_size, dict(model)))
        del coll
        wal = path / WAL_FILE
        cut = int(cut_fraction * wal.stat().st_size)
        with wal.open("r+b") as f:
            f.truncate(cut)
        expected = [state for end, state in history if end <= cut][-1]
        _assert_state(Collection.open(path), expected)


WRITER = textwrap.dedent(
    """
    import sys
    import numpy as np
    from pathlib import Path
    from quiver import CollectionConfig, Point
    from quiver.collection import Collection

    path = Path(sys.argv[1])
    coll = Collection.create(path, CollectionConfig(name="k", dim=8), snapshot_every=7)
    rng = np.random.default_rng(0)
    batch = 0
    while True:
        points = [Point(f"b{batch}-{j}", rng.normal(size=8), {"batch": batch}) for j in range(5)]
        coll.upsert(points)
        print(batch, flush=True)  # acknowledged: upsert() returned
        batch += 1
    """
)


def test_sigkill_mid_write_loses_no_acknowledged_batch(tmp_path: Path) -> None:
    path = tmp_path / "k"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    proc = subprocess.Popen(
        [sys.executable, "-c", WRITER, str(path)], stdout=subprocess.PIPE, text=True, env=env
    )
    assert proc.stdout is not None
    acked = -1
    for line in proc.stdout:
        acked = int(line)
        if acked >= 40:
            break
    os.kill(proc.pid, signal.SIGKILL)
    proc.wait(timeout=10)
    for line in proc.stdout:  # acks the child printed before dying but we had not read
        acked = int(line)

    coll = Collection.open(path)
    batches = {coll.get(f"b{b}-0").payload["batch"] for b in range(acked + 1)}
    assert batches == set(range(acked + 1))  # every acknowledged batch is durable
    total = len(coll)
    assert total % 5 == 0  # batches are atomic: no partially applied batch
    assert acked + 1 <= total // 5 <= acked + 2  # at most one in-flight batch extra
