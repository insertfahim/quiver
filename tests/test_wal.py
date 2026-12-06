from pathlib import Path

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from quiver.wal import Op, WalRecord, WriteAheadLog, encode_record, read_records


def _record(seq: int) -> WalRecord:
    vectors = np.full((2, 3), seq, dtype=np.float32)
    return WalRecord(seq, Op.UPSERT, {"ids": [f"a{seq}", f"b{seq}"], "dim": 3}, vectors)


def test_round_trip(tmp_path: Path) -> None:
    wal = WriteAheadLog(tmp_path / "wal.log")
    assert wal.recover() == []
    for seq in range(1, 4):
        wal.append(_record(seq))
    wal.append(WalRecord(4, Op.DELETE, {"ids": ["a1"]}, None))
    wal.close()
    records, end = read_records(tmp_path / "wal.log")
    assert [r.seq for r in records] == [1, 2, 3, 4]
    assert records[3].op is Op.DELETE and records[3].vectors is None
    assert records[1].vectors is not None
    np.testing.assert_array_equal(records[1].vectors, np.full((2, 3), 2))
    assert end == (tmp_path / "wal.log").stat().st_size


def test_reset_discards_records(tmp_path: Path) -> None:
    wal = WriteAheadLog(tmp_path / "wal.log")
    wal.recover()
    wal.append(_record(1))
    wal.reset()
    wal.append(_record(2))
    wal.close()
    assert [r.seq for r in read_records(tmp_path / "wal.log")[0]] == [2]


@settings(max_examples=60, deadline=None)
@given(cut=st.integers(min_value=0, max_value=10_000), flip=st.booleans())
def test_torn_or_corrupt_tail_recovers_a_prefix(
    tmp_path_factory: object, cut: int, flip: bool
) -> None:
    path = Path(str(tmp_path_factory.mktemp("wal"))) / "wal.log"  # type: ignore[attr-defined]
    blobs = [encode_record(_record(seq)) for seq in range(1, 6)]
    data = bytearray(b"".join(blobs))
    cut %= len(data) + 1
    if flip and cut > 0:
        data[cut - 1] ^= 0xFF  # corrupt the byte just before the cut
    path.write_bytes(bytes(data[:cut]))

    wal = WriteAheadLog(path)
    recovered = [r.seq for r in wal.recover()]
    boundaries = np.cumsum([len(b) for b in blobs]).tolist()
    intact = sum(1 for b in boundaries if b <= cut and not (flip and b >= cut))
    assert recovered == list(range(1, intact + 1))
    assert path.stat().st_size == sum(len(b) for b in blobs[:intact])

    wal.append(_record(99))  # appends after the truncation point stay readable
    wal.close()
    assert [r.seq for r in read_records(path)[0]] == [*range(1, intact + 1), 99]
