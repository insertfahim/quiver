"""Append-only write-ahead log with CRC-protected, length-prefixed records.

On-disk record layout (little-endian)::

    +-----------+-----------+------------------------------------------------+
    | len: u32  | crc: u32  | payload (len bytes)                            |
    +-----------+-----------+------------------------------------------------+
    payload = seq: u64 | op: u8 | header_len: u32 | header (JSON) | vectors (f32)

``crc`` is CRC-32 over the payload. A record is valid only if it is complete and its
checksum matches. Replay stops at the first invalid record and the file is truncated
there: a crash can only tear the *last* write, and truncating stops new records from
being appended behind garbage (where a later replay would never reach them).

Ordering contract: a mutation is appended (and, with ``sync="always"``, fsync'ed)
before it is applied in memory and before the caller gets an acknowledgement.
"""

import json
import logging
import os
import struct
import zlib
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, BinaryIO, Literal

import numpy as np

from quiver.distance import FloatArray

log = logging.getLogger(__name__)

SyncMode = Literal["always", "none"]
_FRAME = struct.Struct("<II")  # payload length, crc32
_PREFIX = struct.Struct("<QBI")  # seq, op, header length
MAX_RECORD_BYTES = 1 << 30


class Op(IntEnum):
    UPSERT = 1
    DELETE = 2


@dataclass(frozen=True)
class WalRecord:
    seq: int
    op: Op
    header: dict[str, Any]
    vectors: FloatArray | None


def encode_record(record: WalRecord) -> bytes:
    header = json.dumps(record.header, separators=(",", ":")).encode()
    body = b"" if record.vectors is None else record.vectors.astype("<f4").tobytes()
    payload = _PREFIX.pack(record.seq, int(record.op), len(header)) + header + body
    return _FRAME.pack(len(payload), zlib.crc32(payload)) + payload


def _decode_payload(payload: bytes) -> WalRecord:
    seq, op, header_len = _PREFIX.unpack_from(payload)
    start = _PREFIX.size
    header = json.loads(payload[start : start + header_len])
    body = payload[start + header_len :]
    vectors = None
    if body:
        vectors = np.frombuffer(body, dtype="<f4").astype(np.float32).reshape(-1, header["dim"])
    return WalRecord(seq=seq, op=Op(op), header=header, vectors=vectors)


def read_records(path: Path) -> tuple[list[WalRecord], int]:
    """Decode every valid record; return them plus the byte offset where validity ends."""
    records: list[WalRecord] = []
    valid_end = 0
    if not path.exists():
        return records, 0
    with path.open("rb") as f:
        while True:
            frame = f.read(_FRAME.size)
            if len(frame) < _FRAME.size:
                break
            length, crc = _FRAME.unpack(frame)
            if length > MAX_RECORD_BYTES:
                break
            payload = f.read(length)
            if len(payload) < length or zlib.crc32(payload) != crc:
                break
            try:
                records.append(_decode_payload(payload))
            except (ValueError, KeyError, struct.error):
                break
            valid_end = f.tell()
    return records, valid_end


class WriteAheadLog:
    """Owns the WAL file handle. Callers serialise access (the collection's write lock)."""

    def __init__(self, path: Path, sync: SyncMode = "always") -> None:
        self.path = path
        self.sync = sync
        self._file: BinaryIO | None = None

    def recover(self) -> list[WalRecord]:
        """Read valid records, cut off any torn tail, and open the log for appending."""
        records, valid_end = read_records(self.path)
        size = self.path.stat().st_size if self.path.exists() else 0
        if valid_end < size:
            log.warning(
                "wal_torn_tail_truncated",
                extra={"path": str(self.path), "valid_bytes": valid_end, "file_bytes": size},
            )
            with self.path.open("r+b") as f:
                f.truncate(valid_end)
                f.flush()
                os.fsync(f.fileno())
        self._file = self.path.open("ab")
        return records

    def append(self, record: WalRecord) -> None:
        f = self._require_open()
        f.write(encode_record(record))
        f.flush()
        if self.sync == "always":
            os.fsync(f.fileno())

    def reset(self) -> None:
        """Discard all records (called after a snapshot made them redundant)."""
        f = self._require_open()
        f.truncate(0)
        f.flush()
        os.fsync(f.fileno())

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def _require_open(self) -> BinaryIO:
        if self._file is None:
            raise RuntimeError("WAL is not open; call recover() first")
        return self._file
