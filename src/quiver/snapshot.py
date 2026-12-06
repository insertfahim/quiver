"""Atomic, crash-safe snapshot files.

A snapshot is a single ``.npz`` written to a temp file, fsync'ed, atomically renamed
over the previous snapshot, and followed by an fsync of the directory so the rename
itself is durable. Readers therefore see either the old or the new snapshot, never a
partial one. Pickle is disabled on load; metadata travels as UTF-8 JSON bytes.
"""

import io
import json
import os
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from quiver.errors import StorageError

Arrays = dict[str, npt.NDArray[np.generic]]
_META_KEY = "__meta__"


def write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fsync_dir(path.parent)


def fsync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_snapshot(path: Path, meta: dict[str, Any], arrays: Arrays) -> None:
    buffer = io.BytesIO()
    meta_bytes = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    np.savez(buffer, allow_pickle=False, **{_META_KEY: meta_bytes}, **arrays)
    write_atomic(path, buffer.getvalue())


def load_snapshot(path: Path) -> tuple[dict[str, Any], Arrays]:
    try:
        with np.load(path, allow_pickle=False) as npz:
            arrays: Arrays = {key: npz[key] for key in npz.files}
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise StorageError(f"snapshot {path} is unreadable: {exc}") from exc
    meta = json.loads(arrays.pop(_META_KEY).tobytes().decode())
    return meta, arrays
