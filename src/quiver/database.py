"""A directory of collections. This is the embeddable entry point.

db = Database("./data")
docs = db.create_collection(CollectionConfig(name="docs", dim=384))
"""

import shutil
import threading
from pathlib import Path
from typing import Any

from quiver.collection import CONFIG_FILE, Collection
from quiver.errors import CollectionExistsError, CollectionNotFoundError
from quiver.models import CollectionConfig
from quiver.wal import SyncMode


class Database:
    """Owns every collection under ``root``. Thread-safe."""

    def __init__(
        self, root: str | Path, *, sync: SyncMode = "always", snapshot_every: int = 10_000
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._options: dict[str, Any] = {"sync": sync, "snapshot_every": snapshot_every}
        self._registry_lock = threading.Lock()
        self._collections: dict[str, Collection] = {}
        for child in sorted(self.root.iterdir()):
            if (child / CONFIG_FILE).is_file():
                self._collections[child.name] = Collection.open(child, **self._options)

    def create_collection(self, config: CollectionConfig) -> Collection:
        with self._registry_lock:
            if config.name in self._collections or (self.root / config.name).exists():
                raise CollectionExistsError(f"collection {config.name!r} already exists")
            collection = Collection.create(self.root / config.name, config, **self._options)
            self._collections[config.name] = collection
            return collection

    def get_collection(self, name: str) -> Collection:
        with self._registry_lock:
            collection = self._collections.get(name)
        if collection is None:
            raise CollectionNotFoundError(f"collection {name!r} not found")
        return collection

    def list_collections(self) -> list[str]:
        with self._registry_lock:
            return sorted(self._collections)

    def drop_collection(self, name: str) -> None:
        with self._registry_lock:
            collection = self._collections.pop(name, None)
            if collection is None:
                raise CollectionNotFoundError(f"collection {name!r} not found")
            collection.close()
            shutil.rmtree(collection.path)

    def close(self) -> None:
        with self._registry_lock:
            for collection in self._collections.values():
                collection.close()
            self._collections.clear()

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
