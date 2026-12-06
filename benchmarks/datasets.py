"""Benchmark datasets: a seeded synthetic mixture and the SIFT-small corpus."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from quiver.distance import Metric
from quiver.flat import FlatIndex

DATASETS_DIR = Path(__file__).resolve().parent.parent / "datasets"


@dataclass(frozen=True)
class Dataset:
    name: str
    metric: Metric
    base: npt.NDArray[np.float32]
    queries: npt.NDArray[np.float32]
    ground_truth: npt.NDArray[np.int64]  # (n_queries, >= k) exact neighbour ids

    @property
    def description(self) -> str:
        n, dim = self.base.shape
        return f"{self.name}: {n:,} x {dim}-d, {len(self.queries)} queries, {self.metric}"


def synthetic(
    n: int = 20_000, dim: int = 128, n_queries: int = 500, k: int = 100, seed: int = 0
) -> Dataset:
    """Gaussian mixture (200 clusters): clustered like real embeddings, unlike uniform noise.

    Ground truth is computed with the exact :class:`FlatIndex`.
    """
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(200, dim))

    def sample(count: int) -> npt.NDArray[np.float32]:
        labels = rng.integers(0, len(centers), size=count)
        return (centers[labels] + 0.6 * rng.normal(size=(count, dim))).astype(np.float32)

    base, queries = sample(n), sample(n_queries)
    flat = FlatIndex(dim, Metric.COSINE)
    flat.add_batch(base)
    truth = np.stack([flat.search(q, k)[0] for q in queries]).astype(np.int64)
    return Dataset(f"synthetic-{n // 1000}k", Metric.COSINE, base, queries, truth)


def _read_vecs(path: Path, dtype: type[np.generic]) -> npt.NDArray[np.generic]:
    """TEXMEX .fvecs/.ivecs: each row is an int32 dimension followed by that many values."""
    raw = np.fromfile(path, dtype=np.int32)
    dim = int(raw[0])
    return raw.reshape(-1, dim + 1)[:, 1:].copy().view(dtype)


def sift_small(root: Path = DATASETS_DIR) -> Dataset:
    folder = root / "siftsmall"
    if not (folder / "siftsmall_base.fvecs").exists():
        raise FileNotFoundError(f"{folder} missing; run scripts/download_sift.sh first")
    base = _read_vecs(folder / "siftsmall_base.fvecs", np.float32).astype(np.float32)
    queries = _read_vecs(folder / "siftsmall_query.fvecs", np.float32).astype(np.float32)
    truth = _read_vecs(folder / "siftsmall_groundtruth.ivecs", np.int32).astype(np.int64)
    return Dataset("sift-small-10k", Metric.L2, base, queries, truth)
