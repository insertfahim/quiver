import numpy as np
import numpy.typing as npt
import pytest


def clustered(
    n: int, dim: int, *, clusters: int = 32, spread: float = 0.35, seed: int = 0
) -> npt.NDArray[np.float32]:
    """Gaussian-mixture vectors: harder for ANN than uniform noise, like real embeddings."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(clusters, dim))
    labels = rng.integers(0, clusters, size=n)
    return (centers[labels] + spread * rng.normal(size=(n, dim))).astype(np.float32)


def recall_at_k(found: list[set[int]], truth: list[set[int]]) -> float:
    hits = sum(len(f & t) for f, t in zip(found, truth, strict=True))
    return hits / sum(len(t) for t in truth)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)
