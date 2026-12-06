import math

import numpy as np
import pytest

from quiver.bm25 import BM25Index, tokenize
from quiver.fusion import reciprocal_rank_fusion

DOCS = {
    0: "The quick brown fox jumps over the lazy dog",
    1: "A fast brown fox",
    2: "Vector databases index embeddings with HNSW graphs",
    3: "BM25 is a ranking function used by search engines",
    4: "fox fox fox fox fox",
}


@pytest.fixture
def index() -> BM25Index:
    idx = BM25Index()
    for doc_id, text in DOCS.items():
        idx.add(doc_id, text)
    return idx


def test_tokenize_casefolds_and_drops_stopwords() -> None:
    assert tokenize("The HNSW-Graph, is FAST!") == ["hnsw", "graph", "fast"]


def test_matches_hand_computed_score(index: BM25Index) -> None:
    n, df = 5, 1
    lengths = {d: len(tokenize(t)) for d, t in DOCS.items()}
    avgdl = sum(lengths.values()) / n
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    tf, dl = 1, lengths[2]
    want = idf * tf * 2.2 / (tf + 1.2 * (1 - 0.75 + 0.75 * dl / avgdl))
    [(doc, score)] = index.search("embeddings", 5)
    assert doc == 2
    assert score == pytest.approx(want)


def test_term_frequency_saturates_and_length_normalises(index: BM25Index) -> None:
    ranked = [d for d, _ in index.search("fox", 5)]
    assert ranked[0] == 4
    assert set(ranked) == {0, 1, 4}
    assert ranked.index(1) < ranked.index(0)  # shorter doc wins at equal tf


def test_rare_terms_weigh_more(index: BM25Index) -> None:
    assert index.idf("hnsw") > index.idf("fox")


def test_remove_updates_statistics(index: BM25Index) -> None:
    index.remove(4)
    index.remove(4)  # idempotent
    assert len(index) == 4
    assert 4 not in [d for d, _ in index.search("fox", 5)]
    fresh = BM25Index()
    for doc_id, text in DOCS.items():
        if doc_id != 4:
            fresh.add(doc_id, text)
    assert index.search("brown fox", 5) == fresh.search("brown fox", 5)


def test_re_adding_a_doc_replaces_it(index: BM25Index) -> None:
    index.add(2, "nothing relevant")
    assert index.search("embeddings", 5) == []


def test_allowed_mask_filters_results(index: BM25Index) -> None:
    allowed = np.array([True, False, True, True, False])
    assert [d for d, _ in index.search("fox", 5, allowed=allowed)] == [0]


def test_rrf_rewards_agreement_between_rankers() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "b", "d"]])
    assert {item for item, _ in fused[:2]} == {"b", "c"}  # found by both rankers
    scores = dict(fused)
    assert scores["b"] == pytest.approx(2 / 62)
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["b"] > scores["a"]


def test_rrf_weights_and_validation() -> None:
    fused = reciprocal_rank_fusion([["a"], ["b"]], weights=[1.0, 2.0])
    assert fused[0][0] == "b"
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], weights=[1.0, 2.0])
