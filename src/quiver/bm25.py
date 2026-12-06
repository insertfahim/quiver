"""Okapi BM25 over an in-memory inverted index, from scratch.

    score(D, Q) = sum_{t in Q} idf(t) * tf(t,D) * (k1 + 1)
                               / (tf(t,D) + k1 * (1 - b + b * |D| / avgdl))
    idf(t)      = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

The "+1" inside the log (Lucene's variant) keeps idf positive for very common terms.
Statistics (N, df, avgdl) are maintained incrementally so adds and removes are
O(unique terms in the document); scoring only touches the postings of query terms.
"""

import heapq
import math
import re
from collections import Counter

import numpy as np
import numpy.typing as npt

_TOKEN = re.compile(r"\w+", re.UNICODE)
_STOPWORD_TEXT = (
    "a an and are as at be but by for if in into is it no not of on or such that the "
    "their then there these they this to was will with"
)
STOPWORDS = frozenset(_STOPWORD_TEXT.split())


def tokenize(text: str) -> list[str]:
    """Casefold, split on non-word characters, drop English stopwords."""
    return [t for t in _TOKEN.findall(text.casefold()) if t not in STOPWORDS]


class BM25Index:
    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._postings: dict[str, dict[int, int]] = {}
        self._doc_len: dict[int, int] = {}
        self._doc_terms: dict[int, tuple[str, ...]] = {}
        self._total_len = 0

    def __len__(self) -> int:
        return len(self._doc_len)

    def add(self, doc_id: int, text: str) -> None:
        if doc_id in self._doc_len:
            self.remove(doc_id)
        counts = Counter(tokenize(text))
        for term, tf in counts.items():
            self._postings.setdefault(term, {})[doc_id] = tf
        length = sum(counts.values())
        self._doc_len[doc_id] = length
        self._doc_terms[doc_id] = tuple(counts)
        self._total_len += length

    def remove(self, doc_id: int) -> None:
        if doc_id not in self._doc_len:
            return
        for term in self._doc_terms.pop(doc_id):
            postings = self._postings[term]
            del postings[doc_id]
            if not postings:
                del self._postings[term]
        self._total_len -= self._doc_len.pop(doc_id)

    def idf(self, term: str) -> float:
        df = len(self._postings.get(term, ()))
        n = len(self._doc_len)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def search(
        self, query: str, k: int, allowed: npt.NDArray[np.bool_] | None = None
    ) -> list[tuple[int, float]]:
        """Top-``k`` (doc_id, score) pairs, best first. Docs with score 0 are omitted."""
        if not self._doc_len or k < 1:
            return []
        avgdl = self._total_len / len(self._doc_len)
        scores: dict[int, float] = {}
        for term in set(tokenize(query)):
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self.idf(term)
            for doc_id, tf in postings.items():
                if allowed is not None and not allowed[doc_id]:
                    continue
                norm = tf + self.k1 * (1 - self.b + self.b * self._doc_len[doc_id] / avgdl)
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * tf * (self.k1 + 1) / norm
        return heapq.nlargest(k, scores.items(), key=lambda item: (item[1], -item[0]))
