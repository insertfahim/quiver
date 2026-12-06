"""Hierarchical Navigable Small World graph (Malkov & Yashunin, 2016), from scratch.

Layout
------
* Vectors live in a :class:`~quiver.vectors.VectorStore` indexed by dense internal ids.
* ``_links[node][level]`` is the adjacency list of ``node`` on ``level``. Every node is on
  level 0; a node drawn at level ``L`` also appears on levels ``1..L``. Level ``L`` is
  drawn from a geometric distribution with ``mL = 1 / ln(M)`` so each layer up holds
  roughly ``1/M`` of the nodes below it.
* Search descends greedily from the single top-level entry point, then runs a beam
  search of width ``ef`` on level 0.

Per-hop work is vectorised: when a node is expanded, the distances to *all* of its
unvisited neighbours are computed in one NumPy call. Python is still the bottleneck for
the heap bookkeeping, which is the main reason this is ~10-100x slower than hnswlib.

Deletes are tombstones: a deleted node is still traversed (so the graph stays connected)
but never returned. :meth:`HNSWIndex.repair` later rewires every node that points at a
tombstone to that tombstone's live neighbours and isolates the tombstone.
"""

import heapq
import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from quiver.distance import FloatArray, Metric, as_matrix, as_vector, distances, pairwise, top_k
from quiver.errors import InvalidConfigError, PointNotFoundError
from quiver.vectors import Float32Store, VectorStore

BoolArray = npt.NDArray[np.bool_]
IntArray = npt.NDArray[np.intp]
Candidate = tuple[float, int]  # (distance, internal id)


@dataclass(frozen=True)
class HNSWParams:
    """Index hyper-parameters.

    m:                 max out-degree on levels >= 1 (level 0 allows ``2 * m``).
    ef_construction:   beam width while inserting; higher = better graph, slower build.
    ef_search:         default beam width while querying; the recall/latency knob.
    repair_threshold:  auto-repair once pending tombstones exceed this fraction of live nodes.
    seed:              RNG seed for level assignment (makes builds reproducible).
    """

    m: int = 16
    ef_construction: int = 200
    ef_search: int = 64
    repair_threshold: float = 0.1
    seed: int = 42

    def __post_init__(self) -> None:
        if self.m < 2:
            raise InvalidConfigError("m must be >= 2")
        if self.ef_construction < 1 or self.ef_search < 1:
            raise InvalidConfigError("ef_construction and ef_search must be >= 1")
        if not 0.0 < self.repair_threshold <= 1.0:
            raise InvalidConfigError("repair_threshold must be in (0, 1]")

    @property
    def max_m0(self) -> int:
        return 2 * self.m


class HNSWIndex:
    """Approximate nearest-neighbour index. Not thread-safe: callers hold a lock."""

    def __init__(
        self,
        dim: int,
        metric: Metric = Metric.COSINE,
        params: HNSWParams | None = None,
        store: VectorStore | None = None,
    ) -> None:
        if dim < 1:
            raise InvalidConfigError("dim must be >= 1")
        self.dim = dim
        self.metric = metric
        self.params = params or HNSWParams()
        self.store: VectorStore = store if store is not None else Float32Store(dim)
        self._links: list[list[list[int]]] = []
        self._levels: list[int] = []
        self._deleted: BoolArray = np.zeros(1024, dtype=np.bool_)
        self._pending_repair: set[int] = set()
        self._num_deleted = 0
        self._entry: int | None = None
        self._max_level = -1
        self._ml = 1.0 / math.log(self.params.m)
        self._rng = np.random.default_rng(self.params.seed)

    # ------------------------------------------------------------------ properties
    def __len__(self) -> int:
        """Number of live (non-deleted) vectors."""
        return len(self._levels) - self._num_deleted

    @property
    def capacity_used(self) -> int:
        """Number of internal ids allocated, including tombstones."""
        return len(self._levels)

    @property
    def pending_repairs(self) -> int:
        return len(self._pending_repair)

    def is_deleted(self, node: int) -> bool:
        return bool(self._deleted[node])

    def vector(self, node: int) -> FloatArray:
        row: FloatArray = self.store.get([node])[0]
        return row

    # ------------------------------------------------------------------ insertion
    def add_batch(self, vectors: npt.ArrayLike) -> list[int]:
        """Insert vectors one by one (HNSW insertion is inherently sequential)."""
        matrix = as_matrix(vectors, self.dim, self.metric)
        self.store.prepare(matrix)
        return [self._insert(row) for row in matrix]

    def add(self, vector: npt.ArrayLike) -> int:
        return self.add_batch(vector)[0]

    def _insert(self, vector: FloatArray) -> int:
        node = self.store.append(vector.reshape(1, -1))
        level = self._random_level()
        self._levels.append(level)
        self._links.append([[] for _ in range(level + 1)])
        self._grow_deleted(node + 1)
        query = self.store.get([node])[0]  # quantised stores may round the vector

        if self._entry is None:
            self._entry, self._max_level = node, level
            return node

        entry = self._entry
        entry_dist = float(distances(query, self.store.get([entry]), self.metric)[0])
        for layer in range(self._max_level, level, -1):
            entry, entry_dist = self._greedy_closest(query, entry, entry_dist, layer)

        entries: list[Candidate] = [(entry_dist, entry)]
        live = ~self._deleted
        for layer in range(min(level, self._max_level), -1, -1):
            found = self._search_layer(query, entries, self.params.ef_construction, layer, live)
            found = [c for c in found if c[1] != node]
            neighbours = self._select_neighbours(found, self.params.m)
            self._links[node][layer] = neighbours
            for other in neighbours:
                self._connect(other, node, layer)
            entries = found or entries

        if level > self._max_level:
            self._entry, self._max_level = node, level
        return node

    def _random_level(self) -> int:
        return int(-math.log(1.0 - self._rng.random()) * self._ml)

    def _max_degree(self, layer: int) -> int:
        return self.params.max_m0 if layer == 0 else self.params.m

    def _connect(self, node: int, new_neighbour: int, layer: int) -> None:
        """Add a back-link and shrink the list with the heuristic if it overflows."""
        links = self._links[node][layer]
        links.append(new_neighbour)
        if len(links) <= self._max_degree(layer):
            return
        base = self.store.get([node])[0]
        dists = distances(base, self.store.get(links), self.metric)
        ranked = sorted(zip(dists.tolist(), links, strict=True))
        self._links[node][layer] = self._select_neighbours(ranked, self._max_degree(layer))

    def _select_neighbours(self, candidates: list[Candidate], m: int) -> list[int]:
        """Heuristic selection (Malkov & Yashunin, Algorithm 4).

        Walk candidates nearest-first and keep one only if it is closer to the base
        node than to every neighbour already kept. This prefers edges pointing in
        *diverse directions*, which keeps clustered data navigable where a plain
        "M closest" rule would spend every edge inside the local cluster.
        """
        candidates = sorted(candidates)
        if len(candidates) <= m:
            return [c[1] for c in candidates]
        ids = [c[1] for c in candidates]
        between = pairwise(self.store.get(ids), self.metric)
        kept: list[int] = []
        for i, (dist_to_base, _) in enumerate(candidates):
            if not kept or float(between[i, kept].min()) > dist_to_base:
                kept.append(i)
                if len(kept) == m:
                    break
        return [ids[i] for i in kept]

    # ------------------------------------------------------------------ search
    def search(
        self,
        query: npt.ArrayLike,
        k: int,
        ef: int | None = None,
        allowed: BoolArray | None = None,
    ) -> tuple[IntArray, FloatArray]:
        """Approximate k-NN. ``allowed`` (indexed by internal id) restricts *results*
        while traversal still passes through disallowed nodes ("in-graph filtering")."""
        q = as_vector(query, self.dim, self.metric)
        if self._entry is None or k < 1:
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.float32)
        eligible = self._eligible_mask(allowed)
        entry = self._entry
        entry_dist = float(distances(q, self.store.get([entry]), self.metric)[0])
        for layer in range(self._max_level, 0, -1):
            entry, entry_dist = self._greedy_closest(q, entry, entry_dist, layer)
        beam = max(ef or self.params.ef_search, k)
        found = self._search_layer(q, [(entry_dist, entry)], beam, 0, eligible)[:k]
        ids = np.fromiter((c[1] for c in found), dtype=np.intp, count=len(found))
        dists = np.fromiter((c[0] for c in found), dtype=np.float32, count=len(found))
        return ids, dists

    def exact_search(
        self, query: npt.ArrayLike, k: int, allowed: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]:
        """Brute-force scan over eligible nodes. Used for highly selective filters."""
        q = as_vector(query, self.dim, self.metric)
        candidates = np.flatnonzero(self._eligible_mask(allowed))
        if candidates.size == 0 or k < 1:
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.float32)
        dists = distances(q, self.store.get(candidates), self.metric)
        order = top_k(dists, k)
        return candidates[order], dists[order]

    def _eligible_mask(self, allowed: BoolArray | None) -> BoolArray:
        n = len(self._levels)
        mask: BoolArray = ~self._deleted[:n]
        if allowed is not None:
            mask = mask & allowed[:n]
        return mask

    def _greedy_closest(
        self, query: FloatArray, entry: int, entry_dist: float, layer: int
    ) -> tuple[int, float]:
        """ef=1 descent used on the upper layers: hop to any closer neighbour until none."""
        best, best_dist = entry, entry_dist
        improved = True
        while improved:
            improved = False
            links = self._links[best][layer]
            if not links:
                break
            dists = distances(query, self.store.get(links), self.metric)
            i = int(np.argmin(dists))
            if float(dists[i]) < best_dist:
                best, best_dist, improved = links[i], float(dists[i]), True
        return best, best_dist

    def _search_layer(
        self,
        query: FloatArray,
        entries: list[Candidate],
        ef: int,
        layer: int,
        eligible: BoolArray,
    ) -> list[Candidate]:
        """Beam search on one layer; returns up to ``ef`` eligible candidates, nearest first.

        ``candidates`` is a min-heap of nodes to expand; ``results`` is a max-heap
        (negated distances) of the best ``ef`` eligible nodes seen. Ineligible nodes
        (tombstoned or filtered out) are expanded but never enter ``results``.
        """
        visited = {node for _, node in entries}
        candidates = list(entries)
        heapq.heapify(candidates)
        results: list[tuple[float, int]] = [(-d, n) for d, n in entries if eligible[n]]
        heapq.heapify(results)
        while results and len(results) > ef:
            heapq.heappop(results)
        worst = -results[0][0] if len(results) >= ef else math.inf

        while candidates:
            dist, node = heapq.heappop(candidates)
            if dist > worst:
                break
            fresh = [n for n in self._links[node][layer] if n not in visited]
            if not fresh:
                continue
            visited.update(fresh)
            fresh_dists = distances(query, self.store.get(fresh), self.metric).tolist()
            fresh_ok = eligible[fresh].tolist()
            for n, d, ok in zip(fresh, fresh_dists, fresh_ok, strict=True):
                if d >= worst:
                    continue
                heapq.heappush(candidates, (d, n))
                if ok:
                    heapq.heappush(results, (-d, n))
                    if len(results) > ef:
                        heapq.heappop(results)
                    if len(results) >= ef:
                        worst = -results[0][0]
        return sorted((-d, n) for d, n in results)

    # ------------------------------------------------------------------ deletion
    def mark_deleted(self, node: int) -> None:
        """Tombstone ``node``. Auto-repairs when tombstones pile up."""
        if node < 0 or node >= len(self._levels) or self._deleted[node]:
            raise PointNotFoundError(f"internal id {node} is not a live node")
        self._deleted[node] = True
        self._num_deleted += 1
        self._pending_repair.add(node)
        if len(self._pending_repair) > max(1, self.params.repair_threshold * len(self)):
            self.repair()

    def repair(self) -> None:
        """Rewire every live node that links to a pending tombstone, then isolate it.

        For a live node ``u`` that points at tombstones, the replacement candidates are
        ``u``'s live neighbours plus the live neighbours of each tombstone it pointed at
        (a 2-hop patch), re-pruned with the same heuristic used during insertion.
        Cost is one pass over all nodes, which is why repairs are batched.
        """
        if not self._pending_repair:
            return
        dead = self._deleted
        for node in range(len(self._levels)):
            if dead[node]:
                continue
            for layer, links in enumerate(self._links[node]):
                if links and dead[links].any():
                    self._links[node][layer] = self._patched_links(node, layer, links)
        for node in self._pending_repair:
            self._links[node] = [[] for _ in self._links[node]]
        self._pending_repair.clear()
        if self._entry is not None and dead[self._entry]:
            self._choose_new_entry()

    def _patched_links(self, node: int, layer: int, links: list[int]) -> list[int]:
        dead = self._deleted
        pool = {n for n in links if not dead[n]}
        for gone in (n for n in links if dead[n]):
            if layer < len(self._links[gone]):
                pool.update(n for n in self._links[gone][layer] if not dead[n])
        pool.discard(node)
        if not pool:
            return []
        ids = list(pool)
        dists = distances(self.store.get([node])[0], self.store.get(ids), self.metric)
        ranked = sorted(zip(dists.tolist(), ids, strict=True))
        return self._select_neighbours(ranked, self._max_degree(layer))

    def _choose_new_entry(self) -> None:
        live = [(lvl, node) for node, lvl in enumerate(self._levels) if not self._deleted[node]]
        if not live:
            self._entry, self._max_level = None, -1
            return
        self._max_level, self._entry = max(live, key=lambda t: (t[0], -t[1]))

    def _grow_deleted(self, needed: int) -> None:
        if needed <= self._deleted.shape[0]:
            return
        grown = np.zeros(max(needed, 2 * self._deleted.shape[0]), dtype=np.bool_)
        grown[: self._deleted.shape[0]] = self._deleted
        self._deleted = grown

    # ------------------------------------------------------------------ persistence
    def graph_arrays(self) -> dict[str, npt.NDArray[np.generic]]:
        """Serialise the graph (not the vectors) into flat arrays (CSR-style)."""
        counts: list[int] = []
        targets: list[int] = []
        for node_links in self._links:
            for links in node_links:
                counts.append(len(links))
                targets.extend(links)
        n = len(self._levels)
        return {
            "levels": np.asarray(self._levels, dtype=np.int32),
            "link_counts": np.asarray(counts, dtype=np.int32),
            "link_targets": np.asarray(targets, dtype=np.int64),
            "deleted": self._deleted[:n].copy(),
            "pending": np.asarray(sorted(self._pending_repair), dtype=np.int64),
            "entry": np.asarray([-1 if self._entry is None else self._entry], dtype=np.int64),
        }

    def load_graph(self, arrays: dict[str, npt.NDArray[np.generic]]) -> None:
        """Inverse of :meth:`graph_arrays`; the store must already hold the vectors."""
        levels = [int(x) for x in arrays["levels"]]
        counts = iter(int(c) for c in arrays["link_counts"])
        targets = [int(t) for t in arrays["link_targets"]]
        links: list[list[list[int]]] = []
        pos = 0
        for level in levels:
            node_links = []
            for _ in range(level + 1):
                c = next(counts)
                node_links.append(targets[pos : pos + c])
                pos += c
            links.append(node_links)
        self._levels, self._links = levels, links
        self._grow_deleted(len(levels))
        self._deleted[: len(levels)] = np.asarray(arrays["deleted"], dtype=np.bool_)
        self._num_deleted = int(self._deleted[: len(levels)].sum())
        self._pending_repair = {int(x) for x in arrays["pending"]}
        entry = int(np.asarray(arrays["entry"])[0])
        self._entry = None if entry < 0 else entry
        self._max_level = -1 if self._entry is None else levels[self._entry]
