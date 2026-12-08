"""Python prototype of Bounded Multi-Source Shortest Path (BMSSP).

Based on:
Duan, Mao, Mao, Shu, Yin, "Breaking the Sorting Barrier for Directed Single-Source
Shortest Paths" (arXiv:2504.17033v2, 2025).
"""

from __future__ import annotations

import heapq
import math
from typing import Any, Callable

import networkx as nx

# Total-order distance key: (distance, hop_count, node_rank)
DistKey = tuple[float, int, int]
_INF_KEY: DistKey = (math.inf, 0, 0)


def _weight_function(G: nx.Graph, weight: str | Callable) -> Callable[[Any, Any, dict], float]:
    if callable(weight):
        return weight
    if G.is_multigraph():
        return lambda u, v, d: min(attr.get(weight, 1) for attr in d.values())
    return lambda u, v, d: d.get(weight, 1)


class _PartialSortDS:
    """Block-oriented partial priority queue supporting Insert, BatchPrepend, and Pull."""

    def __init__(self, m: int, upper_bound: DistKey) -> None:
        self.m = max(1, m)
        self.upper_bound = upper_bound
        self._best: dict[Any, DistKey] = {}
        self._heap: list[tuple[DistKey, Any]] = []

    def insert(self, key: Any, value: DistKey) -> None:
        if value >= self.upper_bound:
            return
        prev = self._best.get(key)
        if prev is None or value < prev:
            self._best[key] = value
            heapq.heappush(self._heap, (value, key))

    def batch_prepend(self, items: list[tuple[Any, DistKey]]) -> None:
        for key, value in items:
            self.insert(key, value)

    def pull(self) -> tuple[DistKey, list[Any]]:
        """Extract up to `m` smallest valid keys and return a separating upper bound."""
        out: list[Any] = []
        while self._heap and len(out) < self.m:
            val, key = heapq.heappop(self._heap)
            cur = self._best.get(key)
            if cur is None or cur != val:
                continue
            del self._best[key]
            out.append(key)

        sep = self.upper_bound
        while self._heap:
            val, key = self._heap[0]
            cur = self._best.get(key)
            if cur is None or cur != val:
                heapq.heappop(self._heap)
                continue
            sep = val
            break
        return sep, out

    def is_empty(self) -> bool:
        while self._heap:
            val, key = self._heap[0]
            cur = self._best.get(key)
            if cur is None or cur != val:
                heapq.heappop(self._heap)
                continue
            return False
        return True


def bmssp_shortest_paths(
    G: nx.Graph,
    source: Any,
    weight: str | Callable = "weight",
) -> dict[Any, float]:
    """Compute single-source shortest path distances using a BMSSP prototype.

    Parameters
    ----------
    G : NetworkX graph (directed or undirected, non-negative weights)
    source : node
        Starting node.
    weight : string or function, optional (default="weight")
        Edge data key or callable returning non-negative edge weight.

    Returns
    -------
    distances : dict
        Mapping of reachable nodes to their shortest-path distance from `source`.
    """
    if source not in G:
        raise nx.NodeNotFound(f"Source {source} is not in G")

    n = G.number_of_nodes()
    if n <= 1:
        return {source: 0.0}

    weight_fn = _weight_function(G, weight)
    rank: dict[Any, int] = {node: idx for idx, node in enumerate(G.nodes)}

    log2_n = max(1.0, math.log2(n))
    k = max(2, int(log2_n ** (1.0 / 3.0)))
    t = max(2, int(log2_n ** (2.0 / 3.0)))
    max_level = max(1, math.ceil(log2_n / t))

    dist: dict[Any, DistKey] = {source: (0.0, 0, rank[source])}

    def _get_dist(u: Any) -> DistKey:
        return dist.get(u, _INF_KEY)

    def _cand_dist(u: Any, v: Any, w: float) -> DistKey:
        du, hu, _ = _get_dist(u)
        return (du + w, hu + 1, rank[v])

    def _relax(u: Any, v: Any, w: float) -> bool:
        if w < 0:
            raise ValueError("Negative edge weights are not supported by BMSSP")
        cand = _cand_dist(u, v, w)
        if cand < _get_dist(v):
            dist[v] = cand
            return True
        return False

    def _find_pivots(B: DistKey, S: list[Any]) -> tuple[list[Any], set[Any]]:
        W: set[Any] = set(S)
        W_prev: set[Any] = set(S)
        parent: dict[Any, Any] = {}

        for _ in range(k):
            W_curr: set[Any] = set()
            for u in W_prev:
                if _get_dist(u) >= B:
                    continue
                for v, edata in G[u].items():
                    w = weight_fn(u, v, edata)
                    if _relax(u, v, w):
                        parent[v] = u
                        if _get_dist(v) < B and v not in W:
                            W_curr.add(v)
                    elif _cand_dist(u, v, w) == _get_dist(v):
                        if v not in parent:
                            parent[v] = u
                        if _get_dist(v) < B and v not in W:
                            W_curr.add(v)
            W.update(W_curr)
            if len(W) > k * max(1, len(S)):
                return list(S), W
            W_prev = W_curr
            if not W_prev:
                break

        children: dict[Any, list[Any]] = {u: [] for u in W}
        for v, p in parent.items():
            if v in W and p in W and v != p:
                children[p].append(v)

        memo_size: dict[Any, int] = {}

        def _subtree_size(root: Any) -> int:
            if root in memo_size:
                return memo_size[root]
            total = 1
            stack = [root]
            seen = {root}
            while stack:
                curr = stack.pop()
                for ch in children.get(curr, ()):
                    if ch not in seen:
                        seen.add(ch)
                        stack.append(ch)
                        total += 1
            memo_size[root] = total
            return total

        P = [u for u in S if _subtree_size(u) >= k]
        if not P and S:
            P = list(S)
        return P, W

    def _base_case(B: DistKey, S: list[Any]) -> tuple[DistKey, set[Any]]:
        if not S:
            return B, set()
        x = S[0]
        U0: set[Any] = set()
        pq: list[tuple[DistKey, Any]] = [(_get_dist(x), x)]
        visited: set[Any] = set()

        while pq and len(U0) < k + 1:
            dkey, u = heapq.heappop(pq)
            if u in visited or dkey != _get_dist(u) or dkey >= B:
                continue
            visited.add(u)
            U0.add(u)
            for v, edata in G[u].items():
                w = weight_fn(u, v, edata)
                if _relax(u, v, w) or (_cand_dist(u, v, w) == _get_dist(v) and v not in visited):
                    dv = _get_dist(v)
                    if dv < B:
                        heapq.heappush(pq, (dv, v))

        if len(U0) <= k:
            return B, U0
        max_d = max(_get_dist(v) for v in U0)
        U_filtered = {v for v in U0 if _get_dist(v) < max_d}
        return max_d, U_filtered

    def _bmssp(l: int, B: DistKey, S: list[Any]) -> tuple[DistKey, set[Any]]:
        if l == 0:
            return _base_case(B, S)

        P, W = _find_pivots(B, S)
        M = 2 ** max(0, (l - 1) * t)
        D = _PartialSortDS(M, B)
        for x in P:
            D.insert(x, _get_dist(x))

        B_prime = min((_get_dist(x) for x in P), default=B)
        U: set[Any] = set()
        limit = k * (2 ** (l * t))

        while len(U) < limit and not D.is_empty():
            B_i, S_i = D.pull()
            if not S_i:
                break
            B_i_prime, U_i = _bmssp(l - 1, B_i, S_i)
            U.update(U_i)

            K_prepend: list[tuple[Any, DistKey]] = []
            for u in U_i:
                for v, edata in G[u].items():
                    w = weight_fn(u, v, edata)
                    improved = _relax(u, v, w)
                    tight = _cand_dist(u, v, w) == _get_dist(v)
                    if improved or (tight and v not in U_i):
                        dv = _get_dist(v)
                        if B_i <= dv < B:
                            D.insert(v, dv)
                        elif B_i_prime <= dv < B_i:
                            K_prepend.append((v, dv))

            for x in S_i:
                dx = _get_dist(x)
                if B_i_prime <= dx < B_i:
                    K_prepend.append((x, dx))
            D.batch_prepend(K_prepend)
            B_prime = B_i_prime

        if D.is_empty() and len(U) < limit:
            B_prime = B

        final_B = min(B_prime, B)
        for x in W:
            if _get_dist(x) < final_B:
                U.add(x)
        return final_B, U

    _bmssp(max_level, _INF_KEY, [source])
    return {u: dkey[0] for u, dkey in dist.items() if not math.isinf(dkey[0])}
