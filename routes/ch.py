"""Contraction hierarchies (CH) for directed road graphs.

Adapted from Listing 4.10 of Alaa Khamis, *Optimization Algorithms: AI techniques for design,
planning, and control problems* (Manning, 2024), companion code, MIT License (see
THIRD_PARTY_NOTICES.md in this folder).

Changes from the listing:
- any edge attribute as the weight (length, travel_time, ...), not only "length";
- works on a plain adjacency dict {u: {v: weight}} as well as an OSMnx MultiDiGraph;
- the query stops as soon as both frontiers are no cheaper than the best route found
  (the standard CH stopping rule; the listing searched both upward graphs exhaustively);
- shortcut unpacking is iterative (no recursion limit on long routes);
- timing and memory are measured by the caller, not inside the functions.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from time import perf_counter

import networkx as nx


@dataclass(frozen=True)
class Arc:
    """A directed original edge or a CH shortcut (left/right: the two arcs it replaces)."""

    u: object
    v: object
    weight: float
    left: int | None = None
    right: int | None = None


@dataclass
class CHIndex:
    arcs: list
    rank: dict
    forward_upward: dict
    backward_upward: dict
    preprocessing_s: float
    shortcuts: int


@dataclass
class CHResult:
    distance: float
    route: list
    settled: int
    hierarchy_arcs: int


def min_edge_adjacency(G: nx.MultiDiGraph, weight: str = "length") -> dict:
    """{u: {v: smallest weight among parallel edges}}, self-loops dropped."""
    adj = {n: {} for n in G.nodes}
    for u, v, d in G.edges(data=True):
        if u == v:
            continue
        w = float(d.get(weight, math.inf))
        if w < adj[u].get(v, math.inf):
            adj[u][v] = w
    return adj


def _witness_search(source, banned, cutoff, active, out, arcs) -> dict:
    """Bounded Dijkstra that ignores the node being contracted."""
    dist = {source: 0.0}
    pq = [(0.0, source)]
    while pq:
        d, u = heapq.heappop(pq)
        if d != dist.get(u) or d > cutoff:
            continue
        for v, arc_id in out[u].items():
            if v == banned or v not in active:
                continue
            nd = d + arcs[arc_id].weight
            if nd <= cutoff and nd < dist.get(v, math.inf):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist


def build(adj: dict) -> CHIndex:
    """Contract every node (lazy importance updates) and build the upward search graphs."""
    start = perf_counter()
    nodes = list(adj)
    arcs: list[Arc] = []
    out = {n: {} for n in nodes}
    inc = {n: {} for n in nodes}
    for u, nbrs in adj.items():
        for v, w in nbrs.items():
            out[u][v] = len(arcs)
            inc[v][u] = len(arcs)
            arcs.append(Arc(u, v, w))
    original = len(arcs)
    active = set(nodes)
    contracted_nbrs = dict.fromkeys(nodes, 0)
    level = dict.fromkeys(nodes, 0)
    rank: dict = {}
    hierarchy: set[int] = set()

    def importance(n):
        i, o = len(inc[n]), len(out[n])
        return i * o - i - o + contracted_nbrs[n] + level[n]

    pq = [(importance(n), t, n) for t, n in enumerate(nodes)]
    heapq.heapify(pq)
    tie = len(pq)

    while active:
        _, _, node = heapq.heappop(pq)
        if node not in active:
            continue
        imp = importance(node)
        while pq and pq[0][2] not in active:
            heapq.heappop(pq)
        if pq and imp > pq[0][0]:  # lazy update: re-queue if no longer the least important
            heapq.heappush(pq, (imp, tie, node))
            tie += 1
            continue

        preds = list(inc[node].items())
        succs = list(out[node].items())
        for p, left in preds:
            cands = {}
            for s, right in succs:
                if p == s:
                    continue
                cw = arcs[left].weight + arcs[right].weight
                existing = out[p].get(s)
                if existing is None or cw < arcs[existing].weight:
                    cands[s] = (cw, right)
            if not cands:
                continue
            witness = _witness_search(p, node, max(c[0] for c in cands.values()), active, out, arcs)
            for s, (cw, right) in cands.items():
                if witness.get(s, math.inf) <= cw + 1e-9:
                    continue  # another path is as short: no shortcut needed
                out[p][s] = len(arcs)
                inc[s][p] = len(arcs)
                arcs.append(Arc(p, s, cw, left, right))

        hierarchy.update(inc[node].values())
        hierarchy.update(out[node].values())
        nbrs = set(inc[node]) | set(out[node])
        rank[node] = len(rank)
        active.remove(node)
        for p in list(inc[node]):
            out[p].pop(node, None)
        for s in list(out[node]):
            inc[s].pop(node, None)
        inc[node].clear()
        out[node].clear()
        for n in nbrs:
            if n in active:
                contracted_nbrs[n] += 1
                level[n] = max(level[n], level[node] + 1)
                heapq.heappush(pq, (importance(n), tie, n))
                tie += 1

    fwd = {n: [] for n in nodes}
    bwd = {n: [] for n in nodes}
    for arc_id in hierarchy:
        a = arcs[arc_id]
        if rank[a.u] < rank[a.v]:
            fwd[a.u].append((a.v, arc_id))
        elif rank[a.u] > rank[a.v]:
            bwd[a.v].append((a.u, arc_id))
    return CHIndex(arcs, rank, fwd, bwd, perf_counter() - start, len(arcs) - original)


def _unpack(arc_id: int, arcs: list) -> list:
    """Expand a (possibly nested) shortcut into the original node sequence."""
    nodes, stack = [], [arc_id]
    while stack:
        a = arcs[stack.pop()]
        if a.left is None:
            if not nodes:
                nodes.append(a.u)
            nodes.append(a.v)
        else:
            stack.append(a.right)
            stack.append(a.left)
    return nodes


def query(index: CHIndex, source, target) -> CHResult:
    """Bidirectional upward search; stops when neither frontier can improve the best route."""
    if source == target:
        return CHResult(0.0, [source], 0, 0)
    arcs = index.arcs
    dist = [{source: 0.0}, {target: 0.0}]
    parent = [{}, {}]
    pq = [[(0.0, source)], [(0.0, target)]]
    settled = [set(), set()]
    graphs = (index.forward_upward, index.backward_upward)
    best, meet = math.inf, None

    while pq[0] or pq[1]:
        for side in (0, 1):  # drop stale queue entries
            while pq[side] and (pq[side][0][1] in settled[side] or pq[side][0][0] != dist[side].get(pq[side][0][1])):
                heapq.heappop(pq[side])
        top = [pq[s][0][0] if pq[s] else math.inf for s in (0, 1)]
        if min(top) >= best:
            break  # stopping rule: no unsettled node on either side can lead to a shorter route
        side = 0 if top[0] <= top[1] else 1
        d, u = heapq.heappop(pq[side])
        settled[side].add(u)
        other = dist[1 - side]
        if u in other and d + other[u] < best:
            best, meet = d + other[u], u
        for v, arc_id in graphs[side][u]:
            nd = d + arcs[arc_id].weight
            if nd < dist[side].get(v, math.inf):
                dist[side][v] = nd
                parent[side][v] = (u, arc_id)
                heapq.heappush(pq[side], (nd, v))
                if v in other and nd + other[v] < best:
                    best, meet = nd + other[v], v

    if meet is None:
        raise nx.NetworkXNoPath(f"No route from {source} to {target}")
    up, n = [], meet
    while n != source:
        n, arc_id = parent[0][n]
        up.append(arc_id)
    up.reverse()
    down, n = [], meet
    while n != target:
        n, arc_id = parent[1][n]
        down.append(arc_id)
    route: list = []
    for arc_id in up + down:
        seg = _unpack(arc_id, arcs)
        route.extend(seg if not route else seg[1:])
    return CHResult(best, route, len(settled[0]) + len(settled[1]), len(up) + len(down))
