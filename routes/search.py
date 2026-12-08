"""Point-to-point searches on a road adjacency dict {u: {v: weight}}, instrumented with nodes settled.

Written in the style of the lab companions to Khamis, *Optimization Algorithms* ch. 3-4 (MIT License,
see THIRD_PARTY_NOTICES.md), with heap-based priority queues so timings are comparable across methods.
Each function returns (cost, path, settled).
"""

from __future__ import annotations

import heapq
import math

import networkx as nx

EARTH_RADIUS_M = 6_371_009.0


def reverse(adj: dict) -> dict:
    radj = {n: {} for n in adj}
    for u, nbrs in adj.items():
        for v, w in nbrs.items():
            radj[v][u] = w
    return radj


def haversine_m(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def make_heuristic(coords: dict, target, scale: float = 1.0):
    """Great-circle distance to the target times scale. Admissible for 'length' with scale=1,
    and for 'travel_time' with scale = 1 / (fastest speed in m/s)."""
    tlat, tlon = coords[target]
    cache: dict = {}

    def h(n):
        v = cache.get(n)
        if v is None:
            lat, lon = coords[n]
            v = cache[n] = haversine_m(lat, lon, tlat, tlon) * scale
        return v

    return h


def _trace(parent: dict, n) -> list:
    path = []
    while n is not None:
        path.append(n)
        n = parent[n]
    return path[::-1]


def dijkstra(adj: dict, s, t):
    """Dijkstra stopping at the target (uniform-cost search)."""
    dist, parent, done, pq = {s: 0.0}, {s: None}, set(), [(0.0, s)]
    while pq:
        d, u = heapq.heappop(pq)
        if u in done:
            continue
        done.add(u)
        if u == t:
            return d, _trace(parent, t), len(done)
        for v, w in adj[u].items():
            nd = d + w
            if nd < dist.get(v, math.inf):
                dist[v], parent[v] = nd, u
                heapq.heappush(pq, (nd, v))
    raise nx.NetworkXNoPath(f"No route from {s} to {t}")


def bidirectional_dijkstra(adj: dict, radj: dict, s, t):
    """Forward from s and backward from t; stop when the two smallest keys reach the best meeting cost."""
    if s == t:
        return 0.0, [s], 0
    graphs = (adj, radj)
    dist, parent = [{s: 0.0}, {t: 0.0}], [{s: None}, {t: None}]
    pq, done = [[(0.0, s)], [(0.0, t)]], [set(), set()]
    best, meet = math.inf, None
    while pq[0] and pq[1] and pq[0][0][0] + pq[1][0][0] < best:
        side = 0 if pq[0][0][0] <= pq[1][0][0] else 1  # expand the cheaper frontier
        d, u = heapq.heappop(pq[side])
        if u in done[side]:
            continue
        done[side].add(u)
        for v, w in graphs[side][u].items():
            nd = d + w
            if nd < dist[side].get(v, math.inf):
                dist[side][v], parent[side][v] = nd, u
                heapq.heappush(pq[side], (nd, v))
            if v in dist[1 - side] and nd + dist[1 - side][v] < best:
                best, meet = nd + dist[1 - side][v], v
    if meet is None:
        raise nx.NetworkXNoPath(f"No route from {s} to {t}")
    path = _trace(parent[0], meet) + _trace(parent[1], meet)[::-1][1:]
    return best, path, len(done[0]) + len(done[1])


def astar(adj: dict, s, t, h, weight: float = 1.0):
    """A* with f = g + weight * h. weight=1 with an admissible h is optimal; weight=w costs at most w x optimal."""
    g, parent, done, pq = {s: 0.0}, {s: None}, set(), [(weight * h(s), 0.0, s)]
    while pq:
        _, gu, u = heapq.heappop(pq)
        if u in done:
            continue
        done.add(u)
        if u == t:
            return gu, _trace(parent, t), len(done)
        for v, w in adj[u].items():
            nd = gu + w
            if nd < g.get(v, math.inf):
                g[v], parent[v] = nd, u
                heapq.heappush(pq, (nd + weight * h(v), nd, v))
    raise nx.NetworkXNoPath(f"No route from {s} to {t}")


def beam_search(adj: dict, s, t, h, width: int = 50):
    """Beam search on the frontier: keep only the `width` best nodes by g + h at each level.
    Fast but incomplete: may return a longer route or none (then NetworkXNoPath)."""
    g, parent, seen = {s: 0.0}, {s: None}, {s}
    beam, settled = [s], 0
    while beam:
        settled += len(beam)
        if t in beam:
            return g[t], _trace(parent, t), settled
        nxt = {}
        for u in beam:
            for v, w in adj[u].items():
                nd = g[u] + w
                if v not in seen and nd < nxt.get(v, (math.inf,))[0]:
                    nxt[v] = (nd, u)
        for v, (nd, u) in nxt.items():
            g[v], parent[v] = nd, u
        seen.update(nxt)
        beam = heapq.nsmallest(width, nxt, key=lambda v: g[v] + h(v))
    raise nx.NetworkXNoPath(f"Beam search found no route from {s} to {t}")


def path_cost(adj: dict, path: list) -> float:
    return sum(adj[a][b] for a, b in zip(path, path[1:]))
