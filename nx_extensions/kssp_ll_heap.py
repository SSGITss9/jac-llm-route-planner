"""Label-setting heuristic (KSSP_LL_Heap) for multi-destination k-simple shortest paths.

Based on:
Udhayasekar et al., "Label-Setting Algorithm for Multi-Destination K Simple Shortest
Paths Problem and Application", Algorithms 2024, 17, 325.
"""

from __future__ import annotations

import heapq
from typing import Any, Callable

import networkx as nx


def _weight_function(G: nx.Graph, weight: str | Callable) -> Callable[[Any, Any, dict], float]:
    if callable(weight):
        return weight
    if G.is_multigraph():
        return lambda u, v, d: min(attr.get(weight, 1) for attr in d.values())
    return lambda u, v, d: d.get(weight, 1)


def k_simple_shortest_paths_ll(
    G: nx.Graph,
    source: Any,
    k: int,
    target: Any | None = None,
    weight: str | Callable = "weight",
) -> dict[Any, list[tuple[float, list[Any]]]] | list[tuple[float, list[Any]]]:
    """Compute up to k simple (loopless) shortest paths using KSSP_LL_Heap.

    Uses a two-level heap strategy: each node maintains at most `k` temporary
    labels (evicting the largest when full), while a global min-heap selects
    the smallest temporary label across all nodes to make permanent.

    Parameters
    ----------
    G : NetworkX graph
    source : node
        Starting node.
    k : int
        Number of simple shortest paths to find per destination (k >= 1).
    target : node, optional
        If provided, stops once k paths to `target` are finalized and returns
        a list of `(cost, path)` tuples. If None, computes for all reachable
        nodes and returns `{node: [(cost, path), ...]}`.
    weight : string or function, optional (default="weight")
        Edge data key or callable returning non-negative edge weight.

    Returns
    -------
    paths : dict or list
        If `target` is None, dict mapping each reachable node to a list of
        `(cost, path)` tuples sorted by cost.
        If `target` is given, list of `(cost, path)` tuples for `target`.
    """
    if source not in G:
        raise nx.NodeNotFound(f"Source {source} is not in G")
    if target is not None and target not in G:
        raise nx.NodeNotFound(f"Target {target} is not in G")
    if k < 1:
        raise ValueError("k must be >= 1")

    weight_fn = _weight_function(G, weight)

    # Permanent labels: node -> list of (cost, path)
    perm: dict[Any, list[tuple[float, list[Any]]]] = {n: [] for n in G.nodes}
    # Temporary labels per node: node -> max-heap stored as list of (-cost, label_id, path, path_set)
    # Keeping at most k smallest temporary labels per node.
    temp: dict[Any, list[tuple[float, int, list[Any], frozenset[Any]]]] = {n: [] for n in G.nodes}
    # Global min-heap of candidate labels: (cost, label_id, node, path, path_set)
    global_heap: list[tuple[float, int, Any, list[Any], frozenset[Any]]] = []

    counter = 0
    init_set = frozenset((source,))
    heapq.heappush(temp[source], (-0.0, counter, [source], init_set))
    heapq.heappush(global_heap, (0.0, counter, source, [source], init_set))

    while global_heap:
        cost, lid, u, path, path_set = heapq.heappop(global_heap)

        # Skip if already finalized k paths for u or if label was evicted from temp[u].
        if len(perm[u]) >= k:
            continue

        # Verify label is still in temp[u] (lazy deletion check).
        if not any(item[1] == lid for item in temp[u]):
            continue

        # Remove from temp[u] and finalize into perm[u].
        temp[u] = [item for item in temp[u] if item[1] != lid]
        heapq.heapify(temp[u])
        perm[u].append((cost, path))

        if target is not None and u == target and len(perm[target]) >= k:
            break

        # Relax outgoing edges to form loopless extensions.
        for v, edata in G[u].items():
            if v in path_set or len(perm[v]) >= k:
                continue
            w = weight_fn(u, v, edata)
            if w < 0:
                raise ValueError("Negative edge weights are not supported by KSSP_LL_Heap")
            new_cost = cost + w

            # Enforce per-node temporary label cap of k.
            if len(temp[v]) >= k:
                worst_neg_cost = temp[v][0][0]
                if new_cost >= -worst_neg_cost:
                    continue
                heapq.heappop(temp[v])

            counter += 1
            new_path = path + [v]
            new_set = path_set | {v}
            heapq.heappush(temp[v], (-new_cost, counter, new_path, new_set))
            heapq.heappush(global_heap, (new_cost, counter, v, new_path, new_set))

    if target is not None:
        if not perm[target]:
            raise nx.NetworkXNoPath(f"No path between {source} and {target}.")
        return perm[target]
    return perm
