"""Simplified Memory-Bounded A* (SMA*) shortest-path algorithm for NetworkX."""

from __future__ import annotations

import math
from typing import Any, Callable

import networkx as nx


def _weight_function(G: nx.Graph, weight: str | Callable) -> Callable[[Any, Any, dict], float]:
    """Return a callable edge-weight accessor matching NetworkX conventions."""
    if callable(weight):
        return weight
    if G.is_multigraph():
        return lambda u, v, d: min(attr.get(weight, 1) for attr in d.values())
    return lambda u, v, d: d.get(weight, 1)


class _SMANode:
    """Internal search-tree node for SMA*."""

    __slots__ = ("node", "g", "f", "parent", "children", "forgotten_f", "depth")

    def __init__(
        self,
        node: Any,
        g: float,
        f: float,
        parent: _SMANode | None = None,
        depth: int = 0,
    ) -> None:
        self.node = node
        self.g = g
        self.f = f
        self.parent = parent
        self.children: dict[Any, _SMANode] = {}
        self.forgotten_f: float = math.inf
        self.depth = depth

    def is_leaf(self) -> bool:
        return len(self.children) == 0


def sma_star_path(
    G: nx.Graph,
    source: Any,
    target: Any,
    heuristic: Callable[[Any, Any], float] | None = None,
    weight: str | Callable = "weight",
    max_nodes: int = 1000,
) -> list[Any]:
    """Return a shortest path between source and target using Simplified Memory-Bounded A* (SMA*).

    Parameters
    ----------
    G : NetworkX graph
    source : node
        Starting node for path.
    target : node
        Ending node for path.
    heuristic : function, optional
        A function to evaluate the estimate of the distance from a node to the target.
        The function takes two nodes arguments and must return a number.
        If None, defaults to 0 (reducing to memory-bounded Dijkstra).
    weight : string or function, optional (default="weight")
        Edge data key or callable returning edge weight.
    max_nodes : int, optional (default=1000)
        Maximum number of search-tree nodes kept in memory simultaneously.

    Returns
    -------
    path : list
        List of nodes in a shortest path from source to target.

    Raises
    ------
    NetworkXNoPath
        If no path exists between source and target.
    NodeNotFound
        If either source or target is not in G.
    ValueError
        If max_nodes < 2.
    """
    if source not in G:
        raise nx.NodeNotFound(f"Source {source} is not in G")
    if target not in G:
        raise nx.NodeNotFound(f"Target {target} is not in G")
    if max_nodes < 2:
        raise ValueError("max_nodes must be at least 2")
    if source == target:
        return [source]

    if heuristic is None:
        def heuristic(u: Any, v: Any) -> float:
            return 0.0

    weight_fn = _weight_function(G, weight)
    root = _SMANode(source, 0.0, float(heuristic(source, target)), parent=None, depth=0)

    # Active nodes in memory (tree nodes).
    in_memory: set[_SMANode] = {root}
    # Best g-cost seen per graph node among currently retained nodes to prune cycles/worse duplicates.
    best_g: dict[Any, float] = {source: 0.0}

    def _backup_f(n: _SMANode) -> None:
        """Propagate minimum f-cost of children/forgotten children upward."""
        curr = n
        while curr is not None:
            child_min = min((c.f for c in curr.children.values()), default=math.inf)
            new_f = min(child_min, curr.forgotten_f)
            if math.isinf(new_f) and curr.is_leaf():
                break
            if new_f != curr.f and (curr.children or not math.isinf(curr.forgotten_f)):
                curr.f = new_f
                curr = curr.parent
            else:
                break

    def _evict_worst_leaf(protected: _SMANode) -> bool:
        """Evict the highest-f (and shallowest on ties) leaf node not equal to protected."""
        leaves = [n for n in in_memory if n.is_leaf() and n is not protected and n.parent is not None]
        if not leaves:
            return False
        worst = max(leaves, key=lambda n: (n.f, -n.depth))
        parent = worst.parent
        assert parent is not None
        parent.children.pop(worst.node, None)
        parent.forgotten_f = min(parent.forgotten_f, worst.f)
        in_memory.remove(worst)
        if best_g.get(worst.node) == worst.g:
            best_g.pop(worst.node, None)
        _backup_f(parent)
        return True

    while in_memory:
        # Select best expandable node (lowest f, deepest on ties).
        candidates = [n for n in in_memory if not math.isinf(n.f)]
        if not candidates:
            break
        best = min(candidates, key=lambda n: (n.f, -n.depth))

        if best.node == target:
            path = []
            curr: _SMANode | None = best
            while curr is not None:
                path.append(curr.node)
                curr = curr.parent
            path.reverse()
            return path

        # Expand best node: generate un-materialized or previously forgotten successors.
        min_child_f = min((c.f for c in best.children.values()), default=math.inf)
        if not best.children or best.forgotten_f <= best.f or best.forgotten_f < min_child_f:
            nbrs = G[best.node]
            generated_any = False
            for nbr, edata in nbrs.items():
                if nbr in best.children:
                    continue
                if best.parent is not None and nbr == best.parent.node:
                    continue
                w = weight_fn(best.node, nbr, edata)
                if w < 0:
                    raise ValueError("Negative edge weights are not supported by SMA*")
                g_new = best.g + w
                if nbr in best_g and g_new >= best_g[nbr]:
                    continue

                # Ensure capacity before inserting child.
                if len(in_memory) >= max_nodes:
                    if not _evict_worst_leaf(best):
                        break

                h_val = 0.0 if nbr == target else float(heuristic(nbr, target))
                f_new = max(best.f, g_new + h_val)
                child = _SMANode(nbr, g_new, f_new, parent=best, depth=best.depth + 1)
                best.children[nbr] = child
                in_memory.add(child)
                best_g[nbr] = g_new
                generated_any = True

            best.forgotten_f = math.inf
            if not best.children and not generated_any:
                best.f = math.inf
                if best.parent is not None:
                    best.parent.children.pop(best.node, None)
                    in_memory.remove(best)
                    _backup_f(best.parent)
                else:
                    in_memory.remove(best)
            else:
                _backup_f(best)
        else:
            # All children already in memory; update f from children.
            best.f = min(min_child_f, best.forgotten_f)
            if math.isinf(best.f):
                in_memory.remove(best)

    raise nx.NetworkXNoPath(f"No path between {source} and {target}.")


def sma_star_path_length(
    G: nx.Graph,
    source: Any,
    target: Any,
    heuristic: Callable[[Any, Any], float] | None = None,
    weight: str | Callable = "weight",
    max_nodes: int = 1000,
) -> float:
    """Return the length of a shortest path between source and target using SMA*."""
    path = sma_star_path(
        G,
        source,
        target,
        heuristic=heuristic,
        weight=weight,
        max_nodes=max_nodes,
    )
    weight_fn = _weight_function(G, weight)
    return sum(weight_fn(u, v, G[u][v]) for u, v in zip(path[:-1], path[1:]))
