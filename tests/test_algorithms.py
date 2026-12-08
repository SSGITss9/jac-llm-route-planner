"""Unit tests for NetworkX-compatible shortest-path extensions."""

from __future__ import annotations

import math
import random

import networkx as nx
import pytest

from nx_extensions import (
    bmssp_shortest_paths,
    k_simple_shortest_paths_ll,
    sma_star_path,
    sma_star_path_length,
)


def _weighted_grid(rows: int, cols: int, seed: int = 42) -> tuple[nx.DiGraph, tuple[int, int], tuple[int, int]]:
    rng = random.Random(seed)
    G = nx.grid_2d_graph(rows, cols).to_directed()
    for u, v in G.edges():
        G[u][v]["weight"] = round(rng.uniform(1.0, 5.0), 3)
    return G, (0, 0), (rows - 1, cols - 1)


def _weighted_er(n: int, p: float, seed: int = 42) -> nx.DiGraph:
    rng = random.Random(seed)
    G = nx.gnp_random_graph(n, p, seed=seed, directed=True)
    for u, v in G.edges():
        G[u][v]["weight"] = round(rng.uniform(1.0, 10.0), 3)
    return G


def _weighted_scale_free(n: int, m: int, seed: int = 42) -> nx.Graph:
    rng = random.Random(seed)
    G = nx.barabasi_albert_graph(n, m, seed=seed)
    for u, v in G.edges():
        G[u][v]["weight"] = round(rng.uniform(1.0, 10.0), 3)
    return G


def test_sma_star_matches_dijkstra_on_grid():
    G, src, dst = _weighted_grid(6, 6)
    manhattan = lambda u, v: abs(u[0] - v[0]) + abs(u[1] - v[1])
    expected = nx.dijkstra_path_length(G, src, dst, weight="weight")
    got = sma_star_path_length(G, src, dst, heuristic=manhattan, weight="weight", max_nodes=200)
    assert got == pytest.approx(expected, rel=1e-9)

    path = sma_star_path(G, src, dst, heuristic=manhattan, weight="weight", max_nodes=200)
    assert path[0] == src and path[-1] == dst


def test_sma_star_memory_bounded_no_path_and_errors():
    G = nx.DiGraph()
    G.add_edge("A", "B", weight=1.0)
    G.add_node("C")
    with pytest.raises(nx.NetworkXNoPath):
        sma_star_path(G, "A", "C")
    with pytest.raises(nx.NodeNotFound):
        sma_star_path(G, "MISSING", "B")
    assert sma_star_path(G, "A", "A") == ["A"]


def test_kssp_ll_heap_matches_yen_for_small_graph():
    G = nx.DiGraph()
    edges = [
        ("A", "B", 1),
        ("B", "D", 4),
        ("A", "C", 2),
        ("C", "D", 1),
        ("B", "C", 1),
        ("A", "D", 6),
    ]
    for u, v, w in edges:
        G.add_edge(u, v, weight=w)

    got = k_simple_shortest_paths_ll(G, "A", k=3, target="D", weight="weight")
    got_costs = [cost for cost, _ in got]
    expected_paths = list(nx.shortest_simple_paths(G, "A", "D", weight="weight"))[:3]
    expected_costs = [nx.path_weight(G, p, "weight") for p in expected_paths]
    assert got_costs == pytest.approx(expected_costs)

    # Verify all paths are simple (loopless)
    for _, p in got:
        assert len(p) == len(set(p))


def test_kssp_ll_heap_one_to_all():
    G = _weighted_scale_free(25, 2, seed=7)
    res = k_simple_shortest_paths_ll(G, 0, k=2, target=None, weight="weight")
    assert 0 in res
    assert len(res[0]) >= 1
    dijkstra_lens = nx.single_source_dijkstra_path_length(G, 0, weight="weight")
    for node, dist in dijkstra_lens.items():
        assert res[node][0][0] == pytest.approx(dist, rel=1e-9)


@pytest.mark.parametrize(
    "graph_builder,source",
    [
        (lambda: _weighted_grid(7, 7)[0], (0, 0)),
        (lambda: _weighted_er(45, 0.12, seed=11), 0),
        (lambda: _weighted_scale_free(50, 2, seed=19), 0),
    ],
)
def test_bmssp_matches_dijkstra_across_topologies(graph_builder, source):
    G = graph_builder()
    expected = nx.single_source_dijkstra_path_length(G, source, weight="weight")
    got = bmssp_shortest_paths(G, source, weight="weight")
    assert set(got.keys()) == set(expected.keys())
    for node, dist in expected.items():
        assert got[node] == pytest.approx(dist, rel=1e-9)
