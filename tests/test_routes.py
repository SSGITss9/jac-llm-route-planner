"""Unit and property tests for routes/ch.py and routes/search.py.

Verifies:
- search.dijkstra, search.bidirectional_dijkstra, search.astar (weight=1), and ch.query
  yield the exact optimal cost matching nx.dijkstra_path_length across random directed graphs.
- Every returned path starts at s, ends at t, uses only valid existing edges, and satisfies
  search.path_cost(adj, path) == cost.
- Weighted A* (weight=2) never exceeds 2x optimal cost.
- Edge cases: s == t returns cost 0, unreachable target raises nx.NetworkXNoPath (in search and CH).
- search.beam_search either returns a valid path or raises nx.NetworkXNoPath.
- Verification on real-world road graph routes/maps/sugar_land.graphml (20 pairs, length and travel_time).
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import networkx as nx
import pytest

from routes import ch, search

SUGAR_LAND_MAP = Path(__file__).resolve().parent.parent / "routes" / "maps" / "sugar_land.graphml"


def _generate_synthetic_multidigraph(
    num_nodes: int = 50,
    edge_prob: float = 0.12,
    seed: int = 42,
) -> tuple[nx.MultiDiGraph, dict[int, tuple[float, float]]]:
    """Build a synthetic MultiDiGraph with one-way and parallel edges, coords, and admissible lengths."""
    rng = random.Random(seed)
    G = nx.MultiDiGraph()

    # Place nodes in a small geographic degree bounding box (lat ~29.7, lon ~-95.6)
    coords: dict[int, tuple[float, float]] = {}
    for i in range(num_nodes):
        lat = 29.70 + rng.uniform(-0.05, 0.05)
        lon = -95.60 + rng.uniform(-0.05, 0.05)
        coords[i] = (lat, lon)
        G.add_node(i, y=lat, x=lon)

    # Add edges: ensure edge length is >= straight-line haversine distance
    for u in range(num_nodes):
        for v in range(num_nodes):
            if u == v:
                continue
            if rng.random() < edge_prob:
                straight_line = search.haversine_m(coords[u][0], coords[u][1], coords[v][0], coords[v][1])
                # Road detours are longer than straight line: factor in [1.05, 2.5] + positive padding
                length1 = straight_line * rng.uniform(1.05, 2.5) + rng.uniform(5.0, 50.0)
                G.add_edge(u, v, length=length1)

                # Add parallel edge with some probability (MultiDiGraph test)
                if rng.random() < 0.35:
                    length2 = straight_line * rng.uniform(1.05, 2.5) + rng.uniform(5.0, 50.0)
                    G.add_edge(u, v, length=length2)

    return G, coords


def _check_path_validity(adj: dict, path: list, s, t, expected_cost: float, tol: float = 1e-4) -> None:
    """Validate path endpoints, edge existence, and path cost."""
    assert len(path) >= 1
    assert path[0] == s
    assert path[-1] == t
    for u, v in zip(path, path[1:]):
        assert v in adj[u], f"Edge ({u}, {v}) does not exist in adjacency dict"
    cost = search.path_cost(adj, path)
    assert abs(cost - expected_cost) <= tol, f"Path cost {cost} does not match expected {expected_cost}"


@pytest.fixture(scope="module")
def synthetic_graph():
    G, coords = _generate_synthetic_multidigraph(num_nodes=60, edge_prob=0.10, seed=1337)
    adj = ch.min_edge_adjacency(G, weight="length")
    radj = search.reverse(adj)
    ch_index = ch.build(adj)
    nx_digraph = nx.DiGraph()
    for u, nbrs in adj.items():
        for v, w in nbrs.items():
            nx_digraph.add_edge(u, v, weight=w)
    return {
        "G": G,
        "coords": coords,
        "adj": adj,
        "radj": radj,
        "ch_index": ch_index,
        "nx_G": nx_digraph,
        "nodes": list(G.nodes),
    }


def test_random_pairs_equivalence(synthetic_graph):
    """Test ~100 random pairs: dijkstra, bidirectional_dijkstra, astar, and CH query match NetworkX."""
    adj = synthetic_graph["adj"]
    radj = synthetic_graph["radj"]
    ch_index = synthetic_graph["ch_index"]
    nx_G = synthetic_graph["nx_G"]
    coords = synthetic_graph["coords"]
    nodes = synthetic_graph["nodes"]

    rng = random.Random(2026)
    tested_pairs = 0

    for _ in range(150):
        if tested_pairs >= 100:
            break
        s, t = rng.choice(nodes), rng.choice(nodes)
        h = search.make_heuristic(coords, t, scale=1.0)

        # Check reachability in NetworkX ground truth
        has_route = nx.has_path(nx_G, s, t)
        if not has_route:
            with pytest.raises(nx.NetworkXNoPath):
                search.dijkstra(adj, s, t)
            with pytest.raises(nx.NetworkXNoPath):
                search.bidirectional_dijkstra(adj, radj, s, t)
            with pytest.raises(nx.NetworkXNoPath):
                search.astar(adj, s, t, h, weight=1.0)
            with pytest.raises(nx.NetworkXNoPath):
                ch.query(ch_index, s, t)
            continue

        nx_cost = nx.dijkstra_path_length(nx_G, s, t, weight="weight")

        # 1. search.dijkstra
        d_cost, d_path, _ = search.dijkstra(adj, s, t)
        assert abs(d_cost - nx_cost) < 1e-4
        _check_path_validity(adj, d_path, s, t, d_cost)

        # 2. search.bidirectional_dijkstra
        b_cost, b_path, _ = search.bidirectional_dijkstra(adj, radj, s, t)
        assert abs(b_cost - nx_cost) < 1e-4
        _check_path_validity(adj, b_path, s, t, b_cost)

        # 3. search.astar (weight=1.0, exact)
        a_cost, a_path, _ = search.astar(adj, s, t, h, weight=1.0)
        assert abs(a_cost - nx_cost) < 1e-4
        _check_path_validity(adj, a_path, s, t, a_cost)

        # 4. ch.query
        ch_res = ch.query(ch_index, s, t)
        assert abs(ch_res.distance - nx_cost) < 1e-4
        _check_path_validity(adj, ch_res.route, s, t, ch_res.distance)

        tested_pairs += 1

    assert tested_pairs >= 50, f"Expected at least 50 reachable pairs tested, got {tested_pairs}"


def test_weighted_astar_bound(synthetic_graph):
    """Weighted A* with weight=2 is guaranteed to return cost <= 2 * optimal cost."""
    adj = synthetic_graph["adj"]
    nx_G = synthetic_graph["nx_G"]
    coords = synthetic_graph["coords"]
    nodes = synthetic_graph["nodes"]

    rng = random.Random(777)
    tested = 0
    for _ in range(80):
        if tested >= 40:
            break
        s, t = rng.choice(nodes), rng.choice(nodes)
        if s == t or not nx.has_path(nx_G, s, t):
            continue

        opt_cost = nx.dijkstra_path_length(nx_G, s, t, weight="weight")
        h = search.make_heuristic(coords, t, scale=1.0)
        w_cost, w_path, _ = search.astar(adj, s, t, h, weight=2.0)

        assert opt_cost - 1e-4 <= w_cost <= 2.0 * opt_cost + 1e-4
        _check_path_validity(adj, w_path, s, t, w_cost)
        tested += 1

    assert tested >= 20


def test_beam_search_behavior(synthetic_graph):
    """Beam search must either return a valid route or raise nx.NetworkXNoPath."""
    adj = synthetic_graph["adj"]
    coords = synthetic_graph["coords"]
    nodes = synthetic_graph["nodes"]

    rng = random.Random(999)
    for _ in range(40):
        s, t = rng.choice(nodes), rng.choice(nodes)
        h = search.make_heuristic(coords, t, scale=1.0)
        try:
            b_cost, b_path, settled = search.beam_search(adj, s, t, h, width=20)
            assert settled > 0
            _check_path_validity(adj, b_path, s, t, b_cost)
        except nx.NetworkXNoPath:
            # Beam search is incomplete: raising NetworkXNoPath is valid
            pass


def test_edge_cases(synthetic_graph):
    """Verify s == t cost is 0 and disconnected targets raise NetworkXNoPath."""
    adj = synthetic_graph["adj"]
    radj = synthetic_graph["radj"]
    ch_index = synthetic_graph["ch_index"]
    coords = synthetic_graph["coords"]

    # 1. s == t
    node = synthetic_graph["nodes"][0]
    h = search.make_heuristic(coords, node, scale=1.0)

    d_cost, d_path, _ = search.dijkstra(adj, node, node)
    assert d_cost == 0.0 and d_path == [node]

    b_cost, b_path, _ = search.bidirectional_dijkstra(adj, radj, node, node)
    assert b_cost == 0.0 and b_path == [node]

    a_cost, a_path, _ = search.astar(adj, node, node, h, weight=1.0)
    assert a_cost == 0.0 and a_path == [node]

    ch_res = ch.query(ch_index, node, node)
    assert ch_res.distance == 0.0 and ch_res.route == [node]

    # 2. Explicitly disconnected node
    adj_disc = {u: dict(nbrs) for u, nbrs in adj.items()}
    adj_disc["ISOLATED"] = {}
    radj_disc = search.reverse(adj_disc)
    ch_disc = ch.build(adj_disc)
    coords_disc = dict(coords)
    coords_disc["ISOLATED"] = (29.0, -95.0)
    h_disc = search.make_heuristic(coords_disc, "ISOLATED", scale=1.0)

    with pytest.raises(nx.NetworkXNoPath):
        search.dijkstra(adj_disc, node, "ISOLATED")
    with pytest.raises(nx.NetworkXNoPath):
        search.bidirectional_dijkstra(adj_disc, radj_disc, node, "ISOLATED")
    with pytest.raises(nx.NetworkXNoPath):
        search.astar(adj_disc, node, "ISOLATED", h_disc, weight=1.0)
    with pytest.raises(nx.NetworkXNoPath):
        ch.query(ch_disc, node, "ISOLATED")


@pytest.mark.skipif(not SUGAR_LAND_MAP.exists(), reason="sugar_land.graphml not present")
def test_sugar_land_map_routing():
    """Verify 20 reachable pairs on Sugar Land map across both length and travel_time."""
    G = nx.read_graphml(SUGAR_LAND_MAP)
    coords = {n: (float(d["y"]), float(d["x"])) for n, d in G.nodes(data=True)}

    # Length adjacency and CH
    adj_len = ch.min_edge_adjacency(G, weight="length")
    radj_len = search.reverse(adj_len)
    ch_len = ch.build(adj_len)

    # Travel time adjacency and CH
    adj_time = ch.min_edge_adjacency(G, weight="travel_time")
    radj_time = search.reverse(adj_time)
    ch_time = ch.build(adj_time)

    # Compute max speed for travel_time admissible heuristic scale: scale = 1 / max_speed_mps
    max_speed = 0.0
    for u, nbrs in adj_len.items():
        for v, l in nbrs.items():
            tt = adj_time[u][v]
            if tt > 0:
                speed = l / tt
                if speed > max_speed:
                    max_speed = speed
    scale_time = 1.0 / max_speed if max_speed > 0 else 1.0

    nodes = list(G.nodes)
    rng = random.Random(42)

    modes = [
        ("length", adj_len, radj_len, ch_len, 1.0),
        ("travel_time", adj_time, radj_time, ch_time, scale_time),
    ]

    for mode_name, adj, radj, ch_idx, scale in modes:
        verified = 0
        while verified < 20:
            s, t = rng.choice(nodes), rng.choice(nodes)
            h = search.make_heuristic(coords, t, scale=scale)
            try:
                ch_res = ch.query(ch_idx, s, t)
                d_cost, d_path, _ = search.dijkstra(adj, s, t)
                b_cost, b_path, _ = search.bidirectional_dijkstra(adj, radj, s, t)
                a_cost, a_path, _ = search.astar(adj, s, t, h, weight=1.0)

                assert abs(ch_res.distance - d_cost) < 1e-3, f"CH distance mismatch in {mode_name}"
                assert abs(b_cost - d_cost) < 1e-3, f"Bidirectional Dijkstra mismatch in {mode_name}"
                assert abs(a_cost - d_cost) < 1e-3, f"A* mismatch in {mode_name}"

                _check_path_validity(adj, ch_res.route, s, t, ch_res.distance, tol=1e-3)
                _check_path_validity(adj, d_path, s, t, d_cost, tol=1e-3)
                _check_path_validity(adj, b_path, s, t, b_cost, tol=1e-3)
                _check_path_validity(adj, a_path, s, t, a_cost, tol=1e-3)
                verified += 1
            except nx.NetworkXNoPath:
                continue

        assert verified == 20
