"""Unit and integration tests for routes/map_service.py and workbench static serving."""

import http.client
import random
import threading
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from pathlib import Path

import networkx as nx
import osmnx as ox
import pytest

import routes.ch as ch
import routes.map_service as map_service
from workbench import WorkbenchHandler


def create_synthetic_city() -> map_service.CityData:
    """Build a synthetic MultiDiGraph with parallel edges, one-way streets, and coordinates."""
    G = nx.MultiDiGraph()
    # Nodes with coordinates (x=lon, y=lat) spaced so haversine <= edge length
    G.add_node(0, x=0.0, y=0.0)
    G.add_node(1, x=0.0005, y=0.0)
    G.add_node(2, x=0.0008, y=0.0)
    G.add_node(3, x=0.0012, y=0.0)
    G.add_node(4, x=0.0016, y=0.0)  # unreachable node

    # Parallel edges between 0 and 1:
    # key 0: length=100.0, travel_time=10.0, name="Main St"
    # key 1: length=80.0, travel_time=20.0, name="Main St"
    G.add_edge(0, 1, key=0, length=100.0, travel_time=10.0, name="Main St")
    G.add_edge(0, 1, key=1, length=80.0, travel_time=20.0, name="Main St")

    # 1 -> 2: same street name "Main St"
    G.add_edge(1, 2, key=0, length=50.0, travel_time=5.0, name="Main St")

    # 2 -> 3: one-way street "Broadway"
    G.add_edge(2, 3, key=0, length=60.0, travel_time=6.0, name="Broadway")

    # Alternative longer path 0 -> 2 directly ("Bypass Ave") for testing alternatives
    G.add_edge(0, 2, key=0, length=200.0, travel_time=25.0, name="Bypass Ave")

    gazetteer = {
        "places": [
            {"name": "Central Park", "kind": "park", "node": 1, "lat": 0.0, "lon": 0.01},
            {"name": "Grand Central", "kind": "station", "node": 2, "lat": 0.0, "lon": 0.02},
            {"name": "Jiefangbei", "name_en": "Liberation Monument", "kind": "monument", "node": 3, "lat": 0.0, "lon": 0.03},
        ],
        "streets": {
            "Main St": [0, 1, 2],
            "Central Avenue": [1, 2],
        },
        "intersections": {
            "Central & 5th": 1,
            "Main & Broadway": 2,
        },
    }
    meta = {
        "city": "synthetic",
        "label": "Synthetic Test City",
        "max_speed_kph": 60.0,
        "bbox": [0.0, 0.0, 0.04, 0.04],
        "center": {"lat": 0.02, "lon": 0.02},
    }
    return map_service.CityData("synthetic", G, gazetteer, meta)


@pytest.fixture(autouse=True)
def inject_synthetic_city():
    """Inject synthetic city into map_service cache for tests without requiring map files."""
    city_data = create_synthetic_city()
    with map_service._CACHE_LOCK:
        map_service._CACHE["synthetic"] = city_data
    yield
    with map_service._CACHE_LOCK:
        map_service._CACHE.pop("synthetic", None)


EXPECTED_ROUTE_KEYS = {
    "city",
    "weight",
    "method_used",
    "method_reason",
    "origin",
    "destination",
    "distance_m",
    "travel_time_s",
    "compute_ms",
    "nodes_settled",
    "path_nodes",
    "geometry",
    "roads",
    "alternatives",
    "warnings",
}


def test_synthetic_routing_methods_match():
    """Every routing method gives same cost as nx.shortest_path_length and returns exact keys."""
    city_data = map_service.get_city("synthetic")
    for weight in ("length", "travel_time"):
        G_digraph = ox.convert.to_digraph(city_data.graph, weight=weight)
        expected_cost = nx.shortest_path_length(G_digraph, 0, 3, weight=weight)

        for method in ("ch", "astar", "bidirectional", "dijkstra"):
            facts = map_service.route("synthetic", 0, 3, weight=weight, method=method, alternatives=1)
            assert set(facts.keys()) == EXPECTED_ROUTE_KEYS
            cost = facts["distance_m"] if weight == "length" else facts["travel_time_s"]
            assert abs(cost - expected_cost) < 1e-4, f"Method {method} mismatch for {weight}"
            assert facts["method_used"] == method
            assert facts["origin"]["node"] == 0
            assert facts["destination"]["node"] == 3
            assert len(facts["alternatives"]) == 1
            assert facts["alternatives"][0]["distance_m"] == 260.0


def test_synthetic_cheapest_parallel_edge_and_roads_merge():
    """Cheapest parallel edge is chosen for weight, and same-name consecutive roads are merged."""
    # When weight="length", key 1 (80.0) is cheaper than key 0 (100.0)
    facts_len = map_service.route("synthetic", 0, 3, weight="length", method="dijkstra")
    assert facts_len["distance_m"] == 80.0 + 50.0 + 60.0
    assert facts_len["travel_time_s"] == 20.0 + 5.0 + 6.0
    assert len(facts_len["roads"]) == 2
    assert facts_len["roads"][0]["name"] == "Main St"
    assert facts_len["roads"][0]["length_m"] == 80.0 + 50.0
    assert facts_len["roads"][1]["name"] == "Broadway"
    assert facts_len["roads"][1]["length_m"] == 60.0

    # When weight="travel_time", key 0 (10.0) is cheaper than key 1 (20.0)
    facts_time = map_service.route("synthetic", 0, 3, weight="travel_time", method="dijkstra")
    assert facts_time["distance_m"] == 100.0 + 50.0 + 60.0
    assert facts_time["travel_time_s"] == 10.0 + 5.0 + 6.0
    assert facts_time["roads"][0]["name"] == "Main St"
    assert facts_time["roads"][0]["length_m"] == 100.0 + 50.0


def test_synthetic_same_origin_destination():
    """Same origin/destination gives distance 0 and a warning without error."""
    facts = map_service.route("synthetic", 1, 1, weight="length")
    assert facts["distance_m"] == 0.0
    assert facts["travel_time_s"] == 0.0
    assert any("same" in w.lower() for w in facts["warnings"])


def test_synthetic_unreachable_raises():
    """Unreachable target raises NetworkXNoPath."""
    with pytest.raises(nx.NetworkXNoPath):
        map_service.route("synthetic", 0, 4, weight="length")
    # Due to one-way street, 3 -> 0 is also unreachable
    with pytest.raises(nx.NetworkXNoPath):
        map_service.route("synthetic", 3, 0, weight="length")


def test_search_exact_prefix_and_name_en():
    """Search matches exact prefix first, matches name_en, and respects limit."""
    results = map_service.search("synthetic", "central", limit=20)
    assert len(results) >= 2
    # Exact prefixes ('Central Park', 'Central Avenue', 'Central & 5th') must come before 'Grand Central'
    names = [r["name"] for r in results]
    assert "Grand Central" in names
    grand_idx = names.index("Grand Central")
    park_idx = names.index("Central Park")
    assert park_idx < grand_idx

    # Match name_en
    en_results = map_service.search("synthetic", "liberation", limit=20)
    assert len(en_results) == 1
    assert "Liberation Monument (Jiefangbei)" in en_results[0]["name"]

    # Limit respected
    lim_results = map_service.search("synthetic", "central", limit=2)
    assert len(lim_results) == 2

    # Empty query returns empty list
    assert map_service.search("synthetic", "") == []


@pytest.mark.skipif(
    not (map_service.MAPS_DIR / "sugar_land.graphml").exists(),
    reason="sugar_land.graphml not found",
)
def test_sugar_land_10_pairs_ch_and_astar():
    """10 random node pairs on sugar_land: CH and A* equal nx.shortest_path_length for both weights."""
    city_data = map_service.get_city("sugar_land")
    G = city_data.graph

    # Find nodes in largest strongly connected component to avoid unreachable pairs
    sccs = list(nx.strongly_connected_components(G))
    largest_scc = max(sccs, key=len)
    candidate_nodes = sorted(list(largest_scc))

    rng = random.Random(7)
    pairs = []
    while len(pairs) < 10:
        s = rng.choice(candidate_nodes)
        t = rng.choice(candidate_nodes)
        if s != t:
            pairs.append((s, t))

    for weight in ("length", "travel_time"):
        G_digraph = ox.convert.to_digraph(G, weight=weight)
        for s, t in pairs:
            expected_cost = nx.shortest_path_length(G_digraph, s, t, weight=weight)

            facts_ch = map_service.route("sugar_land", s, t, weight=weight, method="ch")
            cost_ch = facts_ch["distance_m"] if weight == "length" else facts_ch["travel_time_s"]
            assert abs(cost_ch - expected_cost) / max(expected_cost, 1.0) < 1e-4

            facts_astar = map_service.route("sugar_land", s, t, weight=weight, method="astar")
            cost_astar = facts_astar["distance_m"] if weight == "length" else facts_astar["travel_time_s"]
            assert abs(cost_astar - expected_cost) / max(expected_cost, 1.0) < 1e-4


def test_static_file_path_traversal_refused():
    """Static file server refuses /static/../workbench.py and /static/%2e%2e/.env."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), WorkbenchHandler)
    port = server.server_port
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)

        # 1. Path traversal with ..
        conn.request("GET", "/static/../workbench.py")
        resp = conn.getresponse()
        resp.read()
        assert resp.status in (HTTPStatus.FORBIDDEN, HTTPStatus.BAD_REQUEST, HTTPStatus.NOT_FOUND)
        assert resp.status != HTTPStatus.OK

        # 2. Path traversal with urlencoded %2e%2e
        conn.request("GET", "/static/%2e%2e/.env")
        resp = conn.getresponse()
        resp.read()
        assert resp.status in (HTTPStatus.FORBIDDEN, HTTPStatus.BAD_REQUEST, HTTPStatus.NOT_FOUND)
        assert resp.status != HTTPStatus.OK

        # 3. Legitimate static file access works
        conn.request("GET", "/static/map.css")
        resp = conn.getresponse()
        data = resp.read()
        assert resp.status == HTTPStatus.OK
        assert b"--bg:" in data

        conn.close()
    finally:
        server.shutdown()
        server.server_close()


def test_map_paths_cannot_leave_their_folder():
    with pytest.raises(ValueError):
        map_service._inside(map_service.MAPS_DIR, "../workbench.py")
    with pytest.raises(ValueError):
        map_service.get_city("../etc")
    assert map_service._inside(map_service.MAPS_DIR, "x.graphml").name == "x.graphml"
