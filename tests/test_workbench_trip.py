"""Integration tests for /api/map/trip, /api/map/ask, and static path safety in workbench.py."""

import http.client
import json
import threading
from http import HTTPStatus
from http.server import ThreadingHTTPServer

import networkx as nx
import pytest

import routes.map_service as map_service
from workbench import WorkbenchHandler


def _make_synthetic_trip_city() -> map_service.CityData:
    """Small strongly-connected 4-node synthetic road graph with places for trip tests."""
    G = nx.MultiDiGraph()
    G.add_node(0, x=0.0000, y=0.0000)
    G.add_node(1, x=0.0010, y=0.0000)
    G.add_node(2, x=0.0020, y=0.0000)
    G.add_node(3, x=0.0030, y=0.0000)

    # Bidirectional chain 0 <-> 1 <-> 2 <-> 3 so optimal order differs from scrambled order (0, 3, 1, 2)
    edges = [
        (0, 1, 120.0, 12.0, "Alpha St"),
        (1, 0, 120.0, 12.0, "Alpha St"),
        (1, 2, 120.0, 12.0, "Beta St"),
        (2, 1, 120.0, 12.0, "Beta St"),
        (2, 3, 120.0, 12.0, "Gamma St"),
        (3, 2, 120.0, 12.0, "Gamma St"),
    ]
    for u, v, length, tt, name in edges:
        G.add_edge(u, v, key=0, length=length, travel_time=tt, name=name, highway="residential")

    gazetteer = {
        "places": [
            {"name": "Alpha Depot", "kind": "amenity=cafe", "node": 0, "lat": 0.0000, "lon": 0.0000},
            {"name": "Beta Plaza", "kind": "amenity=cafe", "node": 1, "lat": 0.0000, "lon": 0.0010},
            {"name": "Gamma Market", "kind": "shop=supermarket", "node": 2, "lat": 0.0000, "lon": 0.0020},
            {"name": "Delta Tower", "kind": "tourism=attraction", "node": 3, "lat": 0.0000, "lon": 0.0030},
        ],
        "streets": {
            "Alpha St": [0, 1],
            "Beta St": [1, 2],
            "Gamma St": [2, 3],
        },
        "intersections": {},
    }
    meta = {
        "key": "syn_trip",
        "label": "Synthetic Trip City",
        "max_speed_kph": 50.0,
        "bbox": {"south": -0.001, "north": 0.001, "west": -0.001, "east": 0.004},
    }
    return map_service.CityData("syn_trip", G, gazetteer, meta)


@pytest.fixture
def live_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), WorkbenchHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield port
    server.shutdown()
    server.server_close()


def _post_json(port: int, path: str, payload: dict, timeout: int = 60) -> tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    body = json.dumps(payload).encode("utf-8")
    conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8")
    conn.close()
    return resp.status, json.loads(raw)


def test_api_map_trip_synthetic_city(live_server):
    """POST /api/map/trip plans a multi-stop trip on a synthetic city and returns full facts + geometry."""
    city_data = _make_synthetic_trip_city()
    with map_service._CACHE_LOCK:
        map_service._CACHE["syn_trip"] = city_data

    try:
        # Scrambled order: Alpha Depot -> Delta Tower -> Beta Plaza -> Gamma Market
        status, data = _post_json(
            live_server,
            "/api/map/trip",
            {
                "city": "syn_trip",
                "stops": ["Alpha Depot", "Delta Tower", "Beta Plaza", "Gamma Market"],
                "weight": "travel_time",
                "mode": "open",
                "keep_order": False,
            },
        )
        assert status == HTTPStatus.OK
        assert data["trip"] is True
        assert data["order_proven_optimal"] is True
        assert data["stops_in_order"] == ["Alpha Depot", "Beta Plaza", "Gamma Market", "Delta Tower"]
        assert data["saving_vs_given_order_pct"] > 0
        assert len(data["legs"]) == 3
        assert len(data["geometry"]) >= 4
        assert data["all_checks_passed"] is True

        # Bad stop name returns 400 with error and suggestions list
        err_status, err_data = _post_json(
            live_server,
            "/api/map/trip",
            {
                "city": "syn_trip",
                "stops": ["Alpha Depot", "Nonexistent Place"],
                "weight": "travel_time",
                "mode": "open",
            },
        )
        assert err_status == HTTPStatus.BAD_REQUEST
        assert "error" in err_data
        assert isinstance(err_data.get("suggestions"), list)
    finally:
        with map_service._CACHE_LOCK:
            map_service._CACHE.pop("syn_trip", None)


def test_static_path_safety_unchanged(live_server):
    """Static path traversal remains refused after adding trip and ask endpoints."""
    conn = http.client.HTTPConnection("127.0.0.1", live_server, timeout=5)
    for bad_path in ("/static/../workbench.py", "/static/%2e%2e/.env"):
        conn.request("GET", bad_path)
        resp = conn.getresponse()
        resp.read()
        assert resp.status in (HTTPStatus.FORBIDDEN, HTTPStatus.BAD_REQUEST, HTTPStatus.NOT_FOUND)
        assert resp.status != HTTPStatus.OK

    conn.request("GET", "/static/map.js")
    resp = conn.getresponse()
    body = resp.read()
    assert resp.status == HTTPStatus.OK
    assert b"/api/map/trip" in body
    assert b"/api/map/ask" in body
    conn.close()


@pytest.mark.skipif(
    not (map_service.MAPS_DIR / "manhattan.graphml").exists(),
    reason="manhattan.graphml not found",
)
def test_api_map_ask_rules_only_manhattan(live_server):
    """POST /api/map/ask with model='' (rules only) returns ok + geometry for Manhattan route."""
    status, data = _post_json(
        live_server,
        "/api/map/ask",
        {
            "city": "manhattan",
            "text": "fastest way from Washington Square Park to Times Square in Manhattan",
            "model": "",
            "api_base": "",
        },
        timeout=90,
    )
    assert status == HTTPStatus.OK
    assert data["ok"] is True
    assert data["parsed_by"] == "rules"
    assert data["explained_by"] == "template"
    assert data["verification"]["ok"] is True
    assert data["explanation"]
    assert isinstance(data.get("geometry"), list) and len(data["geometry"]) >= 2
    assert data["facts"]["city"] == "manhattan"
