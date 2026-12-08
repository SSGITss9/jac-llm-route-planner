"""Tests for routes/planner.py (item 1.3). The synthetic city needs no map files."""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import pytest

from routes import map_service as ms
from routes import planner as P

LAT0, LON0, STEP = 29.600, 106.500, 0.002   # 0.002 deg of longitude is about 194 m here
KEY = "syn_planner"


def _lon(i: int) -> float:
    return LON0 + i * STEP


def _edge(G, u, v, length, kph, **attrs):
    G.add_edge(u, v, length=float(length), travel_time=length / (kph / 3.6), **attrs)


@pytest.fixture()
def city():
    """Main St (ordinary, two-way) along lat 29.600; motorway M1 (one-way) 111 m north,
    reached from Main St by an unnamed ramp; one bridge on Main St."""
    G = nx.MultiDiGraph()
    G.graph["crs"] = "epsg:4326"
    for i in range(1, 5):
        G.add_node(i, y=LAT0, x=_lon(i), street_count=2)
    for j, i in zip((10, 11, 12), (3, 4, 5)):
        G.add_node(j, y=LAT0 + 0.001, x=_lon(i), street_count=2)
    for a, b in ((1, 2), (2, 3), (3, 4)):
        extra = {"bridge": "yes"} if (a, b) == (2, 3) else {}
        _edge(G, a, b, 194, 40, name="Main St", highway="residential", **extra)
        _edge(G, b, a, 194, 40, name="Main St", highway="residential", **extra)
    _edge(G, 4, 10, 220, 50, highway="motorway_link")                 # unnamed ramp
    _edge(G, 10, 11, 194, 100, name="M1", highway="motorway", ref="G99")
    _edge(G, 11, 12, 194, 100, name="M1", highway="motorway", ref="G99")
    _edge(G, 12, 4, 400, 50, highway="motorway_link")                 # way back
    gaz = {
        "streets": {"Main St": [1, 2, 3, 4], "M1": [10, 11, 12]},
        "intersections": {},
        "places": [{"name": "Corner Cafe", "kind": "amenity=cafe", "node": 1, "lat": LAT0 + 0.0002, "lon": _lon(1)}],
    }
    meta = {"key": KEY, "label": "Synthetic town", "max_speed_kph": 100}
    data = ms.CityData(KEY, G, gaz, meta)
    with ms._CACHE_LOCK:
        ms._CACHE[KEY] = data
    yield data
    with ms._CACHE_LOCK:
        ms._CACHE.pop(KEY, None)


def test_click_next_to_motorway_prefers_ordinary_road(city):
    e = P.resolve_point(KEY, LAT0 + 0.001, _lon(4))       # right on motorway node 11
    assert e.node in (1, 2, 3, 4)                           # an ordinary road node instead
    assert 100 < e.snap_m < 200


def test_far_click_refused_with_nearby_places(city):
    with pytest.raises(P.PlannerError) as exc:
        P.resolve_point(KEY, LAT0 + 0.007, _lon(1))         # ~670 m from the motorway, ~780 m from Main St
    assert "nearest road" in str(exc.value)
    assert exc.value.suggestions and exc.value.suggestions[0]["name"] == "Corner Cafe"


def test_street_end_faces_the_other_end_of_the_trip(city):
    assert P.resolve_name(KEY, "Main St", toward=(LAT0, _lon(4))).node == 4
    assert P.resolve_name(KEY, "Main St", toward=(LAT0, _lon(1))).node == 1


def test_steps_describe_ramps_bridges_and_add_up(city):
    f = P.plan(KEY, "Corner Cafe", {"node": 12}, weight="travel_time")
    roads = [s["road"] for s in f["steps"]]
    assert roads == ["Main St", "ramp onto M1", "M1"]
    assert f["steps"][0]["includes"] == {"bridge": 194.0}
    assert f["steps"][1]["kind"] == "ramp" and f["steps"][2]["kind"] == "expressway"
    assert f["all_checks_passed"]
    assert abs(sum(s["length_m"] for s in f["steps"]) - f["distance_m"]) < 1.0
    assert f["distance_km"] == round(f["distance_m"] / 1000, 2)
    assert "geometry" not in P.facts_for_llm(f)


def test_unknown_place_is_a_clear_error(city):
    with pytest.raises(P.PlannerError, match="No place"):
        P.plan(KEY, "Nowhere Plaza", "Corner Cafe")


@pytest.mark.skipif(not (ms.MAPS_DIR / "manhattan.graphml").exists(), reason="Manhattan map not built")
def test_manhattan_route_matches_networkx():
    f = P.plan("manhattan", "Washington Square Park", "Times Square", weight="length", method="ch")
    G = ms.get_city("manhattan").graph
    D = nx.DiGraph()
    for u, v, d in G.edges(data=True):
        w = float(d["length"])
        if not D.has_edge(u, v) or w < D[u][v]["w"]:
            D.add_edge(u, v, w=w)
    ref = nx.shortest_path_length(D, f["origin"]["node"], f["destination"]["node"], weight="w")
    assert abs(f["distance_m"] - ref) < 0.01
    assert f["all_checks_passed"]
    assert any("Avenue" in s["road"] for s in f["main_roads"])


# --- multi-stop trips (item 1.7) ----------------------------------------------------------
def test_trip_orders_stops_and_checks_add_up(city):
    stops = ["Corner Cafe", {"node": 12, "label": "M1 end"}, {"node": 3, "label": "Main St 3"}]
    f = P.plan_trip(KEY, stops, mode="open")
    assert f["stops_in_order"][0] == "Corner Cafe"
    assert f["stops_in_order"] == ["Corner Cafe", "Main St 3", "M1 end"]      # 3 is on the way to the motorway
    assert f["order_proven_optimal"] and f["all_checks_passed"]
    assert f["planned_cost"] <= f["given_order_cost"]
    assert abs(sum(l["distance_m"] for l in f["legs"]) - f["distance_m"]) < 0.5
    kept = P.plan_trip(KEY, stops, keep_order=True)
    assert kept["stops_in_order"] == ["Corner Cafe", "M1 end", "Main St 3"] and kept["saving_vs_given_order_pct"] == 0.0


def test_trip_modes_return_and_fixed_end(city):
    stops = ["Corner Cafe", {"node": 12, "label": "M1 end"}, {"node": 3, "label": "Main St 3"}]
    r = P.plan_trip(KEY, stops, mode="return")
    assert r["stops_in_order"][0] == r["stops_in_order"][-1] == "Corner Cafe"
    e = P.plan_trip(KEY, stops[:1] + stops[2:] + stops[1:2], mode="fixed_end")
    assert e["stops_in_order"][-1] == "M1 end"


def test_trip_rejects_too_few_or_too_many_stops(city):
    with pytest.raises(P.PlannerError):
        P.plan_trip(KEY, ["Corner Cafe"])
    with pytest.raises(P.PlannerError):
        P.plan_trip(KEY, ["Corner Cafe"] * (P.MAX_TRIP_STOPS + 1))
