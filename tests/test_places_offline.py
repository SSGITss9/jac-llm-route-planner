"""Unit tests for offline places extraction (routes/places_offline.py).

Verifies that:
- Near named places (<150m) are kept with correct kind and snapped node.
- Places more than 150 m from any road are dropped; places outside the mapped
  area are counted separately.
- A place on a long block is kept by its distance to the road, even when the
  nearest junction is more than 150 m away.
- Unnamed places are dropped.
- Duplicates on (name, node) are dropped.
- Streets and intersections in the gazetteer remain intact.
- The original gazetteer is backed up to .gazetteer.json.bak.
"""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pytest

from routes.places_offline import process_places_from_xml


TINY_OSM_XML = """<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6" generator="test">
  <!-- Road nodes and way -->
  <node id="1" lat="29.600000" lon="-95.600000"/>
  <node id="2" lat="29.601000" lon="-95.600000"/>
  <way id="10">
    <nd ref="1"/>
    <nd ref="2"/>
    <tag k="highway" v="residential"/>
    <tag k="name" v="Main St"/>
  </way>

  <!-- Near named place 1 (~2.2 m from node 1) -->
  <node id="101" lat="29.600020" lon="-95.600000">
    <tag k="amenity" v="cafe"/>
    <tag k="name" v="Alpha Cafe"/>
  </node>

  <!-- Near named place 2 (~2.2 m from node 2) -->
  <node id="102" lat="29.601020" lon="-95.600000">
    <tag k="shop" v="books"/>
    <tag k="name" v="Beta Books"/>
  </node>

  <!-- Far named place 3 (>400 m from nearest node 2) -->
  <node id="103" lat="29.605000" lon="-95.600000">
    <tag k="tourism" v="gallery"/>
    <tag k="name" v="Gamma Gallery"/>
  </node>

  <!-- Mid-block place: ~20 m from the 1-3 road, ~195 m from either junction -->
  <node id="106" lat="29.600180" lon="-95.602000">
    <tag k="amenity" v="pharmacy"/>
    <tag k="name" v="Delta Pharmacy"/>
    <tag k="short_name" v="Delta"/>
  </node>

  <!-- Inside the mapped area but ~200 m from every road -->
  <node id="107" lat="29.598200" lon="-95.601500">
    <tag k="leisure" v="park"/>
    <tag k="name" v="Epsilon Park"/>
  </node>

  <!-- Unnamed place near node 1 -->
  <node id="104" lat="29.600010" lon="-95.600000">
    <tag k="amenity" v="bench"/>
  </node>

  <!-- Duplicate of Alpha Cafe (snaps to node 1 with same name) -->
  <node id="105" lat="29.600030" lon="-95.600000">
    <tag k="amenity" v="cafe"/>
    <tag k="name" v="Alpha Cafe"/>
  </node>
</osm>
"""


def test_places_offline_processing(tmp_path: Path):
    # 1. Build small directed graph
    G = nx.MultiDiGraph()
    G.graph["crs"] = "epsg:4326"
    G.add_node(1, y=29.600000, x=-95.600000, street_count=1)
    G.add_node(2, y=29.601000, x=-95.600000, street_count=1)
    G.add_edge(1, 2, 0, length=111.19, highway="residential", name="Main St", oneway=False)
    G.add_edge(2, 1, 0, length=111.19, highway="residential", name="Main St", oneway=False)
    # A long block running west from node 1 (~387 m)
    G.add_node(3, y=29.600000, x=-95.604000, street_count=1)
    G.add_edge(1, 3, 0, length=387.0, highway="residential", name="Long Rd", oneway=False)
    G.add_edge(3, 1, 0, length=387.0, highway="residential", name="Long Rd", oneway=False)
    # A road running south from node 3 (~444 m), so the mapped area has width
    G.add_node(4, y=29.596000, x=-95.604000, street_count=1)
    G.add_edge(3, 4, 0, length=444.0, highway="residential", name="South Rd", oneway=False)
    G.add_edge(4, 3, 0, length=444.0, highway="residential", name="South Rd", oneway=False)

    # 2. Write tiny OSM XML
    xml_path = tmp_path / "test_city.osm"
    xml_path.write_text(TINY_OSM_XML, encoding="utf-8")

    # 3. Create initial gazetteer and meta
    gaz_path = tmp_path / "test_city.gazetteer.json"
    initial_streets = {"Main St": [1, 2]}
    initial_intersections = {"Main St & 1st Ave": 1}
    gaz_path.write_text(
        json.dumps({"streets": initial_streets, "intersections": initial_intersections, "places": []}),
        encoding="utf-8",
    )

    meta_path = tmp_path / "test_city.meta.json"
    meta_path.write_text(json.dumps({"key": "test_city", "places": 0}), encoding="utf-8")

    # 4. Run offline places processing
    summary = process_places_from_xml(
        city_key="test_city",
        xml_path=xml_path,
        G=G,
        gazetteer_path=gaz_path,
        meta_path=meta_path,
        extract_source_name="test_extract.osm.pbf",
        max_snap_dist_m=150.0,
    )

    # Check summary counts
    # Named places in XML = 6 (101, 102, 103, 105, 106, 107)
    assert summary["places_found"] == 6
    # Gamma Gallery (103) is ~440 m beyond the mapped area
    assert summary["places_outside_map"] == 1
    # Epsilon Park (107) is inside the area but ~200 m from every road
    assert summary["places_dropped_far"] == 1
    # Kept = Alpha Cafe, Beta Books, Delta Pharmacy (duplicate Alpha Cafe dropped)
    assert summary["places_kept"] == 3
    # Road distances are ~2, ~2 and ~20 m; node distances ~2, ~2 and ~195 m
    assert 0.0 < summary["median_road_m"] < 5.0
    assert summary["median_snap_m"] > 0.0

    # 5. Check gazetteer contents
    with open(gaz_path, "r", encoding="utf-8") as f:
        gaz = json.load(f)

    # Streets and intersections must remain exactly as they were
    assert gaz["streets"] == initial_streets
    assert gaz["intersections"] == initial_intersections

    # Check kept places
    places = gaz["places"]
    assert len(places) == 4   # 3 places + the short-name alias "Delta"
    alias = next(p for p in places if p["name"] == "Delta")
    assert alias["alias_of"] == "Delta Pharmacy"

    pharmacy = next(p for p in places if p["name"] == "Delta Pharmacy")
    assert pharmacy["node"] in (1, 3)

    cafe = next(p for p in places if p["name"] == "Alpha Cafe")
    assert cafe["kind"] == "amenity=cafe"
    assert cafe["node"] == 1
    assert pytest.approx(cafe["lat"], 1e-5) == 29.600020
    assert pytest.approx(cafe["lon"], 1e-5) == -95.600000

    books = next(p for p in places if p["name"] == "Beta Books")
    assert books["kind"] == "shop=books"
    assert books["node"] == 2
    assert pytest.approx(books["lat"], 1e-5) == 29.601020
    assert pytest.approx(books["lon"], 1e-5) == -95.600000

    # 6. Check backup was created and retains original places: []
    bak_path = tmp_path / "test_city.gazetteer.json.bak"
    assert bak_path.exists()
    with open(bak_path, "r", encoding="utf-8") as f:
        bak_gaz = json.load(f)
    assert bak_gaz["places"] == []

    # 7. Check meta was updated
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["places"] == 3
    assert meta["places_source"] == "extract test_extract.osm.pbf"
