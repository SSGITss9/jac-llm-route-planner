"""Routing and spatial lookup service for road network maps.

Provides thread-safe lazy loading of city maps with LRU eviction (maximum 2 cities
held in memory), Contraction Hierarchies index caching, gazetteer search,
nearest-node snapping, and multi-algorithm route computation.
"""

from __future__ import annotations

import json
import os
import math
import pickle
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import networkx as nx
import osmnx as ox

import routes.ch as ch
from routes.names_en import normalize_search_text, transliterate_zh
import routes.search as rsearch

HERE = Path(__file__).resolve().parent
MAPS_DIR = HERE / "maps"
RESULTS_DIR = HERE / "results"

CITIES_METADATA_ORDER = ("sugar_land", "manhattan", "pune_central", "chongqing_core")


class CityData:
    """In-memory cache for a single city's road network and indices."""

    def __init__(
        self,
        key: str,
        graph: nx.MultiDiGraph,
        gazetteer: dict,
        meta: dict,
        names_en: dict[str, Any] | None = None,
    ):
        self.key = key
        self.graph = graph
        self.gazetteer = gazetteer
        self.meta = meta
        self.names_en = names_en
        self.coords = {n: (float(d["y"]), float(d["x"])) for n, d in graph.nodes(data=True)}
        self.adj: dict[str, dict] = {}
        self.radj: dict[str, dict] = {}
        self.ch_indices: dict[str, ch.CHIndex] = {}
        self.digraphs: dict[str, nx.DiGraph] = {}
        self.lock = threading.RLock()
        self.node_to_place: dict[int, dict[str, Any]] = {}
        self._road_search_cache: dict[str, tuple[str, str, str, str, str]] = {}
        self._place_search_cache: dict[str, tuple[str, str, str, str, str]] = {}
        if self.names_en is not None:
            self._init_names_en_caches()

    def _init_names_en_caches(self) -> None:
        """Build fast lookup caches when <city>.names_en.json is present."""
        assert self.names_en is not None
        places_tbl = self.names_en.get("places", {})
        roads_tbl = self.names_en.get("roads", {})

        for zh, entry in roads_tbl.items():
            en = entry.get("en") or ""
            py = entry.get("pinyin") or ""
            src = entry.get("source") or ("osm" if en else "pinyin")
            disp = en or py or zh
            self._road_search_cache[zh] = (
                disp,
                src,
                normalize_search_text(zh),
                normalize_search_text(en),
                normalize_search_text(py),
            )

        for zh, entry in places_tbl.items():
            en = entry.get("en") or ""
            py = entry.get("pinyin") or ""
            src = entry.get("source") or ("osm" if en else "pinyin")
            disp = en or py or zh
            self._place_search_cache[zh] = (
                disp,
                src,
                normalize_search_text(zh),
                normalize_search_text(en),
                normalize_search_text(py),
            )

        for p in self.gazetteer.get("places", []):
            node_id = int(p["node"])
            zh = str(p.get("name", "")).strip()
            if not zh:
                continue
            # Prefer a place with an OSM English name if multiple places share a node
            existing = self.node_to_place.get(node_id)
            if existing is None:
                self.node_to_place[node_id] = p
            else:
                ex_entry = places_tbl.get(str(existing.get("name", "")).strip(), {})
                new_entry = places_tbl.get(zh, {})
                if new_entry.get("source") == "osm" and ex_entry.get("source") != "osm":
                    self.node_to_place[node_id] = p

    def lookup_road_en(self, zh_name: str) -> tuple[str, str | None]:
        """Return (english_or_pinyin_name, source) for a road name when names_en is loaded."""
        if zh_name == "(unnamed road)":
            return "(unnamed road)", None
        cached = self._road_search_cache.get(zh_name)
        if cached is not None:
            return cached[0], cached[1]
        cached_place = self._place_search_cache.get(zh_name)
        if cached_place is not None:
            return cached_place[0], cached_place[1]
        return transliterate_zh(zh_name), "pinyin"

    def lookup_place_en(self, zh_name: str, gaz_name_en: str = "") -> tuple[str, str]:
        """Return (english_or_pinyin_name, source) for a place name when names_en is loaded."""
        cached = self._place_search_cache.get(zh_name)
        if cached is not None:
            if cached[1] == "osm":
                return cached[0], "osm"
            if gaz_name_en:
                return gaz_name_en, "osm"
            return cached[0], cached[1]
        if gaz_name_en:
            return gaz_name_en, "osm"
        return transliterate_zh(zh_name), "pinyin"

    def get_adj(self, weight: str) -> dict:
        with self.lock:
            if weight not in self.adj:
                self.adj[weight] = ch.min_edge_adjacency(self.graph, weight=weight)
                self.radj[weight] = rsearch.reverse(self.adj[weight])
            return self.adj[weight]

    def get_radj(self, weight: str) -> dict:
        with self.lock:
            if weight not in self.radj:
                self.adj[weight] = ch.min_edge_adjacency(self.graph, weight=weight)
                self.radj[weight] = rsearch.reverse(self.adj[weight])
            return self.radj[weight]

    def get_ch_index(self, weight: str) -> ch.CHIndex:
        with self.lock:
            if weight not in self.ch_indices:
                # Shared on-disk cache with routes/lade_study.py: <city>.ch_<weight>.pkl,
                # used only if newer than the graph file (rebuilt otherwise).
                graph_file = _inside(MAPS_DIR, f"{self.key}.graphml")
                cache = _inside(MAPS_DIR, f"{self.key}.ch_{'length' if weight == 'length' else 'travel_time'}.pkl")
                if cache.exists() and graph_file.exists() and cache.stat().st_mtime > graph_file.stat().st_mtime:
                    with open(cache, "rb") as f:
                        self.ch_indices[weight] = pickle.load(f)
                else:
                    self.ch_indices[weight] = ch.build(self.get_adj(weight))
                    if graph_file.exists():  # never cache in-memory test graphs
                        try:
                            with open(cache, "wb") as f:
                                pickle.dump(self.ch_indices[weight], f, protocol=pickle.HIGHEST_PROTOCOL)
                        except OSError:
                            pass
            return self.ch_indices[weight]

    def get_digraph(self, weight: str) -> nx.DiGraph:
        with self.lock:
            if weight not in self.digraphs:
                self.digraphs[weight] = ox.convert.to_digraph(self.graph, weight=weight)
            return self.digraphs[weight]


def _inside(base: Path, name: str) -> Path:
    """base/name, refused unless it stays inside base (map names and weights come from HTTP)."""
    root = os.path.realpath(base)
    full = os.path.realpath(os.path.join(root, name))
    if not full.startswith(root + os.sep):
        raise ValueError(f"Refused path '{name}'")
    return Path(full)


_CACHE: OrderedDict[str, CityData] = OrderedDict()
_CACHE_LOCK = threading.Lock()
MAX_CACHED_CITIES = 2


def get_city(key: str) -> CityData:
    """Thread-safe lazy loader for city maps with LRU eviction (max 2 cities)."""
    # The key comes from HTTP requests: allow only plain map names, never paths.
    if not isinstance(key, str) or not re.fullmatch(r"[a-z0-9_]{1,64}", key):
        raise ValueError(f"Unknown city '{key}'")
    with _CACHE_LOCK:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]

        graphml_path = _inside(MAPS_DIR, f"{key}.graphml")
        gaz_path = _inside(MAPS_DIR, f"{key}.gazetteer.json")
        meta_path = _inside(MAPS_DIR, f"{key}.meta.json")
        names_en_path = _inside(MAPS_DIR, f"{key}.names_en.json")

        if not graphml_path.exists():
            raise FileNotFoundError(f"Map graph for city '{key}' not found at {graphml_path}")

        G = ox.load_graphml(graphml_path)
        gaz = (
            json.loads(gaz_path.read_text(encoding="utf-8"))
            if gaz_path.exists()
            else {"streets": {}, "intersections": {}, "places": []}
        )
        meta = (
            json.loads(meta_path.read_text(encoding="utf-8"))
            if meta_path.exists()
            else {"key": key}
        )
        names_en = (
            json.loads(names_en_path.read_text(encoding="utf-8"))
            if names_en_path.exists()
            else None
        )

        city_data = CityData(key, G, gaz, meta, names_en=names_en)

        if len(_CACHE) >= MAX_CACHED_CITIES:
            _CACHE.popitem(last=False)  # evict least recently used city
        _CACHE[key] = city_data
        return city_data


def list_cities() -> list[dict[str, Any]]:
    """Return summary metadata for all cached city maps."""
    cities = []
    # Check ordered default cities first, then any other meta files in MAPS_DIR
    found_keys = []
    for k in CITIES_METADATA_ORDER:
        meta_file = MAPS_DIR / f"{k}.meta.json"
        if meta_file.exists():
            found_keys.append(k)

    for p in sorted(MAPS_DIR.glob("*.meta.json")):
        k = p.name.replace(".meta.json", "")
        if k not in found_keys:
            found_keys.append(k)

    for k in found_keys:
        meta_file = MAPS_DIR / f"{k}.meta.json"
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            continue

        bbox = meta.get("bbox", {})
        if bbox and "south" in bbox and "north" in bbox and "west" in bbox and "east" in bbox:
            center = [
                round((float(bbox["south"]) + float(bbox["north"])) / 2, 6),
                round((float(bbox["west"]) + float(bbox["east"])) / 2, 6),
            ]
        else:
            center = [0.0, 0.0]

        cities.append({
            "key": meta.get("key", k),
            "label": meta.get("label", k.replace("_", " ").title()),
            "bbox": bbox,
            "center": center,
            "nodes": int(meta.get("nodes", 0)),
            "edges": int(meta.get("edges", 0)),
            "places": int(meta.get("places", 0)),
            "max_speed_kph": float(meta.get("max_speed_kph", 120.0)),
        })
    return cities


def search(city: str, q: str, limit: int = 20) -> list[dict[str, Any]]:
    """Case-insensitive substring search over places, streets, and intersections."""
    if not q or not q.strip():
        return []

    q_clean = q.strip().lower()
    city_data = get_city(city)
    gaz = city_data.gazetteer
    has_names_en = city_data.names_en is not None
    q_norm = normalize_search_text(q) if has_names_en else ""

    results: list[tuple[int, dict[str, Any]]] = []

    # 1. Search places
    for p in gaz.get("places", []):
        name = p.get("name", "")
        name_en = p.get("name_en", "")
        name_lower = name.lower()
        name_en_lower = name_en.lower() if name_en else ""

        if not has_names_en:
            match = q_clean in name_lower or (name_en_lower and q_clean in name_en_lower)
            if match:
                is_prefix = name_lower.startswith(q_clean) or (name_en_lower and name_en_lower.startswith(q_clean))
                rank = 0 if is_prefix else 1

                if name_en and name_en != name:
                    disp_name = f"{name_en} ({name})"
                else:
                    disp_name = name

                results.append((
                    rank,
                    {
                        "type": "place",
                        "name": disp_name,
                        "node": int(p["node"]),
                        "lat": float(p["lat"]),
                        "lon": float(p["lon"]),
                        "kind": p.get("kind", "place"),
                    },
                ))
        else:
            cached = city_data._place_search_cache.get(name)
            if cached is not None:
                disp_en, src, zh_norm, en_norm, py_norm = cached
                if src != "osm" and name_en:
                    disp_en, src = name_en, "osm"
                    en_norm = normalize_search_text(name_en)
            else:
                disp_en, src = city_data.lookup_place_en(name, name_en)
                zh_norm = normalize_search_text(name)
                en_norm = normalize_search_text(name_en) if name_en else ""
                py_norm = normalize_search_text(disp_en)

            cands_norm = [c for c in (zh_norm, en_norm, py_norm) if c]
            match = (
                q_clean in name_lower
                or (name_en_lower and q_clean in name_en_lower)
                or (q_norm and any(q_norm in c for c in cands_norm))
            )
            if match:
                is_prefix = (
                    name_lower.startswith(q_clean)
                    or (name_en_lower and name_en_lower.startswith(q_clean))
                    or (q_norm and any(c.startswith(q_norm) for c in cands_norm))
                )
                rank = 0 if is_prefix else 1
                disp_name = f"{disp_en} ({name})" if disp_en and disp_en != name else name
                results.append((
                    rank,
                    {
                        "type": "place",
                        "name": disp_name,
                        "name_zh": name,
                        "name_en": disp_en,
                        "name_source": src,
                        "node": int(p["node"]),
                        "lat": float(p["lat"]),
                        "lon": float(p["lon"]),
                        "kind": p.get("kind", "place"),
                    },
                ))

    # 2. Search intersections
    for iname, inode in gaz.get("intersections", {}).items():
        iname_lower = iname.lower()
        node_id = int(inode)
        if node_id not in city_data.coords:
            continue

        if not has_names_en:
            if q_clean in iname_lower:
                rank = 0 if iname_lower.startswith(q_clean) else 1
                lat, lon = city_data.coords[node_id]
                results.append((
                    rank,
                    {
                        "type": "intersection",
                        "name": iname,
                        "node": node_id,
                        "lat": lat,
                        "lon": lon,
                        "kind": "intersection",
                    },
                ))
        else:
            parts = [part.strip() for part in iname.split(" & ")]
            en_parts = []
            py_parts = []
            srcs = []
            for part in parts:
                c = city_data._road_search_cache.get(part)
                if c is not None:
                    en_parts.append(c[0])
                    py_parts.append(city_data.names_en.get("roads", {}).get(part, {}).get("pinyin", c[0]))
                    srcs.append(c[1])
                else:
                    p_en, p_src = city_data.lookup_road_en(part)
                    en_parts.append(p_en)
                    py_parts.append(p_en)
                    srcs.append(p_src or "pinyin")
            disp_en = " & ".join(en_parts)
            py_joined = " & ".join(py_parts)
            src = "osm" if srcs and all(s == "osm" for s in srcs) else "pinyin"
            cands_norm = [
                normalize_search_text(iname),
                normalize_search_text(disp_en),
                normalize_search_text(py_joined),
            ]
            match = q_clean in iname_lower or (q_norm and any(q_norm in c for c in cands_norm if c))
            if match:
                is_prefix = iname_lower.startswith(q_clean) or (
                    q_norm and any(c.startswith(q_norm) for c in cands_norm if c)
                )
                rank = 0 if is_prefix else 1
                lat, lon = city_data.coords[node_id]
                disp_name = f"{disp_en} ({iname})" if disp_en and disp_en != iname else iname
                results.append((
                    rank,
                    {
                        "type": "intersection",
                        "name": disp_name,
                        "name_zh": iname,
                        "name_en": disp_en,
                        "name_source": src,
                        "node": node_id,
                        "lat": lat,
                        "lon": lon,
                        "kind": "intersection",
                    },
                ))

    # 3. Search streets
    for sname, snodes in gaz.get("streets", {}).items():
        if not snodes:
            continue
        first_node = int(snodes[0])
        if first_node not in city_data.coords:
            continue
        sname_lower = sname.lower()

        if not has_names_en:
            if q_clean in sname_lower:
                rank = 0 if sname_lower.startswith(q_clean) else 1
                lat, lon = city_data.coords[first_node]
                results.append((
                    rank,
                    {
                        "type": "street",
                        "name": sname,
                        "node": first_node,
                        "lat": lat,
                        "lon": lon,
                        "kind": "street",
                    },
                ))
        else:
            cached = city_data._road_search_cache.get(sname)
            if cached is not None:
                disp_en, src, zh_norm, en_norm, py_norm = cached
            else:
                disp_en, src_opt = city_data.lookup_road_en(sname)
                src = src_opt or "pinyin"
                zh_norm = normalize_search_text(sname)
                en_norm = ""
                py_norm = normalize_search_text(disp_en)

            cands_norm = [c for c in (zh_norm, en_norm, py_norm) if c]
            match = q_clean in sname_lower or (q_norm and any(q_norm in c for c in cands_norm))
            if match:
                is_prefix = sname_lower.startswith(q_clean) or (
                    q_norm and any(c.startswith(q_norm) for c in cands_norm)
                )
                rank = 0 if is_prefix else 1
                lat, lon = city_data.coords[first_node]
                disp_name = f"{disp_en} ({sname})" if disp_en and disp_en != sname else sname
                results.append((
                    rank,
                    {
                        "type": "street",
                        "name": disp_name,
                        "name_zh": sname,
                        "name_en": disp_en,
                        "name_source": src,
                        "node": first_node,
                        "lat": lat,
                        "lon": lon,
                        "kind": "street",
                    },
                ))

    # Sort exact-prefix matches first, then shorter names
    results.sort(key=lambda item: (item[0], len(item[1]["name"])))

    # Deduplicate by (type, name, node) and limit
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    for _, item in results:
        key = (item["type"], item["name"], item["node"])
        if key not in seen:
            seen.add(key)
            out.append(item)
            if len(out) >= limit:
                break
    return out


def nearest(city: str, lat: float, lon: float) -> tuple[int, float]:
    """Snap (lat, lon) to nearest road graph node, returning (node_id, distance_m)."""
    city_data = get_city(city)
    node = int(ox.distance.nearest_nodes(city_data.graph, lon, lat))
    n_lat, n_lon = city_data.coords[node]
    dist_m = rsearch.haversine_m(lat, lon, n_lat, n_lon)
    return node, round(dist_m, 2)


def _pick_cheapest_edge(G: nx.MultiDiGraph, u: int, v: int, weight: str) -> dict[str, Any]:
    """Return attribute dict of the cheapest parallel edge between u and v."""
    edges_dict = G[u][v]
    if len(edges_dict) == 1:
        return next(iter(edges_dict.values()))
    return min(edges_dict.values(), key=lambda d: float(d.get(weight, float("inf"))))


def _build_path_details(
    G: nx.MultiDiGraph, coords: dict[int, tuple[float, float]], path_nodes: list[int], weight: str
) -> tuple[float, float, list[list[float]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute distance_m, travel_time_s, geometry, roads, and chosen edge records along path."""
    if len(path_nodes) <= 1:
        single_lat, single_lon = coords[path_nodes[0]]
        return 0.0, 0.0, [[single_lat, single_lon]], [], []

    chosen_edges = []
    geom_points: list[list[float]] = []
    roads: list[dict[str, Any]] = []

    total_dist = 0.0
    total_time = 0.0

    for u, v in zip(path_nodes[:-1], path_nodes[1:]):
        edge_data = _pick_cheapest_edge(G, u, v, weight)
        chosen_edges.append(edge_data)

        e_len = float(edge_data.get("length", 0.0))
        e_time = float(edge_data.get("travel_time", 0.0))
        total_dist += e_len
        total_time += e_time

        # Extract edge geometry
        if "geometry" in edge_data and hasattr(edge_data["geometry"], "coords"):
            pts = [[round(lat, 6), round(lon, 6)] for lon, lat in edge_data["geometry"].coords]
        else:
            pts = [
                [round(coords[u][0], 6), round(coords[u][1], 6)],
                [round(coords[v][0], 6), round(coords[v][1], 6)],
            ]

        if not geom_points:
            geom_points.extend(pts)
        else:
            geom_points.extend(pts[1:])

        # Extract road name
        raw_name = edge_data.get("name")
        if isinstance(raw_name, list):
            raw_name = raw_name[0] if raw_name else None
        road_name = str(raw_name).strip() if (raw_name and str(raw_name).strip()) else "(unnamed road)"

        if roads and roads[-1]["name"] == road_name:
            roads[-1]["length_m"] += e_len
        else:
            roads.append({"name": road_name, "length_m": e_len})

    for r in roads:
        r["length_m"] = round(r["length_m"], 1)

    return round(total_dist, 2), round(total_time, 2), geom_points, roads, chosen_edges


def _get_auto_method(city: str, weight: str) -> tuple[str, str]:
    """Determine best routing method from benchmark JSON if available, else default to CH."""
    try:
        bench_file = _inside(RESULTS_DIR, f"road_{city}_{'length' if weight == 'length' else 'travel_time'}.json")
    except ValueError:
        return "ch", "default (no benchmark for this city/weight)"
    if not bench_file.exists():
        return "ch", "default (no benchmark for this city/weight)"

    try:
        data = json.loads(bench_file.read_text(encoding="utf-8"))
        summary = data.get("summary", [])

        method_mapping = {
            "Contraction hierarchies": "ch",
            "A*": "astar",
            "Bidirectional Dijkstra": "bidirectional",
            "Dijkstra": "dijkstra",
        }

        candidates = []
        for item in summary:
            algo_name = item.get("algorithm", "")
            if algo_name in method_mapping and item.get("median_ms") is not None:
                candidates.append((float(item["median_ms"]), method_mapping[algo_name], algo_name))

        if candidates:
            candidates.sort(key=lambda x: x[0])
            best_ms, best_key, best_algo_name = candidates[0]
            return best_key, f"fastest in benchmark for {city}/{weight} ({best_ms:.3f} ms median)"
    except Exception:
        pass

    return "ch", "default (no benchmark for this city/weight)"


def route(
    city: str,
    origin_node: int,
    dest_node: int,
    weight: str = "length",
    method: str = "auto",
    alternatives: int = 0,
) -> dict[str, Any]:
    """Compute optimal path and optional alternatives between two nodes."""
    city_data = get_city(city)
    G = city_data.graph
    coords = city_data.coords

    weight = "travel_time" if weight == "travel_time" else "length"
    alternatives = max(0, min(3, int(alternatives)))

    origin_node = int(origin_node)
    dest_node = int(dest_node)

    if origin_node not in coords:
        raise ValueError(f"Origin node {origin_node} not found in map for '{city}'")
    if dest_node not in coords:
        raise ValueError(f"Destination node {dest_node} not found in map for '{city}'")

    orig_lat, orig_lon = coords[origin_node]
    dest_lat, dest_lon = coords[dest_node]

    origin_dict: dict[str, Any] = {"node": origin_node, "lat": orig_lat, "lon": orig_lon}
    dest_dict: dict[str, Any] = {"node": dest_node, "lat": dest_lat, "lon": dest_lon}

    if city_data.names_en is not None:
        orig_place = city_data.node_to_place.get(origin_node)
        if orig_place is not None:
            p_en, p_src = city_data.lookup_place_en(
                str(orig_place.get("name", "")), str(orig_place.get("name_en", ""))
            )
            origin_dict["name_en"] = p_en
            origin_dict["name_source"] = p_src

        dest_place = city_data.node_to_place.get(dest_node)
        if dest_place is not None:
            p_en, p_src = city_data.lookup_place_en(
                str(dest_place.get("name", "")), str(dest_place.get("name_en", ""))
            )
            dest_dict["name_en"] = p_en
            dest_dict["name_source"] = p_src

    warnings: list[str] = []

    # Handle same origin and destination
    if origin_node == dest_node:
        warnings.append("Origin and destination are the same node")
        return {
            "city": city,
            "weight": weight,
            "method_used": method if method != "auto" else "ch",
            "method_reason": "same origin and destination",
            "origin": origin_dict,
            "destination": dest_dict,
            "distance_m": 0.0,
            "travel_time_s": 0.0,
            "compute_ms": 0.0,
            "nodes_settled": 0,
            "path_nodes": [origin_node],
            "geometry": [[orig_lat, orig_lon]],
            "roads": [],
            "alternatives": [],
            "warnings": warnings,
        }

    # Resolve algorithm
    if method == "auto":
        method_used, method_reason = _get_auto_method(city, weight)
    else:
        method_used = method.lower()
        method_reason = f"requested ({method_used})"

    # Ensure data structures / indices are ready before timing the query itself
    if method_used == "ch":
        ch_idx = city_data.get_ch_index(weight)
        t0 = time.perf_counter()
        ch_res = ch.query(ch_idx, origin_node, dest_node)
        cost = ch_res.distance
        path_nodes = [int(n) for n in ch_res.route]
        nodes_settled: int | None = ch_res.settled
    elif method_used == "astar":
        adj = city_data.get_adj(weight)
        scale = 1.0 if weight == "length" else (3.6 / float(city_data.meta.get("max_speed_kph", 120.0)))
        h = rsearch.make_heuristic(coords, dest_node, scale=scale)
        t0 = time.perf_counter()
        cost, raw_path, settled = rsearch.astar(adj, origin_node, dest_node, h, weight=1.0)
        path_nodes = [int(n) for n in raw_path]
        nodes_settled = settled
    elif method_used == "bidirectional":
        adj = city_data.get_adj(weight)
        radj = city_data.get_radj(weight)
        t0 = time.perf_counter()
        cost, raw_path, settled = rsearch.bidirectional_dijkstra(adj, radj, origin_node, dest_node)
        path_nodes = [int(n) for n in raw_path]
        nodes_settled = settled
    elif method_used == "dijkstra":
        adj = city_data.get_adj(weight)
        t0 = time.perf_counter()
        cost, raw_path, settled = rsearch.dijkstra(adj, origin_node, dest_node)
        path_nodes = [int(n) for n in raw_path]
        nodes_settled = settled
    else:
        raise ValueError(f"Unsupported routing method: {method_used}")

    compute_ms = round((time.perf_counter() - t0) * 1000, 3)

    # Build path details and geometry
    dist_m, tt_s, geom, roads, chosen_edges = _build_path_details(G, coords, path_nodes, weight)
    if city_data.names_en is not None:
        for r in roads:
            r_en, r_src = city_data.lookup_road_en(r["name"])
            r["name_en"] = r_en
            r["name_source"] = r_src

    # Self-check: cost returned by search must equal summed edge weight within 1e-6 relative
    summed_cost = sum(float(e.get(weight, 0.0)) for e in chosen_edges)
    rel_diff = abs(cost - summed_cost) / max(cost, 1e-9)
    if rel_diff > 1e-6:
        warnings.append(
            f"Self-check warning: search cost ({cost:.4f}) differs from summed edge {weight} ({summed_cost:.4f}) by {rel_diff:.2e}"
        )

    # Compute alternative routes
    alt_routes: list[dict[str, Any]] = []
    if alternatives > 0:
        t_alt0 = time.perf_counter()
        try:
            k_iter = ox.routing.k_shortest_paths(
                G, orig=origin_node, dest=dest_node, k=alternatives + 1, weight=weight
            )
            # Drop the optimum path
            next(k_iter, None)

            for alt_nodes in k_iter:
                if time.perf_counter() - t_alt0 > 3.0:
                    warnings.append("Alternatives search exceeded 3.0 s time limit; returning partial alternatives.")
                    break

                a_nodes = [int(n) for n in alt_nodes]
                a_dist, a_time, a_geom, a_roads, _ = _build_path_details(G, coords, a_nodes, weight)
                if city_data.names_en is not None:
                    for r in a_roads:
                        r_en, r_src = city_data.lookup_road_en(r["name"])
                        r["name_en"] = r_en
                        r["name_source"] = r_src
                alt_routes.append({
                    "distance_m": a_dist,
                    "travel_time_s": a_time,
                    "geometry": a_geom,
                    "roads": a_roads,
                })
        except Exception as exc:
            warnings.append(f"Alternatives calculation skipped: {exc}")

    return {
        "city": city,
        "weight": weight,
        "method_used": method_used,
        "method_reason": method_reason,
        "origin": origin_dict,
        "destination": dest_dict,
        "distance_m": dist_m,
        "travel_time_s": tt_s,
        "compute_ms": compute_ms,
        "nodes_settled": nodes_settled,
        "path_nodes": path_nodes,
        "geometry": geom,
        "roads": roads,
        "alternatives": alt_routes,
        "warnings": warnings,
    }
