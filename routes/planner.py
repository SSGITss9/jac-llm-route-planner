"""Route planner core (PLAN item 1.3).

Turns "from A to B" into a checked route and a *facts* object. The facts object is the
only thing the language layer (routes/planner_talk.jac, item 1.4) may use: every number an
explanation states must be found in it, so explanations can be verified automatically.

What this adds on top of routes/map_service.py (which does the routing itself):
- Finding places by name: places, intersections and streets from the offline gazetteer
  (English/pinyin as well as local names for Chongqing). For a street, the planner picks
  the point of the street closest to the other end of the trip, instead of whichever end
  happens to be stored first.
- Snapping clicked points sensibly: prefer ordinary roads over motorway carriageways and
  ramps (a click next to a one-way expressway otherwise forces a U-turn detour), and
  refuse snaps over MAX_SNAP_M with nearby named places as suggestions.
- Steps: consecutive edges grouped by road, each with its kind (road, expressway, ramp,
  bridge, tunnel), length and free-flow time; unnamed ramps described by where they lead
  ("ramp onto Yudu Avenue"), unnamed expressways by their route number where OSM has one.
- Checks recorded in the facts: steps add up to the route totals; the method's cost
  equals the summed edge weights (map_service self-check); snaps within limits.

Usage (from sp_sandbox):
    .venv/bin/python -m routes.planner manhattan "Washington Square Park" "Times Square"
    .venv/bin/python -m routes.planner chongqing_core "Hongshi Lu Tunnel" "West Airport Road" --weight length
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from routes import map_service as ms

MAX_SNAP_M = 500.0          # refuse a clicked point further than this from any road
WARN_SNAP_M = 150.0         # warn above this
PREFER_ORDINARY_WITHIN_M = 200.0  # use an ordinary road if one is this close to the click
MOTORWAY_CLASSES = {"motorway", "motorway_link", "trunk_link"}
RAMP_CLASSES = {"motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link"}
EXPRESSWAY_CLASSES = {"motorway", "trunk"}
UNNAMED = "(unnamed road)"


class PlannerError(ValueError):
    """A request the planner cannot answer as asked; carries suggestions when it has them."""

    def __init__(self, message: str, suggestions: list[dict[str, Any]] | None = None):
        super().__init__(message)
        self.suggestions = suggestions or []


@dataclass
class Endpoint:
    label: str                 # what to show/say ("Times Square", "Hongshi Lu Tunnel (红石路隧道)")
    node: int
    lat: float
    lon: float
    source: str                # place | intersection | street | point | node
    snap_m: float = 0.0        # click/place position to the chosen road node
    query: str = ""
    name_local: str | None = None
    same_name_count: int = 1   # how many places share this exact name (e.g. bank branches)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371008.8 * np.arcsin(np.sqrt(a))


def _first(value: Any) -> Any:
    """OSMnx stores merged attributes as lists (or their string form after a GraphML round trip)."""
    if isinstance(value, str) and value.startswith("[") and value.endswith("]"):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    return value


def _truthy(value: Any) -> bool:
    v = _first(value)
    return v not in (None, "", "no", "False", False) and not (isinstance(v, float) and math.isnan(v))


def _node_index(city: ms.CityData) -> dict[str, Any]:
    """Cached arrays of node ids and coordinates, and the set of 'ordinary road' nodes."""
    cached = getattr(city, "_planner_index", None)
    if cached is not None:
        return cached
    G = city.graph
    ids = np.fromiter(city.coords.keys(), dtype=np.int64, count=len(city.coords))
    lat = np.array([city.coords[int(n)][0] for n in ids])
    lon = np.array([city.coords[int(n)][1] for n in ids])
    ordinary = np.zeros(len(ids), dtype=bool)
    for i, n in enumerate(ids):
        n = int(n)
        classes = {str(_first(d.get("highway"))) for _, _, d in G.out_edges(n, data=True)}
        classes |= {str(_first(d.get("highway"))) for _, _, d in G.in_edges(n, data=True)}
        ordinary[i] = bool(classes - MOTORWAY_CLASSES - {"trunk"})
    idx = {"ids": ids, "lat": lat, "lon": lon, "ordinary": ordinary}
    city._planner_index = idx
    return idx


def _road_display(city: ms.CityData, name: str) -> tuple[str, str | None]:
    """(display name, name source) — English/pinyin first where the city has a names table."""
    if name == UNNAMED or city.names_en is None:
        return name, None
    en, src = city.lookup_road_en(name)
    if en and en != name:
        return f"{en} ({name})", src
    return name, src


# ---------------------------------------------------------------------------
# resolving endpoints
# ---------------------------------------------------------------------------
def resolve_point(city_key: str, lat: float, lon: float, label: str | None = None) -> Endpoint:
    """Snap a clicked point to a road node, preferring ordinary roads over motorway carriageways."""
    city = ms.get_city(city_key)
    idx = _node_index(city)
    d = _haversine_m(lat, lon, idx["lat"], idx["lon"])
    i_any = int(np.argmin(d))
    best = i_any
    if not idx["ordinary"][i_any]:
        d_ord = np.where(idx["ordinary"], d, np.inf)
        i_ord = int(np.argmin(d_ord))
        if d_ord[i_ord] <= PREFER_ORDINARY_WITHIN_M:
            best = i_ord
    snap = float(d[best])
    if snap > MAX_SNAP_M:
        raise PlannerError(
            f"The nearest road is {snap:.0f} m from that point (limit {MAX_SNAP_M:.0f} m). "
            "Pick a point closer to a road, or one of the nearby named places.",
            suggestions=nearby_places(city_key, lat, lon, radius_m=1500, limit=5),
        )
    node = int(idx["ids"][best])
    return Endpoint(
        label=label or f"map point ({lat:.5f}, {lon:.5f})",
        node=node, lat=city.coords[node][0], lon=city.coords[node][1],
        source="point", snap_m=round(snap, 1),
    )


def nearby_places(city_key: str, lat: float, lon: float, radius_m: float = 1000, limit: int = 5) -> list[dict]:
    city = ms.get_city(city_key)
    places = city.gazetteer.get("places", [])
    if not places:
        return []
    plat = np.array([p["lat"] for p in places])
    plon = np.array([p["lon"] for p in places])
    d = _haversine_m(lat, lon, plat, plon)
    order = np.argsort(d)[:limit]
    out = []
    for i in order:
        if d[i] > radius_m:
            break
        p = places[int(i)]
        name = p["name"]
        if city.names_en is not None:
            en, _ = city.lookup_place_en(name, p.get("name_en", ""))
            name = f"{en} ({p['name']})" if en and en != p["name"] else name
        out.append({"name": name, "kind": p.get("kind"), "distance_m": round(float(d[i]))})
    return out


# Words that say what kind of place it is rather than which one; they count little when matching.
_GENERIC_WORDS = {
    "the", "of", "and", "a", "an", "at", "in", "near", "temple", "mandir", "church", "mosque", "park", "garden",
    "station", "railway", "metro", "subway", "bus", "stop", "road", "street", "st", "rd", "avenue", "ave", "lane",
    "place", "area", "square", "market", "mall", "centre", "center", "building", "tower", "bridge", "gate", "hall",
    "museum", "school", "college", "university", "hospital", "hotel", "restaurant", "cafe", "shop", "store",
    "new", "old", "north", "south", "east", "west", "shree", "shri", "sri", "lu", "jie", "dao", "lu", "qiao",
}


def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+|[\u3400-\u9fff]", str(s or "").lower())


def _name_index(city_key: str) -> list[tuple[str, str, set[str], str]]:
    """(display name, kind, tokens, joined form) for every named place and street, built once per city."""
    city = ms.get_city(city_key)
    cached = getattr(city, "_did_you_mean_index", None)
    if cached is not None:
        return cached
    out, seen = [], set()

    def add(display: str, kind: str, *forms: str) -> None:
        if not display or display in seen:
            return
        seen.add(display)
        toks: set[str] = set()
        for f in forms:
            toks.update(_tokens(f))
        joined = re.sub(r"[\s\W_]+", "", " ".join(forms)).lower()
        out.append((display, kind, toks, joined))

    for p in city.gazetteer.get("places", []):
        name, en = p.get("name", ""), p.get("name_en", "") or ""
        display = name
        if city.names_en is not None:
            en2, _ = city.lookup_place_en(name, en)
            if en2 and en2 != name:
                display, en = f"{en2} ({name})", en2
        add(display, p.get("kind") or "place", name, en)
    for street in city.gazetteer.get("streets", {}):
        display, en = street, ""
        if city.names_en is not None:
            en, _ = city.lookup_road_en(street)
            if en and en != street:
                display = f"{en} ({street})"
        add(display, "street", street, en)
    city._did_you_mean_index = out
    return out


def did_you_mean(city_key: str, query: str, limit: int = 5) -> list[dict]:
    """Names on the map that look like what was typed: the distinctive words of the query (not
    "temple", "station", ...) must mostly appear, with small spelling slips allowed. Returns [] rather
    than a weak guess."""
    import difflib

    q_toks = _tokens(query)
    if not q_toks:
        return []
    city_words = set(_tokens(ms.get_city(city_key).meta.get("label", ""))) | set(_tokens(city_key.replace("_", " ")))
    weights = [0.25 if t in _GENERIC_WORDS or t in city_words or len(t) < 2 else 1.0 for t in q_toks]
    if sum(w for w in weights if w == 1.0) == 0:
        return []
    total = sum(weights)
    q_join = re.sub(r"[\s\W_]+", "", query).lower()
    scored = []
    for display, kind, toks, joined in _name_index(city_key):
        got = 0.0
        for t, w in zip(q_toks, weights):
            if t in toks:
                got += w
            elif len(t) >= 5 and w == 1.0 and any(
                abs(len(x) - len(t)) <= 2 and difflib.SequenceMatcher(None, t, x).ratio() >= 0.85 for x in toks
            ):
                got += w * 0.9
        score = got / total
        if score < 0.6 and len(q_join) >= 6:  # "Hongyadongg", "Ciqiko": whole-name spelling slips
            r = difflib.SequenceMatcher(None, q_join, joined).ratio() if abs(len(joined) - len(q_join)) <= 4 else 0
            score = max(score, r if r >= 0.85 else 0)
        if score >= 0.6:
            kind_words = set(_tokens(kind)) | toks
            bonus = 0.05 if any(t in kind_words for t, w in zip(q_toks, weights) if w < 1.0) else 0.0
            closeness = difflib.SequenceMatcher(None, q_join, joined).ratio()
            scored.append((round(score + bonus, 3), closeness, display, kind))
    scored.sort(reverse=True)
    return [{"name": d, "kind": k, "for": query, "score": round(s, 2)} for s, _, d, k in scored[:limit]]


def resolve_name(city_key: str, query: str, toward: tuple[float, float] | None = None) -> Endpoint:
    """Find a named place, intersection or street. `toward` (lat, lon) picks the street point nearest it."""
    q = (query or "").strip()
    if not q:
        raise PlannerError("Empty place name.")
    hits = ms.search(city_key, q, limit=50)
    if not hits:
        close = did_you_mean(city_key, q)
        hint = f" Did you mean: {', '.join(s['name'] for s in close[:3])}?" if close else ""
        raise PlannerError(f"No place, street or intersection called '{q}' on the {city_key} map.{hint}",
                           suggestions=close)
    def norm(x: Any) -> str:  # case, spaces and punctuation do not matter ("Hong Ya Dong" = "Hongyadong")
        return re.sub(r"[\s\W_]+", "", str(x or "")).lower()

    ql = norm(q)

    def exactness(h):  # exact name (local or English) beats a prefix, which beats a substring
        names = {norm(h.get("name")), norm(h.get("name_zh")), norm(h.get("name_en")), norm(str(h.get("name", "")).split(" (")[0])}
        names.discard("")
        if ql in names:
            return 0
        if any(n.startswith(ql) for n in names):
            return 1
        return 2

    type_rank = {"place": 0, "intersection": 1, "street": 2}
    hits.sort(key=lambda h: (exactness(h), type_rank.get(h.get("type"), 3)))
    h = hits[0]
    same = [x for x in hits if x.get("type") == h.get("type") and x.get("name") == h.get("name")]
    city = ms.get_city(city_key)
    node, kind = int(h["node"]), h.get("type", "place")
    label = h.get("name", q)
    if kind == "street":
        local = h.get("name_zh") or label
        nodes = [int(n) for n in city.gazetteer.get("streets", {}).get(local, []) if int(n) in city.coords]
        if nodes:
            if toward is not None:
                lat = np.array([city.coords[n][0] for n in nodes])
                lon = np.array([city.coords[n][1] for n in nodes])
                node = nodes[int(np.argmin(_haversine_m(toward[0], toward[1], lat, lon)))]
            else:
                node = nodes[len(nodes) // 2]
    snap = 0.0
    if kind == "place":
        snap = float(_haversine_m(h["lat"], h["lon"], city.coords[node][0], city.coords[node][1]))
    return Endpoint(
        label=label, node=node, lat=city.coords[node][0], lon=city.coords[node][1],
        source=kind, snap_m=round(snap, 1), query=q, name_local=h.get("name_zh"),
        same_name_count=len(same),
    )


def resolve(city_key: str, spec: Any, toward: tuple[float, float] | None = None) -> Endpoint:
    """spec: a name (str), {"lat", "lon"} (a click), or {"node"}."""
    if isinstance(spec, Endpoint):
        return spec
    if isinstance(spec, str):
        return resolve_name(city_key, spec, toward)
    if isinstance(spec, dict) and spec.get("node") is not None:
        city = ms.get_city(city_key)
        n = int(spec["node"])
        if n not in city.coords:
            raise PlannerError(f"Node {n} is not on the {city_key} map.")
        return Endpoint(label=spec.get("label", f"node {n}"), node=n, lat=city.coords[n][0],
                        lon=city.coords[n][1], source="node")
    if isinstance(spec, dict) and "lat" in spec and "lon" in spec:
        return resolve_point(city_key, float(spec["lat"]), float(spec["lon"]), spec.get("label"))
    raise PlannerError(f"Cannot understand the location {spec!r}.")


# ---------------------------------------------------------------------------
# steps
# ---------------------------------------------------------------------------
def _edge_kind(d: dict) -> str:
    hw = str(_first(d.get("highway")))
    if _truthy(d.get("tunnel")):
        return "tunnel"
    if _truthy(d.get("bridge")):
        return "bridge"
    if hw in RAMP_CLASSES:
        return "ramp"
    if hw in EXPRESSWAY_CLASSES:
        return "expressway"
    return "road"


def build_steps(city: ms.CityData, path_nodes: list[int], weight: str) -> list[dict[str, Any]]:
    """Group the path's edges into steps by road name (unnamed pieces by kind)."""
    G = city.graph
    raw = []
    for u, v in zip(path_nodes[:-1], path_nodes[1:]):
        d = ms._pick_cheapest_edge(G, u, v, weight)
        name = _first(d.get("name"))
        name = str(name).strip() if name not in (None, "") and str(name) != "nan" else UNNAMED
        ref = _first(d.get("ref"))
        raw.append({
            "name": name,
            "kind": _edge_kind(d),
            "ref": str(ref) if ref not in (None, "") and str(ref) != "nan" else None,
            "length_m": float(d.get("length", 0.0)),
            "time_s": float(d.get("travel_time", 0.0)),
        })
    steps: list[dict[str, Any]] = []
    for e in raw:
        key = (e["name"], e["kind"] if e["name"] == UNNAMED else None)
        if steps and steps[-1]["_key"] == key:
            s = steps[-1]
            s["length_m"] += e["length_m"]
            s["time_s"] += e["time_s"]
            s["kinds"][e["kind"]] = s["kinds"].get(e["kind"], 0.0) + e["length_m"]
            s["ref"] = s["ref"] or e["ref"]
        else:
            steps.append({"_key": key, "name": e["name"], "kinds": {e["kind"]: e["length_m"]}, "ref": e["ref"],
                          "length_m": e["length_m"], "time_s": e["time_s"]})
    # Describe each step; unnamed ramps by where they lead.
    for i, s in enumerate(steps):
        kinds = s.pop("kinds")
        s.pop("_key")
        kind = max(kinds, key=kinds.get)          # what most of the step is
        s["kind"] = kind
        s["includes"] = {k: round(v, 1) for k, v in kinds.items() if k in ("tunnel", "bridge") and k != kind}
        if s["name"] != UNNAMED:
            s["road"], s["name_source"] = _road_display(city, s["name"])
        else:
            nxt = next((t for t in steps[i + 1:] if t.get("name", UNNAMED) != UNNAMED), None)
            nxt_name = _road_display(city, nxt["name"])[0] if nxt else None
            prv = next((t for t in reversed(steps[:i]) if t.get("name", UNNAMED) != UNNAMED), None)
            if kind == "ramp" and nxt and prv and nxt["name"] == prv["name"]:
                s["road"] = f"interchange ramp, staying on {nxt_name}"
            elif kind == "ramp":
                s["road"] = f"ramp onto {nxt_name}" if nxt_name else "ramp"
            elif kind == "expressway" and s["ref"]:
                s["road"] = f"expressway {s['ref']}"
            elif kind in ("bridge", "tunnel"):
                s["road"] = f"unnamed {kind}"
            else:
                s["road"] = "unnamed road"
            s["name_source"] = None
        s["length_m"] = round(s["length_m"], 1)
        s["time_s"] = round(s["time_s"], 1)
    return steps


# ---------------------------------------------------------------------------
# planning
# ---------------------------------------------------------------------------
def plan(city_key: str, origin: Any, destination: Any, weight: str = "travel_time",
         method: str = "auto", alternatives: int = 0) -> dict[str, Any]:
    """Resolve both ends, route, and return the facts object."""
    weight = "length" if weight in ("length", "distance") else "travel_time"
    city = ms.get_city(city_key)

    # Resolve a clicked/explicit end first, so a street at the other end can face it.
    o_fixed = not isinstance(origin, str)
    d_fixed = not isinstance(destination, str)
    if o_fixed or not d_fixed:
        o = resolve(city_key, origin)
        d = resolve(city_key, destination, toward=(o.lat, o.lon))
        if not o_fixed and o.source == "street":
            o = resolve(city_key, origin, toward=(d.lat, d.lon))
    else:
        d = resolve(city_key, destination)
        o = resolve(city_key, origin, toward=(d.lat, d.lon))

    r = ms.route(city_key, o.node, d.node, weight=weight, method=method, alternatives=alternatives)
    steps = build_steps(city, r["path_nodes"], weight) if len(r["path_nodes"]) > 1 else []

    warnings = list(r.get("warnings", []))
    for end, label in ((o, "Start"), (d, "Destination")):
        if end.same_name_count > 1:
            warnings.append(f"{label}: {end.same_name_count} places are called '{end.label}'; "
                            "one of them was used (not necessarily the one you mean). Name a street or area to choose another.")
        if end.snap_m > WARN_SNAP_M:
            warnings.append(f"{label} is {end.snap_m:.0f} m from the nearest road point used for routing.")

    step_len = sum(s["length_m"] for s in steps)
    step_time = sum(s["time_s"] for s in steps)
    checks = {
        "steps_sum_to_distance": abs(step_len - r["distance_m"]) <= max(1.0, 0.001 * r["distance_m"]),
        "steps_sum_to_time": abs(step_time - r["travel_time_s"]) <= max(1.0, 0.001 * r["travel_time_s"]),
        "method_cost_matches_edges": not any("Self-check" in w or "self-check" in w for w in r.get("warnings", [])),
        "snaps_within_limit": o.snap_m <= MAX_SNAP_M and d.snap_m <= MAX_SNAP_M,
    }
    by_road: dict[str, float] = {}
    for s in steps:                       # a road can appear in several steps (e.g. split by a ramp)
        if s["name"] != UNNAMED:
            by_road[s["road"]] = by_road.get(s["road"], 0.0) + s["length_m"]
    main_roads = sorted(({"road": r, "length_m": round(v, 1)} for r, v in by_road.items()),
                        key=lambda r: r["length_m"], reverse=True)[:3]
    hours = r["travel_time_s"] / 3600.0
    facts = {
        "city": city_key,
        "city_label": city.meta.get("label", city_key),
        "weight": weight,
        "optimised_for": "shortest distance" if weight == "length" else "shortest free-flow travel time",
        "origin": asdict(o),
        "destination": asdict(d),
        "distance_m": r["distance_m"],
        "distance_km": round(r["distance_m"] / 1000.0, 2),
        "travel_time_s": r["travel_time_s"],
        "travel_time_min": round(r["travel_time_s"] / 60.0, 1),
        "average_speed_kph": round(r["distance_m"] / 1000.0 / hours, 1) if hours > 0 else None,
        "method_used": r["method_used"],
        "method_reason": r["method_reason"],
        "compute_ms": r["compute_ms"],
        "nodes_settled": r.get("nodes_settled"),
        "steps": steps,
        "main_roads": main_roads,
        "alternatives": [
            {"distance_m": a["distance_m"], "distance_km": round(a["distance_m"] / 1000.0, 2),
             "travel_time_s": a["travel_time_s"], "travel_time_min": round(a["travel_time_s"] / 60.0, 1)}
            for a in r.get("alternatives", [])
        ],
        "warnings": warnings,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "caveats": ["Travel times are free-flow estimates from speed limits and road types, not live traffic."],
        "geometry": r["geometry"],
        "path_nodes": r["path_nodes"],
    }
    return facts


# ---------------------------------------------------------------------------
# multi-stop trips (item 1.7)
# ---------------------------------------------------------------------------
MAX_TRIP_STOPS = 15            # stops including the start; Held-Karp is exact up to 13


def _trip_matrix(city: ms.CityData, nodes: list[int], weight: str) -> np.ndarray:
    from routes import ch
    index = city.get_ch_index(weight)
    n = len(nodes)
    m = np.zeros((n, n))
    for i, a in enumerate(nodes):
        for j, b in enumerate(nodes):
            if i != j:
                d = ch.query(index, a, b).distance
                if not math.isfinite(d):
                    raise PlannerError(f"No road route between stop {i + 1} and stop {j + 1}.")
                m[i, j] = d
    return m


def _order_stops(m: np.ndarray, mode: str, time_limit: float = 1.0) -> tuple[list[int], str, bool]:
    """Best visiting order starting at stop 0. mode: open (end anywhere), return (back to start),
    fixed_end (finish at the last stop given). Returns (order, solver, proven_optimal)."""
    from routes.tsp import solvers as S
    n = len(m)
    if n <= 2:
        return list(range(n)), "trivial", True
    mo = m.copy()
    if mode == "open":
        mo[:, 0] = 0.0                       # free return = the route may end anywhere
    elif mode == "fixed_end":
        big = 1e3 * (m.max() + 1.0) * n
        mo[:, 0] = big                       # only the last stop may "return"
        mo[n - 1, 0] = 0.0
    candidates = []
    if n <= 13:
        sol = S.solve_held_karp(mo, depot=0, time_limit_s=time_limit)
        candidates.append((sol, "held_karp", True))
    else:
        for fn, name in ((S.solve_ortools, "ortools"), (S.solve_or_opt, "or_opt"),
                         (S.solve_simulated_annealing, "simulated_annealing")):
            candidates.append((fn(mo, depot=0, seed=7, time_limit_s=time_limit), name, False))
    best_sol, name, exact = min(candidates, key=lambda c: S.route_cost(c[0].routes[0], mo))
    tour = best_sol.routes[0]
    order = tour[:-1] if mode != "return" else tour[:-1]
    assert order[0] == 0 and sorted(order) == list(range(n))
    if mode == "fixed_end":
        assert order[-1] == n - 1, "fixed end not respected"
    return order, name, exact


def plan_trip(city_key: str, stops: list[Any], weight: str = "travel_time", mode: str = "open",
              keep_order: bool = False) -> dict[str, Any]:
    """Plan a trip through several stops. stops[0] is the start; mode open | return | fixed_end
    (finish at the last stop given); keep_order=True drives the stops in the order given."""
    weight = "length" if weight in ("length", "distance") else "travel_time"
    if mode not in ("open", "return", "fixed_end"):
        raise PlannerError(f"Unknown trip mode '{mode}'.")
    if len(stops) < 2:
        raise PlannerError("A trip needs at least two stops.")
    if len(stops) > MAX_TRIP_STOPS:
        raise PlannerError(f"At most {MAX_TRIP_STOPS} stops per trip (got {len(stops)}).")
    city = ms.get_city(city_key)
    ends = [resolve(city_key, s) for s in stops]
    # streets: use the point nearest the middle of the other stops
    for i, (spec, e) in enumerate(zip(stops, ends)):
        if e.source == "street" and isinstance(spec, str):
            others = [x for j, x in enumerate(ends) if j != i]
            centre = (float(np.mean([o.lat for o in others])), float(np.mean([o.lon for o in others])))
            ends[i] = resolve_name(city_key, spec, toward=centre)
    warnings: list[str] = []
    seen: dict[int, int] = {}
    unique: list[int] = []
    for i, e in enumerate(ends):
        if e.node in seen:
            warnings.append(f"'{e.label}' is at the same road point as '{ends[seen[e.node]].label}'; visited once.")
            continue
        seen[e.node] = i
        unique.append(i)
        if e.same_name_count > 1:
            warnings.append(f"{e.same_name_count} places are called '{e.label}'; one of them was used "
                            "(not necessarily the one you mean). Name a street or area to choose another.")
        if e.snap_m > WARN_SNAP_M:
            warnings.append(f"'{e.label}' is {e.snap_m:.0f} m from the nearest road point used for routing.")
    nodes = [ends[i].node for i in unique]
    if mode == "fixed_end" and unique[-1] != len(ends) - 1:
        mode = "open"
        warnings.append("The last stop coincides with an earlier one, so the trip may end anywhere.")
    m = _trip_matrix(city, nodes, weight)
    given = list(range(len(nodes)))
    if keep_order:
        order, solver, exact = given, "as given", True
    else:
        order, solver, exact = _order_stops(m, mode)
    visit = order + ([0] if mode == "return" else [])

    def seq_cost(seq):
        return float(sum(m[a, b] for a, b in zip(seq[:-1], seq[1:])))

    given_seq = given + ([0] if mode == "return" else [])
    legs, total_d, total_t, geometry, path_nodes = [], 0.0, 0.0, [], []
    checks_ok = True
    for a, b in zip(visit[:-1], visit[1:]):
        r = ms.route(city_key, nodes[a], nodes[b], weight=weight, method="ch")
        steps = build_steps(city, r["path_nodes"], weight) if len(r["path_nodes"]) > 1 else []
        cost = r["distance_m"] if weight == "length" else r["travel_time_s"]
        checks_ok &= abs(cost - m[a, b]) <= max(0.02, 1e-6 * m[a, b])
        by_road: dict[str, float] = {}
        for s in steps:
            if s["name"] != UNNAMED:
                by_road[s["road"]] = by_road.get(s["road"], 0.0) + s["length_m"]
        main = sorted(({"road": k, "length_m": round(v, 1)} for k, v in by_road.items()),
                      key=lambda x: x["length_m"], reverse=True)[:2]
        legs.append({
            "from": ends[unique[a]].label, "to": ends[unique[b]].label,
            "distance_m": r["distance_m"], "distance_km": round(r["distance_m"] / 1000, 2),
            "travel_time_s": r["travel_time_s"], "travel_time_min": round(r["travel_time_s"] / 60, 1),
            "main_roads": main, "steps": steps,
        })
        total_d += r["distance_m"]
        total_t += r["travel_time_s"]
        geometry += r["geometry"] if not geometry else r["geometry"][1:]
        path_nodes += r["path_nodes"] if not path_nodes else r["path_nodes"][1:]
    planned_cost, given_cost = seq_cost(visit), seq_cost(given_seq)
    unit = "m" if weight == "length" else "s"
    facts = {
        "city": city_key,
        "city_label": city.meta.get("label", city_key),
        "trip": True,
        "weight": weight,
        "optimised_for": "shortest distance" if weight == "length" else "shortest free-flow travel time",
        "mode": mode,
        "keep_order": keep_order,
        "stops_given": [e.label for e in ends],
        "stops_in_order": [ends[unique[i]].label for i in visit],
        "stop_points": [{"label": e.label, "node": e.node, "lat": e.lat, "lon": e.lon} for e in ends],
        "origin": asdict(ends[0]),
        "destination": asdict(ends[unique[visit[-1]]]),
        "legs": legs,
        "distance_m": round(total_d, 2),
        "distance_km": round(total_d / 1000, 2),
        "travel_time_s": round(total_t, 2),
        "travel_time_min": round(total_t / 60, 1),
        "given_order_cost": round(given_cost, 2),
        "planned_cost": round(planned_cost, 2),
        "cost_unit": unit,
        "saving_vs_given_order_pct": round(100 * (given_cost - planned_cost) / given_cost, 1) if given_cost > 0 else 0.0,
        "solver": solver,
        "order_proven_optimal": exact,
        "method_used": "ch",
        "method_reason": "contraction hierarchies for the stop-to-stop matrix and every leg",
        "compute_ms": None,
        "steps": [s for leg in legs for s in leg["steps"]],
        "main_roads": [],
        "alternatives": [],
        "warnings": warnings,
        "checks": {
            "legs_match_matrix": bool(checks_ok),
            "planned_not_worse_than_given": planned_cost <= given_cost + 1e-6,
            "legs_sum_to_totals": abs(sum(l["distance_m"] for l in legs) - total_d) < 0.5,
        },
        "caveats": ["Travel times are free-flow estimates from speed limits and road types, not live traffic.",
                    "Time spent at each stop is not included."],
        "geometry": geometry,
        "path_nodes": path_nodes,
    }
    by_road: dict[str, float] = {}
    for s in facts["steps"]:
        if s["name"] != UNNAMED:
            by_road[s["road"]] = by_road.get(s["road"], 0.0) + s["length_m"]
    facts["main_roads"] = sorted(({"road": k, "length_m": round(v, 1)} for k, v in by_road.items()),
                                 key=lambda x: x["length_m"], reverse=True)[:3]
    facts["all_checks_passed"] = all(facts["checks"].values())
    return facts


def facts_for_llm(facts: dict[str, Any]) -> dict[str, Any]:
    """What the explanation step is allowed to see: no geometry or node lists; for trips, no
    per-step detail (legs keep their main roads), so the prompt stays small."""
    out = {k: v for k, v in facts.items() if k not in ("geometry", "path_nodes", "stop_points")}
    if facts.get("trip"):
        out.pop("steps", None)
        out["legs"] = [{k: v for k, v in leg.items() if k != "steps"} for leg in facts["legs"]]
    return out


def facts_for_check(facts: dict[str, Any]) -> dict[str, Any]:
    """What an explanation is checked against: everything except geometry and node lists."""
    return {k: v for k, v in facts.items() if k not in ("geometry", "path_nodes", "stop_points")}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Plan a route on a cached city map and print the facts.")
    p.add_argument("city")
    p.add_argument("origin", help='a name, or "lat,lon"')
    p.add_argument("destination", help='a name, or "lat,lon"')
    p.add_argument("--weight", choices=["travel_time", "length"], default="travel_time")
    p.add_argument("--method", default="auto")
    p.add_argument("--alternatives", type=int, default=0)
    p.add_argument("--json", action="store_true", help="print the full facts object")
    a = p.parse_args(argv)

    def spec(s: str) -> Any:
        parts = s.split(",")
        if len(parts) == 2:
            try:
                return {"lat": float(parts[0]), "lon": float(parts[1])}
            except ValueError:
                pass
        return s

    try:
        f = plan(a.city, spec(a.origin), spec(a.destination), a.weight, a.method, a.alternatives)
    except PlannerError as e:
        print(f"Cannot plan: {e}")
        for s in e.suggestions:
            print(f"  nearby: {s['name']} ({s['distance_m']} m)")
        return 1
    if a.json:
        print(json.dumps(facts_for_llm(f), ensure_ascii=False, indent=1))
        return 0
    print(f"{f['origin']['label']}  ->  {f['destination']['label']}   [{f['city_label']}]")
    print(f"{f['distance_km']} km, {f['travel_time_min']} min ({f['optimised_for']}); "
          f"{f['method_used']} in {f['compute_ms']} ms ({f['method_reason']})")
    for s in f["steps"]:
        print(f"  {s['length_m']:8.0f} m  {s['kind']:<10} {s['road']}")
    for w in f["warnings"]:
        print("  warning:", w)
    print("checks:", "all passed" if f["all_checks_passed"] else f["checks"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
