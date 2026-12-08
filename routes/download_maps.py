"""Download and cache the city road maps for the road benchmark and route planner (run on the Mac).

    .venv/bin/python routes/download_maps.py                 # all cities
    .venv/bin/python routes/download_maps.py --only manhattan
    .venv/bin/python routes/download_maps.py --no-places     # skip named places (faster)
    .venv/bin/python routes/download_maps.py --places-only   # add named places to maps already cached
    .venv/bin/python routes/download_maps.py --overpass https://overpass.kumi.systems/api
    .venv/bin/python routes/download_maps.py --chunk-km2 5 --timeout 900   # very busy servers
    .venv/bin/python routes/download_maps.py --only manhattan --pbf ~/Downloads/manhattan.osm.pbf
                         # offline: build from an OpenStreetMap extract (Geofabrik), cut with osmium

For each city it writes, in routes/maps/:
  <city>.graphml        driving network (largest strongly connected part), with
                        length (m), speed_kph, travel_time (s), highway, name, toll, oneway
  <city>.gazetteer.json street names, intersections ("A & B") and named places -> nodes
  <city>.meta.json      size, bounding box, query, OSMnx version, date

Needs internet once (OpenStreetMap Overpass, or a downloaded extract with --pbf). After that everything
works offline. A server that runs out of time returns a partial map with only a log "remark"; this
script treats that as a failure and tries the next server, so a cached map is never silently incomplete.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import defaultdict
from pathlib import Path

import networkx as nx
import osmnx as ox

HERE = Path(__file__).resolve().parent
MAPS = HERE / "maps"

CITIES = {
    "sugar_land": {"label": "Sugar Land, Texas", "place": "Sugar Land, Texas, USA"},
    "manhattan": {"label": "Manhattan, New York", "place": "Manhattan, New York, USA"},
    # Pune is large: a 6 km radius around the city centre keeps the graph manageable.
    "pune_central": {"label": "Pune (central)", "point": (18.5204, 73.8567), "dist": 6000},
    # Chongqing's urban core (25 km around the centre) holds ~89% of the LaDe-D Chongqing deliveries.
    # Build it offline from an extract: --only chongqing_core --pbf <extract>.
    "chongqing_core": {"label": "Chongqing (urban core)", "point": (29.60, 106.50), "dist": 25000},
}
# Default speeds (km/h) for road classes with no posted limits in OSM. OSMnx uses the real
# 'maxspeed' values where they exist and the mean per road class elsewhere; these fill the gaps.
DEFAULT_SPEEDS = {
    "motorway": 100, "motorway_link": 60, "trunk": 80, "trunk_link": 50, "primary": 60,
    "primary_link": 45, "secondary": 50, "secondary_link": 40, "tertiary": 40, "tertiary_link": 35,
    "residential": 30, "unclassified": 30, "living_street": 15, "service": 15, "road": 30,
}
# Public Overpass servers, tried in order. The main one throttles or refuses heavy users at times.
OVERPASS_SERVERS = [
    "https://overpass-api.de/api",
    "https://maps.mail.ru/osm/tools/overpass/api",  # mirror that answered when the main server refused (2026)
    "https://overpass.kumi.systems/api",
    "https://overpass.private.coffee/api",
]
PLACE_TAGS = {"amenity": True, "shop": True, "tourism": True, "leisure": True, "historic": True, "railway": "station"}


class PartialResult(RuntimeError):
    """Overpass ran out of time and returned only part of the data (HTTP 200 with a 'remark')."""


_REMARKS: list[str] = []
_orig_log = ox.utils.log


def _log_watch(message, level=None, name=None, filename=None):
    # OSMnx reports server remarks only through its logger, which is off by default, so a
    # truncated download looks complete. Record them here and turn them into an error.
    if "remarked" in str(message) or "contains remark" in str(message):
        _REMARKS.append(str(message))
    if level is not None and level >= logging.WARNING:  # show warnings only, not routine progress
        return _orig_log(message, level=level, name=name, filename=filename)
    return None


ox.utils.log = _log_watch


def _check_remarks(label: str) -> None:
    if _REMARKS:
        msg = _REMARKS[-1]
        _REMARKS.clear()
        raise PartialResult(f"{label}: server returned a partial result ({msg[:160]})")


def _first(v):
    return v[0] if isinstance(v, list) and v else v


def _as_list(v):
    if v is None or (isinstance(v, float) and v != v):  # NaN
        return []
    return v if isinstance(v, list) else [v]


def prepare(G: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """Largest strongly connected part, speeds and travel times, tidy attributes."""
    G = ox.truncate.largest_component(G, strongly=True)
    G = ox.routing.add_edge_speeds(G, hwy_speeds=DEFAULT_SPEEDS, fallback=30)
    G = ox.routing.add_edge_travel_times(G)
    for _, _, d in G.edges(data=True):
        d["highway"] = _first(d.get("highway"))
        d.setdefault("toll", "no")
    return G


def build_gazetteer(G: nx.MultiDiGraph, places: list[dict]) -> dict:
    streets: dict[str, set] = defaultdict(set)
    node_streets: dict[int, set] = defaultdict(set)
    for u, v, d in G.edges(data=True):
        for name in _as_list(d.get("name")):
            if isinstance(name, str) and name.strip():
                streets[name].update((u, v))
                node_streets[u].add(name)
                node_streets[v].add(name)
    intersections: dict[str, int] = {}
    for node, names in node_streets.items():
        names = sorted(names)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                intersections.setdefault(f"{a} & {b}", node)
    return {
        "streets": {k: sorted(v)[:50] for k, v in sorted(streets.items())},  # sample of nodes per street
        "intersections": dict(sorted(intersections.items())),
        "places": places,
    }


def named_places(cfg: dict, G: nx.MultiDiGraph) -> list[dict]:
    try:
        if "place" in cfg:
            gdf = ox.features_from_place(cfg["place"], PLACE_TAGS)
        else:
            gdf = ox.features_from_point(cfg["point"], PLACE_TAGS, dist=cfg["dist"])
    except Exception as exc:  # network or empty result: places are optional
        if _is_network_error(exc):
            raise
        print(f"    (named places skipped: {exc})")
        return []
    if "name" not in gdf.columns:
        return []
    gdf = gdf[gdf["name"].notna()]
    cents = gdf.geometry.centroid if len(gdf) else []
    xs = [c.x for c in cents]
    ys = [c.y for c in cents]
    if not xs:
        return []
    nodes = ox.distance.nearest_nodes(G, xs, ys)
    out, seen = [], set()
    for name, x, y, node, kind in zip(gdf["name"], xs, ys, nodes, _kinds(gdf)):
        key = (name, int(node))
        if key in seen:
            continue
        seen.add(key)
        out.append({"name": str(name), "kind": kind, "node": int(node), "lat": round(y, 6), "lon": round(x, 6)})
    return out


def _is_network_error(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}"
    if isinstance(exc, PartialResult):
        return True  # try the next server rather than keep a truncated map
    return any(s in text for s in ("ConnectionError", "Connection refused", "Max retries", "Timeout",
                                   "timed out", "429", "504", "503", "Too Many Requests"))


def with_servers(fn, label: str, servers: list[str]):
    """Run fn() against each Overpass server in turn until one works."""
    last = None
    for url in servers:
        ox.settings.overpass_url = url
        _REMARKS.clear()
        try:
            out = fn()
            _check_remarks(label)
            return out
        except Exception as exc:
            if not _is_network_error(exc):
                raise
            last = exc
            print(f"    {label}: {url} unavailable ({type(exc).__name__}); trying the next server ...", flush=True)
            time.sleep(5)
    raise RuntimeError(f"{label}: all Overpass servers unavailable ({last})")


def _kinds(gdf):
    cols = [c for c in ("amenity", "shop", "tourism", "leisure", "historic", "railway") if c in gdf.columns]
    for _, row in gdf[cols].iterrows():
        kind = next((f"{c}={row[c]}" for c in cols if isinstance(row[c], str)), "")
        yield kind


def graph_from_extract(cfg: dict, pbf: Path) -> nx.MultiDiGraph:
    """Build the drive network from a local .osm.pbf extract (no Overpass). Needs `pip install osmium`.
    Cut big regional files down first, e.g.  osmium extract -b W,S,E,N region.osm.pbf -o city.osm.pbf"""
    G = ox.graph.graph_from_pbf(pbf, network_type="drive")
    if "point" in cfg:
        bbox = ox.utils_geo.bbox_from_point(cfg["point"], dist=cfg["dist"])
        try:
            G = ox.truncate.truncate_graph_bbox(G, bbox)
        except ValueError:
            raise RuntimeError(f"{pbf.name} does not cover {cfg['label']}") from None
    elif "place" in cfg:
        try:  # one Nominatim lookup for the city boundary; keep the whole extract if it fails
            poly = ox.geocode_to_gdf(cfg["place"]).geometry.iloc[0]
            G = ox.truncate.truncate_graph_polygon(G, poly, truncate_by_edge=True)
        except Exception as exc:
            print(f"    boundary lookup failed ({type(exc).__name__}); keeping the whole extract", flush=True)
    return G


def fetch_graph(cfg: dict) -> nx.MultiDiGraph:
    if "place" in cfg:
        return ox.graph_from_place(cfg["place"], network_type="drive")
    return ox.graph_from_point(cfg["point"], dist=cfg["dist"], network_type="drive")


def fetch_places(key: str, cfg: dict, G: nx.MultiDiGraph, servers: list[str]) -> list[dict]:
    try:
        return with_servers(lambda: named_places(cfg, G), f"[{key}] places", servers)
    except RuntimeError as exc:
        print(f"    {exc}; continuing without named places (add them later with --places-only)")
        return []


def download(key: str, cfg: dict, with_places: bool, servers: list[str], pbf: Path | None = None) -> None:
    print(f"[{key}] {'building' if pbf else 'downloading'} {cfg['label']} ...", flush=True)
    t0 = time.time()
    raw = graph_from_extract(cfg, pbf) if pbf else with_servers(lambda: fetch_graph(cfg), f"[{key}] road network", servers)
    G = prepare(raw)
    places = fetch_places(key, cfg, G, servers) if with_places else []
    gaz = build_gazetteer(G, places)
    MAPS.mkdir(parents=True, exist_ok=True)
    ox.save_graphml(G, MAPS / f"{key}.graphml")
    (MAPS / f"{key}.gazetteer.json").write_text(json.dumps(gaz, indent=1))
    ys = [d["y"] for _, d in G.nodes(data=True)]
    xs = [d["x"] for _, d in G.nodes(data=True)]
    meta = {
        "key": key, **{k: v for k, v in cfg.items()},
        "nodes": G.number_of_nodes(), "edges": G.number_of_edges(),
        "bbox": {"south": min(ys), "north": max(ys), "west": min(xs), "east": max(xs)},
        "max_speed_kph": max(d["speed_kph"] for _, _, d in G.edges(data=True)),
        "streets": len(gaz["streets"]), "intersections": len(gaz["intersections"]), "places": len(places),
        "source": f"extract {pbf.name}" if pbf else ox.settings.overpass_url,
        "osmnx": ox.__version__, "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (MAPS / f"{key}.meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[{key}] {meta['nodes']} nodes, {meta['edges']} edges, {meta['streets']} streets, "
          f"{meta['places']} places in {time.time() - t0:.0f}s", flush=True)


def add_places(key: str, cfg: dict, servers: list[str]) -> None:
    """Add named places to a map that is already cached (no road download)."""
    print(f"[{key}] adding named places ...", flush=True)
    G = ox.load_graphml(MAPS / f"{key}.graphml")
    places = fetch_places(key, cfg, G, servers)
    if not places:
        return
    gaz = build_gazetteer(G, places)
    (MAPS / f"{key}.gazetteer.json").write_text(json.dumps(gaz, indent=1))
    meta_path = MAPS / f"{key}.meta.json"
    meta = json.loads(meta_path.read_text())
    meta["places"] = len(places)
    meta_path.write_text(json.dumps(meta, indent=1))
    print(f"[{key}] {len(places)} places added", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", default="", help="comma-separated: " + ", ".join(CITIES))
    ap.add_argument("--no-places", action="store_true", help="skip named places (faster)")
    ap.add_argument("--force", action="store_true", help="re-download cities already cached")
    ap.add_argument("--places-only", action="store_true", help="add named places to maps already cached")
    ap.add_argument("--overpass", default="", help="use this Overpass server first")
    ap.add_argument("--timeout", type=int, default=600, help="seconds to wait for each server request")
    ap.add_argument("--chunk-km2", type=float, default=15,
                    help="split each city into pieces of at most this many km2 (smaller = quicker requests)")
    ap.add_argument("--pbf", default="", help="build ONE city (--only) from a local .osm.pbf extract instead of Overpass")
    args = ap.parse_args()
    keys = [k for k in args.only.split(",") if k] or list(CITIES)
    bad = [k for k in keys if k not in CITIES]
    if bad:
        raise SystemExit(f"Unknown city: {bad}")
    pbf = Path(args.pbf).expanduser() if args.pbf else None
    if pbf and (len(keys) != 1 or not pbf.exists()):
        raise SystemExit("--pbf needs an existing file and exactly one city in --only")
    servers = ([args.overpass] if args.overpass else []) + [u for u in OVERPASS_SERVERS if u != args.overpass]
    # Two budgets: the server's [timeout:N] and our wait. Ours must be longer, or we hang up on
    # queries the server would have finished. Keep {maxsize}: OSMnx fills it in.
    ox.settings.overpass_settings = f"[out:json][timeout:{args.timeout}]{{maxsize}}"
    ox.settings.requests_timeout = args.timeout + 120
    ox.settings.log_console = True  # show OSMnx warnings such as server remarks
    ox.settings.max_query_area_size = args.chunk_km2 * 1e6  # OSMnx splits larger areas into several requests
    ox.settings.use_cache = True  # finished queries are reused, so a re-run doesn't download them again
    ox.settings.cache_folder = str(MAPS / "_osmnx_cache")
    failed = []
    for key in keys:
        cached = (MAPS / f"{key}.graphml").exists()
        try:
            if args.places_only:
                if cached:
                    add_places(key, CITIES[key], servers)
                else:
                    print(f"[{key}] not downloaded yet; skipping")
            elif cached and not args.force:
                print(f"[{key}] already cached (use --force to re-download)")
            else:
                download(key, CITIES[key], with_places=not args.no_places, servers=servers, pbf=pbf)
        except RuntimeError as exc:
            print(f"[{key}] FAILED: {exc}")
            failed.append(key)
    if failed:
        print(f"\nNot downloaded: {', '.join(failed)}. Re-run the same command later; finished cities are skipped.")


if __name__ == "__main__":
    sys.exit(main())
