"""Add named places to cached road maps offline from OpenStreetMap extract files.

Usage:
    .venv/bin/python routes/places_offline.py
    .venv/bin/python routes/places_offline.py --only manhattan,pune_central,chongqing_core
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", category=UserWarning)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import geopandas as gpd
import networkx as nx
import osmnx as ox
from shapely.geometry import MultiPoint, Point

from routes.download_maps import CITIES, PLACE_TAGS, _kinds

HERE = Path(__file__).resolve().parent
MAPS_DIR = HERE / "maps"
EXTRACTS_DIR = MAPS_DIR / "extracts"


def check_osmium() -> str:
    """Ensure osmium CLI is on PATH."""
    path = shutil.which("osmium")
    if not path:
        raise RuntimeError(
            "osmium CLI not found on PATH. Please install osmium-tool (e.g. `brew install osmium-tool`)."
        )
    return path


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Haversine great-circle distance in metres between two (lat, lon) coordinates."""
    R = 6371008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def ensure_sugar_land_extract(
    extracts_dir: Path, us_pbf: Path | None = None
) -> Path | None:
    """Create Sugar Land extract from US regional extract if needed."""
    sl_extract = extracts_dir / "sugar_land.osm.pbf"
    if sl_extract.exists():
        return sl_extract

    if us_pbf is None:
        us_pbf = Path.home() / "Downloads" / "us-261124.osm.pbf"

    if not us_pbf.exists():
        print(f"Sugar Land: {us_pbf} not found. Skipping Sugar Land extract creation.")
        return None

    check_osmium()
    extracts_dir.mkdir(parents=True, exist_ok=True)
    print(f"Creating Sugar Land extract from {us_pbf} ...", flush=True)
    cmd = [
        "osmium",
        "extract",
        "-b",
        "-95.70,29.54,-95.58,29.67",
        str(us_pbf),
        "-o",
        str(sl_extract),
    ]
    subprocess.run(cmd, check=True)
    return sl_extract


def filter_places_osm(pbf_path: Path, output_xml_path: Path) -> None:
    """Filter OSM extract to OSM XML containing places of interest."""
    check_osmium()
    cmd = [
        "osmium",
        "tags-filter",
        str(pbf_path),
        "nwr/amenity",
        "nwr/shop",
        "nwr/tourism",
        "nwr/leisure",
        "nwr/historic",
        "nwr/railway=station",
        "-o",
        str(output_xml_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def process_places_from_xml(
    city_key: str,
    xml_path: Path,
    G: nx.MultiDiGraph,
    gazetteer_path: Path,
    meta_path: Path,
    extract_source_name: str,
    max_snap_dist_m: float = 150.0,
) -> dict[str, Any]:
    """Read places from OSM XML, snap to road graph, update gazetteer and metadata."""
    try:
        gdf = ox.features_from_xml(xml_path, tags=PLACE_TAGS)
    except Exception as exc:
        print(f"    (features_from_xml returned empty or failed: {exc})")
        gdf = None

    dropped_outside = 0
    road_distances: list[float] = []
    if gdf is None or len(gdf) == 0 or "name" not in gdf.columns:
        places_found = 0
        kept_places: list[dict[str, Any]] = []
        dropped_far = 0
        snap_distances: list[float] = []
    else:
        # Keep features with a non-empty name
        gdf = gdf[gdf["name"].notna() & (gdf["name"].astype(str).str.strip() != "")]
        places_found = len(gdf)

        # Representative points are always inside their polygon (centroids of
        # L-shaped or ring-shaped areas may not be).
        cents = gdf.geometry.representative_point() if len(gdf) else []
        xs = [c.x for c in cents]
        ys = [c.y for c in cents]

        if not xs:
            kept_places = []
            dropped_far = 0
            snap_distances = []
        else:
            # Work in metres: project the graph once, then measure each place's
            # distance to the nearest road segment (not just the nearest
            # junction, which overstates the distance on long blocks) and
            # whether it lies inside the mapped area at all.
            Gp = ox.project_graph(G)
            pts = gpd.GeoSeries([Point(x, y) for x, y in zip(xs, ys)], crs="EPSG:4326").to_crs(Gp.graph["crs"])
            px, py = pts.x.to_numpy(), pts.y.to_numpy()
            nodes, node_dists = ox.distance.nearest_nodes(Gp, px, py, return_dist=True)
            _, road_dists = ox.distance.nearest_edges(Gp, px, py, return_dist=True)
            area = MultiPoint([(d["x"], d["y"]) for _, d in Gp.nodes(data=True)]).convex_hull.buffer(max_snap_dist_m)
            inside = pts.within(area).to_numpy()
            kinds = list(_kinds(gdf))
            has_name_en = "name:en" in gdf.columns if city_key == "chongqing_core" else False
            names_en = gdf["name:en"].tolist() if has_name_en else [None] * len(gdf)
            names = gdf["name"].tolist()
            # The everyday name is often only in short_name (抗战胜利纪功碑暨人民解放纪念碑 -> 解放碑)
            short_names = gdf["short_name"].tolist() if "short_name" in gdf.columns else [None] * len(gdf)

            kept_places = []
            seen: set[tuple[str, int]] = set()
            snap_distances = []
            dropped_far = 0

            for i in range(len(gdf)):
                u = nodes[i]
                if not inside[i]:
                    dropped_outside += 1
                    continue
                if road_dists[i] > max_snap_dist_m:
                    dropped_far += 1
                    continue
                dist = float(node_dists[i])

                name_str = str(names[i])
                key = (name_str, int(u))
                if key in seen:
                    continue
                seen.add(key)

                snap_distances.append(dist)
                road_distances.append(float(road_dists[i]))
                place_dict: dict[str, Any] = {
                    "name": name_str,
                    "kind": kinds[i],
                    "node": int(u),
                    "lat": round(ys[i], 6),
                    "lon": round(xs[i], 6),
                }
                if names_en[i] is not None and isinstance(names_en[i], str) and names_en[i].strip():
                    place_dict["name_en"] = names_en[i].strip()
                kept_places.append(place_dict)
                short = short_names[i]
                if isinstance(short, str) and short.strip() and short.strip() != name_str:
                    kept_places.append({**{k: v for k, v in place_dict.items() if k != "name_en"},
                                        "name": short.strip(), "alias_of": name_str})

    median_snap = statistics.median(snap_distances) if snap_distances else 0.0
    median_road = statistics.median(road_distances) if road_distances else 0.0
    top_kinds = Counter(p["kind"] for p in kept_places).most_common(10)

    # 1. Back up gazetteer to .bak (only if no backup exists yet)
    bak_path = gazetteer_path.with_name(f"{city_key}.gazetteer.json.bak")
    if not bak_path.exists() and gazetteer_path.exists():
        shutil.copy2(gazetteer_path, bak_path)

    # 2. Write updated gazetteer back with places filled in, leaving streets/intersections untouched
    if gazetteer_path.exists():
        with open(gazetteer_path, "r", encoding="utf-8") as f:
            gaz = json.load(f)
    else:
        gaz = {"streets": {}, "intersections": {}, "places": []}
    gaz["places"] = kept_places
    with open(gazetteer_path, "w", encoding="utf-8") as f:
        json.dump(gaz, f, indent=1)

    # 3. Update meta.json
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        meta["places"] = sum(1 for p in kept_places if "alias_of" not in p)
        meta["places_source"] = f"extract {extract_source_name}"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)

    return {
        "city": city_key,
        "places_found": places_found,
        "places_kept": sum(1 for p in kept_places if "alias_of" not in p),
        "places_dropped_far": dropped_far,
        "places_outside_map": dropped_outside,
        "median_snap_m": median_snap,
        "median_road_m": median_road,
        "top_kinds": top_kinds,
        "extract": extract_source_name,
    }


def process_city(city_key: str, maps_dir: Path = MAPS_DIR, extracts_dir: Path = EXTRACTS_DIR) -> dict[str, Any] | None:
    """Process a single city from its extract file."""
    graphml_path = maps_dir / f"{city_key}.graphml"
    gazetteer_path = maps_dir / f"{city_key}.gazetteer.json"
    meta_path = maps_dir / f"{city_key}.meta.json"

    if not graphml_path.exists():
        print(f"Skipping {city_key}: {graphml_path.name} not found.")
        return None

    extract_path = extracts_dir / f"{city_key}.osm.pbf"
    if not extract_path.exists():
        if city_key == "sugar_land":
            p = ensure_sugar_land_extract(extracts_dir)
            if p is None:
                return None
            extract_path = p
        else:
            print(f"Skipping {city_key}: extract {extract_path.name} not found.")
            return None

    print(f"\nProcessing {city_key} (from {extract_path.name}) ...", flush=True)
    t0 = time.perf_counter()

    # Load road network graph
    G = ox.load_graphml(graphml_path)

    # Filter places via osmium into a temporary OSM XML file
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_osm = Path(tmp_dir) / f"{city_key}_places.osm"
        filter_places_osm(extract_path, tmp_osm)
        res = process_places_from_xml(
            city_key=city_key,
            xml_path=tmp_osm,
            G=G,
            gazetteer_path=gazetteer_path,
            meta_path=meta_path,
            extract_source_name=extract_path.name,
        )

    elapsed = time.perf_counter() - t0
    res["runtime_s"] = elapsed

    # Print summary
    print(f"  Places found:              {res['places_found']:,}")
    print(f"  Places kept:               {res['places_kept']:,}")
    print(f"  Outside the mapped area:   {res['places_outside_map']:,}")
    print(f"  Too far from any road:     {res['places_dropped_far']:,}")
    print(f"  Median distance to road:   {res['median_road_m']:.1f} m")
    print(f"  Median distance to node:   {res['median_snap_m']:.1f} m")
    print(f"  Runtime:                   {res['runtime_s']:.1f} s")
    print("  Top 10 kinds:")
    for kind, count in res["top_kinds"]:
        print(f"    {kind or '(unclassified)'}: {count:,}")

    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Add named places to cached road maps offline from OSM extracts.")
    parser.add_argument(
        "--only",
        type=str,
        default="",
        help="Comma-separated list of city keys (e.g. manhattan,pune_central,chongqing_core)",
    )
    args = parser.parse_args()

    check_osmium()

    if args.only:
        targets = [c.strip() for c in args.only.split(",") if c.strip()]
    else:
        # Default: all cities with an extract (or sugar_land if extract can be made)
        targets = list(CITIES.keys())

    print(f"Running offline places extraction for: {', '.join(targets)}")
    results = []
    for city in targets:
        r = process_city(city)
        if r is not None:
            results.append(r)

    print(f"\nFinished offline places extraction for {len(results)} cities.")


if __name__ == "__main__":
    main()
