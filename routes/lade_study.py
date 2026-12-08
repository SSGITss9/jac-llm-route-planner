"""LaDe delivery study (PLAN item 1.1): how much shorter than the couriers' actual order
is the best order we can find, measured on real Chongqing roads?

Data: LaDe-D Chongqing (Wu et al., KDD 2024; CC BY-NC 4.0). Research use only, with
credit; results are published only as aggregates (no maps or lists of delivery points).

Method
1. Coordinates in the file are GCJ-02 (China's offset system); convert them to WGS-84
   before snapping to the OpenStreetMap road graph. Two independent checks support this
   (see PLAN.md 1.1): alignment with roads, and alignment with building footprints.
2. Units of comparison (--unit):
   - trip (default, the fair comparison): a run of deliveries by one courier with no gap
     longer than --max-gap-min minutes between consecutive deliveries. Couriers' days
     have long breaks (median longest gap is over 2 hours: returns to the station,
     pick-ups, which are not in this file), so a whole day is not one route.
   - day: all deliveries of one courier on one date, as one route (an upper bound on
     the possible saving, since it ignores breaks, pick-ups and time windows).
   Keep a unit only if every delivery of that courier-day is inside the mapped area,
   every stop snaps to a road node within --max-snap-m, it has --min-stops to
   --max-stops distinct stops, and most deliveries were confirmed near the stop
   (delivery GPS within --confirm-m of the stop for at least --confirm-share of them;
   otherwise the recorded times may not reflect the visiting order).
3. Actual route: the stop sequence in delivery-time order (consecutive deliveries at the
   same road node merged; a node visited again later counts again, because the courier
   really drove there twice).
4. Best route: start fixed at the courier's first actual stop, end anywhere (open path),
   every distinct stop once. Solved as an asymmetric tour with zero cost back to the
   start. Held-Karp (exact) when there are at most 13 stops; otherwise the best of the
   heuristics (OR-Tools guided local search, or-opt, simulated annealing, ...).
5. Costs from contraction-hierarchy queries on the drive network, for both distance
   (metres) and free-flow travel time (seconds).

Run (from sp_sandbox):
    .venv/bin/python routes/lade_study.py                       # trips (fair comparison)
    .venv/bin/python routes/lade_study.py --unit day --min-stops 10 --out-prefix lade_study_day
Outputs:
    routes/results/lade_study_summary.json   aggregate tables (publishable)
    routes/results/lade_study_days.csv       one row per courier-day (local only)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import osmnx as ox  # noqa: E402

from routes import ch  # noqa: E402
from routes.tsp import solvers as S  # noqa: E402

DATA = HERE / "tsp" / "data" / "lade" / "delivery_cq-00000-of-00001-465887add76aeabc.parquet"
MAPS = HERE / "maps"
RESULTS = HERE / "results"

# ---------------------------------------------------------------------------
# GCJ-02 <-> WGS-84 (the standard published transform; inverse by iteration)
# ---------------------------------------------------------------------------
_A = 6378245.0
_EE = 0.00669342162296594323


def _tlat(x, y):
    r = -100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * np.sqrt(np.abs(x))
    r += (20.0 * np.sin(6.0 * x * np.pi) + 20.0 * np.sin(2.0 * x * np.pi)) * 2.0 / 3.0
    r += (20.0 * np.sin(y * np.pi) + 40.0 * np.sin(y / 3.0 * np.pi)) * 2.0 / 3.0
    r += (160.0 * np.sin(y / 12.0 * np.pi) + 320 * np.sin(y * np.pi / 30.0)) * 2.0 / 3.0
    return r


def _tlng(x, y):
    r = 300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y + 0.1 * np.sqrt(np.abs(x))
    r += (20.0 * np.sin(6.0 * x * np.pi) + 20.0 * np.sin(2.0 * x * np.pi)) * 2.0 / 3.0
    r += (20.0 * np.sin(x * np.pi) + 40.0 * np.sin(x / 3.0 * np.pi)) * 2.0 / 3.0
    r += (150.0 * np.sin(x / 12.0 * np.pi) + 300.0 * np.sin(x / 30.0 * np.pi)) * 2.0 / 3.0
    return r


def wgs_to_gcj(lng, lat):
    lng = np.asarray(lng, float)
    lat = np.asarray(lat, float)
    dlat = _tlat(lng - 105.0, lat - 35.0)
    dlng = _tlng(lng - 105.0, lat - 35.0)
    rad = lat / 180.0 * np.pi
    magic = 1 - _EE * np.sin(rad) ** 2
    sq = np.sqrt(magic)
    dlat = (dlat * 180.0) / ((_A * (1 - _EE)) / (magic * sq) * np.pi)
    dlng = (dlng * 180.0) / (_A / sq * np.cos(rad) * np.pi)
    return lng + dlng, lat + dlat


def gcj_to_wgs(lng, lat, iters: int = 4):
    lng = np.asarray(lng, float)
    lat = np.asarray(lat, float)
    wl, wt = lng.copy(), lat.copy()
    for _ in range(iters):
        gl, gt = wgs_to_gcj(wl, wt)
        wl -= gl - lng
        wt -= gt - lat
    return wl, wt


def haversine_m(lng1, lat1, lng2, lat2):
    lng1, lat1, lng2, lat2 = map(np.radians, (lng1, lat1, lng2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 2 * 6371008.8 * np.arcsin(np.sqrt(a))


# ---------------------------------------------------------------------------
# Courier-day selection
# ---------------------------------------------------------------------------
def load_days(args, bbox) -> tuple[pd.DataFrame, dict]:
    cols = ["order_id", "courier_id", "lng", "lat", "delivery_time", "delivery_gps_lng", "delivery_gps_lat"]
    df = pd.read_parquet(DATA, columns=cols)
    counts = {"deliveries": len(df)}
    df["day"] = df["delivery_time"].str[:5]
    df["wlng"], df["wlat"] = gcj_to_wgs(df["lng"].to_numpy(), df["lat"].to_numpy())
    # delivery GPS is in the same (GCJ-02) system, so compare it with the raw stop position
    df["confirm_m"] = haversine_m(df["lng"], df["lat"], df["delivery_gps_lng"], df["delivery_gps_lat"])
    df["inside"] = (
        df["wlng"].between(bbox["west"], bbox["east"]) & df["wlat"].between(bbox["south"], bbox["north"])
    )
    df["loc"] = df["wlng"].round(5).astype(str) + "," + df["wlat"].round(5).astype(str)
    g = df.groupby(["courier_id", "day"])
    agg = g.agg(n=("order_id", "size"), inside=("inside", "all"), uniq=("loc", "nunique"))
    agg["confirmed"] = g["confirm_m"].apply(lambda s: float((s <= args.confirm_m).mean()))
    counts["courier_days"] = len(agg)
    cand = agg[agg["inside"]]
    counts["all_inside_map"] = len(cand)
    if args.unit == "day":
        cand = cand[cand["uniq"].between(args.min_stops, args.max_stops + 5)]  # final count after snapping
    else:
        cand = cand[cand["uniq"] >= args.min_stops]
    counts["stop_count_prefilter"] = len(cand)
    cand = cand[cand["confirmed"] >= args.confirm_share]
    counts["confirmed_near_stop"] = len(cand)
    keys = cand.sample(n=min(len(cand), args.routes * 4), random_state=args.seed).index
    sel = df.set_index(["courier_id", "day"]).loc[keys].reset_index()
    return sel, counts


# ---------------------------------------------------------------------------
# Matrices and solving
# ---------------------------------------------------------------------------
def units(sel: pd.DataFrame, args):
    """Yield (courier-day key, unit number, deliveries in time order)."""
    for key, d in sel.groupby(["courier_id", "day"], sort=False):
        d = d.sort_values(["delivery_time", "order_id"])
        if args.unit == "day":
            yield key, 0, d
            continue
        t = pd.to_datetime("2022-" + d["delivery_time"], format="%Y-%m-%d %H:%M:%S")
        trip = (t.diff().dt.total_seconds().fillna(0) > args.max_gap_min * 60).cumsum()
        for k, part in d.groupby(trip.to_numpy(), sort=True):
            yield key, int(k), part


def matrix(index, nodes) -> np.ndarray:
    n = len(nodes)
    m = np.zeros((n, n))
    for i, a in enumerate(nodes):
        for j, b in enumerate(nodes):
            if i != j:
                m[i, j] = ch.query(index, a, b).distance
    return m


def seq_cost(m: np.ndarray, seq: list[int]) -> float:
    return float(sum(m[a, b] for a, b in zip(seq[:-1], seq[1:])))


SOLVERS = {
    "held_karp": S.solve_held_karp,
    "nearest_neighbour": S.solve_nearest_neighbour,
    "two_opt": S.solve_two_opt,
    "or_opt": S.solve_or_opt,
    "simulated_annealing": S.solve_simulated_annealing,
    "genetic": S.solve_genetic,
    "ant_colony": S.solve_ant_colony,
    "ortools": S.solve_ortools,
}


def open_path_solutions(m: np.ndarray, time_limit: float, seed: int) -> dict:
    """Open path from stop 0 through all stops: tour with zero cost back to stop 0."""
    mo = m.copy()
    mo[:, 0] = 0.0
    out = {}
    n = len(m)
    for name, fn in SOLVERS.items():
        if name == "held_karp" and n > 13:
            continue
        t0 = time.perf_counter()
        sol = fn(mo, depot=0, seed=seed, time_limit_s=time_limit)
        route = sol.routes[0]
        assert route[0] == 0 and route[-1] == 0 and sorted(route[:-1]) == list(range(n)), name
        path = route[:-1]
        out[name] = {"cost": seq_cost(m, path), "s": time.perf_counter() - t0}
    return out


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else None


def summarise(vals) -> dict:
    a = np.asarray(vals, float)
    return {
        "n": int(len(a)),
        "mean": float(a.mean()) if len(a) else None,
        "p10": pct(a, 10), "p25": pct(a, 25), "median": pct(a, 50), "p75": pct(a, 75), "p90": pct(a, 90),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--unit", choices=["trip", "day"], default="trip")
    p.add_argument("--max-gap-min", type=float, default=30.0, help="trip mode: longest break inside a trip")
    p.add_argument("--routes", type=int, default=300, help="routes (trips or courier-days) to study")
    p.add_argument("--min-stops", type=int, default=6)
    p.add_argument("--max-stops", type=int, default=25)
    p.add_argument("--max-snap-m", type=float, default=250.0)
    p.add_argument("--confirm-m", type=float, default=200.0)
    p.add_argument("--confirm-share", type=float, default=0.8)
    p.add_argument("--time-limit", type=float, default=1.0, help="seconds per heuristic solver")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--graph", default=str(MAPS / "chongqing_core.graphml"))
    p.add_argument("--out-prefix", default="lade_study")
    args = p.parse_args()

    t_start = time.perf_counter()
    meta = json.loads((MAPS / "chongqing_core.meta.json").read_text())
    print("Loading LaDe-D Chongqing and selecting courier-days ...", flush=True)
    sel, counts = load_days(args, meta["bbox"])

    print("Loading the Chongqing road graph ...", flush=True)
    G = ox.load_graphml(args.graph)
    print("Snapping stops to road nodes ...", flush=True)
    nodes, dist = ox.distance.nearest_nodes(G, sel["wlng"].to_numpy(), sel["wlat"].to_numpy(), return_dist=True)
    sel["node"] = nodes
    sel["snap_m"] = dist

    print("Building contraction hierarchies (distance, travel time) ...", flush=True)
    idx = {}
    for w in ("length", "travel_time"):
        t0 = time.perf_counter()
        cache = MAPS / f"{Path(args.graph).stem}.ch_{w}.pkl"   # local cache, rebuilt if the graph is newer
        if cache.exists() and cache.stat().st_mtime > Path(args.graph).stat().st_mtime:
            with open(cache, "rb") as f:
                idx[w] = pickle.load(f)
            how = "loaded from cache"
        else:
            idx[w] = ch.build(ch.min_edge_adjacency(G, w))
            with open(cache, "wb") as f:
                pickle.dump(idx[w], f, protocol=pickle.HIGHEST_PROTOCOL)
            how = "built"
        print(f"  {w}: {how} in {time.perf_counter() - t0:.1f} s, {idx[w].shortcuts:,} shortcuts", flush=True)

    rows = []
    skipped = {"snap_too_far": 0, "stop_count_after_merge": 0}
    for key, trip_no, d in units(sel, args):
        if len(rows) >= args.routes:
            break
        if (d["snap_m"] > args.max_snap_m).any():
            skipped["snap_too_far"] += 1
            continue
        visit = [int(x) for x in d["node"]]
        actual = [visit[0]] + [b for a, b in zip(visit[:-1], visit[1:]) if b != a]  # merge repeats in a row
        stops = list(dict.fromkeys(actual))                                         # distinct, first-visit order
        if not (args.min_stops <= len(stops) <= args.max_stops):
            skipped["stop_count_after_merge"] += 1
            continue
        pos = {n: i for i, n in enumerate(stops)}
        t = pd.to_datetime("2022-" + d["delivery_time"], format="%Y-%m-%d %H:%M:%S")
        rec = {
            "route": len(rows) + 1,
            "unit": args.unit,
            "minutes": round((t.max() - t.min()).total_seconds() / 60, 1),
            "deliveries": len(d),
            "stops": len(stops),
            "revisits": len(actual) - len(stops),
            "median_snap_m": round(float(d["snap_m"].median()), 1),
        }
        for w, key in (("length", "dist"), ("travel_time", "time")):
            m = matrix(idx[w], stops)
            act = seq_cost(m, [pos[n] for n in actual])
            sols = open_path_solutions(m, args.time_limit, args.seed)
            best_name = min(sols, key=lambda k: sols[k]["cost"])
            best = sols[best_name]["cost"]
            rec[f"{key}_actual"] = round(act, 2)
            rec[f"{key}_best"] = round(best, 2)
            rec[f"{key}_best_by"] = best_name
            rec[f"{key}_exact"] = "held_karp" in sols
            rec[f"{key}_saving_pct"] = round(100.0 * (act - best) / act, 3) if act > 0 else 0.0
            for name, s in sols.items():
                rec[f"{key}_{name}_gap_pct"] = round(100.0 * (s["cost"] - best) / best, 3) if best > 0 else 0.0
                rec[f"{key}_{name}_s"] = round(s["s"], 3)
        rows.append(rec)
        if len(rows) % 10 == 0:
            print(f"  {len(rows)} {args.unit}s done ({time.perf_counter() - t_start:.0f} s)", flush=True)

    RESULTS.mkdir(parents=True, exist_ok=True)
    days_csv = RESULTS / f"{args.out_prefix}_days.csv"
    if rows:
        with open(days_csv, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}, key=lambda k: (k != "route", k)))
            wr.writeheader()
            wr.writerows(rows)

    df = pd.DataFrame(rows)
    summary = {
        "study": "LaDe-D Chongqing: couriers' actual delivery order vs best order found, on OpenStreetMap roads",
        "data_credit": "LaDe (Wu et al., KDD 2024), CC BY-NC 4.0; roads (c) OpenStreetMap contributors",
        "parameters": vars(args),
        "selection": {**counts, **skipped, "studied": len(df)},
        "runtime_s": round(time.perf_counter() - t_start, 1),
    }
    if len(df):
        summary["stops"] = summarise(df["stops"])
        summary["minutes"] = summarise(df["minutes"])
        summary["median_snap_m"] = summarise(df["median_snap_m"])
        summary["revisit_days_share"] = float((df["revisits"] > 0).mean())
        for key, label in (("dist", "distance_m"), ("time", "travel_time_s")):
            summary[label] = {
                "actual": summarise(df[f"{key}_actual"]),
                "best": summarise(df[f"{key}_best"]),
                "saving_pct": summarise(df[f"{key}_saving_pct"]),
                "share_days_saving_over_10pct": float((df[f"{key}_saving_pct"] > 10).mean()),
                "share_days_courier_within_1pct": float((df[f"{key}_saving_pct"] <= 1).mean()),
                "exact_share": float(df[f"{key}_exact"].mean()),
                "best_found_by": df[f"{key}_best_by"].value_counts().to_dict(),
                "solver_gap_pct": {
                    name: {**summarise(df[f"{key}_{name}_gap_pct"].dropna()),
                           "share_matching_best": float((df[f"{key}_{name}_gap_pct"].dropna() <= 1e-6).mean()),
                           "median_s": float(df[f"{key}_{name}_s"].dropna().median())}
                    for name in SOLVERS if f"{key}_{name}_gap_pct" in df
                },
            }
    out = RESULTS / f"{args.out_prefix}_summary.json"
    out.write_text(json.dumps(summary, indent=1))

    print(f"\nStudied {len(df)} {args.unit}s in {summary['runtime_s']} s")
    print("Selection:", json.dumps(summary["selection"]))
    if len(df):
        for label in ("distance_m", "travel_time_s"):
            s = summary[label]["saving_pct"]
            print(f"{label}: saving vs courier order  median {s['median']:.1f}%  "
                  f"p25 {s['p25']:.1f}%  p75 {s['p75']:.1f}%  p90 {s['p90']:.1f}%  "
                  f"(>10% on {100 * summary[label]['share_days_saving_over_10pct']:.0f}% of {args.unit}s)")
        print("Per-solver median gap to best (distance):",
              {k: round(v["median"], 2) for k, v in summary["distance_m"]["solver_gap_pct"].items()})
    print(f"Wrote {out.relative_to(ROOT)} and {days_csv.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
