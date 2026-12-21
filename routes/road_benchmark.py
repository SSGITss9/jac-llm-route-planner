"""Road-network benchmark (plan step 3, milestone 2): shortest-path algorithms on a cached city map.

    .venv/bin/python routes/road_benchmark.py --city sugar_land
    .venv/bin/python routes/road_benchmark.py --city sugar_land --weight travel_time
    .venv/bin/python routes/road_benchmark.py --city manhattan --pairs 50 --repeats 7

For random origin-destination pairs (fixed seed) it runs:
  exact, all pairs:   Dijkstra, bidirectional Dijkstra, A* (great-circle heuristic), contraction
                      hierarchies (query only; preprocessing reported separately), and the NetworkX
                      versions of Dijkstra, bidirectional Dijkstra and A* as references
  approximate:        weighted A* (w=2, cost <= 2x optimal), beam search (width 50, may fail)
  slow, subset:       SMA* (memory-bounded), KSSP_LL_Heap (k=3), BMSSP prototype (all nodes)
and records median query time over repeats, nodes settled, route cost, gap to optimal.
Results: routes/results/road_<city>_<weight>.json. Uses one CPU core; memory is a few hundred MB at most.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import random
import signal
import statistics
import sys
import time
from pathlib import Path

import networkx as nx
import osmnx as ox

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import ch  # noqa: E402
import search  # noqa: E402
from nx_extensions import bmssp_shortest_paths, k_simple_shortest_paths_ll, sma_star_path_length  # noqa: E402


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout


def timed(fn, repeats: int):
    """One run for the result, then `repeats` timed runs with GC paused. Returns (result, median_ms, runs)."""
    result = fn()
    runs = []
    for _ in range(repeats):
        gc.collect()
        gc.disable()
        t0 = time.perf_counter()
        fn()
        runs.append((time.perf_counter() - t0) * 1000)
        gc.enable()
    return result, statistics.median(runs), runs


def with_limit(fn, seconds: int):
    """Run fn with a wall-clock limit (Unix signals); returns ('timeout', None) when exceeded."""
    if not hasattr(signal, "SIGALRM"):
        return "ok", fn()
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(seconds)
    try:
        return "ok", fn()
    except _Timeout:
        return "timeout", None
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def pick_pairs(nodes: list, coords: dict, n: int, rng: random.Random, min_m: float) -> list:
    pairs = []
    while len(pairs) < n:
        s, t = rng.sample(nodes, 2)
        d = search.haversine_m(*coords[s], *coords[t])
        if d >= min_m:
            pairs.append((s, t, round(d)))
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--city", default="sugar_land")
    ap.add_argument("--weight", default="length", choices=["length", "travel_time"])
    ap.add_argument("--pairs", type=int, default=30)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--slow-pairs", type=int, default=8, help="pairs for SMA*, KSSP and BMSSP")
    ap.add_argument("--slow-limit", type=int, default=60, help="seconds per slow-algorithm call")
    ap.add_argument("--sma-max-nodes", type=int, default=3000)
    ap.add_argument("--min-distance-m", type=float, default=500)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out-dir", default="", help="folder under routes/ for the result (default results/); "
                    "the fresh question set uses results/road_fresh")
    args = ap.parse_args()

    graph_path = HERE / "maps" / f"{args.city}.graphml"
    if not graph_path.exists():
        raise SystemExit(f"{graph_path} not found. Run routes/download_maps.py first.")
    print(f"Loading {args.city} ...", flush=True)
    G = ox.load_graphml(graph_path)
    adj = ch.min_edge_adjacency(G, args.weight)
    radj = search.reverse(adj)
    coords = {n: (d["y"], d["x"]) for n, d in G.nodes(data=True)}
    max_kph = max(float(d.get("speed_kph", 0) or 0) for _, _, d in G.edges(data=True))
    scale = 1.0 if args.weight == "length" else 3.6 / max_kph  # metres -> lower bound in seconds
    D = nx.DiGraph()
    for u, nbrs in adj.items():
        for v, w in nbrs.items():
            D.add_edge(u, v, weight=w)
    unit = "m" if args.weight == "length" else "s"
    print(f"  {D.number_of_nodes()} nodes, {D.number_of_edges()} directed edges; weight = {args.weight} ({unit})")

    print("Building contraction hierarchy ...", flush=True)
    index = ch.build(adj)
    print(f"  {index.preprocessing_s:.1f} s, {index.shortcuts} shortcuts")

    rng = random.Random(args.seed)
    pairs = pick_pairs(list(adj), coords, args.pairs, rng, args.min_distance_m)
    records = []
    for i, (s, t, crow) in enumerate(pairs, 1):
        h = search.make_heuristic(coords, t, scale)
        hn = lambda u, v, _h=h: _h(u)  # NetworkX heuristic signature
        fast = {
            "Dijkstra": lambda: search.dijkstra(adj, s, t),
            "Bidirectional Dijkstra": lambda: search.bidirectional_dijkstra(adj, radj, s, t),
            "A*": lambda: search.astar(adj, s, t, h),
            "Contraction hierarchies": lambda: (lambda r: (r.distance, r.route, r.settled))(ch.query(index, s, t)),
            "Weighted A* (w=2)": lambda: search.astar(adj, s, t, h, weight=2.0),
            "Beam search (width 50)": lambda: search.beam_search(adj, s, t, h, width=50),
            "NetworkX Dijkstra": lambda: (nx.dijkstra_path_length(D, s, t), None, None),
            "NetworkX bidirectional Dijkstra": lambda: (nx.bidirectional_dijkstra(D, s, t)[0], None, None),
            "NetworkX A*": lambda: (nx.astar_path_length(D, s, t, heuristic=hn), None, None),
        }
        ref = None
        for name, fn in fast.items():
            try:
                (cost, path, settled), ms, _ = timed(fn, args.repeats)
                status = "ok"
            except nx.NetworkXNoPath:
                cost, path, settled, ms, status = None, None, None, None, "no_route"
            if name == "Dijkstra":
                ref = cost
            records.append({"pair": i, "algorithm": name, "status": status, "ms": ms, "cost": cost,
                            "settled": settled, "path_nodes": len(path) if path else None, "crow_m": crow})
        if i <= args.slow_pairs:
            slow = {
                "SMA* (memory-bounded)": lambda: sma_star_path_length(
                    D, s, t, heuristic=hn, weight="weight", max_nodes=args.sma_max_nodes),
                "KSSP_LL_Heap (k=3)": lambda: k_simple_shortest_paths_ll(D, s, k=3, target=t, weight="weight")[0][0],
                "BMSSP (all nodes)": lambda: bmssp_shortest_paths(D, s, weight="weight").get(t),
            }
            for name, fn in slow.items():
                status, out = with_limit(lambda: timed(fn, min(3, args.repeats)), args.slow_limit)
                cost, ms = (out[0], out[1]) if out else (None, None)
                records.append({"pair": i, "algorithm": name, "status": status, "ms": ms, "cost": cost,
                                "settled": None, "path_nodes": None, "crow_m": crow})
        for r in records:
            if r["pair"] == i:
                ok = r["cost"] is not None and ref is not None
                r["gap_pct"] = round(100 * (r["cost"] - ref) / ref, 4) if ok and ref else (0.0 if ok else None)
                r["optimal"] = bool(ok and abs(r["cost"] - ref) <= 1e-6 * max(1.0, ref))
        print(f"  pair {i}/{len(pairs)} ({crow} m apart) done", flush=True)

    order = list(dict.fromkeys(r["algorithm"] for r in records))
    summary = []
    for name in order:
        rs = [r for r in records if r["algorithm"] == name]
        ok = [r for r in rs if r["status"] == "ok"]
        ms = sorted(r["ms"] for r in ok)
        st = [r["settled"] for r in ok if r["settled"] is not None]
        gaps = [r["gap_pct"] for r in ok if r["gap_pct"] is not None]
        summary.append({
            "algorithm": name, "pairs": len(rs), "completed": len(ok),
            "median_ms": round(statistics.median(ms), 3) if ms else None,
            "p90_ms": round(ms[min(len(ms) - 1, int(0.9 * (len(ms) - 1) + 0.5))], 3) if ms else None,
            "median_settled": statistics.median(st) if st else None,
            "optimal_pct": round(100 * sum(r["optimal"] for r in ok) / len(ok), 1) if ok else None,
            "mean_gap_pct": round(statistics.mean(gaps), 3) if gaps else None,
            "max_gap_pct": round(max(gaps), 3) if gaps else None,
        })

    meta_file = HERE / "maps" / f"{args.city}.meta.json"
    out = {
        "city": args.city, "weight": args.weight, "unit": unit,
        "map": json.loads(meta_file.read_text()) if meta_file.exists() else {},
        "graph": {"nodes": D.number_of_nodes(), "directed_edges": D.number_of_edges(), "max_speed_kph": max_kph},
        "contraction_hierarchy": {"preprocessing_s": round(index.preprocessing_s, 3), "shortcuts": index.shortcuts},
        "method": {"pairs": args.pairs, "repeats": args.repeats, "slow_pairs": args.slow_pairs,
                   "slow_limit_s": args.slow_limit, "seed": args.seed, "min_distance_m": args.min_distance_m,
                   "time_stat": "median over pairs of the per-pair median of repeats",
                   "reference": "Dijkstra (exact)"},
        "environment": {"python": platform.python_version(), "networkx": nx.__version__, "osmnx": ox.__version__,
                        "platform": platform.platform(), "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
        "summary": summary,
        "records": records,
    }
    res_dir = HERE / (args.out_dir or "results")
    res_dir.mkdir(parents=True, exist_ok=True)
    out_path = res_dir / f"road_{args.city}_{args.weight}.json"
    out_path.write_text(json.dumps(out, indent=1))

    print(f"\n{args.city}, weight={args.weight}: CH preprocessing {index.preprocessing_s:.1f} s, {index.shortcuts} shortcuts")
    print(f"{'Algorithm':<32}{'done':>9}{'median ms':>11}{'p90 ms':>10}{'settled':>9}{'optimal':>9}{'mean gap':>10}")
    for s_ in summary:
        f = lambda v, fmt: "-" if v is None else format(v, fmt)
        print(f"{s_['algorithm']:<32}{s_['completed']:>4}/{s_['pairs']:<4}{f(s_['median_ms'], '.3f'):>11}"
              f"{f(s_['p90_ms'], '.3f'):>10}{f(s_['median_settled'], '.0f'):>9}"
              f"{f(s_['optimal_pct'], '.0f') + '%' if s_['optimal_pct'] is not None else '-':>9}"
              f"{f(s_['mean_gap_pct'], '.2f') + '%' if s_['mean_gap_pct'] is not None else '-':>10}")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
