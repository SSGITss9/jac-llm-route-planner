"""Shortest-Path Benchmark Suite across Grid, Erdős–Rényi, and Scale-Free topologies.

Measures wall-clock runtime (ms) and peak traced memory (KB) for:
- Dijkstra (NetworkX)
- A* (NetworkX)
- SMA* (nx_extensions.sma_star)
- KSSP_LL_Heap (nx_extensions.kssp_ll_heap, k=3)
- BMSSP prototype (nx_extensions.bmssp)

Method (plan step 0.2):
- Timing pass: 1 untimed warm-up, then `repeats` timed runs with tracemalloc OFF and the
  garbage collector paused during each run (as `timeit` does). `time_ms` is the MEDIAN, so
  existing readers (advisor.jac, the Workbench) keep working; IQR, min and raw runs are stored too.
- Memory pass: a separate single run with tracemalloc ON (tracemalloc slows code down, so it
  never overlaps the timing pass). Peak memory is deterministic for a fixed input.
- Graphs are built once per (topology, n) from `seed`, so every algorithm sees the same graph.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import random
import statistics
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable

import networkx as nx

from nx_extensions import (
    bmssp_shortest_paths,
    k_simple_shortest_paths_ll,
    sma_star_path_length,
)


DEFAULT_REPEATS = 7
DEFAULT_SEED = 42


def _time_runs(fn: Callable[[], Any], repeats: int) -> list[float]:
    """Timing pass: one warm-up, then `repeats` timed runs (ms), GC paused, no tracemalloc."""
    fn()  # warm-up: caches, lazy imports, first-call allocation
    runs: list[float] = []
    gc_was_enabled = gc.isenabled()
    try:
        for _ in range(repeats):
            gc.collect()
            gc.disable()
            t0 = time.perf_counter()
            fn()
            runs.append((time.perf_counter() - t0) * 1000.0)
            if gc_was_enabled:
                gc.enable()
    finally:
        if gc_was_enabled:
            gc.enable()
    return runs


def _memory_run(fn: Callable[[], Any]) -> tuple[float, Any]:
    """Memory pass: one run under tracemalloc. Returns (peak_kb, result)."""
    gc.collect()
    tracemalloc.start()
    try:
        result = fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return round(peak_bytes / 1024.0, 2), result


def _summarize(runs: list[float]) -> dict[str, Any]:
    ordered = sorted(runs)
    if len(ordered) >= 4:
        q1, _, q3 = statistics.quantiles(ordered, n=4, method="inclusive")
    else:
        q1, q3 = ordered[0], ordered[-1]
    return {
        "time_ms": round(statistics.median(ordered), 3),
        "time_iqr_ms": round(q3 - q1, 3),
        "time_q1_ms": round(q1, 3),
        "time_q3_ms": round(q3, 3),
        "time_min_ms": round(ordered[0], 3),
        "time_runs_ms": [round(x, 3) for x in runs],
    }


def _measure(fn: Callable[[], Any], repeats: int) -> tuple[dict[str, Any], float, Any]:
    """Return (timing summary, peak_kb, result) using separate timing and memory passes."""
    timing = _summarize(_time_runs(fn, repeats))
    peak_kb, result = _memory_run(fn)
    return timing, peak_kb, result


def build_grid(n_target: int, seed: int = 42) -> tuple[nx.DiGraph, Any, Any, Callable[[Any, Any], float]]:
    side = max(4, int(round(math.sqrt(n_target))))
    rng = random.Random(seed)
    G = nx.grid_2d_graph(side, side).to_directed()
    for u, v in G.edges():
        G[u][v]["weight"] = round(rng.uniform(1.0, 5.0), 3)
    src, dst = (0, 0), (side - 1, side - 1)
    heuristic = lambda u, v: float(abs(u[0] - v[0]) + abs(u[1] - v[1]))
    return G, src, dst, heuristic


def build_erdos_renyi(n: int, seed: int = 42) -> tuple[nx.DiGraph, Any, Any, Callable[[Any, Any], float]]:
    rng = random.Random(seed)
    p = min(0.25, max(0.04, 6.0 / max(1, n)))
    G = nx.gnp_random_graph(n, p, seed=seed, directed=True)
    # Ensure a path exists from 0 to n-1 by adding a light backbone if needed.
    if not nx.has_path(G, 0, n - 1):
        for i in range(n - 1):
            G.add_edge(i, i + 1)
    for u, v in G.edges():
        G[u][v]["weight"] = round(rng.uniform(1.0, 10.0), 3)
    return G, 0, n - 1, (lambda u, v: 0.0)


def build_scale_free(n: int, seed: int = 42) -> tuple[nx.Graph, Any, Any, Callable[[Any, Any], float]]:
    rng = random.Random(seed)
    G = nx.barabasi_albert_graph(n, 3, seed=seed)
    for u, v in G.edges():
        G[u][v]["weight"] = round(rng.uniform(1.0, 10.0), 3)
    return G, 0, n - 1, (lambda u, v: 0.0)


def run_benchmarks(
    sizes: list[int] | None = None,
    output_path: str | Path | None = None,
    repeats: int = DEFAULT_REPEATS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    if sizes is None:
        sizes = [100, 300, 600]
    repeats = max(1, int(repeats))

    topologies = {
        "Grid": build_grid,
        "Erdos-Renyi": build_erdos_renyi,
        "Scale-Free": build_scale_free,
    }

    records: list[dict[str, Any]] = []

    for topo_name, builder in topologies.items():
        for n in sizes:
            G, src, dst, heuristic = builder(n, seed=seed)
            actual_n = G.number_of_nodes()
            actual_m = G.number_of_edges()

            # 1. Dijkstra (all-nodes SSSP)
            d_t, d_kb, d_res = _measure(
                lambda: nx.single_source_dijkstra_path_length(G, src, weight="weight"), repeats
            )
            opt_cost = d_res[dst]

            # 2. A* (point-to-point)
            a_t, a_kb, a_cost = _measure(
                lambda: nx.astar_path_length(G, src, dst, heuristic=heuristic, weight="weight"), repeats
            )

            # 3. SMA* (point-to-point, bounded memory)
            s_t, s_kb, s_cost = _measure(
                lambda: sma_star_path_length(G, src, dst, heuristic=heuristic, weight="weight", max_nodes=300),
                repeats,
            )

            # 4. KSSP_LL_Heap (k=3 simple shortest paths to dst)
            k_t, k_kb, k_res = _measure(
                lambda: k_simple_shortest_paths_ll(G, src, k=3, target=dst, weight="weight"), repeats
            )

            # 5. BMSSP prototype (all-nodes SSSP)
            b_t, b_kb, b_res = _measure(lambda: bmssp_shortest_paths(G, src, weight="weight"), repeats)

            algo_entries = [
                ("Dijkstra (SSSP)", d_t, d_kb, abs(d_res[dst] - opt_cost) < 1e-6),
                ("A* (s-t)", a_t, a_kb, abs(a_cost - opt_cost) < 1e-6),
                ("SMA* (s-t, M=300)", s_t, s_kb, abs(s_cost - opt_cost) < 1e-6),
                ("KSSP_LL_Heap (k=3)", k_t, k_kb, len(k_res) >= 1 and abs(k_res[0][0] - opt_cost) < 1e-6),
                ("BMSSP (SSSP proto)", b_t, b_kb, abs(b_res.get(dst, -1) - opt_cost) < 1e-6),
            ]

            for algo_name, timing, kb, optimal in algo_entries:
                records.append(
                    {
                        "topology": topo_name,
                        "nodes": actual_n,
                        "edges": actual_m,
                        "algorithm": algo_name,
                        **timing,
                        "peak_mem_kb": kb,
                        "optimal": optimal,
                    }
                )

    payload = {
        "sizes": sizes,
        "method": {
            "repeats": repeats,
            "warmup_runs": 1,
            "time_stat": "median",
            "spread_stat": "IQR (q3 - q1)",
            "memory": "separate single run under tracemalloc",
            "gc_paused_during_timing": True,
            "seed": seed,
        },
        "environment": {
            "python": platform.python_version(),
            "networkx": nx.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        },
        "records": records,
    }
    if output_path is not None:
        Path(output_path).write_text(json.dumps(payload, indent=2))
    return payload


def print_summary(payload: dict[str, Any]) -> None:
    method = payload.get("method", {})
    print(f"Median of {method.get('repeats', 1)} runs (after 1 warm-up), seed={method.get('seed')}")
    print(f"{'Topology':<13} {'N':>5} {'M':>6} {'Algorithm':<22} {'Median ms':>10} {'IQR ms':>8} {'Mem(KB)':>10} {'Opt':>5}")
    print("-" * 87)
    for r in payload["records"]:
        print(
            f"{r['topology']:<13} {r['nodes']:>5} {r['edges']:>6} "
            f"{r['algorithm']:<22} {r['time_ms']:>10.3f} {r.get('time_iqr_ms', 0.0):>8.3f} "
            f"{r['peak_mem_kb']:>10.2f} {str(r['optimal']):>5}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", default="100,300,600", help="comma-separated graph sizes")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS, help="timed runs per algorithm")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="graph and weight seed")
    args = parser.parse_args()
    out = Path(__file__).resolve().parent / "benchmark_results.json"
    data = run_benchmarks(
        sizes=[int(x) for x in args.sizes.split(",") if x.strip()],
        output_path=out,
        repeats=args.repeats,
        seed=args.seed,
    )
    print_summary(data)
    print(f"\nSaved results to {out}")
