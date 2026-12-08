"""Benchmark runner for TSP and CVRP solvers across benchmark instances.

Runs:
- TSP solvers: nearest_neighbour, two_opt, or_opt, simulated_annealing, genetic, ant_colony, ortools
  on TSPLIB berlin52 and Khamis 20-city US tour.
- CVRP solvers: clarke_wright, ortools_cvrp
  on eilA101 and QES school bus instances.

Uses seeds 0, 1, 2 for randomized solvers and a 10s time limit per run.
Saves results to routes/tsp/results/tsp_results.json and prints a formatted summary table.
"""

from __future__ import annotations

import json
from pathlib import Path

from .instances import (
    load_berlin52,
    load_khamis_20city,
    load_eila101,
    load_qes_school_bus,
)
from .solvers import (
    solve_ant_colony,
    solve_cvrp_clarke_wright,
    solve_cvrp_ortools,
    solve_genetic,
    solve_nearest_neighbour,
    solve_or_opt,
    solve_ortools,
    solve_simulated_annealing,
    solve_two_opt,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def run_all_benchmarks(time_limit_s: float = 10.0) -> list[dict]:
    """Execute all benchmark combinations."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results = []

    # 1. TSP instances
    tsp_instances = [
        ("berlin52", load_berlin52()),
        ("khamis_20city", load_khamis_20city()),
    ]

    deterministic_tsp = [
        ("nearest_neighbour", solve_nearest_neighbour),
        ("two_opt", solve_two_opt),
        ("or_opt", solve_or_opt),
    ]

    randomized_tsp = [
        ("simulated_annealing", solve_simulated_annealing),
        ("genetic", solve_genetic),
        ("ant_colony", solve_ant_colony),
    ]

    # Try OR-Tools
    has_ortools = True
    try:
        import ortools  # noqa: F401
    except ImportError:
        has_ortools = False

    for inst_name, (matrix, coords, optimum) in tsp_instances:
        # Deterministic
        for algo_name, solver in deterministic_tsp:
            sol = solver(matrix, depot=0, seed=0, time_limit_s=time_limit_s)
            gap = ((sol.cost - optimum) / optimum * 100.0) if optimum is not None else None
            results.append(
                {
                    "problem_type": "TSP",
                    "instance": inst_name,
                    "solver": algo_name,
                    "seed": 0,
                    "cost": round(sol.cost, 3),
                    "optimum": optimum,
                    "gap_pct": round(gap, 2) if gap is not None else None,
                    "runtime_s": round(sol.runtime_s, 4),
                    "optimal": sol.optimal,
                }
            )

        # Randomized across seeds 0, 1, 2
        for algo_name, solver in randomized_tsp:
            for seed in (0, 1, 2):
                sol = solver(matrix, depot=0, seed=seed, time_limit_s=time_limit_s)
                gap = ((sol.cost - optimum) / optimum * 100.0) if optimum is not None else None
                results.append(
                    {
                        "problem_type": "TSP",
                        "instance": inst_name,
                        "solver": algo_name,
                        "seed": seed,
                        "cost": round(sol.cost, 3),
                        "optimum": optimum,
                        "gap_pct": round(gap, 2) if gap is not None else None,
                        "runtime_s": round(sol.runtime_s, 4),
                        "optimal": sol.optimal,
                    }
                )

        if has_ortools:
            sol = solve_ortools(matrix, depot=0, seed=0, time_limit_s=time_limit_s)
            gap = ((sol.cost - optimum) / optimum * 100.0) if optimum is not None else None
            results.append(
                {
                    "problem_type": "TSP",
                    "instance": inst_name,
                    "solver": "ortools",
                    "seed": 0,
                    "cost": round(sol.cost, 3),
                    "optimum": optimum,
                    "gap_pct": round(gap, 2) if gap is not None else None,
                    "runtime_s": round(sol.runtime_s, 4),
                    "optimal": sol.optimal,
                }
            )

    # 2. CVRP instances
    eil_mat, eil_demands, eil_cap, eil_coords, eil_opt = load_eila101()
    qes_mat, qes_demands, qes_cap, qes_coords, qes_sym, qes_info = load_qes_school_bus()

    cvrp_instances = [
        ("eilA101", eil_mat, eil_demands, eil_cap, eil_opt),
        ("QES_school_bus", qes_mat, qes_demands, qes_cap, None),
    ]

    for inst_name, mat, demands, cap, opt in cvrp_instances:
        # Clarke-Wright
        sol_cw = solve_cvrp_clarke_wright(mat, demands, cap, depot=0, seed=0, time_limit_s=time_limit_s)
        gap_cw = ((sol_cw.cost - opt) / opt * 100.0) if opt is not None else None
        results.append(
            {
                "problem_type": "CVRP",
                "instance": inst_name,
                "solver": "clarke_wright",
                "seed": 0,
                "cost": round(sol_cw.cost, 3),
                "optimum": opt,
                "gap_pct": round(gap_cw, 2) if gap_cw is not None else None,
                "runtime_s": round(sol_cw.runtime_s, 4),
                "optimal": sol_cw.optimal,
                "num_routes": len(sol_cw.routes),
            }
        )

        if has_ortools:
            sol_ort = solve_cvrp_ortools(mat, demands, cap, depot=0, seed=0, time_limit_s=time_limit_s)
            gap_ort = ((sol_ort.cost - opt) / opt * 100.0) if opt is not None else None
            results.append(
                {
                    "problem_type": "CVRP",
                    "instance": inst_name,
                    "solver": "ortools_cvrp",
                    "seed": 0,
                    "cost": round(sol_ort.cost, 3),
                    "optimum": opt,
                    "gap_pct": round(gap_ort, 2) if gap_ort is not None else None,
                    "runtime_s": round(sol_ort.runtime_s, 4),
                    "optimal": sol_ort.optimal,
                    "num_routes": len(sol_ort.routes),
                }
            )

    # Save JSON results
    out_file = RESULTS_DIR / "tsp_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results


def print_table(results: list[dict]) -> None:
    """Print formatted summary table."""
    header = f"{'Type':<5} {'Instance':<15} {'Solver':<20} {'Seed':>4} {'Cost':>12} {'Optimum':>10} {'Gap(%)':>8} {'Time(s)':>8}"
    print("\n" + "=" * len(header))
    print("Multi-Stop Trip Solvers Benchmark (TSP & CVRP)")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for r in results:
        opt_str = f"{r['optimum']:.1f}" if r["optimum"] is not None else "-"
        gap_str = f"{r['gap_pct']:+.2f}%" if r["gap_pct"] is not None else "-"
        print(
            f"{r['problem_type']:<5} {r['instance']:<15} {r['solver']:<20} {r['seed']:>4} "
            f"{r['cost']:>12.2f} {opt_str:>10} {gap_str:>8} {r['runtime_s']:>8.3f}"
        )
    print("=" * len(header) + "\n")


if __name__ == "__main__":
    res = run_all_benchmarks(time_limit_s=5.0)
    print_table(res)
    print(f"Results saved to {RESULTS_DIR / 'tsp_results.json'}")
