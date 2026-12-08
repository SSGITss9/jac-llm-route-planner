"""Unit and property tests for routes/tsp solvers and instances.

Verifies:
1. Held-Karp matches brute force on 20 random asymmetric 7-stop matrices (fixed seed).
2. Every solver returns a valid tour (each stop exactly once, starts and ends at the depot),
   and reported cost equals the cost recomputed from the matrix on a 12-stop asymmetric matrix.
3. 2-opt is never worse than its nearest-neighbour start.
4. CVRP: every stop appears exactly once, and capacity is respected on every route.
5. OR-Tools tests are skipped cleanly if ortools is not installed.
"""

from __future__ import annotations

import itertools
import math
import random

import numpy as np
import pytest

from routes.tsp import (
    load_berlin52,
    load_khamis_20city,
    route_cost,
    solve_ant_colony,
    solve_cvrp_clarke_wright,
    solve_cvrp_ortools,
    solve_genetic,
    solve_held_karp,
    solve_nearest_neighbour,
    solve_or_opt,
    solve_ortools,
    solve_simulated_annealing,
    solve_two_opt,
)

try:
    import ortools  # noqa: F401

    HAS_ORTOOLS = True
except ImportError:
    HAS_ORTOOLS = False


def _brute_force_tsp(matrix: np.ndarray, depot: int = 0) -> tuple[float, list[int]]:
    """Brute force exact TSP search for small n."""
    n = matrix.shape[0]
    stops = [i for i in range(n) if i != depot]
    best_cost = math.inf
    best_tour = []
    for perm in itertools.permutations(stops):
        tour = [depot] + list(perm) + [depot]
        c = route_cost(tour, matrix)
        if c < best_cost:
            best_cost = c
            best_tour = tour
    return best_cost, best_tour


def test_held_karp_equals_brute_force_20_random():
    """Held-Karp equals brute force on 20 random asymmetric 7-stop matrices."""
    rng = random.Random(42)
    n = 7
    for trial in range(20):
        # Create random asymmetric matrix with strictly positive costs
        mat = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(n):
                if i != j:
                    mat[i, j] = round(rng.uniform(5.0, 100.0), 3)

        bf_cost, bf_tour = _brute_force_tsp(mat, depot=0)
        sol = solve_held_karp(mat, depot=0, time_limit_s=5.0)

        assert sol.optimal is True
        assert abs(sol.cost - bf_cost) < 1e-6, f"Trial {trial}: Held-Karp {sol.cost} != Brute Force {bf_cost}"
        assert abs(route_cost(sol.routes[0], mat) - sol.cost) < 1e-6


def test_all_tsp_solvers_valid_tour_12_stop_asymmetric():
    """Every solver returns a valid tour on an asymmetric 12-stop matrix, matching recomputed cost."""
    rng = random.Random(1337)
    n = 12
    depot = 0
    mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                mat[i, j] = round(rng.uniform(10.0, 200.0), 3)

    solvers = [
        ("held_karp", solve_held_karp),
        ("nearest_neighbour", solve_nearest_neighbour),
        ("two_opt", solve_two_opt),
        ("or_opt", solve_or_opt),
        ("simulated_annealing", solve_simulated_annealing),
        ("genetic", solve_genetic),
        ("ant_colony", solve_ant_colony),
    ]

    if HAS_ORTOOLS:
        solvers.append(("ortools", solve_ortools))

    for name, solver in solvers:
        sol = solver(mat, depot=depot, seed=42, time_limit_s=2.0)
        assert len(sol.routes) == 1, f"{name}: expected 1 route, got {len(sol.routes)}"
        route = sol.routes[0]

        # Valid tour: starts and ends at depot
        assert route[0] == depot, f"{name}: route must start at depot"
        assert route[-1] == depot, f"{name}: route must end at depot"
        assert len(route) == n + 1, f"{name}: tour length must be n+1"

        # Every stop visited exactly once
        visited_stops = route[:-1]
        assert sorted(visited_stops) == list(range(n)), f"{name}: every stop must be visited exactly once"

        # Cost matches recomputed cost
        recomputed = route_cost(route, mat)
        assert abs(sol.cost - recomputed) < 1e-6, f"{name}: reported cost {sol.cost} != recomputed {recomputed}"


def test_two_opt_never_worse_than_nearest_neighbour():
    """2-opt is never worse than its nearest-neighbour start."""
    rng = random.Random(2026)
    n = 15
    for _ in range(5):
        mat = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(n):
                if i != j:
                    mat[i, j] = round(rng.uniform(5.0, 150.0), 3)

        nn_sol = solve_nearest_neighbour(mat, depot=0)
        two_opt_sol = solve_two_opt(mat, depot=0, time_limit_s=2.0)
        or_opt_sol = solve_or_opt(mat, depot=0, time_limit_s=2.0)

        assert two_opt_sol.cost <= nn_sol.cost + 1e-6
        assert or_opt_sol.cost <= two_opt_sol.cost + 1e-6


def test_cvrp_validity_and_capacity():
    """CVRP: every stop visited exactly once, and capacity respected on every route."""
    rng = random.Random(999)
    n = 16
    depot = 0
    mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                mat[i, j] = round(rng.uniform(10.0, 100.0), 3)

    capacity = 50.0
    demands = [0.0] + [round(rng.uniform(5.0, 20.0), 1) for _ in range(1, n)]

    cvrp_solvers = [("clarke_wright", solve_cvrp_clarke_wright)]
    if HAS_ORTOOLS:
        cvrp_solvers.append(("ortools_cvrp", solve_cvrp_ortools))

    for name, solver in cvrp_solvers:
        sol = solver(mat, demands, capacity, depot=depot, seed=42, time_limit_s=3.0)
        assert len(sol.routes) >= 1

        all_visited = []
        route_costs_sum = 0.0

        for r in sol.routes:
            assert r[0] == depot, f"{name}: each route must start at depot"
            assert r[-1] == depot, f"{name}: each route must end at depot"
            customers = r[1:-1]
            all_visited.extend(customers)

            # Check capacity
            route_demand = sum(demands[c] for c in customers)
            assert route_demand <= capacity + 1e-6, f"{name}: route demand {route_demand} exceeds capacity {capacity}"

            route_costs_sum += route_cost(r, mat)

        # Every customer stop visited exactly once
        expected_customers = [i for i in range(n) if i != depot]
        assert sorted(all_visited) == expected_customers, f"{name}: every customer must appear exactly once"
        assert abs(sol.cost - route_costs_sum) < 1e-6


def test_held_karp_raises_above_13():
    """Held-Karp dynamic programming raises ValueError for n > 13."""
    mat = np.zeros((14, 14), dtype=np.float64)
    with pytest.raises(ValueError, match="n <= 13"):
        solve_held_karp(mat, depot=0)


def test_instances_loading():
    """Verify instance loaders for berlin52 and khamis_20city."""
    b_mat, b_coords, b_opt = load_berlin52()
    assert b_mat.shape == (52, 52)
    assert len(b_coords) == 52
    assert b_opt == 7542.0

    k_mat, k_coords, k_opt = load_khamis_20city()
    assert k_mat.shape == (20, 20)
    assert len(k_coords) == 20
    assert k_opt == 10934.8
