"""Single-vehicle (TSP) and multi-vehicle (CVRP) solvers supporting asymmetric costs.

Every solver takes an n x n cost matrix (list of lists or NumPy array) and
returns a Solution dataclass. Costs and transitions handle asymmetry:
cost(i -> j) != cost(j -> i).
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class Solution:
    """Solution to a TSP or CVRP problem.

    routes: list of routes, where each route is a list of node indices starting
            and ending at the depot (e.g. [[0, 1, 2, 0]] for TSP).
    cost: total sum of all route costs.
    method: name of the solver / algorithm used.
    runtime_s: execution wall-clock time in seconds.
    optimal: True if mathematically guaranteed optimal, False or None otherwise.
    """

    routes: list[list[int]]
    cost: float
    method: str
    runtime_s: float
    optimal: bool | None = None


def _to_numpy_matrix(matrix: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Convert input cost matrix to 2D float64 NumPy array and validate."""
    mat = np.asarray(matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Cost matrix must be square (n x n), got shape {mat.shape}")
    return mat


def route_cost(route: Sequence[int], matrix: np.ndarray) -> float:
    """Compute exact total cost of a closed route: sum(matrix[u, v] for u, v in zip(route, route[1:]))."""
    if len(route) < 2:
        return 0.0
    total = 0.0
    for u, v in zip(route[:-1], route[1:]):
        total += float(matrix[u, v])
    return total


# =============================================================================
# TSP Solvers (Single-vehicle, closed tour from depot)
# =============================================================================


def solve_held_karp(
    matrix: Sequence[Sequence[float]] | np.ndarray,
    depot: int = 0,
    *,
    seed: int = 0,
    time_limit_s: float = 10.0,
) -> Solution:
    """Exact Held-Karp dynamic programming for asymmetric TSP (n <= 13).

    Time complexity: O(n^2 * 2^n). Raises ValueError for n > 13.
    """
    t0 = time.perf_counter()
    mat = _to_numpy_matrix(matrix)
    n = mat.shape[0]
    if n <= 1:
        return Solution(routes=[[depot, depot]], cost=0.0, method="held_karp", runtime_s=0.0, optimal=True)
    if n > 13:
        raise ValueError(f"Held-Karp dynamic programming is only supported for n <= 13, got n={n}")

    # Map nodes so depot is index 0
    nodes = [depot] + [i for i in range(n) if i != depot]
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    idx_to_node = {i: node for i, node in enumerate(nodes)}

    cost_m = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            cost_m[i, j] = mat[idx_to_node[i], idx_to_node[j]]

    # DP table: C[(mask, u)] = min cost to visit subset `mask` starting at 0 and ending at u
    # mask is a bitmask of visited nodes (0 to n-1), with bit 0 always set.
    dp: dict[tuple[int, int], tuple[float, int]] = {}

    # Base cases: single step from 0 to u
    for u in range(1, n):
        mask = (1 << 0) | (1 << u)
        dp[(mask, u)] = (cost_m[0, u], 0)

    # Subsets of increasing size
    for size in range(3, n + 1):
        # We can iterate through bitmasks with `size` bits set including bit 0
        for mask in range(1, 1 << n):
            if not (mask & 1):
                continue
            if bin(mask).count("1") != size:
                continue

            for u in range(1, n):
                if not (mask & (1 << u)):
                    continue
                prev_mask = mask ^ (1 << u)
                best_cost = math.inf
                best_p = -1
                for p in range(1, n):
                    if prev_mask & (1 << p):
                        prev_entry = dp.get((prev_mask, p))
                        if prev_entry is not None:
                            cand = prev_entry[0] + cost_m[p, u]
                            if cand < best_cost:
                                best_cost = cand
                                best_p = p
                if best_p != -1:
                    dp[(mask, u)] = (best_cost, best_p)

    full_mask = (1 << n) - 1
    best_total = math.inf
    best_last = -1
    for u in range(1, n):
        entry = dp.get((full_mask, u))
        if entry is not None:
            cand = entry[0] + cost_m[u, 0]
            if cand < best_total:
                best_total = cand
                best_last = u

    # Reconstruct path
    curr_mask = full_mask
    curr_u = best_last
    rev_path = [0, curr_u]
    while curr_u != 0:
        _, prev_u = dp[(curr_mask, curr_u)]
        curr_mask = curr_mask ^ (1 << curr_u)
        curr_u = prev_u
        if curr_u != 0:
            rev_path.append(curr_u)

    path_idx = [0] + rev_path[1:][::-1] + [0]
    final_route = [idx_to_node[idx] for idx in path_idx]
    final_cost = route_cost(final_route, mat)
    elapsed = time.perf_counter() - t0

    return Solution(
        routes=[final_route],
        cost=final_cost,
        method="held_karp",
        runtime_s=elapsed,
        optimal=True,
    )


def solve_nearest_neighbour(
    matrix: Sequence[Sequence[float]] | np.ndarray,
    depot: int = 0,
    *,
    seed: int = 0,
    time_limit_s: float = 10.0,
) -> Solution:
    """Nearest neighbour greedy construction from the depot."""
    t0 = time.perf_counter()
    mat = _to_numpy_matrix(matrix)
    n = mat.shape[0]
    if n <= 1:
        return Solution(routes=[[depot, depot]], cost=0.0, method="nearest_neighbour", runtime_s=0.0, optimal=True)

    unvisited = set(range(n))
    unvisited.remove(depot)
    route = [depot]
    curr = depot

    while unvisited:
        nxt = min(unvisited, key=lambda j: (mat[curr, j], j))
        unvisited.remove(nxt)
        route.append(nxt)
        curr = nxt
    route.append(depot)

    cost = route_cost(route, mat)
    elapsed = time.perf_counter() - t0
    return Solution(routes=[route], cost=cost, method="nearest_neighbour", runtime_s=elapsed, optimal=False)


def _apply_two_opt_asymmetric(route: list[int], mat: np.ndarray, deadline: float) -> list[int]:
    """Iterative 2-opt local search recomputing reversed segment costs for asymmetric matrices."""
    best_route = list(route)
    n_stops = len(best_route) - 1  # excludes final depot
    improved = True

    while improved and time.perf_counter() < deadline:
        improved = False
        # Choose two cut points i and j: 1 <= i < j < len(best_route) - 1
        # Edge (i-1 -> i) and (j -> j+1) replaced by (i-1 -> j) + reversed(i..j) + (i -> j+1)
        for i in range(1, n_stops):
            if time.perf_counter() >= deadline:
                break
            for j in range(i + 1, n_stops):
                u_prev = best_route[i - 1]
                u_i = best_route[i]
                u_j = best_route[j]
                u_next = best_route[j + 1]

                # Old segment cost: (u_prev -> u_i) + sum(best_route[k]->best_route[k+1] for k in i..j-1) + (u_j -> u_next)
                old_cost = mat[u_prev, u_i] + mat[u_j, u_next]
                for k in range(i, j):
                    old_cost += mat[best_route[k], best_route[k + 1]]

                # New segment cost with reversed order best_route[j..i]:
                new_cost = mat[u_prev, u_j] + mat[u_i, u_next]
                for k in range(j, i, -1):
                    new_cost += mat[best_route[k], best_route[k - 1]]

                if new_cost < old_cost - 1e-9:
                    best_route[i : j + 1] = best_route[i : j + 1][::-1]
                    improved = True
                    break
            if improved:
                break

    return best_route


def _apply_or_opt_asymmetric(route: list[int], mat: np.ndarray, deadline: float) -> list[int]:
    """Or-opt local search: relocate chains of 1, 2, or 3 stops to an alternative position."""
    best_route = list(route)
    improved = True

    while improved and time.perf_counter() < deadline:
        improved = False
        n_stops = len(best_route) - 1
        for length in (3, 2, 1):
            if improved or time.perf_counter() >= deadline:
                break
            for i in range(1, n_stops - length + 1):
                if time.perf_counter() >= deadline:
                    break
                chain = best_route[i : i + length]
                u_prev = best_route[i - 1]
                u_next = best_route[i + length]

                chain_internal_cost = 0.0
                for c_idx in range(len(chain) - 1):
                    chain_internal_cost += mat[chain[c_idx], chain[c_idx + 1]]

                # Cost removed by excising chain
                removed_cost = mat[u_prev, chain[0]] + chain_internal_cost + mat[chain[-1], u_next]
                bypass_cost = mat[u_prev, u_next]

                # Candidate remaining route after removing chain
                rem_route = best_route[:i] + best_route[i + length :]

                # Try inserting chain between rem_route[k] and rem_route[k+1]
                for k in range(len(rem_route) - 1):
                    v1 = rem_route[k]
                    v2 = rem_route[k + 1]

                    cost_before_insert = mat[v1, v2]
                    cost_after_insert = mat[v1, chain[0]] + chain_internal_cost + mat[chain[-1], v2]

                    delta = (bypass_cost - removed_cost) + (cost_after_insert - cost_before_insert)
                    if delta < -1e-9:
                        best_route = rem_route[: k + 1] + chain + rem_route[k + 1 :]
                        improved = True
                        break
                if improved:
                    break
    return best_route


def solve_two_opt(
    matrix: Sequence[Sequence[float]] | np.ndarray,
    depot: int = 0,
    *,
    seed: int = 0,
    time_limit_s: float = 10.0,
) -> Solution:
    """Nearest neighbour followed by asymmetric 2-opt local search."""
    t0 = time.perf_counter()
    mat = _to_numpy_matrix(matrix)
    deadline = t0 + time_limit_s

    nn_sol = solve_nearest_neighbour(mat, depot=depot, seed=seed, time_limit_s=time_limit_s)
    route = nn_sol.routes[0]

    improved_route = _apply_two_opt_asymmetric(route, mat, deadline)
    cost = route_cost(improved_route, mat)
    elapsed = time.perf_counter() - t0

    return Solution(routes=[improved_route], cost=cost, method="two_opt", runtime_s=elapsed, optimal=False)


def solve_or_opt(
    matrix: Sequence[Sequence[float]] | np.ndarray,
    depot: int = 0,
    *,
    seed: int = 0,
    time_limit_s: float = 10.0,
) -> Solution:
    """Nearest neighbour followed by 2-opt and Or-opt (moving runs of 1 to 3 stops)."""
    t0 = time.perf_counter()
    mat = _to_numpy_matrix(matrix)
    deadline = t0 + time_limit_s

    nn_sol = solve_nearest_neighbour(mat, depot=depot, seed=seed, time_limit_s=time_limit_s)
    route = _apply_two_opt_asymmetric(nn_sol.routes[0], mat, deadline)
    route = _apply_or_opt_asymmetric(route, mat, deadline)

    cost = route_cost(route, mat)
    elapsed = time.perf_counter() - t0

    return Solution(routes=[route], cost=cost, method="or_opt", runtime_s=elapsed, optimal=False)


def solve_simulated_annealing(
    matrix: Sequence[Sequence[float]] | np.ndarray,
    depot: int = 0,
    *,
    seed: int = 0,
    time_limit_s: float = 10.0,
) -> Solution:
    """Simulated annealing with geometric cooling, using inversion, swap, and insert moves."""
    t0 = time.perf_counter()
    mat = _to_numpy_matrix(matrix)
    n = mat.shape[0]
    deadline = t0 + time_limit_s
    rng = random.Random(seed)

    if n <= 2:
        sol = solve_nearest_neighbour(mat, depot=depot, seed=seed, time_limit_s=time_limit_s)
        return Solution(routes=sol.routes, cost=sol.cost, method="simulated_annealing", runtime_s=time.perf_counter() - t0)

    # Initial solution from Nearest Neighbour
    nn_sol = solve_nearest_neighbour(mat, depot=depot, seed=seed, time_limit_s=time_limit_s)
    curr_route = list(nn_sol.routes[0])
    curr_cost = route_cost(curr_route, mat)

    best_route = list(curr_route)
    best_cost = curr_cost

    # Estimate initial temperature: average delta of a few random moves
    deltas = []
    for _ in range(min(50, n * 2)):
        i, j = sorted(rng.sample(range(1, n), 2))
        cand = curr_route[:i] + curr_route[i : j + 1][::-1] + curr_route[j + 1 :]
        c = route_cost(cand, mat)
        if c > curr_cost:
            deltas.append(c - curr_cost)
    avg_delta = float(np.mean(deltas)) if deltas else 1.0
    T_init = max(1.0, avg_delta / 0.7)
    T = T_init
    alpha = 0.995

    n_stops = n  # depot is fixed at index 0 and index n

    while time.perf_counter() < deadline:
        # Move type: 0 = inversion, 1 = swap, 2 = insert
        move = rng.randint(0, 2)
        if move == 0:
            i, j = sorted(rng.sample(range(1, n), 2))
            cand_route = curr_route[:i] + curr_route[i : j + 1][::-1] + curr_route[j + 1 :]
        elif move == 1:
            i, j = rng.sample(range(1, n), 2)
            cand_route = list(curr_route)
            cand_route[i], cand_route[j] = cand_route[j], cand_route[i]
        else:
            i, j = rng.sample(range(1, n), 2)
            cand_route = list(curr_route)
            val = cand_route.pop(i)
            cand_route.insert(j, val)

        cand_cost = route_cost(cand_route, mat)
        diff = cand_cost - curr_cost

        if diff < 0 or (T > 1e-8 and rng.random() < math.exp(-diff / max(1e-6, T))):
            curr_route = cand_route
            curr_cost = cand_cost
            if curr_cost < best_cost:
                best_route = list(curr_route)
                best_cost = curr_cost

        T *= alpha
        if T < 1e-4:
            T = T_init * 0.1

    elapsed = time.perf_counter() - t0
    return Solution(
        routes=[best_route],
        cost=best_cost,
        method="simulated_annealing",
        runtime_s=elapsed,
        optimal=False,
    )


def _ox1_crossover(p1: list[int], p2: list[int], a: int, b: int) -> list[int]:
    """Order 1 crossover (OX1) on a permutation slice [a, b]."""
    n = len(p1)
    child: list[int | None] = [None] * n
    child[a : b + 1] = p1[a : b + 1]
    child_set = set(p1[a : b + 1])

    fill = [p2[(b + 1 + k) % n] for k in range(n) if p2[(b + 1 + k) % n] not in child_set]
    fill_idx = 0
    for k in range(n - (b - a + 1)):
        pos = (b + 1 + k) % n
        child[pos] = fill[fill_idx]
        fill_idx += 1
    return [int(x) for x in child if x is not None]


def solve_genetic(
    matrix: Sequence[Sequence[float]] | np.ndarray,
    depot: int = 0,
    *,
    seed: int = 0,
    time_limit_s: float = 10.0,
    pop_size: int = 60,
) -> Solution:
    """Permutation GA with OX1 crossover, inversion mutation, and (mu + lambda) survivor selection.

    Depot is fixed as the first and last element of every tour.
    """
    t0 = time.perf_counter()
    mat = _to_numpy_matrix(matrix)
    n = mat.shape[0]
    deadline = t0 + time_limit_s
    rng = random.Random(seed)

    if n <= 2:
        sol = solve_nearest_neighbour(mat, depot=depot, seed=seed, time_limit_s=time_limit_s)
        return Solution(routes=sol.routes, cost=sol.cost, method="genetic", runtime_s=time.perf_counter() - t0)

    stops = [i for i in range(n) if i != depot]
    k = len(stops)

    # Seed population with Nearest Neighbour + random permutations
    nn_sol = solve_nearest_neighbour(mat, depot=depot, seed=seed, time_limit_s=time_limit_s)
    nn_stops = nn_sol.routes[0][1:-1]
    P = [list(nn_stops)]

    while len(P) < pop_size:
        perm = list(stops)
        rng.shuffle(perm)
        P.append(perm)

    def eval_perm(perm: list[int]) -> float:
        r = [depot] + perm + [depot]
        return route_cost(r, mat)

    F = [eval_perm(perm) for perm in P]

    best_perm = min(P, key=eval_perm)
    best_cost = eval_perm(best_perm)

    while time.perf_counter() < deadline:
        kids = []
        for _ in range(pop_size):
            # Binary tournament selection
            cand_a = rng.sample(range(pop_size), 2)
            i1 = cand_a[0] if F[cand_a[0]] < F[cand_a[1]] else cand_a[1]
            cand_b = rng.sample(range(pop_size), 2)
            i2 = cand_b[0] if F[cand_b[0]] < F[cand_b[1]] else cand_b[1]

            # OX1 crossover
            if k >= 2:
                a_, b_ = sorted(rng.sample(range(k), 2))
                child = _ox1_crossover(P[i1], P[i2], a_, b_)
            else:
                child = list(P[i1])

            # Inversion mutation
            if k >= 2:
                u, v = sorted(rng.sample(range(k), 2))
                child[u : v + 1] = child[u : v + 1][::-1]

            kids.append(child)

        # (mu + lambda) survivor selection with deduplication
        pool = {}
        for perm, cost in zip(P + kids, F + [eval_perm(k) for k in kids]):
            tup = tuple(perm)
            if tup not in pool or cost < pool[tup]:
                pool[tup] = cost

        survivors = sorted(pool.items(), key=lambda kv: kv[1])[:pop_size]
        P = [list(kv[0]) for kv in survivors]
        F = [kv[1] for kv in survivors]

        if F[0] < best_cost:
            best_cost = F[0]
            best_perm = list(P[0])

    final_route = [depot] + best_perm + [depot]
    elapsed = time.perf_counter() - t0
    return Solution(routes=[final_route], cost=best_cost, method="genetic", runtime_s=elapsed, optimal=False)


def solve_ant_colony(
    matrix: Sequence[Sequence[float]] | np.ndarray,
    depot: int = 0,
    *,
    seed: int = 0,
    time_limit_s: float = 10.0,
    colony_size: int = 15,
    alpha: float = 1.0,
    beta: float = 2.0,
    q0: float = 0.85,
    rho: float = 0.1,
    phi: float = 0.1,
) -> Solution:
    """Ant Colony System (ACS) with q0 rule, local and global pheromone updates, corrected for asymmetric costs."""
    t0 = time.perf_counter()
    mat = _to_numpy_matrix(matrix)
    n = mat.shape[0]
    deadline = t0 + time_limit_s
    rng = random.Random(seed)

    if n <= 2:
        sol = solve_nearest_neighbour(mat, depot=depot, seed=seed, time_limit_s=time_limit_s)
        return Solution(routes=sol.routes, cost=sol.cost, method="ant_colony", runtime_s=time.perf_counter() - t0)

    # Initial pheromone tau0 = 1 / (n * L_nn)
    nn_sol = solve_nearest_neighbour(mat, depot=depot, seed=seed, time_limit_s=time_limit_s)
    L_nn = max(1e-6, nn_sol.cost)
    tau0 = 1.0 / (n * L_nn)

    # Pheromone matrix (directed): pheromone[i, j]
    pheromone = np.full((n, n), tau0, dtype=np.float64)

    # Heuristic matrix eta[i, j] = 1 / d(i, j)
    eta = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                d = max(1e-6, mat[i, j])
                eta[i, j] = 1.0 / d

    best_route = list(nn_sol.routes[0])
    best_cost = L_nn

    while time.perf_counter() < deadline:
        ant_tours = []
        ant_costs = []

        for _ in range(colony_size):
            if time.perf_counter() >= deadline:
                break
            curr = depot
            tour = [curr]
            visited = {curr}

            for _ in range(n - 1):
                unvisited = [j for j in range(n) if j not in visited]
                weights = []
                for j in unvisited:
                    w = (pheromone[curr, j] ** alpha) * (eta[curr, j] ** beta)
                    weights.append(max(1e-12, w))

                q = rng.random()
                if q <= q0:
                    # Exploitation: argmax
                    nxt = unvisited[int(np.argmax(weights))]
                else:
                    # Exploration: biased roulette wheel
                    tot = sum(weights)
                    probs = [w / tot for w in weights]
                    nxt = rng.choices(unvisited, weights=probs, k=1)[0]

                # Local pheromone update: (1 - phi) * tau + phi * tau0
                pheromone[curr, nxt] = (1.0 - phi) * pheromone[curr, nxt] + phi * tau0

                tour.append(nxt)
                visited.add(nxt)
                curr = nxt

            # Return to depot
            pheromone[curr, depot] = (1.0 - phi) * pheromone[curr, depot] + phi * tau0
            tour.append(depot)

            cost = route_cost(tour, mat)
            ant_tours.append(tour)
            ant_costs.append(cost)

            if cost < best_cost:
                best_cost = cost
                best_route = list(tour)

        # Global pheromone update (best-so-far ant)
        if ant_costs:
            # Evaporation
            pheromone *= (1.0 - rho)
            deposit = rho / max(1e-6, best_cost)
            for u, v in zip(best_route[:-1], best_route[1:]):
                pheromone[u, v] += deposit

    elapsed = time.perf_counter() - t0
    return Solution(routes=[best_route], cost=best_cost, method="ant_colony", runtime_s=elapsed, optimal=False)


def solve_ortools(
    matrix: Sequence[Sequence[float]] | np.ndarray,
    depot: int = 0,
    *,
    seed: int = 0,
    time_limit_s: float = 10.0,
) -> Solution:
    """OR-Tools routing with guided local search (asymmetric safe)."""
    t0 = time.perf_counter()
    mat = _to_numpy_matrix(matrix)
    n = mat.shape[0]
    if n <= 1:
        return Solution(routes=[[depot, depot]], cost=0.0, method="ortools", runtime_s=0.0, optimal=True)

    try:
        from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    except ImportError as exc:
        raise ImportError(
            "OR-Tools is not installed. Install with `pip install ortools` to use solve_ortools."
        ) from exc

    # Scale costs to integer for OR-Tools routing solver
    # Find scale factor: if float, multiply by 1000
    scale = 1000 if np.issubdtype(mat.dtype, np.floating) else 1
    int_mat = np.round(mat * scale).astype(np.int64)

    manager = pywrapcp.RoutingIndexManager(n, 1, depot)
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index: int, to_index: int) -> int:
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return int(int_mat[from_node, to_node])

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    search_parameters.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    search_parameters.time_limit.seconds = max(1, int(time_limit_s))

    solution = routing.SolveWithParameters(search_parameters)
    if solution is None:
        # Fallback to nearest neighbour if no solution found
        nn = solve_nearest_neighbour(mat, depot=depot, seed=seed, time_limit_s=time_limit_s)
        return Solution(routes=nn.routes, cost=nn.cost, method="ortools", runtime_s=time.perf_counter() - t0, optimal=False)

    index = routing.Start(0)
    route = []
    while not routing.IsEnd(index):
        route.append(manager.IndexToNode(index))
        index = solution.Value(routing.NextVar(index))
    route.append(manager.IndexToNode(index))

    cost = route_cost(route, mat)
    elapsed = time.perf_counter() - t0
    return Solution(routes=[route], cost=cost, method="ortools", runtime_s=elapsed, optimal=False)


# =============================================================================
# CVRP Solvers (Capacitated Vehicle Routing, multiple routes)
# =============================================================================


def solve_cvrp_clarke_wright(
    matrix: Sequence[Sequence[float]] | np.ndarray,
    demands: Sequence[float],
    capacity: float,
    depot: int = 0,
    *,
    seed: int = 0,
    time_limit_s: float = 10.0,
) -> Solution:
    """Clarke-Wright savings algorithm (asymmetric-safe) followed by 2-opt within each route."""
    t0 = time.perf_counter()
    mat = _to_numpy_matrix(matrix)
    n = mat.shape[0]
    deadline = t0 + time_limit_s

    # Non-depot customers
    customers = [i for i in range(n) if i != depot]
    for c in customers:
        if demands[c] > capacity:
            raise ValueError(f"Demand of customer {c} ({demands[c]}) exceeds capacity ({capacity})")

    # Initial routes: round trip to each customer [depot, c, depot]
    # Represent each route as list: [c] (excluding depots for easy merging)
    routes: list[list[int]] = [[c] for c in customers]
    route_demands: list[float] = [float(demands[c]) for c in customers]

    # Asymmetric savings: s(i, j) = cost(i, depot) + cost(depot, j) - cost(i, j)
    savings = []
    for i in customers:
        for j in customers:
            if i != j:
                s_ij = mat[i, depot] + mat[depot, j] - mat[i, j]
                savings.append((s_ij, i, j))

    # Sort savings in descending order
    savings.sort(key=lambda x: x[0], reverse=True)

    def find_route(node: int) -> int:
        for r_idx, r in enumerate(routes):
            if node in r:
                return r_idx
        return -1

    for s_val, i, j in savings:
        if time.perf_counter() >= deadline:
            break
        r_i = find_route(i)
        r_j = find_route(j)

        if r_i == r_j or r_i == -1 or r_j == -1:
            continue

        # Check capacity
        if route_demands[r_i] + route_demands[r_j] > capacity:
            continue

        route_i = routes[r_i]
        route_j = routes[r_j]

        # Valid merge condition for directed routing:
        # i must be the end of route_i, and j must be the start of route_j
        if route_i[-1] == i and route_j[0] == j:
            # Merge route_i + route_j
            routes[r_i] = route_i + route_j
            route_demands[r_i] += route_demands[r_j]
            routes.pop(r_j)
            route_demands.pop(r_j)

    # Post-processing: add depot to endpoints and run 2-opt within each route
    final_routes = []
    total_cost = 0.0
    for r in routes:
        full_route = [depot] + r + [depot]
        if len(full_route) > 3:
            full_route = _apply_two_opt_asymmetric(full_route, mat, deadline)
        c = route_cost(full_route, mat)
        final_routes.append(full_route)
        total_cost += c

    elapsed = time.perf_counter() - t0
    return Solution(
        routes=final_routes,
        cost=total_cost,
        method="clarke_wright",
        runtime_s=elapsed,
        optimal=False,
    )


def solve_cvrp_ortools(
    matrix: Sequence[Sequence[float]] | np.ndarray,
    demands: Sequence[float],
    capacity: float,
    depot: int = 0,
    *,
    seed: int = 0,
    time_limit_s: float = 10.0,
    max_vehicles: int | None = None,
) -> Solution:
    """OR-Tools CVRP solver with guided local search."""
    t0 = time.perf_counter()
    mat = _to_numpy_matrix(matrix)
    n = mat.shape[0]

    try:
        from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    except ImportError as exc:
        raise ImportError(
            "OR-Tools is not installed. Install with `pip install ortools` to use solve_cvrp_ortools."
        ) from exc

    total_demand = sum(demands[i] for i in range(n) if i != depot)
    min_vehicles = max(1, math.ceil(total_demand / capacity))
    num_vehicles = max_vehicles if max_vehicles is not None else min(n - 1, min_vehicles * 2 + 3)

    scale = 1000 if np.issubdtype(mat.dtype, np.floating) else 1
    int_mat = np.round(mat * scale).astype(np.int64)

    demand_scale = 10000
    int_demands = [int(math.ceil(d * demand_scale)) for d in demands]
    int_capacity = int(math.floor(capacity * demand_scale))

    manager = pywrapcp.RoutingIndexManager(n, num_vehicles, depot)
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index: int, to_index: int) -> int:
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return int(int_mat[from_node, to_node])

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    def demand_callback(from_index: int) -> int:
        from_node = manager.IndexToNode(from_index)
        return int_demands[from_node]

    demand_callback_index = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(
        demand_callback_index,
        0,  # null capacity slack
        [int_capacity] * num_vehicles,  # vehicle maximum capacities
        True,  # start cumul to zero
        "Capacity",
    )

    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    search_parameters.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    search_parameters.time_limit.seconds = max(1, int(time_limit_s))

    solution = routing.SolveWithParameters(search_parameters)
    if solution is None:
        # Fallback to Clarke-Wright if OR-Tools fails to find a feasible solution
        return solve_cvrp_clarke_wright(
            mat, demands, capacity, depot=depot, seed=seed, time_limit_s=time_limit_s
        )

    final_routes = []
    total_cost = 0.0

    for vehicle_id in range(num_vehicles):
        index = routing.Start(vehicle_id)
        route = []
        while not routing.IsEnd(index):
            node = manager.IndexToNode(index)
            route.append(node)
            index = solution.Value(routing.NextVar(index))
        route.append(manager.IndexToNode(index))

        # Only keep routes that visit at least one customer
        if len(route) > 2:
            final_routes.append(route)
            total_cost += route_cost(route, mat)

    elapsed = time.perf_counter() - t0
    return Solution(
        routes=final_routes,
        cost=total_cost,
        method="ortools_cvrp",
        runtime_s=elapsed,
        optimal=False,
    )
