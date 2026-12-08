"""Multi-stop trip solvers for asymmetric TSP and CVRP.

Includes:
- Exact DP (Held-Karp) for n <= 13
- Nearest neighbour with 2-opt and or-opt improvement
- Simulated annealing with geometric cooling
- Permutation genetic algorithm (OX1 + inversion mutation)
- Ant colony system (ACS with q0 rule and local/global pheromone updates)
- OR-Tools routing with guided local search
- CVRP: Clarke-Wright savings + 2-opt, and OR-Tools CVRP
"""

from .instances import (
    load_berlin52,
    load_khamis_20city,
    load_eila101,
    load_qes_school_bus,
)
from .solvers import (
    Solution,
    route_cost,
    solve_held_karp,
    solve_nearest_neighbour,
    solve_two_opt,
    solve_or_opt,
    solve_simulated_annealing,
    solve_genetic,
    solve_ant_colony,
    solve_ortools,
    solve_cvrp_clarke_wright,
    solve_cvrp_ortools,
)

__all__ = [
    "Solution",
    "route_cost",
    "solve_held_karp",
    "solve_nearest_neighbour",
    "solve_two_opt",
    "solve_or_opt",
    "solve_simulated_annealing",
    "solve_genetic",
    "solve_ant_colony",
    "solve_ortools",
    "solve_cvrp_clarke_wright",
    "solve_cvrp_ortools",
    "load_berlin52",
    "load_khamis_20city",
    "load_eila101",
    "load_qes_school_bus",
]
