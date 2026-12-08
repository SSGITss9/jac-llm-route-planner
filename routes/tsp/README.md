# Multi-Stop Trip Solvers (`routes.tsp`)

Multi-stop route planning package supporting single-vehicle (TSP) and capacitated multi-vehicle (CVRP) routing under **asymmetric cost matrices** (e.g. road networks with one-way streets and turn penalties).

## Solvers

### Traveling Salesperson Problem (TSP)
All TSP solvers return a `Solution` object with closed routes starting and ending at the depot:
- **`solve_held_karp`**: Exact dynamic programming ($O(n^2 2^n)$) for $n \le 13$ (marks `optimal=True`).
- **`solve_nearest_neighbour`**: Greedy nearest-neighbour heuristic.
- **`solve_two_opt`**: Nearest-neighbour followed by asymmetric 2-opt local search (evaluates reversed segment costs directly).
- **`solve_or_opt`**: Nearest-neighbour + 2-opt + Or-opt relocating runs of 1 to 3 stops.
- **`solve_simulated_annealing`**: Geometric cooling with inversion, swap, and insert moves.
- **`solve_genetic`**: $(\mu + \lambda)$ permutation Genetic Algorithm with OX1 order crossover and inversion mutation.
- **`solve_ant_colony`**: Ant Colony System (ACS) using pseudo-random proportional action choice ($q_0$ rule) and local/global pheromone updates adapted for asymmetric costs on NumPy matrices.
- **`solve_ortools`**: OR-Tools routing model with Guided Local Search.

### Capacitated Vehicle Routing Problem (CVRP)
Multi-vehicle routing with capacity constraints:
- **`solve_cvrp_clarke_wright`**: Asymmetric Clarke-Wright savings construction followed by intra-route 2-opt.
- **`solve_cvrp_ortools`**: OR-Tools CVRP solver with vehicle capacity dimensions and Guided Local Search.

## Benchmark Instances

- **`berlin52`**: TSPLIB 52-city problem (EUC_2D rounding, known optimum 7,542).
- **`khamis_20city`**: 20-city US tour from New York City (Haversine $R=6371.0088$ km, optimum 10,934.8 km).
- **`eilA101`**: Standard CVRP benchmark with 101 locations and capacity 200.
- **`QES_school_bus`**: 64 school bus stops in Frederick County, VA (school at stop 0, capacity 72).
  - **Distance unit**: Shortest-path road distance in **meters** (straight-line haversine distance 2,095.5 m vs road matrix 2,453.0 m, detour ratio ~1.171).
  - **Symmetry**: Matrix is completely **symmetric** ($\max |M - M^T| = 0.0$).

## Running Benchmarks and Tests

```bash
# Run pytest verification
.venv/bin/python -m pytest tests/test_tsp.py -q

# Run benchmark suite across instances
.venv/bin/python -m routes.tsp.bench_tsp
```
