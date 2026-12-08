# NetworkX + Jac/`byllm` Shortest-Path Benchmark Sandbox

A local benchmark sandbox and **NetworkX-PR-ready** algorithm package built from the research in this workspace:

- **`nx_extensions/sma_star.py`**: Simplified Memory-Bounded A* (`sma_star_path`, `sma_star_path_length`), inspired by *Cruz et al. (Applied Sciences, 2025)*.
- **`nx_extensions/kssp_ll_heap.py`**: Multi-destination $k$-simple shortest paths (`k_simple_shortest_paths_ll`) using the two-level heap label-setting heuristic `KSSP_LL_Heap` from *Udhayasekar et al. (Algorithms, 2024)*.
- **`nx_extensions/bmssp.py`**: Python prototype of Bounded Multi-Source Shortest Path (`bmssp_shortest_paths`) from *Duan et al. (arXiv:2504.17033v2, 2025)*.
- **`benchmark.py`**: Generates **Grid**, **Erdős–Rényi**, and **Scale-Free** graphs and benchmarks Dijkstra, A*, SMA*, `KSSP_LL_Heap` ($k=3$), and `BMSSP` on runtime (ms), peak memory (KB via `tracemalloc`), and optimality.
- **`advisor.jac`**: Jac Object-Spatial Programming (`TopologyNode`, `AlgorithmMetric`, `BenchmarkAdvisor` walker) + `byllm` advisor (`recommend_all_with_llm`) that analyzes the empirical curves and recommends the best algorithm per topology (with a local deterministic fallback).

## Quickstart

```bash
cd sp_sandbox
PYTHONPATH=. .venv/bin/pytest -v
.venv/bin/python benchmark.py
ADVISOR_MODE=local .venv/bin/jac run advisor.jac
# Or with a live Gemini / OpenAI key:
.venv/bin/jac run advisor.jac
```

## Contributing `KSSP_LL_Heap` / `SMA*` to NetworkX (PR Checklist)

Following *Cruz et al. (Applied Sciences, 2025)* (`applsci-15-08273.pdf`):
1. **Target module in `networkx`:**
   - `KSSP_LL_Heap` -> `networkx/algorithms/simple_paths.py` (alongside `shortest_simple_paths` / Yen's algorithm)
   - `SMA*` -> `networkx/algorithms/shortest_paths/astar.py`
2. **Conventions already matched here:**
   - Standard `(G, source, target, weight="weight", heuristic=None)` signatures
   - Standard `nx.NodeNotFound`, `nx.NetworkXNoPath`, and `ValueError` exceptions
   - NumPy-style docstrings and pure-Python `heapq` (zero external dependencies)
3. **Next steps before opening a PR:**
   - Add `@nx._dispatchable(edge_attrs="weight")` decorators (NetworkX 3.x dispatch protocol)
   - Add multi-graph and `weight=callable` edge-case tests in `networkx/algorithms/.../tests/`
   - Include benchmark comparison against `nx.shortest_simple_paths` (Yen's) on sparse road/scale-free graphs.
