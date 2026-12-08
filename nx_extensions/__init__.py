"""NetworkX-compatible extensions for shortest-path algorithms.

Implements:
- SMA* (Simplified Memory-Bounded A*) from Cruz et al. (Applied Sciences, 2025)
- KSSP_LL_Heap (Multi-destination k-simple shortest paths) from Udhayasekar et al. (Algorithms, 2024)
- BMSSP (Bounded Multi-Source Shortest Path prototype) from Duan et al. (STOC / arXiv:2504.17033, 2025)
"""

from .bmssp import bmssp_shortest_paths
from .kssp_ll_heap import k_simple_shortest_paths_ll
from .sma_star import sma_star_path, sma_star_path_length

__all__ = [
    "bmssp_shortest_paths",
    "k_simple_shortest_paths_ll",
    "sma_star_path",
    "sma_star_path_length",
]
