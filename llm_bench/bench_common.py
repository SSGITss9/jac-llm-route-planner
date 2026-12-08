"""Shared rules for the LLM-advisor benchmark: reference picks, close calls, rationale checks.

Mirrors `deterministic_picks` in advisor.jac (largest n per topology, optimal rows only,
point-to-point includes all-nodes algorithms, memory excludes KSSP).
"""

from __future__ import annotations

import math
import re
from typing import Any

FIELDS = ["sssp_pick", "st_pick", "kpaths_pick", "memory_pick"]
TOPOLOGIES = ["Grid", "Erdos-Renyi", "Scale-Free"]
TEXTBOOK = {"sssp_pick": "Dijkstra", "st_pick": "A*", "kpaths_pick": "KSSP_LL_Heap", "memory_pick": "SMA*"}
KNOWN_ALGOS = {"dijkstra", "a*", "sma*", "kssp_ll_heap", "kssp", "bmssp"}
# Schema field and topology names a rationale may legitimately quote.
ALLOWED_NAMES = KNOWN_ALGOS | {f.lower() for f in ["sssp_pick", "st_pick", "kpaths_pick", "memory_pick",
                                                     "erdos_renyi", "scale_free", "peak_mem_kb", "time_ms",
                                                     # prompt v3 input keys and their stems
                                                     "all_nodes_candidates", "point_to_point_candidates",
                                                     "k_paths_candidates", "memory_candidates",
                                                     "all_nodes_candidate", "point_to_point_candidate",
                                                     "k_paths_candidate", "memory_candidate",
                                                     "all_nodes", "point_to_point", "k_paths"]}

TIME_MARGIN = 0.10  # winner must beat runner-up by >= 10% (and IQRs must not overlap)
MEM_MARGIN = 0.05  # memory is a single deterministic measurement: >= 5% gap


def family(name: Any) -> str:
    """'SMA* (s-t, M=300)' -> 'sma*'; 'A*' -> 'a*'."""
    return str(name).strip().split(" ")[0].lower() if name else ""


def largest_rows(records: list[dict], topology: str) -> list[dict]:
    rows = [r for r in records if r["topology"] == topology]
    if not rows:
        return []
    n = max(r["nodes"] for r in rows)
    return [r for r in rows if r["nodes"] == n]


def candidates(rows: list[dict], field: str) -> list[dict]:
    ok = [r for r in rows if r["optimal"]]
    if field == "sssp_pick":
        return [r for r in ok if "SSSP" in r["algorithm"]]
    if field == "st_pick":
        return [r for r in ok if "SSSP" in r["algorithm"] or "(s-t" in r["algorithm"]]
    if field == "kpaths_pick":
        return [r for r in rows if "KSSP" in r["algorithm"]]
    if field == "memory_pick":
        return [r for r in ok if "KSSP" not in r["algorithm"]]
    raise ValueError(field)


def _metric(field: str) -> str:
    return "peak_mem_kb" if field == "memory_pick" else "time_ms"


def judge(rows: list[dict], field: str) -> dict | None:
    """Reference winner for one field, with a clear/close label."""
    cands = candidates(rows, field)
    if not cands:
        return None
    key = _metric(field)
    cands = sorted(cands, key=lambda r: r[key])
    win = cands[0]
    runner = cands[1] if len(cands) > 1 else None
    margin = None
    clear = True
    if runner is not None and field != "kpaths_pick":
        margin = (runner[key] - win[key]) / win[key] if win[key] > 0 else math.inf
        if field == "memory_pick":
            clear = margin >= MEM_MARGIN
        else:
            clear = margin >= TIME_MARGIN
            if clear and "time_q3_ms" in win and "time_q1_ms" in runner:
                clear = win["time_q3_ms"] < runner["time_q1_ms"]
    return {
        "winner": win["algorithm"],
        "family": family(win["algorithm"]),
        "runner_up": runner["algorithm"] if runner else None,
        "margin": None if margin is None else round(margin, 4),
        "clear": clear,
    }


def reference(records: list[dict]) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    for topo in TOPOLOGIES:
        rows = largest_rows(records, topo)
        if not rows:
            continue
        out[topo] = {}
        for field in FIELDS:
            j = judge(rows, field)
            if j:
                out[topo][field] = j
    return out


# ---------------------------------------------------------------- rationale checks

_NUM = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.]*[A-Za-z_])")
_UNDERSCORE_NAME = re.compile(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b")


def _matches(x_text: str, values: list[float]) -> bool:
    x = float(x_text)
    decimals = len(x_text.split(".")[1]) if "." in x_text else 0
    tol = 0.5 * 10 ** (-decimals) + 1e-9  # x is some input value rounded to x's precision
    return any(abs(x - v) <= tol for v in values)


def check_rationale(text: str, records: list[dict]) -> dict:
    """Numbers quoted that don't match any input value (after rounding), and invented algorithm names."""
    values: list[float] = []
    for topo in TOPOLOGIES:
        for r in largest_rows(records, topo):
            values += [r["time_ms"], r["peak_mem_kb"], r["nodes"]]
    values += [3, 300]  # k=3, M=300 appear in algorithm names
    unverified = []
    text = text or ""
    for m in _NUM.finditer(text):
        tok = m.group(1)
        after = text[m.end():m.end() + 7].lstrip().lower()
        if after.startswith(("%", "x", "×", "times", "fold")):
            continue  # derived ratios ("22% slower", "8x faster") are not quoted inputs
        if float(tok) <= 10 and "." not in tok:
            continue  # small counts ("3 topologies", "2x")
        if not _matches(tok, values):
            unverified.append(tok)
    invented = [w for w in _UNDERSCORE_NAME.findall(text or "") if w.lower() not in ALLOWED_NAMES]
    return {"unverified_numbers": unverified, "invented_names": invented}


# ---------------------------------------------------------------- statistics


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))
