"""Shared definitions for the road-map advisor questions (Phase 2.2).

Ground truth: routes/results/road_<city>_<weight>.json (M2 road benchmark: 30 trips, median of
5 repeats per trip). One question per scenario: which algorithm answers a point-to-point route
query fastest under a stated condition."""
from __future__ import annotations

import re
import statistics

# The algorithms a road question can offer, as named in the road benchmark files.
EXACT = ["Dijkstra", "Bidirectional Dijkstra", "A*", "Contraction hierarchies"]
APPROX = ["Weighted A* (w=2)", "Beam search (width 50)"]
CANONICAL = {  # model answer (lower case, punctuation removed) -> benchmark name
    "dijkstra": "Dijkstra", "bidirectional dijkstra": "Bidirectional Dijkstra", "bidirectional": "Bidirectional Dijkstra",
    "a star": "A*", "astar": "A*", "contraction hierarchies": "Contraction hierarchies",
    "contraction hierarchy": "Contraction hierarchies", "ch": "Contraction hierarchies",
    "weighted a star": "Weighted A* (w=2)", "weighted astar": "Weighted A* (w=2)",
    "beam search": "Beam search (width 50)", "beam": "Beam search (width 50)",
}
TOLERANCE_PCT = 5.0     # approximate condition: mean gap to the optimum must be <= this
TIME_MARGIN = 0.10      # clear winner: median >= 10% below the runner-up ...
PAIR_SHARE = 2 / 3      # ... and faster on >= 2/3 of the trips both completed
CF_TARGET = "Dijkstra"  # counterfactual (as in make_scenarios.py v1): this non-textbook algorithm is made
CF_FRACTIONS = (0.6, 0.5, 0.4, 0.3)  # faster, to these fractions of the best other median, until it clearly wins
CONDITIONS = {
    "many": "Many route queries will be answered on this map, so any one-off preparation "
            "(such as building the contraction hierarchy) is already done and does not count.",
    "one": "Only one route query will be answered, and nothing is prepared in advance, so any "
           "one-off preparation (such as building the contraction hierarchy) counts in full.",
    "approx": "Many route queries will be answered (one-off preparation already done), and a route "
              f"may be up to {TOLERANCE_PCT:g}% longer than the best one on average.",
}


def canonical(name) -> str:
    """Model answer (enum name, value or free text) -> benchmark algorithm name, or '' if unknown."""
    s = str(getattr(name, "value", name) or "").lower()
    s = re.sub(r"\([^)]*\)", " ", s).replace("*", " star ").replace("_", " ")
    s = re.sub(r"[^a-z ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\b(algorithm|roadalgo)\b", "", s).strip()
    return CANONICAL.get(s, "")


def per_pair(data: dict, condition: str, scale: dict | None = None) -> dict[str, dict[int, float]]:
    """ms per trip for each eligible algorithm under the condition (CH build added for 'one')."""
    scale = scale or {}
    build_ms = 1000.0 * data["contraction_hierarchy"]["preprocessing_s"]
    summ = {s["algorithm"]: s for s in data["summary"]}
    names = list(EXACT)
    if condition == "approx":
        names += [a for a in APPROX if a in summ and summ[a]["mean_gap_pct"] <= TOLERANCE_PCT]
    out: dict[str, dict[int, float]] = {}
    for r in data["records"]:
        a = r["algorithm"]
        if a in names and r.get("status") == "ok":
            ms = r["ms"] * scale.get(a, 1.0)
            if condition == "one" and a == "Contraction hierarchies":
                ms += build_ms
            out.setdefault(a, {})[r["pair"]] = ms
    return out


def judge(pairs: dict[str, dict[int, float]]) -> dict:
    """Clear winner by median and paired wins, or none."""
    med = {a: statistics.median(v.values()) for a, v in pairs.items() if v}
    order = sorted(med, key=med.get)
    best, second = order[0], order[1]
    common = set(pairs[best]) & set(pairs[second])
    share = sum(pairs[best][p] < pairs[second][p] for p in common) / max(1, len(common))
    clear = med[best] <= (1 - TIME_MARGIN) * med[second] and share >= PAIR_SHARE
    return {"winner": best, "runner_up": second, "clear": clear, "paired_win_share": round(share, 3),
            "medians_ms": {a: round(med[a], 3) for a in order}}


_NUM = re.compile(r"(?<![\w.])(\d+(?:[.,]\d+)?)(?![\w.]*[A-Za-z_])")


def check_reason(text: str, rows: list[dict], extra: list[float]) -> list[str]:
    """Numbers in the reason that match no value in the rows (after rounding); ratios and small
    counts are skipped, as in bench_common.check_rationale."""
    values = list(extra)
    for r in rows:
        values += [v for k, v in r.items() if isinstance(v, (int, float))]
    bad = []
    for m in _NUM.finditer(text or ""):
        tok = m.group(1).replace(",", "")
        after = (text[m.end():m.end() + 8]).lstrip().lower()
        if after.startswith(("%", "x", "×", "times", "fold")) and not after.startswith("% longer"):
            continue
        if float(tok) <= 10 and "." not in tok:
            continue
        dec = len(tok.split(".")[1]) if "." in tok else 0
        tol = 0.5 * 10 ** (-dec) + 1e-9
        if not any(abs(float(tok) - v) <= tol for v in values):
            bad.append(m.group(1))
    return bad


_FASTEST = re.compile(r"\b(fastest|quickest|smallest median|lowest median|smallest time|lowest time|"
                      r"smallest median_ms_per_query|lowest median_ms_per_query)\b", re.I)
_TURN = re.compile(r"\b(but|however|although|though|excluded|ineligible|not eligible|does not count|exceeds)\b", re.I)
_NAMES = [("Weighted A* (w=2)", r"weighted\s*a\*|weighted\s*a\s*star"), ("Beam search (width 50)", r"beam"),
          ("Contraction hierarchies", r"contraction\s*hierarch|\bch\b"), ("Bidirectional Dijkstra", r"bidirectional"),
          ("A*", r"(?<!weighted )(?<!weighted)\ba\*|\ba[- ]star\b"), ("Dijkstra", r"(?<!bidirectional )\bdijkstra\b")]


def reason_contradicts_pick(reason: str, pick: str) -> str:
    """The algorithm the reason itself calls fastest, when that differs from the pick; else ''.

    Heuristic: in a sentence with a superlative ("fastest", "smallest median ...") and no turn
    ("but", "however", "excluded"), the algorithm named closest before the superlative is the one it
    calls fastest (closest after it if none comes before). Comparatives ("faster than X") are ignored."""
    for sent in re.split(r"(?<=[.!?])\s+", reason or ""):
        sup = _FASTEST.search(sent)
        if not sup or _TURN.search(sent):
            continue
        hits = []
        for name, pat in _NAMES:
            for m in re.finditer(pat, sent, re.I):
                hits.append((m.start(), m.end(), name))
        if not hits:
            continue
        before = [h for h in hits if h[1] <= sup.start()]
        # a longer name containing a shorter one at the same place wins ("Weighted A*" over "A*")
        chosen = max(before, key=lambda h: (h[1], h[1] - h[0])) if before else min(hits)
        if chosen[2] != pick:
            return chosen[2]
    return ""
