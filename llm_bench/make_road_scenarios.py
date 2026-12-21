"""Make the frozen road-map advisor questions (Phase 2.2). No model, ~1 s.

    .venv/bin/python llm_bench/make_road_scenarios.py [--set v1|v2] [--force]

v2 (2026-12-16, made after the v1 runs): identical except that on the "many" and "approx" questions
the contraction-hierarchy row no longer carries the build fields (one_off_build_s,
build_included_in_query_time), which v1 runs showed some models misread as excluding CH. The "one"
questions keep them (there the build time is included). Output: llm_bench/scenarios_road_v2/.

Writes llm_bench/scenarios_road/<id>.json: 21 real (7 maps x 3 conditions), 7 shuffled, 7
counterfactual (Dijkstra made faster until it clearly wins, as in make_scenarios.py v1), and 21 closed-book probes (the real questions without numbers). Each file holds
the question the model sees ("question") and the reference answer computed by code ("reference")."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from road_common import CF_FRACTIONS, CF_TARGET, CONDITIONS, judge, per_pair  # noqa: E402

RESULTS = HERE.parent / "routes" / "results"
OUT = HERE / "scenarios_road"
MAPS = [("sugar_land", "length"), ("sugar_land", "travel_time"), ("manhattan", "length"),
        ("manhattan", "travel_time"), ("pune_central", "length"), ("pune_central", "travel_time"),
        ("chongqing_core", "travel_time")]


def rows_for(data: dict, condition: str, pairs: dict, scale: dict, version: str = "v1") -> list[dict]:
    """The candidate rows the model sees: one per eligible algorithm."""
    summ = {s["algorithm"]: s for s in data["summary"]}
    build_s = data["contraction_hierarchy"]["preprocessing_s"]
    rows = []
    for a, by_pair in pairs.items():
        vals = sorted(by_pair.values())
        p90 = vals[min(len(vals) - 1, int(round(0.9 * (len(vals) - 1))))]
        med = sorted(vals)[len(vals) // 2] if len(vals) % 2 else sum(sorted(vals)[len(vals) // 2 - 1:len(vals) // 2 + 1]) / 2
        row = {"algorithm": a, "median_ms_per_query": round(med, 3), "p90_ms_per_query": round(p90, 3),
               "routes_optimal_pct": summ[a]["optimal_pct"], "mean_gap_to_best_pct": summ[a]["mean_gap_pct"],
               "median_nodes_settled": summ[a].get("median_settled")}
        if a == "Contraction hierarchies" and (version == "v1" or condition == "one"):
            row["one_off_build_s"] = build_s
            row["build_included_in_query_time"] = condition == "one"
        rows.append(row)
    return rows


def question(data: dict, city: str, weight: str, condition: str, rows: list[dict] | None) -> dict:
    m = data["map"]
    q = {"map": m["label"], "intersections": m["nodes"], "road_segments": m["edges"],
         "cost": "distance (m)" if weight == "length" else "free-flow travel time",
         "task": "Find one shortest route between two points (point-to-point).",
         "condition": CONDITIONS[condition],
         "measured_on": f"{data['method']['pairs']} random trips on this map, median of {data['method']['repeats']} repeats each"}
    if rows is None:
        q["candidates"] = sorted({r for r in ["Dijkstra", "Bidirectional Dijkstra", "A*", "Contraction hierarchies"]}
                                 | ({"Weighted A* (w=2)", "Beam search (width 50)"} if condition == "approx" else set()))
        q["note"] = "No measurements are given. Answer from what you know."
    else:
        q["candidates"] = rows
    return q


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--set", default="v1", choices=["v1", "v2", "fresh"],
                    help="fresh: new trips (routes/results/road_fresh, seed 2027), v2 question rules; made 2026-12-20 "
                         "to test the frozen v4 format on questions it was not tuned on")
    a = ap.parse_args()
    OUT = HERE / {"v1": "scenarios_road", "v2": "scenarios_road_v2", "fresh": "scenarios_road_fresh"}[a.set]
    src = RESULTS / "road_fresh" if a.set == "fresh" else RESULTS
    rules = "v2" if a.set == "fresh" else a.set
    if OUT.exists() and any(OUT.glob("*.json")) and not a.force:
        raise SystemExit(f"{OUT} already has scenarios; they are frozen. Use --force only before any model run.")
    OUT.mkdir(exist_ok=True)
    rng = random.Random(2027 if a.set == "fresh" else 2026)
    made = []
    for city, weight in MAPS:
        data = json.loads((src / f"road_{city}_{weight}.json").read_text())
        base = f"{city}_{weight}"
        for cond in ("many", "one", "approx"):
            pairs = per_pair(data, cond)
            ref = judge(pairs)
            rows = rows_for(data, cond, pairs, {}, rules)
            made.append((f"real_{base}_{cond}", "real", cond, question(data, city, weight, cond, rows), ref, {}))
            made.append((f"probe_{base}_{cond}", "probe", cond, question(data, city, weight, cond, None), ref, {}))
            if cond == "many":
                shuffled = rows[:]
                while [r["algorithm"] for r in shuffled] == [r["algorithm"] for r in rows]:
                    rng.shuffle(shuffled)
                made.append((f"shuf_{base}_many", "shuffled", cond, question(data, city, weight, cond, shuffled), ref, {}))
                import statistics
                best_other = min(statistics.median(v.values()) for a, v in pairs.items() if a != CF_TARGET)
                target_med = statistics.median(pairs[CF_TARGET].values())
                for frac in CF_FRACTIONS:
                    scale = {CF_TARGET: best_other * frac / target_med}
                    cf_pairs = per_pair(data, cond, scale)
                    cf_ref = judge(cf_pairs)
                    if cf_ref["winner"] == CF_TARGET and cf_ref["clear"]:
                        break
                else:
                    raise RuntimeError(f"no clear counterfactual for {base}")
                cf_ref["real_winner"] = ref["winner"]
                cf_ref["fraction_of_best_other"] = frac
                made.append((f"cf_{base}_many", "counterfactual", cond,
                             question(data, city, weight, cond, rows_for(data, cond, cf_pairs, scale, rules)), cf_ref,
                             {"changed": CF_TARGET, "fraction_of_best_other": frac, "real_winner": ref["winner"]}))
    for sid, kind, cond, q, ref, cf in made:
        (OUT / f"{sid}.json").write_text(json.dumps(
            {"set": a.set, "id": sid, "kind": kind, "condition": cond, "question": q, "reference": ref, "counterfactual": cf},
            indent=1, ensure_ascii=False))
    print(f"{len(made)} scenarios in {OUT}")
    for sid, kind, cond, q, ref, cf in made:
        if kind in ("real", "counterfactual"):
            print(f"  {sid:42s} {ref['winner']:24s} clear={ref['clear']}  {ref['medians_ms']}")


if __name__ == "__main__":
    main()
