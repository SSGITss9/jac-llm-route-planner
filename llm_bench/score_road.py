"""Score the road-map advisor runs (Phase 2.2).

    .venv/bin/python llm_bench/score_road.py [--set v1|v2|v2rf]
v1: results/road_*.jsonl (not road_v2_*) -> road_summary.*, road_mcnemar.csv
v2: results/road_v2_*.jsonl (not road_v2_rf_*) -> road_v2_summary.*, road_v2_mcnemar.csv
v2rf: results/road_v2_rf_*.jsonl (v2 questions, reason written before the pick) -> road_v2_rf_*"""
from __future__ import annotations

import csv
import itertools
import json
import statistics
import sys
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bench_common import wilson  # noqa: E402
from road_common import canonical, check_reason, reason_contradicts_pick  # noqa: E402

SET = sys.argv[sys.argv.index("--set") + 1] if "--set" in sys.argv else "v1"
if SET not in ("v1", "v2", "v2rf", "v2rft0", "freshrft0"):
    raise SystemExit("--set must be v1, v2, v2rf (reason first) or v2rft0 (reason first, temperature 0)")
SCEN = {p.stem: json.loads(p.read_text())
        for p in sorted((HERE / ("scenarios_road" if SET == "v1" else "scenarios_road_fresh" if SET.startswith("fresh")
                             else "scenarios_road_v2")).glob("*.json"))}


def share(k: int, n: int) -> dict:
    ci = wilson(k, n)
    return {"k": k, "n": n, "pct": round(100 * k / n, 1) if n else None,
            "ci95": [round(100 * ci[0], 1), round(100 * ci[1], 1)] if ci else None}


def rows_of(scen: dict) -> list[dict]:
    c = scen["question"]["candidates"]
    return c if c and isinstance(c[0], dict) else []


def score_file(path: Path) -> tuple[dict, dict]:
    recs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    recs = [r for r in recs if r.get("scenario") in SCEN and not r.get("pilot")]
    graded = {}
    for r in recs:
        s = SCEN[r["scenario"]]
        if r.get("outcome") != "ok":
            graded[(r["scenario"], r["repeat"])] = {"kind": s["kind"], "failed": True}
            continue
        pick = canonical(r.get("pick"))
        cands = [x["algorithm"] for x in rows_of(s)] or s["question"]["candidates"]
        ref = s["reference"]
        g = {"kind": s["kind"], "condition": s["condition"], "failed": False, "pick": pick,
             "eligible": pick in cands, "clear": ref["clear"], "correct": pick == ref["winner"],
             "seconds": sum(c.get("seconds") or 0 for c in r.get("calls", [])),
             "tokens": sum(c.get("completion_tokens") or 0 for c in r.get("calls", []))}
        if s["kind"] == "counterfactual":
            g["follows_data"] = pick == ref["winner"]
            g["textbook"] = pick == ref["real_winner"]
        if rows_of(s):
            extra = [s["question"]["intersections"], s["question"]["road_segments"], 30, 5]
            g["unverified_numbers"] = check_reason(r.get("reason", ""), rows_of(s), extra)
            g["reason_contradicts_pick"] = bool(reason_contradicts_pick(r.get("reason", ""), pick))
        graded[(r["scenario"], r["repeat"])] = g
    ok = [g for g in graded.values() if not g["failed"]]
    measured = [g for g in ok if g["kind"] in ("real", "shuffled", "counterfactual")]
    clear = [g for g in measured if g["clear"]]
    by_cond = {c: share(sum(g["correct"] for g in clear if g["condition"] == c and g["kind"] == "real"),
                        sum(1 for g in clear if g["condition"] == c and g["kind"] == "real"))
               for c in ("many", "one", "approx")}
    cf = [g for g in ok if g["kind"] == "counterfactual"]
    probes = [g for g in ok if g["kind"] == "probe"]
    with_reason = [g for g in measured if "unverified_numbers" in g]
    # consistency: same pick on all repeats of a measured scenario
    picks: dict[str, set] = {}
    for (sid, _), g in graded.items():
        if not g["failed"] and g["kind"] != "probe":
            picks.setdefault(sid, set()).add(g["pick"])
    model = recs[0]["model"] if recs else path.stem
    summary = {
        "model": model, "file": path.name, "calls": len(recs), "failed_calls": len(graded) - len(ok),
        "clear_pick_accuracy": share(sum(g["correct"] for g in clear), len(clear)),
        "real_by_condition": by_cond,
        "shuffled_accuracy": share(sum(g["correct"] for g in clear if g["kind"] == "shuffled"),
                                   sum(1 for g in clear if g["kind"] == "shuffled")),
        "counterfactual_follows_data": share(sum(g["follows_data"] for g in cf), len(cf)),
        "counterfactual_textbook": share(sum(g["textbook"] for g in cf), len(cf)),
        "eligibility_errors": share(sum(not g["eligible"] for g in measured), len(measured)),
        "consistent_scenarios": share(sum(len(v) == 1 for v in picks.values()), len(picks)),
        "reason_verified": share(sum(not g["unverified_numbers"] for g in with_reason), len(with_reason)),
        "reason_calls_another_fastest": share(sum(g["reason_contradicts_pick"] for g in with_reason), len(with_reason)),
        "probe_matches_measured_answer": share(sum(g["correct"] for g in probes), len(probes)),
        "probe_picks": {p: sum(g["pick"] == p for g in probes) for p in sorted({g["pick"] for g in probes})},
        "seconds_per_call_median": round(statistics.median([g["seconds"] for g in ok]), 2) if ok else None,
        "output_tokens_per_call_median": statistics.median([g["tokens"] for g in ok]) if ok else None,
    }
    return summary, graded


def mcnemar(a: dict, b: dict) -> dict:
    keys = [k for k in a if k in b and not a[k]["failed"] and not b[k]["failed"]
            and a[k]["kind"] != "probe" and a[k]["clear"]]
    x = sum(a[k]["correct"] and not b[k]["correct"] for k in keys)
    y = sum(b[k]["correct"] and not a[k]["correct"] for k in keys)
    n = x + y
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)
    return {"pairs": len(keys), "a_only": x, "b_only": y, "p_exact": round(p, 4)}


def main() -> None:
    pat = {"v1": "road_*.jsonl", "v2": "road_v2_*.jsonl", "v2rf": "road_v2_rf_*.jsonl",
           "v2rft0": "road_v2_rf_t0_*.jsonl", "freshrft0": "road_fresh_rf_t0_*.jsonl"}[SET]
    files = sorted((HERE / "results").glob(pat))
    files = [f for f in files if ".pilot" not in f.name
             and (SET != "v1" or not f.name.startswith(("road_v2_", "road_fresh_")))
             and (SET != "v2" or not f.name.startswith("road_v2_rf_"))
             and (SET != "v2rf" or not f.name.startswith("road_v2_rf_t"))]
    prefix = {"v1": "road", "v2": "road_v2", "v2rf": "road_v2_rf", "v2rft0": "road_v2_rf_t0", "freshrft0": "road_fresh_rf_t0"}[SET]
    if not files:
        raise SystemExit("No road results yet.")
    out, graded = [], {}
    for f in files:
        s, g = score_file(f)
        out.append(s)
        graded[s["model"] + (" think-off" if "think-off" in f.name else "")] = g
        fmt = lambda d: f"{d['pct']}% ({d['k']}/{d['n']}; {d['ci95'][0]}-{d['ci95'][1]})" if d["n"] else "-"
        print(f"\n=== {s['model']} ({f.name}) ===")
        print(f"Clear-pick accuracy: {fmt(s['clear_pick_accuracy'])}")
        print("  real by condition: " + ", ".join(f"{c} {fmt(v)}" for c, v in s["real_by_condition"].items()))
        print(f"  shuffled: {fmt(s['shuffled_accuracy'])}")
        print(f"Counterfactual: follows data {fmt(s['counterfactual_follows_data'])}, textbook {fmt(s['counterfactual_textbook'])}")
        print(f"Eligibility errors: {fmt(s['eligibility_errors'])}; consistent: {fmt(s['consistent_scenarios'])}")
        print(f"Reason verified: {fmt(s['reason_verified'])}; reason calls another algorithm fastest: {fmt(s['reason_calls_another_fastest'])}")
        print(f"Closed-book probe matches the measured answer: {fmt(s['probe_matches_measured_answer'])}  picks {s['probe_picks']}")
        print(f"Speed: {s['seconds_per_call_median']} s, {s['output_tokens_per_call_median']} output tokens per call (median)")
        if s["failed_calls"]:
            print(f"Failed calls: {s['failed_calls']}")
    (HERE / "results" / f"{prefix}_summary.json").write_text(json.dumps(out, indent=1))
    with open(HERE / "results" / f"{prefix}_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "clear_pick_pct", "many_pct", "one_pct", "approx_pct", "shuffled_pct", "cf_follows_data_pct",
                    "cf_textbook_pct", "eligibility_error_pct", "consistent_pct", "reason_verified_pct", "reason_contradicts_pct", "probe_pct",
                    "s_per_call", "tokens_per_call"])
        for s in out:
            w.writerow([s["model"], s["clear_pick_accuracy"]["pct"], *(s["real_by_condition"][c]["pct"] for c in ("many", "one", "approx")),
                        s["shuffled_accuracy"]["pct"], s["counterfactual_follows_data"]["pct"], s["counterfactual_textbook"]["pct"],
                        s["eligibility_errors"]["pct"], s["consistent_scenarios"]["pct"], s["reason_verified"]["pct"], s["reason_calls_another_fastest"]["pct"],
                        s["probe_matches_measured_answer"]["pct"], s["seconds_per_call_median"], s["output_tokens_per_call_median"]])
    with open(HERE / "results" / f"{prefix}_mcnemar.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["A", "B", "pairs", "A_only_correct", "B_only_correct", "p_exact"])
        for a, b in itertools.combinations(graded, 2):
            m = mcnemar(graded[a], graded[b])
            w.writerow([a, b, m["pairs"], m["a_only"], m["b_only"], m["p_exact"]])
            print(f"McNemar {a} vs {b}: {m}")


if __name__ == "__main__":
    main()
