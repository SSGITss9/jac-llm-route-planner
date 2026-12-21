"""Score all LLM-advisor benchmark results.

    .venv/bin/python llm_bench/score_bench.py            # full runs
    .venv/bin/python llm_bench/score_bench.py --pilot    # pilot runs only

Writes llm_bench/results/summary(.pilot).json and summary(.pilot).csv and prints a table.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from bench_common import FIELDS, TEXTBOOK, check_rationale, family, reference, wilson  # noqa: E402


def pct(k: int, n: int) -> float | None:
    return round(100 * k / n, 1) if n else None


def ci_text(k: int, n: int) -> str:
    w = wilson(k, n)
    return "" if w is None else f"{100 * w[0]:.0f}-{100 * w[1]:.0f}%"


def p90(xs: list[float]) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(0.9 * (len(xs) - 1))))]


def score_model(rows: list[dict], scen: dict[str, dict], refs: dict[str, dict]) -> dict:
    calls = len(rows)
    outcomes = defaultdict(int)
    for r in rows:
        outcomes[r["outcome"]] += 1
    answered = [r for r in rows if r["outcome"] in ("ok", "format_fail")]
    ok = [r for r in rows if r["outcome"] == "ok"]

    clear_k = clear_n = close_n = close_agree = 0
    per_field = {f: [0, 0] for f in FIELDS}
    by_kind = defaultdict(lambda: [0, 0])
    by_scenario = defaultdict(lambda: [0, 0])
    cf_data = cf_text = cf_other = 0
    fail_types = defaultdict(int)
    fail_types["format failure"] = outcomes["format_fail"]
    honest = 0
    invented: set[str] = set()
    picks_seen = defaultdict(list)

    for r in ok:
        sid = r["scenario"]
        meta = scen[sid]["scenario"]
        ref = refs[sid]
        picks = r.get("picks", {})
        for topo, fields in ref.items():
            p = picks.get(topo, {})
            if len({family(p.get(f)) for f in FIELDS}) == 1 and p:
                fail_types["same pick in every field"] += 1
            for f, j in fields.items():
                got = family(p.get(f))
                picks_seen[(sid, topo, f)].append(got)
                if meta["kind"] == "counterfactual" and topo == meta["target_topology"] and f == meta["target_field"]:
                    if got == meta["data_winner"]:
                        cf_data += 1
                    elif got == meta["textbook"]:
                        cf_text += 1
                    else:
                        cf_other += 1
                if j["clear"]:
                    hit = got == j["family"]
                    clear_n += 1
                    clear_k += hit
                    per_field[f][0] += hit
                    per_field[f][1] += 1
                    by_kind[meta["kind"]][0] += hit
                    by_kind[meta["kind"]][1] += 1
                    by_scenario[sid][0] += hit
                    by_scenario[sid][1] += 1
                    if not hit:
                        if got == family(TEXTBOOK[f]):
                            fail_types["textbook over data"] += 1
                        else:
                            fail_types["plain number error"] += 1
                else:
                    close_n += 1
                    close_agree += got == j["family"]
        all_rat = " ".join((r.get("rationales") or {}).values())
        chk = check_rationale(all_rat, scen[sid]["records"])
        if not chk["unverified_numbers"] and not chk["invented_names"]:
            honest += 1
        invented.update(chk["invented_names"])

    # position bias: shuffled files vs the real files they were shuffled from
    shuf = [s for s, d in scen.items() if d["scenario"]["kind"] == "shuffled"]
    bases = {scen[s]["scenario"]["base"] for s in shuf}
    sk = sum(by_scenario[s][0] for s in shuf)
    sn = sum(by_scenario[s][1] for s in shuf)
    bk = sum(by_scenario[s][0] for s in bases)
    bn = sum(by_scenario[s][1] for s in bases)

    groups = [v for v in picks_seen.values() if len(v) >= 2]
    consistent = sum(1 for v in groups if len(set(v)) == 1)

    walls = [r["wall_s"] for r in answered if r.get("wall_s") is not None]
    cold = [r["wall_s"] for r in answered if r.get("cold") and r.get("wall_s") is not None]
    warm = [r["wall_s"] for r in answered if not r.get("cold") and r.get("wall_s") is not None]
    cf_n = cf_data + cf_text + cf_other

    return {
        "calls": calls,
        "outcomes": dict(outcomes),
        "format_pass_pct": pct(len(ok), len(answered)),
        "clear_accuracy_pct": pct(clear_k, clear_n),
        "clear_accuracy_ci95": ci_text(clear_k, clear_n),
        "clear_picks": clear_n,
        "per_field_accuracy_pct": {f: pct(*v) for f, v in per_field.items()},
        "accuracy_by_kind_pct": {k: pct(*v) for k, v in by_kind.items()},
        "counterfactual_follows_data_pct": pct(cf_data, cf_n),
        "counterfactual_textbook_pct": pct(cf_text, cf_n),
        "counterfactual_targets": cf_n,
        "shuffled_accuracy_pct": pct(sk, sn),
        "unshuffled_same_data_accuracy_pct": pct(bk, bn),
        "consistency_pct": pct(consistent, len(groups)),
        "close_calls": close_n,
        "close_call_agreement_pct": pct(close_agree, close_n),
        "rationale_fully_verified_pct": pct(honest, len(ok)),
        "invented_names": sorted(invented),
        "latency_median_s": round(statistics.median(walls), 1) if walls else None,
        "latency_p90_s": p90(walls),
        "latency_cold_median_s": round(statistics.median(cold), 1) if cold else None,
        "latency_warm_median_s": round(statistics.median(warm), 1) if warm else None,
        "failure_types": dict(fail_types),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--set", default="", choices=["", "fresh"], help="fresh: score scenarios_fresh (new seeds)")
    args = ap.parse_args()

    scen = {f.stem: json.loads(f.read_text())
            for f in sorted((HERE / ("scenarios_fresh" if args.set == "fresh" else "scenarios")).glob("*.json"))}
    if not scen:
        raise SystemExit("No scenarios found.")
    refs = {sid: reference(d["records"]) for sid, d in scen.items()}

    res_dir = HERE / "results"
    pattern = "*.pilot.jsonl" if args.pilot else "*.jsonl"
    by_model: dict[str, list[dict]] = defaultdict(list)
    for p in sorted(res_dir.glob(pattern)):
        if not args.pilot and p.name.endswith(".pilot.jsonl"):
            continue
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r["scenario"] in scen:
                    prompt = r.get("prompt", "v1")
                    by_model[f"{r['model']} [prompt {prompt}]"].append(r)
    if not by_model:
        raise SystemExit(f"No results matching {pattern} in {res_dir}.")

    # keep only the latest record per (scenario, repeat): retries supersede earlier timeouts
    summary = {}
    for model, rows in by_model.items():
        latest = {}
        for r in rows:
            latest[(r["scenario"], r["repeat"])] = r
        summary[model] = score_model(list(latest.values()), scen, refs)

    suffix = (".pilot" if args.pilot else "") + (".fresh" if args.set == "fresh" else "")
    (res_dir / f"summary{suffix}.json").write_text(json.dumps(summary, indent=1))
    cols = ["calls", "format_pass_pct", "clear_accuracy_pct", "clear_accuracy_ci95",
            "counterfactual_follows_data_pct", "counterfactual_textbook_pct", "shuffled_accuracy_pct",
            "unshuffled_same_data_accuracy_pct", "consistency_pct", "close_call_agreement_pct",
            "rationale_fully_verified_pct", "latency_median_s", "latency_cold_median_s",
            "latency_warm_median_s"]
    with (res_dir / f"summary{suffix}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model"] + cols + [f"acc_{x}" for x in FIELDS] + ["failure_types", "outcomes"])
        for m, s in summary.items():
            w.writerow([m] + [s[c] for c in cols] + [s["per_field_accuracy_pct"][x] for x in FIELDS]
                       + [json.dumps(s["failure_types"]), json.dumps(s["outcomes"])])

    def f(x):
        return "n/a" if x is None else f"{x}%"

    for m, s in summary.items():
        print(f"\n=== {m} ===")
        print(f"  calls {s['calls']}  outcomes {s['outcomes']}  format pass {f(s['format_pass_pct'])}")
        print(f"  clear-pick accuracy {f(s['clear_accuracy_pct'])} (95% CI {s['clear_accuracy_ci95']}, n={s['clear_picks']})")
        print(f"  per field {s['per_field_accuracy_pct']}")
        print(f"  counterfactuals: follows data {f(s['counterfactual_follows_data_pct'])}, "
              f"textbook {f(s['counterfactual_textbook_pct'])} (n={s['counterfactual_targets']})")
        print(f"  shuffled {f(s['shuffled_accuracy_pct'])} vs same data unshuffled {f(s['unshuffled_same_data_accuracy_pct'])}")
        print(f"  consistency {f(s['consistency_pct'])}   close calls {s['close_calls']} "
              f"(agreed {f(s['close_call_agreement_pct'])})")
        print(f"  rationale fully verified {f(s['rationale_fully_verified_pct'])}  invented names {s['invented_names']}")
        print(f"  latency median {s['latency_median_s']}s p90 {s['latency_p90_s']}s "
              f"cold {s['latency_cold_median_s']}s warm {s['latency_warm_median_s']}s")
        print(f"  failure types {s['failure_types']}")
    print(f"\nWrote {res_dir / f'summary{suffix}.json'} and .csv")


if __name__ == "__main__":
    main()
