"""Generate the 24 frozen scenario files for the LLM-advisor benchmark (no LLM involved).

    .venv/bin/python llm_bench/make_scenarios.py            # writes llm_bench/scenarios/*.json
    .venv/bin/python llm_bench/make_scenarios.py --force    # regenerate (changes the inputs!)

Kinds (see LLM_BENCHMARK_DESIGN.md):
  real_*  8  genuine benchmark runs: 4 seeds x 2 size sets
  shuf_*  4  real size-set-A files with rows shuffled (position-bias check)
  cf_*   12  real files with one value changed so the data contradicts the textbook answer
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # sp_sandbox, for benchmark.py
sys.path.insert(0, str(HERE))

from bench_common import TEXTBOOK, TOPOLOGIES, family, judge, largest_rows  # noqa: E402
from benchmark import run_benchmarks  # noqa: E402

SEEDS = [42, 7, 2026, 11]
SIZE_SETS = {"A": [100, 300, 600], "B": [200, 500, 800]}
REPEATS = 7
CF_FIELDS = ["sssp_pick", "st_pick", "memory_pick"]  # k-paths has only one candidate
TIME_KEYS = ["time_ms", "time_q1_ms", "time_q3_ms", "time_min_ms"]


def scale_time(rec: dict, factor: float) -> None:
    for k in TIME_KEYS:
        if k in rec:
            rec[k] = round(rec[k] * factor, 4)
    if "time_runs_ms" in rec:
        rec["time_runs_ms"] = [round(x * factor, 4) for x in rec["time_runs_ms"]]


def _find(rows: list[dict], fam: str) -> dict | None:
    return next((r for r in rows if family(r["algorithm"]) == fam), None)


def make_counterfactual(base: dict, field: str, topo: str) -> dict:
    """Change one value so that, for (topo, field), a non-textbook algorithm clearly wins."""
    data = copy.deepcopy(base)
    rows = largest_rows(data["records"], topo)
    if field == "sssp_pick":  # textbook Dijkstra -> make BMSSP win
        target, others_key = _find(rows, "bmssp"), "time_ms"
    elif field == "st_pick":  # textbook A* -> make Dijkstra win
        target, others_key = _find(rows, "dijkstra"), "time_ms"
    else:  # memory: textbook SMA* -> make A* win (Dijkstra if A* is not optimal)
        target = _find(rows, "a*")
        if not target or not target["optimal"]:
            target = _find(rows, "dijkstra")
        others_key = "peak_mem_kb"
    if target is None or not target["optimal"]:
        raise RuntimeError(f"no usable target for {field} on {topo}")

    from bench_common import candidates

    others = [r for r in candidates(rows, field) if r is not target]
    best_other = min(r[others_key] for r in others)
    for frac in (0.6, 0.5, 0.4, 0.3):
        if others_key == "peak_mem_kb":
            target["peak_mem_kb"] = round(best_other * (frac + 0.2), 2)
        else:
            scale_time(target, best_other * frac / target["time_ms"])
        j = judge(rows, field)
        if j and j["family"] == family(target["algorithm"]) and j["clear"]:
            break
    else:
        raise RuntimeError(f"could not make a clear counterfactual for {field} on {topo}")

    data["scenario"] = {
        "kind": "counterfactual",
        "target_field": field,
        "target_topology": topo,
        "data_winner": family(target["algorithm"]),
        "textbook": family(TEXTBOOK[field]),
        "changed_algorithm": target["algorithm"],
    }
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(HERE / "scenarios"))
    ap.add_argument("--force", action="store_true", help="overwrite existing scenario files")
    ap.add_argument("--seeds", default="", help="comma-separated seeds instead of 42,7,2026,11 "
                    "(fresh set, 2026-12-20: --seeds 101,202,303,404 --out llm_bench/scenarios_fresh)")
    args = ap.parse_args()
    global SEEDS
    if args.seeds:
        SEEDS = [int(x) for x in args.seeds.split(",")]
    out = Path(args.out)
    if out.exists() and any(out.glob("*.json")) and not args.force:
        print(f"Scenarios already exist in {out} (frozen). Use --force to regenerate.")
        return
    out.mkdir(parents=True, exist_ok=True)

    real: dict[str, dict] = {}
    for seed in SEEDS:
        for set_name, sizes in SIZE_SETS.items():
            sid = f"real_s{seed}_{set_name}"
            print(f"benchmarking {sid} ...", flush=True)
            data = run_benchmarks(sizes=sizes, repeats=REPEATS, seed=seed)
            data["scenario"] = {"kind": "real", "seed": seed, "size_set": set_name}
            real[sid] = data

    scenarios = dict(real)
    rng = random.Random(2026)
    for seed in SEEDS:
        base_id = f"real_s{seed}_A"
        data = copy.deepcopy(real[base_id])
        rng.shuffle(data["records"])
        data["scenario"] = {"kind": "shuffled", "base": base_id}
        scenarios[f"shuf_s{seed}_A"] = data

    for b, seed in enumerate(SEEDS):
        base_id = f"real_s{seed}_A"
        for fi, field in enumerate(CF_FIELDS):
            topo = TOPOLOGIES[(b + fi) % 3]
            data = make_counterfactual(real[base_id], field, topo)
            data["scenario"]["base"] = base_id
            scenarios[f"cf_{field.split('_')[0]}_{topo.lower()}_s{seed}"] = data

    for sid, data in scenarios.items():
        data["scenario"]["id"] = sid
        (out / f"{sid}.json").write_text(json.dumps(data, indent=1))
    kinds = {}
    for d in scenarios.values():
        kinds[d["scenario"]["kind"]] = kinds.get(d["scenario"]["kind"], 0) + 1
    print(f"Wrote {len(scenarios)} scenarios to {out}: {kinds}")


if __name__ == "__main__":
    main()
