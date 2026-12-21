"""Comparative-claim check (claimcheck.compare) on every road-advisor reason (§7).

For each logged reason it reads the comparative ("X is faster than Y"), superlative ("X has the
smallest median") and attribution ("X (0.574 ms)") claims and checks them against the question's
own rows: median ms per query for comparisons, every number of a row for attribution. It also
runs the earlier heuristic (road_common.reason_contradicts_pick, the "reason calls another
algorithm fastest" metric) so the two can be compared reason by reason. No model, no maps:

    .venv/bin/python llm_bench/score_comparisons.py            # summary per results file
    .venv/bin/python llm_bench/score_comparisons.py --list     # also print every flagged reason

Writes llm_bench/results/road_comparisons.csv (one row per reason).
"""
from __future__ import annotations

import csv
import glob
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from claimcheck import check_comparisons  # noqa: E402
from road_common import _NAMES, canonical, reason_contradicts_pick  # noqa: E402

ALIASES = {name: pat for name, pat in _NAMES}
OTHER = r"gap|nodes|settled|build|optimal|p90|memory"   # measures other than median ms per query
SETS = {"road_": "scenarios_road", "road_v2_": "scenarios_road_v2", "road_fresh_": "scenarios_road_fresh"}


def scenario_dir(fname: str) -> str:
    for prefix in ("road_fresh_", "road_v2_", "road_"):
        if fname.startswith(prefix):
            return SETS[prefix]
    raise ValueError(fname)


def main() -> None:
    listing = "--list" in sys.argv
    rows_out, summary = [], []
    for path in sorted(glob.glob(str(HERE / "results" / "road_*.jsonl"))):
        fname = Path(path).name
        if ".pilot" in fname:
            continue
        scen_dir = HERE / scenario_dir(fname)
        n = flagged = old_flag = both = only_new = only_old = 0
        kinds = {"comparative": 0, "superlative": 0, "attribution": 0}
        for rec in map(json.loads, open(path)):
            reason, sid = rec.get("reason") or "", rec["scenario"]
            if rec.get("outcome") != "ok" or sid.startswith("probe_") or not reason:
                continue
            scen = json.loads((scen_dir / f"{sid}.json").read_text())
            rows = scen["question"]["candidates"]
            values = {r["algorithm"]: r["median_ms_per_query"] for r in rows}
            attr = {r["algorithm"]: [v for v in r.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
                    for r in rows}
            aliases = {k: v for k, v in ALIASES.items() if k in values}
            claims = check_comparisons(reason, values, aliases, lower_is_better=True, attribution_values=attr,
                                       other_measures=OTHER)
            bad = [c for c in claims if not c.ok]
            pick = canonical(rec.get("pick") or "")
            old = bool(reason_contradicts_pick(reason, pick))
            n += 1
            flagged += bool(bad)
            old_flag += old
            both += bool(bad) and old
            only_new += bool(bad) and not old
            only_old += old and not bad
            for c in bad:
                kinds[c.kind] += 1
            rows_out.append({"file": fname, "scenario": sid, "repeat": rec.get("repeat"), "pick": pick,
                             "claims_read": len(claims), "false_claims": len(bad),
                             "kinds": ";".join(sorted({c.kind for c in bad})), "old_heuristic": int(old),
                             "why": " | ".join(c.why for c in bad), "reason": reason})
            if listing and (bad or old):
                print(f"{fname} {sid} r{rec.get('repeat')} pick={pick} new={len(bad)} old={int(old)}")
                for c in bad:
                    print("    -", c.kind, ":", c.why)
                print("    >", reason[:300].replace("\n", " "))
        summary.append((fname, n, flagged, old_flag, both, only_new, only_old, kinds))
    out = HERE / "results" / "road_comparisons.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    print(f"{'results file':58s} {'reasons':>7} {'new':>4} {'old':>4} {'both':>4} {'new only':>8} {'old only':>8}  false claims by kind")
    for fname, n, fl, of, b, on, oo, k in summary:
        print(f"{fname:58s} {n:7d} {fl:4d} {of:4d} {b:4d} {on:8d} {oo:8d}  {k}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
