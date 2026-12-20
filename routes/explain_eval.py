"""Scoring of the Phase 2.5 explanation runs (3 runs per request, gold parse).

Input: one or more routes/results/talk_eval_*_explain-gold-x3.jsonl files (one per model).
For every explanation shown to the user it reports SURVIVAL and VOLUME together (as VERITYGATE
does): was the first try accepted, accepted after the one retry, or replaced by the template;
and how many facts the shown text carries (total distance, time, main roads, stops, warnings,
the free-flow caveat). The template's own explanation is scored the same way as a baseline.
First tries are also re-checked with the strict (exact-match) checker.

    .venv/bin/python -m routes.explain_eval routes/results/talk_eval_*explain-gold-x3.jsonl

Writes <file>.explain_rows.csv and <file>.explain_summary.json next to each input, and prints
a table. Pass rates carry Wilson 95% intervals; models are compared later on the same requests
(McNemar) from the row files.
"""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

from routes import planner as P
from routes import talk as T

_facts_cache: dict[str, dict] = {}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(100 * max(0.0, c - h), 1), round(100 * min(1.0, c + h), 1))


def facts_for(case_id: str, request: dict) -> dict:
    """Re-plan the (gold) request once per case; the planner is deterministic."""
    if case_id not in _facts_cache:
        q = request
        weight = "length" if q.get("optimise") == "shortest" else "travel_time"
        if q.get("stops"):
            stops = [q["origin"], *q["stops"]] + ([q["destination"]] if q.get("destination") else [])
            mode = "return" if q.get("return_to_start") else ("fixed_end" if q.get("destination") else "open")
            f = P.plan_trip(q["city"], stops, weight=weight, mode=mode, keep_order=q.get("keep_order", False))
        else:
            f = P.plan(q["city"], q["origin"], q["destination"], weight=weight, alternatives=q.get("alternatives", 0))
        _facts_cache[case_id] = P.facts_for_check(f)
    return _facts_cache[case_id]


def _has(text: str, label: str) -> bool:
    low = text.lower()
    return any(v.lower() in low for v in T._name_variants(label))


def volume(text: str, facts: dict) -> dict:
    """Which facts the text carries."""
    dist = tim = False
    for m in T._NUM_UNIT.finditer(text):
        raw, unit = m.group("num"), (m.group("unit") or "").lower()
        value = float(raw.replace(",", ""))
        dec = len(raw.split(".")[1]) if "." in raw else 0
        if unit in ("km", "kilometer", "kilometers", "kilometre", "kilometres"):
            dist |= T._close(value, [facts["distance_m"]], 1000.0, dec)
        elif unit in ("m", "meter", "meters", "metre", "metres"):
            dist |= T._close(value, [facts["distance_m"]], 1.0, dec) or T._close(value, [facts["distance_m"]], 1.0, -1)
        elif unit.startswith(("minute", "min")):
            tim |= T._close(value, [facts["travel_time_s"]], 60.0, dec)
    if facts.get("trip"):
        roads = list(dict.fromkeys(r["road"] for leg in facts.get("legs", []) for r in leg.get("main_roads", [])))
        stops = list(facts.get("stops_in_order", []))[1:]
        if facts.get("mode") == "return" and stops and stops[-1] == facts["stops_in_order"][0]:
            stops = stops[:-1]
    else:
        roads, stops = [r["road"] for r in facts.get("main_roads", [])], []
    warns = facts.get("warnings", [])
    return {
        "distance": dist, "time": tim,
        "roads_named": sum(_has(text, r) for r in roads), "roads_available": len(roads),
        "stops_named": sum(_has(text, s) for s in stops), "stops_total": len(stops),
        "warnings_named": sum(T._mentions(text, w) for w in warns), "warnings_total": len(warns),
        "free_flow": bool(re.search(r"free[- ]flow|not live traffic|no live traffic", text, re.I)),
        "words": len(text.split()),
    }


def score_file(path: Path) -> dict:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    out, templates = [], {}
    for r in rows:
        if not r.get("ok") or not r.get("request"):
            out.append({"id": r.get("id"), "case": r.get("case"), "rep": r.get("rep"), "explained_by": "none",
                        "crash": r.get("crash") or "; ".join(r.get("problems") or [])})
            continue
        case = r.get("case") or r["id"].split("#")[0]
        f = facts_for(case, r["request"])
        first = (r.get("attempts") or [{}])[0]
        first_text = first.get("text", "")
        tol = T.verify_explanation(first_text, f) if first_text else {"ok": False, "problems": ["no text"]}
        strict = T.verify_explanation(first_text, f, strict=True) if first_text else {"ok": False, "problems": []}
        shown = r.get("explanation") or ""
        v = volume(shown, f)
        if case not in templates:
            templates[case] = volume(T.template_explanation(f), f)
        calls = [c for c in r.get("calls", []) if c.get("seconds") is not None]
        by = r.get("explained_by")
        failed = [p for p in (r.get("verification") or {}).get("model_problems", []) if "model explain failed" in p]
        if by == "template" and failed and not r.get("attempts"):
            by = "error"                       # the model call itself failed: not a rejected explanation
        out.append({
            "id": r["id"], "case": case, "rep": r.get("rep"), "trip": bool(f.get("trip")),
            "explained_by": by, "error": "; ".join(failed)[:300],
            "first_try_ok": tol["ok"], "first_try_problems": "; ".join(tol["problems"]),
            "first_try_strict_ok": strict["ok"],
            "shown_verified": bool((r.get("verification") or {}).get("ok")),
            "explain_calls": len(calls), "call_seconds": sum(c["seconds"] for c in calls),
            "completion_tokens": sum(c.get("completion_tokens") or 0 for c in calls),
            **{f"v_{k}": val for k, val in v.items()},
        })
    errors = [o for o in out if o["explained_by"] == "error"]
    good = [o for o in out if o["explained_by"] not in ("none", "error")]
    n = len(good)

    def pct(pred, xs=good):
        k = sum(1 for o in xs if pred(o))
        return {"k": k, "n": len(xs), "pct": round(100 * k / len(xs), 1) if xs else None, "ci95": wilson(k, len(xs))}

    def vol(xs, key):
        return round(statistics.mean(xs), 2) if xs else None

    model_shown = [o for o in good if o["explained_by"] in ("model", "model-retry")]
    tpl = list(templates.values())
    summary = {
        "label": rows[0].get("label") if rows else path.stem, "file": path.name,
        "explanations": n, "requests": len({o["case"] for o in good}), "failed_rows": len(out) - n - len(errors), "model_call_errors": len(errors),
        "first_try_accepted": pct(lambda o: o["explained_by"] == "model"),
        "accepted_after_retry": pct(lambda o: o["explained_by"] == "model-retry"),
        "template_used": pct(lambda o: o["explained_by"] == "template"),
        "shown_verified": pct(lambda o: o["shown_verified"]),
        "first_try_passes_strict": pct(lambda o: o["first_try_strict_ok"]),
        "first_try_passes_current_checker": pct(lambda o: o["first_try_ok"]),
        "volume_model_shown": {
            "n": len(model_shown),
            "distance_pct": pct(lambda o: o["v_distance"], model_shown)["pct"],
            "time_pct": pct(lambda o: o["v_time"], model_shown)["pct"],
            "free_flow_pct": pct(lambda o: o["v_free_flow"], model_shown)["pct"],
            "roads_named_mean": vol([o["v_roads_named"] for o in model_shown], "r"),
            "stops_named_share_trips": round(sum(o["v_stops_named"] for o in model_shown if o["trip"]) /
                                             max(1, sum(o["v_stops_total"] for o in model_shown if o["trip"])), 3),
            "warnings_named_share": round(sum(o["v_warnings_named"] for o in model_shown) /
                                          max(1, sum(o["v_warnings_total"] for o in model_shown)), 3),
            "words_mean": vol([o["v_words"] for o in model_shown], "w"),
        },
        "volume_template_baseline": {
            "n": len(tpl),
            "distance_pct": round(100 * sum(t["distance"] for t in tpl) / max(1, len(tpl)), 1),
            "time_pct": round(100 * sum(t["time"] for t in tpl) / max(1, len(tpl)), 1),
            "roads_named_mean": vol([t["roads_named"] for t in tpl], "r"),
            "words_mean": vol([t["words"] for t in tpl], "w"),
        },
        "seconds_per_explanation_median": round(statistics.median([o["call_seconds"] for o in good]), 2) if good else None,
        "output_tokens_per_explanation_median": statistics.median([o["completion_tokens"] for o in good]) if good else None,
        "first_try_problems": [{"id": o["id"], "problems": o["first_try_problems"]} for o in good if not o["first_try_ok"]],
    }
    base = path.with_suffix("")
    with open(f"{base}.explain_rows.csv", "w", newline="", encoding="utf-8") as fh:
        keys = sorted({k for o in out for k in o}, key=lambda k: (k not in ("id", "case", "rep"), k))
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(out)
    Path(f"{base}.explain_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


def print_summary(s: dict) -> None:
    f = lambda d: f"{d['pct']}% ({d['k']}/{d['n']}, 95% CI {d['ci95'][0]}-{d['ci95'][1]}%)" if d["n"] else "-"
    print(f"\n=== {s['label']}: {s['explanations']} explanations, {s['requests']} requests ===")
    print(f"First try accepted:   {f(s['first_try_accepted'])}")
    print(f"Accepted after retry: {f(s['accepted_after_retry'])}")
    print(f"Template used:        {f(s['template_used'])}")
    print(f"Shown and verified:   {f(s['shown_verified'])}")
    print(f"First try, re-checked now: {f(s['first_try_passes_current_checker'])}")
    print(f"First try, strict:    {f(s['first_try_passes_strict'])}")
    vm, vt = s["volume_model_shown"], s["volume_template_baseline"]
    print(f"Volume (model text shown): distance {vm['distance_pct']}%, time {vm['time_pct']}%, "
          f"roads {vm['roads_named_mean']}, stops {vm['stops_named_share_trips']}, warnings {vm['warnings_named_share']}, "
          f"free-flow {vm['free_flow_pct']}%, {vm['words_mean']} words")
    print(f"Volume (template):         distance {vt['distance_pct']}%, time {vt['time_pct']}%, "
          f"roads {vt['roads_named_mean']}, {vt['words_mean']} words")
    print(f"Speed: {s['seconds_per_explanation_median']} s and {s['output_tokens_per_explanation_median']} "
          f"output tokens per explanation (median)")
    if s["model_call_errors"]:
        print(f"Model calls that failed (not counted above): {s['model_call_errors']}")
    if s["failed_rows"]:
        print(f"Rows without an explanation: {s['failed_rows']}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print_summary(score_file(Path(p)))
