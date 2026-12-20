"""Evaluation of the talking route planner (PLAN item 1.6).

Runs the frozen request set in routes/talk_cases.json through talk.answer() and scores:
- parsing: did the request end up with the right city, places (resolved to the same map
  place as the expected one), fastest/shortest and number of alternatives; and was that
  the model's parse or the rule-based fallback;
- refusals: requests that must not produce a route (unknown place or city, not a route);
- explanations: written by the model first time, after a retry, or replaced by the
  template; all must pass the fact check; warnings added by code;
- speed and tokens per request.

Run through the Jac front end so the real models are used (one model at a time):
    PLAN_EVAL=1 PARSE_MODEL=openai/google/gemma-4-12b PARSE_API_BASE=http://127.0.0.1:1234/v1 \
        PYTHONPATH=. .venv/bin/jac run routes/planner_talk.jac
    PLAN_EVAL=1 PLAN_MODE=rules PYTHONPATH=. .venv/bin/jac run routes/planner_talk.jac      # baseline
Score again later without models:
    .venv/bin/python -m routes.talk_eval routes/results/talk_eval_<label>.jsonl
"""

from __future__ import annotations

import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

from routes import planner as P
from routes import talk as T

HERE = Path(__file__).resolve().parent
CASES = HERE / "talk_cases.json"
RESULTS = HERE / "results"


def safe_label(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_") or "run"


def load_cases(path: Path = CASES) -> list[dict]:
    cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
    # group by city so each map is loaded once (the map cache holds two cities)
    order = {"manhattan": 0, "sugar_land": 1, "pune_central": 2, "chongqing_core": 3}
    return sorted(cases, key=lambda c: order.get((c.get("expect") or {}).get("city") or c.get("default_city", ""), 9))


def run(parse_fn: Callable | None, explain_fn: Callable | None, call_log: list, label: str,
        cases_path: Path = CASES, out_path: Path | None = None, repeats: int = 1, gold_parse: bool = False) -> Path:
    """Answer every case (resuming a partial run) and append one JSON line per case.

    Phase 2.5 explanation runs: gold_parse=True skips the parse model (each route case's own
    `expect` request is used, so only the explanation step varies; refusal cases are skipped),
    and repeats=N answers each case N times, with ids "<case>#r1" .. "<case>#rN"."""
    out_path = out_path or RESULTS / f"talk_eval_{safe_label(label)}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                pass
    cases = load_cases(cases_path)
    if gold_parse:
        cases = [c for c in cases if "expect" in c]
    jobs = [(c, k) for c in cases for k in range(1, repeats + 1)]
    for i, (case, rep) in enumerate(jobs, 1):
        rid = f"{case['id']}#r{rep}" if (repeats > 1 or gold_parse) else case["id"]
        if rid in done:
            continue
        n_calls = len(call_log)
        t0 = time.monotonic()
        case_parse = (lambda t, c=case: dict(c["expect"])) if gold_parse else parse_fn
        try:
            a = T.answer(case["text"], case_parse, explain_fn, case.get("default_city", ""))
            row = {
                "ok": a.ok, "parsed_by": a.parsed_by, "request": a.request, "parse_problems": a.parse_problems,
                "model_request": a.model_request, "cue_changes": a.cue_changes,
                "problems": a.problems, "explained_by": a.explained_by, "explanation": a.explanation,
                "verification": a.verification, "attempts": a.attempts,
                "facts_summary": None if not a.facts else {
                    "distance_km": a.facts["distance_km"], "travel_time_min": a.facts["travel_time_min"],
                    "origin": a.facts["origin"]["label"], "destination": a.facts["destination"]["label"],
                    "warnings": a.facts["warnings"]},
            }
        except Exception as e:                      # never let one case stop the run
            row = {"ok": False, "crash": f"{type(e).__name__}: {e}"}
        row.update({"id": rid, "case": case["id"], "rep": rep, "label": label,
                    "seconds": round(time.monotonic() - t0, 2), "calls": call_log[n_calls:]})
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  [{i}/{len(jobs)}] {rid}: ok={row['ok']} parsed_by={row.get('parsed_by')} "
              f"explained_by={row.get('explained_by')} {row['seconds']} s", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
_resolved: dict[tuple[str, str], str | None] = {}


def _place(city: str, name: str) -> str | None:
    """The map place a name resolves to (its label), or None."""
    key = (city, name)
    if key not in _resolved:
        try:
            _resolved[key] = P.resolve_name(city, name).label
        except (P.PlannerError, ValueError, FileNotFoundError):
            _resolved[key] = None
    return _resolved[key]


def score_row(case: dict, row: dict) -> dict:
    s = _score_row(case, row)
    # The model's own reading, before the trip cue rules (logged since 2026-12-17): was it right?
    if s["kind"] == "route" and row.get("model_request") is not None:
        s["model_reading_correct"] = _score_row(case, {"ok": True, "request": row["model_request"]})["correct"]
        s["cue_changes"] = list(row.get("cue_changes") or [])
    return s


def _score_row(case: dict, row: dict) -> dict:
    s: dict[str, Any] = {"id": case["id"], "tags": case.get("tags", [])}
    if "fail" in case:
        s["kind"] = "refusal"
        s["correct"] = not row.get("ok")
        return s
    s["kind"] = "route"
    exp, got = case["expect"], row.get("request") or {}
    fields = {
        "city": got.get("city") == exp["city"],
        "optimise": got.get("optimise") == exp["optimise"],
        "alternatives": int(got.get("alternatives") or 0) == exp["alternatives"],
    }
    city = got.get("city") or exp["city"]
    for role in ("origin", "destination"):
        if role == "destination" and not exp[role]:              # trip that ends anywhere / returns
            fields[role] = not (got.get(role) or "").strip() or (
                exp.get("return_to_start") and _place(city, got[role]) == _place(exp["city"], exp["origin"]))
            continue
        want = _place(exp["city"], exp[role])
        have = _place(city, got.get(role) or "") if got.get(role) else None
        fields[role] = want is not None and have == want
    if exp.get("keep_order"):
        # with the order kept, "stops A, B; finish at C" and "stops A, B, C" are the same trip
        want_seq = [_place(exp["city"], x) for x in [*exp.get("stops", []), *([exp["destination"]] if exp["destination"] else [])]]
        have_seq = [_place(city, x) for x in [*(got.get("stops") or []), *([got["destination"]] if got.get("destination") else [])]]
        fields["destination"] = fields["stops"] = want_seq == have_seq
        fields["return_to_start"] = bool(got.get("return_to_start")) == bool(exp.get("return_to_start"))
        fields["keep_order"] = bool(got.get("keep_order"))
        s["fields"] = fields
        s["correct"] = bool(row.get("ok")) and all(fields.values())
        s["parsed_by"], s["explained_by"] = row.get("parsed_by"), row.get("explained_by")
        s["verified"] = bool((row.get("verification") or {}).get("ok"))
        s["warnings_added"] = False
        return s
    want_stops = sorted(filter(None, (_place(exp["city"], x) for x in exp.get("stops", []))))
    have_stops = sorted(filter(None, (_place(city, x) for x in (got.get("stops") or []))))
    fields["stops"] = want_stops == have_stops and len(have_stops) == len(got.get("stops") or [])
    if exp.get("stops"):
        fields["return_to_start"] = bool(got.get("return_to_start")) == bool(exp.get("return_to_start"))
        fields["keep_order"] = bool(got.get("keep_order")) == bool(exp.get("keep_order"))
    s["fields"] = fields
    s["correct"] = bool(row.get("ok")) and all(fields.values())
    s["parsed_by"] = row.get("parsed_by")
    s["explained_by"] = row.get("explained_by")
    s["verified"] = bool((row.get("verification") or {}).get("ok"))
    s["warnings_added"] = bool(row.get("explanation")) and any(
        w in row["explanation"] for w in ((row.get("facts_summary") or {}).get("warnings") or []))
    return s


def score(path: Path, cases_path: Path = CASES) -> dict:
    cases = {c["id"]: c for c in load_cases(cases_path)}
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r.get("id") in cases]
    scored = [score_row(cases[r["id"]], r) for r in rows]
    routes = [s for s in scored if s["kind"] == "route"]
    refusals = [s for s in scored if s["kind"] == "refusal"]
    secs = [r["seconds"] for r in rows]
    call_secs = [c["seconds"] for r in rows for c in r.get("calls", []) if c.get("seconds") is not None]
    out_tokens = [c["completion_tokens"] for r in rows for c in r.get("calls", []) if c.get("completion_tokens")]

    def share(xs, pred):
        return round(100.0 * sum(1 for x in xs if pred(x)) / len(xs), 1) if xs else None

    summary = {
        "label": rows[0].get("label") if rows else path.stem,
        "cases": len(rows),
        "route_cases": len(routes),
        "refusal_cases": len(refusals),
        "end_to_end_correct_pct": share(scored, lambda s: s["correct"]),
        "route_requests_correct_pct": share(routes, lambda s: s["correct"]),
        "parsed_by_model_pct": share(routes, lambda s: s["parsed_by"] == "model"),
        "model_parse_correct_pct": share(routes, lambda s: s["parsed_by"] == "model" and s["correct"]),
        "field_accuracy_pct": {f: share([s for s in routes if f in s["fields"]], lambda s, f=f: s["fields"][f])
                               for f in ("city", "origin", "destination", "optimise", "alternatives", "stops",
                                         "return_to_start", "keep_order")},
        "trip_requests_correct_pct": share([s for s in routes if "trip" in s["tags"]], lambda s: s["correct"]),
        "refusals_correct_pct": share(refusals, lambda s: s["correct"]),
        "explained_by_model_first_try_pct": share(routes, lambda s: s["explained_by"] == "model"),
        "explained_by_model_after_retry_pct": share(routes, lambda s: s["explained_by"] == "model-retry"),
        "explained_by_template_pct": share([s for s in routes if s["explained_by"]], lambda s: s["explained_by"] == "template"),
        "explanations_verified_pct": share([s for s in routes if s["explained_by"]], lambda s: s["verified"]),
        "seconds_per_request_median": round(statistics.median(secs), 2) if secs else None,
        "seconds_per_model_call_median": round(statistics.median(call_secs), 2) if call_secs else None,
        "output_tokens_per_call_median": statistics.median(out_tokens) if out_tokens else None,
        "model_reading_correct_pct": share([s for s in routes if "model_reading_correct" in s],
                                           lambda s: s["model_reading_correct"]),
        "cue_rules_changed": [s["id"] for s in routes if s.get("cue_changes")],
        "undone_by_cue_rules": [s["id"] for s in routes if s.get("model_reading_correct") and not s["correct"]],
        "crashes": sum(1 for r in rows if r.get("crash")),
        "wrong": [{"id": s["id"], "tags": s["tags"], **({"fields": {k: v for k, v in s["fields"].items() if not v}}
                                                         if s["kind"] == "route" else {"refused": False})}
                  for s in scored if not s["correct"]],
    }
    return summary


def print_summary(s: dict) -> None:
    print(f"\n=== Talking planner evaluation: {s['label']} ({s['cases']} cases) ===")
    print(f"End to end correct: {s['end_to_end_correct_pct']}%  "
          f"(route requests {s['route_requests_correct_pct']}%, refusals {s['refusals_correct_pct']}%)")
    print(f"Trip requests correct: {s['trip_requests_correct_pct']}%")
    print(f"Parsed by the model: {s['parsed_by_model_pct']}%  (model parse correct: {s['model_parse_correct_pct']}%)")
    print("Field accuracy: " + ", ".join(f"{k} {v}%" for k, v in s["field_accuracy_pct"].items()))
    print(f"Explanations: model first try {s['explained_by_model_first_try_pct']}%, after retry "
          f"{s['explained_by_model_after_retry_pct']}%, template {s['explained_by_template_pct']}%; "
          f"verified {s['explanations_verified_pct']}%")
    print(f"Speed: {s['seconds_per_request_median']} s per request (median), "
          f"{s['seconds_per_model_call_median']} s per model call, {s['output_tokens_per_call_median']} output tokens per call")
    if s.get("model_reading_correct_pct") is not None:
        print(f"Model's own reading correct (before trip cue rules): {s['model_reading_correct_pct']}%; "
              f"cue rules changed {s['cue_rules_changed'] or 'none'}; "
              f"correct reading undone by cue rules: {s['undone_by_cue_rules'] or 'none'}")
    if s["crashes"]:
        print(f"Crashes: {s['crashes']}")
    for w in s["wrong"]:
        print(f"  wrong: {w['id']} {w.get('fields') or 'not refused'} {w['tags']}")


def finish(path: Path, cases_path: Path = CASES) -> dict:
    s = score(path, Path(cases_path))
    print_summary(s)
    path.with_suffix(".summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    return s


if __name__ == "__main__":
    for p in sys.argv[1:] or sorted(RESULTS.glob("talk_eval_*.jsonl")):
        finish(Path(p))
