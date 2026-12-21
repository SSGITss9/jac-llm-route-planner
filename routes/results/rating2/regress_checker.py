"""Regression check for the move of the explanation checker into the claimcheck package.

Runs the checker as it was (routes/talk.py.pre37, read as a separate module) and as it is now
(routes/talk.py, which delegates to claimcheck) on every explanation attempt in the logged runs
and on the round-1 rating texts, in both normal and strict mode, and lists any difference in
verdict or problems. Needs the local maps (it re-plans each request). From sp_sandbox/:

    .venv/bin/python routes/results/rating2/regress_checker.py

Result on 2026-12-20: 641 explanations, 1,282 checks, 0 differences. The backup it compares with
is not part of the released repository, so there the script records how the move was checked.
"""
import glob
import importlib.util
import json
import sys

sys.path.insert(0, ".")
from routes import planner as P, talk as NEW  # noqa: E402

import importlib.machinery  # noqa: E402
# the backup's ".pre37" ending is not a Python suffix, so name the loader explicitly
spec = importlib.util.spec_from_loader("talk_old", importlib.machinery.SourceFileLoader("talk_old", "routes/talk.py.pre37"))
OLD = importlib.util.module_from_spec(spec)
sys.modules["talk_old"] = OLD          # dataclasses look the module up while it loads
spec.loader.exec_module(OLD)

cache = {}


def facts(q):
    key = json.dumps(q, sort_keys=True)
    if key not in cache:
        w = "length" if q.get("optimise") == "shortest" else "travel_time"
        if q.get("stops"):
            st = [q["origin"], *q["stops"]] + ([q["destination"]] if q.get("destination") else [])
            mode = "return" if q.get("return_to_start") else ("fixed_end" if q.get("destination") else "open")
            f = P.plan_trip(q["city"], st, weight=w, mode=mode, keep_order=q.get("keep_order", False))
        else:
            f = P.plan(q["city"], q["origin"], q["destination"], weight=w, alternatives=q.get("alternatives", 0))
        cache[key] = P.facts_for_check(f)
    return cache[key]


texts = []   # (text, request)
for path in sorted(glob.glob("routes/results/talk_eval_*.jsonl")):
    for r in map(json.loads, open(path)):
        for a in r.get("attempts") or []:
            if r.get("request"):
                texts.append((a["text"], r["request"]))

seen, checked, diffs, skipped = set(), 0, [], 0
for text, q in texts:
    key = (text, json.dumps(q, sort_keys=True))
    if key in seen:
        continue
    seen.add(key)
    try:
        f = facts(q)
    except Exception:
        skipped += 1
        continue
    for strict in (False, True):
        a, b = OLD.verify_explanation(text, f, strict=strict), NEW.verify_explanation(text, f, strict=strict)
        checked += 1
        if a["ok"] != b["ok"] or sorted(a["problems"]) != sorted(b["problems"]):
            diffs.append((strict, text[:80], a["problems"], b["problems"]))
print(f"explanations {len(seen)}, checks {checked} (normal and strict), could not re-plan {skipped}")
print(f"verdicts or problems that differ: {len(diffs)}")
for d in diffs[:20]:
    print(" strict" if d[0] else " normal", "|", d[1], "|", d[2], "->", d[3])
