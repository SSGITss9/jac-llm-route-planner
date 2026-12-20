"""Tests for the scoring in routes/talk_eval.py (item 1.6). No model or map files needed."""

from __future__ import annotations

from routes import talk_eval as E
from test_planner import KEY, city  # noqa: F401  (synthetic city fixture)


def test_route_case_scored_field_by_field(city):
    case = {"id": "t1", "expect": {"city": KEY, "origin": "Corner Cafe", "destination": "Main St",
                                   "optimise": "fastest", "alternatives": 0}}
    good = {"ok": True, "parsed_by": "model", "explained_by": "model", "verification": {"ok": True},
            "request": {"city": KEY, "origin": "corner cafe", "destination": "Main St", "optimise": "fastest", "alternatives": 0}}
    s = E.score_row(case, good)
    assert s["correct"] and all(s["fields"].values())
    bad = dict(good, request=dict(good["request"], optimise="shortest", destination="Nowhere"))
    s = E.score_row(case, bad)
    assert not s["correct"] and not s["fields"]["optimise"] and not s["fields"]["destination"] and s["fields"]["origin"]


def test_refusal_case_must_not_produce_a_route():
    case = {"id": "t2", "fail": "destination"}
    assert E.score_row(case, {"ok": False})["correct"]
    assert not E.score_row(case, {"ok": True})["correct"]


def test_frozen_case_file_is_well_formed():
    cases = E.load_cases()
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids)) >= 30
    for c in cases:
        assert ("expect" in c) != ("fail" in c)
        if "expect" in c:
            assert {"city", "origin", "destination", "optimise", "alternatives"} <= set(c["expect"])
            assert set(c["expect"]) <= {"city", "origin", "destination", "optimise", "alternatives",
                                        "stops", "return_to_start", "keep_order"}


def test_gold_parse_repeats_and_explain_scoring(city, tmp_path):
    """Phase 2.5 runs: gold parse (no parse model), 3 runs per request, refusals skipped; then scored."""
    import json
    from routes import explain_eval as X
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps({"cases": [
        {"id": "g1", "text": "Corner Cafe to Main St", "expect": {"city": KEY, "origin": "Corner Cafe",
         "destination": "Main St", "optimise": "fastest", "alternatives": 0}},
        {"id": "g2", "text": "to Nowhere", "fail": "destination"}]}))
    replies = iter(["It is 9 km via Station Road.", "Still 9 km.",          # run 1: wrong twice -> template
                    "A short drive along Main St; free-flow, not live traffic.",  # run 2: first try fine
                    "It is 9 km.", "A short drive; free-flow estimate."])   # run 3: fixed on retry
    out = E.run(lambda t: (_ for _ in ()).throw(AssertionError("parse model must not be called")),
                lambda f, fb: next(replies), [], "fake", cases_path=cases,
                out_path=tmp_path / "x.jsonl", repeats=3, gold_parse=True)
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert [r["id"] for r in rows] == ["g1#r1", "g1#r2", "g1#r3"]
    assert [r["explained_by"] for r in rows] == ["template", "model", "model-retry"]
    s = X.score_file(out)
    assert s["explanations"] == 3 and s["requests"] == 1
    assert s["first_try_accepted"]["k"] == 1 and s["accepted_after_retry"]["k"] == 1 and s["template_used"]["k"] == 1
    assert s["shown_verified"]["k"] == 3
    assert (tmp_path / "x.explain_rows.csv").exists() and (tmp_path / "x.explain_summary.json").exists()
