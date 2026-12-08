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
