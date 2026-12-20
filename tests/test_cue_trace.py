"""The model's own reading is logged before the trip cue rules, and the planner can set a
temperature (2026-12-17)."""
import json
from pathlib import Path

import pytest

from routes import talk as T
from routes import talk_eval as E
from routes import map_service as ms

ROOT = Path(__file__).resolve().parents[1]
# The repository ships no maps (CI); these tests need the Sugar Land map built locally.
needs_map = pytest.mark.skipif(not (ms.MAPS_DIR / "sugar_land.graphml").exists(), reason="Sugar Land map not built")
TJ10 = ("Head out from Smart Financial Centre in Sugar Land, pick things up at HEB and Costco, "
        "and wrap up at Sugar Land Memorial Park")
GOOD = {"city": "sugar_land", "origin": "Smart Financial Centre", "destination": "Sugar Land Memorial Park",
        "optimise": "fastest", "alternatives": 0, "stops": ["HEB", "Costco"],
        "return_to_start": False, "keep_order": False}


@needs_map
def test_model_reading_is_kept_when_cue_rules_change_it():
    a = T.answer(TJ10, lambda t: dict(GOOD))
    assert a.model_request["destination"] == "Sugar Land Memorial Park"
    assert a.model_request["stops"] == ["HEB", "Costco"]
    assert a.request["destination"] == ""                   # the cue rules moved it ("wrap up at" not a cue)
    assert "destination" in a.cue_changes and "stops" in a.cue_changes


@needs_map
def test_no_cue_changes_when_rules_agree():
    text = "From Smart Financial Centre in Sugar Land visit HEB and Costco and end at Sugar Land Memorial Park"
    a = T.answer(text, lambda t: dict(GOOD))
    assert a.cue_changes == [] and a.request["destination"] == "Sugar Land Memorial Park"


def test_rules_only_has_no_model_reading():
    assert T.answer(TJ10, None).model_request is None


@needs_map
def test_scorer_reports_a_correct_reading_undone_by_cue_rules(tmp_path):
    case = {"id": "x1", "text": TJ10, "expect": GOOD, "tags": ["trip"]}
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps({"version": "t", "cases": [case]}))
    a = T.answer(TJ10, lambda t: dict(GOOD))
    row = {"id": "x1", "ok": a.ok, "parsed_by": a.parsed_by, "request": a.request,
           "model_request": a.model_request, "cue_changes": a.cue_changes,
           "explained_by": "", "verification": {}, "seconds": 0.1, "calls": []}
    runs = tmp_path / "run.jsonl"
    runs.write_text(json.dumps(row) + "\n")
    s = E.score(runs, cases)
    assert s["route_requests_correct_pct"] == 0.0
    assert s["model_reading_correct_pct"] == 100.0
    assert s["undone_by_cue_rules"] == ["x1"] and s["cue_rules_changed"] == ["x1"]


@needs_map
def test_old_runs_without_model_reading_still_score(tmp_path):
    case = {"id": "x1", "text": TJ10, "expect": GOOD, "tags": ["trip"]}
    s = E.score_row(case, {"ok": True, "request": GOOD})
    assert s["correct"] and "model_reading_correct" not in s


def test_planner_temperature_is_sent_logged_and_labelled():
    src = (ROOT / "routes" / "planner_talk.jac").read_text()
    assert 'os.environ.get("PLAN_TEMPERATURE", "")' in src
    assert 'kwargs["temperature"] = float(llm_temperature);' in src
    assert '"temperature": kwargs.get("temperature"),' in src
    assert 'suffix = suffix + "_t" + llm_temperature.replace(".", "p");' in src
