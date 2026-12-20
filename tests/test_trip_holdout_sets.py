"""Shape checks for the held-out trip request sets (no model, no maps needed)."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "routes"
SETS = ["talk_cases_trips_holdout.json", "talk_cases_trips_holdout2.json"]
CITIES = {"manhattan", "sugar_land", "pune_central", "chongqing_core"}
KEYS = {"city", "origin", "destination", "optimise", "alternatives",
        "stops", "return_to_start", "keep_order"}


@pytest.mark.parametrize("name", SETS)
def test_set_is_well_formed(name):
    d = json.loads((ROOT / name).read_text(encoding="utf-8"))
    ids = [c["id"] for c in d["cases"]]
    assert len(ids) == len(set(ids)), "duplicate ids"
    for c in d["cases"]:
        assert c["text"].strip()
        assert ("expect" in c) != ("fail" in c), c["id"]
        if "fail" in c:
            continue
        q = c["expect"]
        assert set(q) == KEYS, c["id"]
        assert q["city"] in CITIES
        assert q["optimise"] in {"fastest", "shortest"}
        assert q["stops"], c["id"] + " is a trip, so it needs stops"
        assert not (q["return_to_start"] and q["destination"]), c["id"]


def test_sets_do_not_share_ids_or_texts():
    a, b = (json.loads((ROOT / n).read_text(encoding="utf-8"))["cases"] for n in SETS)
    assert not {c["id"] for c in a} & {c["id"] for c in b}
    assert not {c["text"] for c in a} & {c["text"] for c in b}


def test_holdout2_size():
    d = json.loads((ROOT / SETS[1]).read_text(encoding="utf-8"))
    trips = [c for c in d["cases"] if "expect" in c]
    assert len(trips) == 20 and len(d["cases"]) == 22
