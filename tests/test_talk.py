"""Tests for routes/talk.py (item 1.4). No language model is needed: fakes stand in for it."""

from __future__ import annotations

import pytest

from routes import map_service as ms
from routes import talk as T
from test_planner import KEY, city  # noqa: F401  (synthetic city fixture from tests/test_planner.py)


def test_rule_parser_handles_common_phrasings():
    r = T.deterministic_parse("fastest way from Washington Square Park to Times Square in Manhattan")
    assert (r.city, r.origin, r.destination, r.optimise) == ("manhattan", "Washington Square Park", "Times Square", "fastest")
    r = T.deterministic_parse("How do I get to Chase from Sugar Land Parking Lot 3?")
    assert (r.city, r.origin, r.destination) == ("sugar_land", "Sugar Land Parking Lot 3", "Chase")
    r = T.deterministic_parse("shortest route between A Street and B Road, Chongqing, with 2 alternatives")
    assert (r.city, r.origin, r.destination, r.optimise, r.alternatives) == ("chongqing_core", "A Street", "B Road", "shortest", 2)


def _facts():
    return {
        "origin": {"label": "Corner Cafe", "snap_m": 22.0}, "destination": {"label": "M1 end", "snap_m": 0.0},
        "distance_m": 1196.0, "distance_km": 1.2, "travel_time_s": 79.3, "travel_time_min": 1.3,
        "average_speed_kph": 54.3, "compute_ms": 0.41, "nodes_settled": 7,
        "method_used": "ch", "method_reason": "default (no benchmark for this city/weight)",
        "optimised_for": "shortest free-flow travel time",
        "steps": [
            {"road": "Main St", "name": "Main St", "kind": "road", "length_m": 582.0, "time_s": 52.4, "includes": {"bridge": 194.0}},
            {"road": "ramp onto M1", "name": "(unnamed road)", "kind": "ramp", "length_m": 220.0, "time_s": 15.8, "includes": {}},
            {"road": "M1", "name": "M1", "kind": "expressway", "length_m": 388.0, "time_s": 14.0, "includes": {}},
        ],
        "main_roads": [{"road": "Main St", "length_m": 582.0}, {"road": "M1", "length_m": 388.0}],
        "alternatives": [], "warnings": [], "checks": {}, "all_checks_passed": True,
    }


@pytest.mark.parametrize("text, ok", [
    ("Take Main St for 582 m, then the ramp onto M1; 1.2 km in about 1.3 min (free-flow, not live traffic).", True),
    ("The trip is about 1 km and takes roughly 1 minute.", True),          # rounding is allowed
    ("A 1.2 km, 1.3-minute drive along Main St.", True),                  # "1.3-minute" is a time
    ("The trip is 1.5 km.", False),                                         # wrong number
    ("You save 20% compared with other routes.", False),                    # invented percentage
    ("Average speed is 60 km/h.", False),                                   # wrong derived number
    ("Use Station Road to reach the M1.", False),                           # road not on the route
    ("Expect delays from current traffic.", False),                         # claims live traffic
])
def test_verifier_accepts_facts_and_rejects_inventions(text, ok):
    assert T.verify_explanation(text, _facts())["ok"] is ok


def test_template_explanation_always_verifies():
    f = _facts()
    assert T.verify_explanation(T.template_explanation(f), f)["ok"]


def test_answer_uses_model_retries_then_falls_back(city):
    req = {"city": KEY, "origin": "Corner Cafe", "destination": "M1", "optimise": "fastest", "alternatives": 0}
    replies = iter(["It is 9 km via Station Road.", "Still 9 km."])        # both wrong
    a = T.answer("Corner Cafe to M1", parse_fn=lambda t: req, explain_fn=lambda f, fb: next(replies))
    assert a.ok and a.parsed_by == "model" and a.explained_by == "template"
    assert len(a.attempts) == 2 and a.attempts[0]["problems"]
    assert a.verification["ok"]


def test_answer_accepts_a_correct_model_explanation(city):
    req = {"city": KEY, "origin": "Corner Cafe", "destination": "M1", "optimise": "fastest", "alternatives": 0}
    seen = []

    def explain(facts_json, feedback):
        seen.append(feedback)
        return "Take Main St, then the ramp onto M1. This is a free-flow estimate."
    a = T.answer("Corner Cafe to M1", parse_fn=lambda t: req, explain_fn=explain)
    assert a.explained_by == "model" and seen == [""]


def test_bad_model_parse_falls_back_to_rules(city):
    a = T.answer(f"from Corner Cafe to M1", parse_fn=lambda t: {"city": KEY, "origin": "Cafe Nowhere", "destination": "M1"},
                 default_city=KEY)
    assert a.ok and a.parsed_by == "rules" and a.request["origin"] == "Corner Cafe"


def test_unknown_place_reports_problem(city):
    a = T.answer("from Nowhere Plaza to M1", default_city=KEY)
    assert not a.ok and any("Nowhere Plaza" in p for p in a.problems)


def test_code_adds_warnings_the_model_left_out(city):
    second = dict(city.gazetteer["places"][0], node=4)           # a second "Corner Cafe" -> ambiguity warning
    city.gazetteer["places"].append(second)
    req = {"city": KEY, "origin": "Main St", "destination": "Corner Cafe", "optimise": "fastest", "alternatives": 0}
    a = T.answer("Main St to Corner Cafe", parse_fn=lambda t: req,
                 explain_fn=lambda f, fb: "Take Main St. This is a free-flow estimate.")
    assert a.explained_by == "model" and a.facts["warnings"]
    for w in a.facts["warnings"]:
        assert w in a.explanation


# --- multi-stop trips (item 1.7) ----------------------------------------------------------
def test_rule_parser_reads_trips():
    r = T.deterministic_parse("From Washington Square Park via Union Square, Bryant Park and Columbus Circle to the Empire State Building in Manhattan")
    assert r.stops == ["Union Square", "Bryant Park", "Columbus Circle"] and r.destination == "the Empire State Building"
    r = T.deterministic_parse("Visit Union Square, Bryant Park and Columbus Circle starting from Washington Square Park and come back")
    assert r.origin == "Washington Square Park" and r.return_to_start and len(r.stops) == 3
    r = T.deterministic_parse("from Costco to Walmart, HEB and Target in Sugar Land, in this order")
    assert r.keep_order and r.stops == ["Walmart", "HEB", "Target"] and r.destination == ""


def test_trip_answer_and_stop_order_check(city):
    req = {"city": KEY, "origin": "Corner Cafe", "destination": "", "optimise": "fastest", "alternatives": 0,
           "stops": ["M1", "Main St"], "return_to_start": False, "keep_order": False}
    a = T.answer("trip", parse_fn=lambda t: req, explain_fn=None)
    assert a.ok and a.facts["trip"] and a.verification["ok"]
    order = a.facts["stops_in_order"]
    good = f"Visit {order[1]}, then {order[2]}. Free-flow estimate."
    bad = f"Visit {order[2]}, then {order[1]}. Free-flow estimate."
    f = T.P.facts_for_check(a.facts)
    assert T.verify_explanation(good, f)["ok"]
    assert not T.verify_explanation(bad, f)["ok"]


def test_trip_cues_decide_order_and_end():
    def r(**kw):
        return T.RouteRequest(city="manhattan", origin="A", **kw)
    q = T.apply_trip_cues(r(destination="C", stops=["B"], keep_order=True), "from A visit B and C")
    assert not q.keep_order and q.destination == "" and q.stops == ["B", "C"]      # nothing marks C as the end
    q = T.apply_trip_cues(r(destination="C", stops=["B"]), "from A via B to C")
    assert q.destination == "C" and q.stops == ["B"]
    q = T.apply_trip_cues(r(destination="C", stops=["B"], keep_order=True), "A first, then B, then C, in that order")
    assert q.keep_order and q.destination == "C"
    q = T.apply_trip_cues(r(destination="观音桥", stops=["朝天门"]), "从磁器口出发，去朝天门和观音桥")
    assert q.destination == "" and q.stops == ["朝天门", "观音桥"]


def test_repeated_start_becomes_the_return_and_warning_counts_are_allowed(city):
    req = T.RouteRequest(city=KEY, origin="Corner Cafe", stops=["Main St", "Corner Cafe"])
    req, problems = T.check_request(req)
    assert not problems and req.stops == ["Main St"] and req.return_to_start
    f = {"origin": {"label": "A"}, "destination": {"label": "B"}, "distance_m": 1000.0, "distance_km": 1.0,
         "travel_time_s": 60.0, "travel_time_min": 1.0, "steps": [], "main_roads": [], "alternatives": [],
         "method_reason": "", "warnings": ["Destination: 2 places are called 'B'; one of them was used."]}
    assert T.verify_explanation("There are 2 places called B. 1.0 km.", f)["ok"]


def test_last_stop_and_place_words_are_understood():
    assert T._clean_place("last stop 观音桥") == "观音桥"
    assert T._clean_place("Hong Ya Dong place") == "Hong Ya Dong"
    assert T._clean_place("Stop & Shop") == "Stop & Shop"
    def r(**kw):
        return T.RouteRequest(city="manhattan", origin="A", **kw)
    q = T.apply_trip_cues(r(destination="C", stops=["B"]), "Start from A, visit B and last stop C")
    assert q.destination == "C" and q.stops == ["B"]


def test_unknown_name_gets_did_you_mean_suggestions(city):
    with pytest.raises(T.P.PlannerError) as exc:
        T.P.resolve_name(KEY, "Corner Cafee")
    assert exc.value.suggestions[0]["name"] == "Corner Cafe" and exc.value.suggestions[0]["for"] == "Corner Cafee"
    assert T.P.did_you_mean(KEY, "Space Elevator") == []          # no weak guesses
    req = {"city": KEY, "origin": "Corner Cafee", "destination": "Main St", "optimise": "fastest", "alternatives": 0}
    a = T.answer("x", parse_fn=lambda t: req, explain_fn=None)
    assert not a.ok and any(s["name"] == "Corner Cafe" for s in a.suggestions)


def test_trip_facts_carry_stop_points_but_the_model_does_not_see_them(city):
    f = T.P.plan_trip(KEY, ["Corner Cafe", "Main St", {"node": 12}], weight="travel_time", mode="open")
    assert [p["node"] for p in f["stop_points"]][0] == 1
    assert "stop_points" not in T.P.facts_for_llm(f) and "stop_points" not in T.P.facts_for_check(f)


def test_sequence_and_ending_up_cues():
    def r(**kw):
        return T.RouteRequest(city="manhattan", origin="A", **kw)
    q = T.apply_trip_cues(r(destination="C", stops=["B"], keep_order=True), "A -> B -> C, exactly that sequence")
    assert q.keep_order and q.destination == "C"
    q = T.apply_trip_cues(r(destination="C", stops=["B"]), "From A visit B, ending up at C")
    assert q.destination == "C" and q.stops == ["B"]


# --- 2.5 adjudication: three false rejections fixed, and the strict (exact-match) baseline ---

def _plain_facts(dist_m=9149.0, warnings=()):
    return {"origin": {"label": "A"}, "destination": {"label": "B"}, "distance_m": dist_m, "distance_km": dist_m / 1000,
            "travel_time_s": 750.0, "travel_time_min": 12.5, "steps": [], "main_roads": [], "alternatives": [],
            "method_reason": "", "warnings": list(warnings)}


def test_rounding_from_the_displayed_facts_is_accepted():
    f = _plain_facts()                                   # displayed as 9.15 km, so "9.2 km" is a fair rounding
    assert T.verify_explanation("The trip is 9.2 km.", f)["ok"]
    assert T.verify_explanation("The trip is 9.15 km.", f)["ok"]
    assert not T.verify_explanation("The trip is 9.3 km.", f)["ok"]


def test_a_number_quoted_from_a_warning_must_match_it():
    f = _plain_facts(warnings=["'B' is 228 m from the nearest road point used for routing."])
    assert T.verify_explanation("Note that B is 228 m from the nearest road point.", f)["ok"]
    assert not T.verify_explanation("Note that B is 220 m from the nearest road point.", f)["ok"]


def test_naming_the_fixed_end_first_is_not_a_wrong_order(city):
    req = {"city": KEY, "origin": "Corner Cafe", "destination": "", "optimise": "fastest", "alternatives": 0,
           "stops": ["M1", "Main St"], "return_to_start": False, "keep_order": False}
    a = T.answer("trip", parse_fn=lambda t: req, explain_fn=None)
    order = a.facts["stops_in_order"]
    f = T.P.facts_for_check(a.facts)
    ok = f"The route starts at {order[0]} and ends at {order[2]}, visiting {order[1]} along the way."
    assert T.verify_explanation(ok, f)["ok"]
    swapped = f"Visit {order[2]}, then {order[1]}."
    assert not T.verify_explanation(swapped, f)["ok"]


def test_strict_mode_demands_the_displayed_number_exactly():
    f = _plain_facts()
    assert T.verify_explanation("The trip is 9.15 km and takes 12.5 min.", f, strict=True)["ok"]
    assert not T.verify_explanation("The trip is 9.2 km.", f, strict=True)["ok"]       # rounded: strict says no
    assert not T.verify_explanation("The trip takes about 13 minutes.", f, strict=True)["ok"]
    assert T.verify_explanation("The trip is 9.2 km.", f)["ok"]                        # tolerant mode still yes


def test_from_start_to_end_then_visits_is_not_a_wrong_order(city):
    req = {"city": KEY, "origin": "Corner Cafe", "destination": "", "optimise": "fastest", "alternatives": 0,
           "stops": ["M1", "Main St"], "return_to_start": False, "keep_order": False}
    a = T.answer("trip", parse_fn=lambda t: req, explain_fn=None)
    o = a.facts["stops_in_order"]
    f = T.P.facts_for_check(a.facts)
    assert T.verify_explanation(f"Drive from {o[0]} to {o[2]}, visiting {o[1]} on the way.", f)["ok"]
    assert T.verify_explanation(f"Drive from {o[0]} to {o[2]} via {o[1]}.", f)["ok"]
    assert not T.verify_explanation(f"Drive from {o[0]}, then {o[2]}, then {o[1]}.", f)["ok"]


# --- 2.5 round 2 gaps (found out of sample, fixed afterwards) ---

def test_half_way_display_values_may_round_either_way():
    f = {"origin": {"label": "A"}, "destination": {"label": "B"}, "distance_m": 6250.4, "distance_km": 6.25,
         "travel_time_s": 546.0, "travel_time_min": 9.1, "steps": [], "main_roads": [], "alternatives": [],
         "method_reason": "", "warnings": []}
    assert T.verify_explanation("The trip is 6.2 km.", f)["ok"]
    assert T.verify_explanation("The trip is 6.3 km.", f)["ok"]
    assert not T.verify_explanation("The trip is 6.1 km.", f)["ok"]


def test_a_misspelt_place_name_is_rejected():
    f = {"origin": {"label": "Ciqikou (磁器口)"}, "destination": {"label": "Chaotianmen (朝天门)"},
         "distance_m": 19470.0, "distance_km": 19.47, "travel_time_s": 1134.0, "travel_time_min": 18.9,
         "steps": [], "main_roads": [], "alternatives": [], "method_reason": "", "warnings": []}
    assert T.verify_explanation("From Ciqikou to Chaotianmen (朝天门), 19.5 km.", f)["ok"]
    bad = T.verify_explanation("From Ciqikou to Chaotanmen (朝天门), 19.5 km.", f)
    assert not bad["ok"] and any("Chaotanmen" in p for p in bad["problems"])
