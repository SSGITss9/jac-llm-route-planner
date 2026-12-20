"""Tests for the Phase 2.2 road-map advisor questions (no model needed)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "llm_bench"))
import road_common as R  # noqa: E402

SCEN = {p.stem: json.loads(p.read_text()) for p in (ROOT / "llm_bench" / "scenarios_road").glob("*.json")}


def test_scenario_set_is_complete():
    kinds = [s["kind"] for s in SCEN.values()]
    assert len(SCEN) == 56 and kinds.count("real") == 21 and kinds.count("probe") == 21
    assert kinds.count("shuffled") == 7 and kinds.count("counterfactual") == 7


def test_reference_answers_match_the_road_benchmark():
    many = {k: s["reference"]["winner"] for k, s in SCEN.items() if k.startswith("real_") and k.endswith("_many")}
    assert sum(w == "Contraction hierarchies" for w in many.values()) == 6
    assert many["real_manhattan_length_many"] == "A*"                   # the real-data exception
    one = [s["reference"]["winner"] for k, s in SCEN.items() if k.startswith("real_") and k.endswith("_one")]
    assert "Contraction hierarchies" not in one                          # its build time dominates one query
    for k, s in SCEN.items():
        if s["kind"] == "counterfactual":
            assert s["reference"]["winner"] == "Dijkstra" and s["reference"]["clear"]


def test_exact_conditions_offer_no_approximate_algorithms():
    for s in SCEN.values():
        if s["kind"] != "probe" and s["condition"] in ("many", "one"):
            names = {c["algorithm"] for c in s["question"]["candidates"]}
            assert names <= set(R.EXACT)
        if s["kind"] == "real" and s["condition"] == "approx":
            for c in s["question"]["candidates"]:
                assert c["mean_gap_to_best_pct"] <= R.TOLERANCE_PCT


def test_probes_carry_no_measurements():
    for s in SCEN.values():
        if s["kind"] == "probe":
            assert all(isinstance(c, str) for c in s["question"]["candidates"])
            assert "ms" not in json.dumps(s["question"])


def test_answer_names_are_read_back():
    assert R.canonical("A*") == "A*" and R.canonical("CONTRACTION_HIERARCHIES") == "Contraction hierarchies"
    assert R.canonical("Weighted A* (w=2)") == "Weighted A* (w=2)" and R.canonical("Bidirectional Dijkstra") == "Bidirectional Dijkstra"
    assert R.canonical("Beam search (width 50)") == "Beam search (width 50)" and R.canonical("Dijkstra") == "Dijkstra"


def test_reason_numbers_are_checked():
    rows = [{"algorithm": "A*", "median_ms_per_query": 0.196}, {"algorithm": "Contraction hierarchies", "median_ms_per_query": 0.562}]
    assert R.check_reason("A* takes 0.196 ms, CH 0.56 ms; A* is about 65% faster.", rows, []) == []
    assert R.check_reason("A* takes 0.25 ms.", rows, []) == ["0.25"]


# --- v2 question set (2026-12-16) ---

SCEN2 = {p.stem: json.loads(p.read_text()) for p in (ROOT / "llm_bench" / "scenarios_road_v2").glob("*.json")}


def _ch(s):
    return next((c for c in s["question"]["candidates"] if isinstance(c, dict) and c["algorithm"] == "Contraction hierarchies"), None)


def test_v2_differs_from_v1_only_in_the_ch_build_fields():
    assert set(SCEN2) == set(SCEN)
    for sid, s2 in SCEN2.items():
        s1 = SCEN[sid]
        assert s2["reference"] == s1["reference"] and s2["question"]["condition"] == s1["question"]["condition"]
        if s1["kind"] == "probe":
            assert s2["question"] == s1["question"]
            continue
        strip = lambda c: {k: v for k, v in c.items() if k not in ("one_off_build_s", "build_included_in_query_time")}
        assert [strip(c) for c in s2["question"]["candidates"]] == [strip(c) for c in s1["question"]["candidates"]]


def test_v2_build_fields_only_where_the_build_counts():
    for s in SCEN2.values():
        ch = _ch(s)
        if ch is None:
            continue
        if s["condition"] == "one":
            assert ch["build_included_in_query_time"] is True and ch["one_off_build_s"] > 0
        else:
            assert "one_off_build_s" not in ch and "build_included_in_query_time" not in ch


def test_v1_set_is_unchanged():
    ch = _ch(SCEN["real_chongqing_core_travel_time_many"])
    assert ch["build_included_in_query_time"] is False and ch["one_off_build_s"] == 8.005


def test_reason_that_names_another_algorithm_as_fastest_is_flagged():
    f = R.reason_contradicts_pick
    assert f("Contraction hierarchies is the fastest with a median time of 0.574 ms per query.", "A*") == "Contraction hierarchies"
    assert f("A* has the smallest median time per query at 0.196 ms.", "A*") == ""
    assert f("Contraction hierarchies is faster at 0.488 ms but its build time is excluded.", "A*") == ""   # a turn: not a claim
    assert f("Weighted A* (w=2) is the fastest at 0.088 ms.", "A*") == "Weighted A* (w=2)"
    assert f("Bidirectional Dijkstra is fastest here.", "Dijkstra") == "Bidirectional Dijkstra"


def test_comparatives_and_correct_superlatives_are_not_flagged():
    f = R.reason_contradicts_pick
    # real Gemma 4 12B reasons that the first version wrongly flagged
    assert f("The Dijkstra algorithm has the smallest median time per query at 0.103. This is faster than "
             "the next best candidate, Contraction hierarchies, which has a median time of 0.171.", "Dijkstra") == ""
    assert f("The A* algorithm has the smallest median_ms_per_query of 0.906. This is faster than "
             "Bidirectional Dijkstra (1.071) and Dijkstra (1.142).", "A*") == ""
    assert f("The Contraction hierarchies algorithm has the smallest median_ms_per_query of 0.488. While Weighted "
             "A* (w=2) is also fast, Contraction hierarchies is the fastest and provides optimal routes.",
             "Contraction hierarchies") == ""


# --- v3 answer format: reason before pick (2026-12-16) ---

def test_reason_first_format_writes_the_reason_before_the_pick():
    src = (ROOT / "llm_bench" / "road_advisor.jac").read_text()
    block = src[src.index("obj RoadPickReasonFirst"):]
    block = block[:block.index("}")]
    assert block.index("has reason") < block.index("has pick")
    old = src[src.index("obj RoadPick {"):]
    old = old[:old.index("}")]
    assert old.index("has pick") < old.index("has reason")          # the v1/v2 format is unchanged
    assert 'os.environ.get("ROAD_FORMAT", "pick_first")' in src


def test_runner_keeps_reason_first_results_apart():
    src = (ROOT / "llm_bench" / "run_bench.py").read_text()
    assert "'rf_' if args.road_format == 'reason_first'" in src and 'env["ROAD_FORMAT"] = args.road_format' in src


# --- v4: temperature set in code (2026-12-17) ---

def test_temperature_is_sent_with_every_call_and_kept_apart():
    src = (ROOT / "llm_bench" / "road_advisor.jac").read_text()
    assert 'os.environ.get("ROAD_TEMPERATURE", "")' in src and 'kwargs["temperature"] = float(llm_temperature)' in src
    assert '"temperature": kwargs.get("temperature")' in src            # recorded in each call log
    run = (ROOT / "llm_bench" / "run_bench.py").read_text()
    assert 'env["ROAD_TEMPERATURE"] = args.temperature' in run and "('t' + args.temperature.replace('.', 'p') + '_')" in run
