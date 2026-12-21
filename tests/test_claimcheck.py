"""claimcheck: the reusable checker (quantities, names, comparisons, guard). No maps, no models."""
import pytest

from claimcheck import (check_comparisons, checked_generate, extract_quantities, matches, matches_exactly,
                        misspelt_words, round_half)

# ------------------------------------------------------------------ quantities

@pytest.mark.parametrize("stated,decimals,ok", [
    (3.4, 1, True),     # 3.43 km shown as 3.4 km: display rounding
    (3.43, 2, True),
    (3, 0, True),       # "about 3 km"
    (3.5, 1, False),    # wrong rounding
    (3.0, 1, False),    # 3.0 claims a precision the fact does not have
])
def test_display_rounding(stated, decimals, ok):
    assert matches(stated, decimals, [3430.0], scale=1000.0, display_decimals=2) is ok


def test_rounding_from_a_half_way_display():
    # shown as 6.25 km: 6.3 and 6.2 are both acceptable roundings of what the reader saw
    assert matches(6.3, 1, [6248.0], 1000.0, 2) and matches(6.2, 1, [6248.0], 1000.0, 2)
    assert not matches(6.1, 1, [6248.0], 1000.0, 2)


def test_strict_baseline_rejects_any_further_rounding():
    assert matches_exactly(3.43, 2, [3430.0], 1000.0, 2)
    assert not matches_exactly(3.4, 1, [3430.0], 1000.0, 2)


def test_round_half_is_decimal_not_binary():
    assert round_half(2.675, 2) == 2.68          # binary float rounding would give 2.67
    assert round_half(6.25, 1, "down") == 6.2


def test_extract_quantities_units_and_families():
    qs = extract_quantities("Take 1,200 m then 5.1-minute leg, 3.4 km, 12% shorter, 4 stops")
    got = [(q.value, q.decimals, q.family, q.scale) for q in qs]
    assert got == [(1200.0, 0, "distance", 1.0), (5.1, 1, "time", 60.0), (3.4, 1, "distance", 1000.0),
                   (12.0, 0, "percent", 1.0), (4.0, 0, "plain", 1.0)]


# ------------------------------------------------------------------ names

def test_misspelt_words():
    names = ["Chaotianmen Square", "Jiefangbei"]
    assert misspelt_words("Start at Chaotanmen Square and walk.", names) == [("Chaotanmen", "chaotianmen")]
    assert misspelt_words("Start at Chaotianmen and go to Jiefangbei.", names) == []
    assert misspelt_words("Then the Expressway.", names, vocabulary=["Expressway"]) == []


# ------------------------------------------------------------------ comparisons

ALIASES = {"Contraction hierarchies": r"contraction\s*hierarch|\bCH\b", "Dijkstra": r"(?<!bidirectional )\bdijkstra\b",
           "A*": r"(?<!weighted )\bA\*", "Bidirectional Dijkstra": r"bidirectional\s+dijkstra",
           "Weighted A* (w=2)": r"weighted\s*A\*"}
VALUES = {"Contraction hierarchies": 0.574, "Dijkstra": 0.344, "A*": 0.9, "Bidirectional Dijkstra": 1.2}


def _bad(text, values=VALUES, **kw):
    return [(c.kind, c.subject) for c in check_comparisons(text, values, ALIASES, **kw) if not c.ok]


def test_false_comparison_with_real_numbers_is_caught():
    text = ("Contraction hierarchies has the smallest median time per query at 0.574 ms, which is faster "
            "than Dijkstra (0.344 ms is actually smaller, wait.")
    assert _bad(text) == [("comparative", "Contraction hierarchies"), ("superlative", "Contraction hierarchies")]


def test_true_claims_pass():
    text = ("Dijkstra has the smallest median time per query at 0.344 ms, which is faster than A* (0.9 ms), "
            "Contraction hierarchies (0.574 ms) and Bidirectional Dijkstra (1.2 ms). A* is slower than Dijkstra. "
            "CH is not faster than Dijkstra. Contraction hierarchies is the next fastest.")
    assert _bad(text) == []


def test_number_credited_to_the_wrong_item():
    assert _bad("A* (0.344 ms) is next.") == [("attribution", "A*")]


def test_other_measures_and_turns_are_not_read():
    text = "Weighted A* has the highest gap among them, 4.8%. CH is the fastest but its build time counts."
    values = dict(VALUES, **{"Weighted A* (w=2)": 0.1})
    assert _bad(text, values, other_measures=r"gap|build") == []


def test_higher_is_better():
    scores = {"A*": 0.9, "Dijkstra": 0.5}
    assert _bad("A* is the best.", scores, lower_is_better=False) == []
    assert _bad("Dijkstra is the best.", scores, lower_is_better=False) == [("superlative", "Dijkstra")]


# ------------------------------------------------------------------ guard

def test_guard_retries_once_then_uses_the_template():
    seen = []

    def gen(feedback):
        seen.append(list(feedback))
        return "bad"

    out = checked_generate(gen, lambda t: ["wrong"] if t == "bad" else [], lambda: "template")
    assert (out.text, out.source, out.attempts) == ("template", "template", 2)
    assert seen == [[], ["wrong"]]           # the retry is told what was wrong


def test_guard_accepts_a_good_retry_and_survives_a_failed_call():
    calls = iter([RuntimeError("timeout"), "good"])

    def gen(feedback):
        x = next(calls)
        if isinstance(x, Exception):
            raise x
        return x

    out = checked_generate(gen, lambda t: [], lambda: "template")
    assert (out.text, out.source, out.attempts) == ("good", "model_retry", 2)
