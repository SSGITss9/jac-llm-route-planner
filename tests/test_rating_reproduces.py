"""The human-rating files reproduce Table 4 of the paper (section 5); no maps or models needed."""
import importlib.util
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "routes" / "results" / "rating" / "score_rating.py"


def test_table_4_is_reproduced():
    spec = importlib.util.spec_from_file_location("score_rating", PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = mod.main()
    frozen = rows["Round 2, frozen checker (test)"]
    assert (frozen["n"], frozen["wrong"], frozen["agree"], frozen["fa"], frozen["fr"]) == (53, 7, 49, 1, 3)
    assert round(frozen["kappa"], 2) == 0.71
    raw = rows["Round 2, frozen, labels as first rated"]
    assert (raw["wrong"], raw["agree"], raw["fa"], raw["fr"], round(raw["kappa"], 2)) == (14, 42, 8, 3, 0.40)
    as_run = rows["Round 2, checker as run"]
    assert (as_run["agree"], as_run["fr"], round(as_run["kappa"], 2)) == (35, 17, 0.25)
    dev = rows["Round 1, after fixes (development)"]
    assert (dev["n"], dev["wrong"], dev["agree"]) == (60, 9, 60)
    strict = rows["Round 1, strict exact-match"]
    assert (strict["agree"], strict["fr"], round(strict["kappa"], 2)) == (11, 49, 0.01)
