"""Reproduce Table 4 of the paper (section 5): each checker against the human judgement.

    python routes/results/rating/score_rating.py        (run from the repository root)

Inputs, all in this repository: human_labels.json (the rater's final labels), the two key files
(the checker's verdict at run time and the frozen checker's verdict) and checker_v2.json (round 1
re-checked with the fixed checker and with the strict exact-match variant).
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def compare(human, checker):
    """human: item -> 'wrong'|'correct'; checker: item -> 'accept'|'reject'."""
    items = sorted(human)
    n = len(items)
    wrong = [i for i in items if human[i] == "wrong"]
    right = [i for i in items if human[i] == "correct"]
    agree = sum((human[i] == "wrong") == (checker[i] == "reject") for i in items)
    fa = sum(checker[i] == "accept" for i in wrong)
    fr = sum(checker[i] == "reject" for i in right)
    po = agree / n
    p_h = len(wrong) / n
    p_c = sum(checker[i] == "reject" for i in items) / n
    pe = p_h * p_c + (1 - p_h) * (1 - p_c)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    return dict(n=n, wrong=len(wrong), agree=agree, agree_ci=wilson(agree, n), fa=fa, fa_ci=wilson(fa, len(wrong)),
                fr=fr, fr_ci=wilson(fr, len(right)), right=len(right), kappa=kappa)


def show(name, r):
    pct = lambda ci: f"{100 * ci[0]:.0f}–{100 * ci[1]:.0f}%"
    print(f"{name:38s} {r['n']} ({r['wrong']})  agree {r['agree']} ({pct(r['agree_ci'])})  "
          f"false accept {r['fa']}/{r['wrong']} ({pct(r['fa_ci'])})  false reject {r['fr']}/{r['right']} "
          f"({pct(r['fr_ci'])})  kappa {r['kappa']:.2f}")


def main():
    labels = json.loads((HERE / "human_labels.json").read_text(encoding="utf-8"))
    h1 = {e["item"]: e["final"] for e in labels["round1"]}
    h2 = {e["item"]: e["final"] for e in labels["round2"]}
    # Labels as first rated: column A alone, before the reconciliation rules (paper Table 4, second row).
    h2_raw = {e["item"]: "wrong" if e["rating"]["A_claim_contradicts_facts_or_warnings"] == "Yes" else "correct"
              for e in labels["round2"]}
    key2 = {k["item"]: k for k in json.loads((HERE.parent / "rating2" / "key_DO_NOT_OPEN_BEFORE_RATING.json").read_text())}
    v2 = json.loads((HERE / "checker_v2.json").read_text())
    rows = {
        "Round 2, frozen checker (test)": compare(h2, {i: key2[i]["checker_now"] for i in h2}),
        "Round 2, frozen, labels as first rated": compare(h2_raw, {i: key2[i]["checker_now"] for i in h2}),
        "Round 2, checker as run": compare(h2, {i: key2[i]["as_run"] for i in h2}),
        "Round 1, after fixes (development)": compare(h1, {i: v2[i]["checker_v2"] for i in h1}),
        "Round 1, strict exact-match": compare(h1, {i: v2[i]["strict"] for i in h1}),
    }
    for name, r in rows.items():
        show(name, r)
    return rows


if __name__ == "__main__":
    main()
