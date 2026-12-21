"""Comparative claims about named items, checked against their values.

A reason can quote only real numbers and still be wrong: "Contraction hierarchies has the
smallest median time, 0.574 ms, which is faster than Dijkstra (0.344 ms)". A number check passes
it; this module does not. It reads three kinds of claim, sentence by sentence:

    superlative   "X is the fastest", "X has the smallest median"       -> X has the best value
    comparative   "X is faster than Y (and Z)", "X is slower than Y"     -> X's value vs each of theirs
    attribution   "X (0.574 ms)", "X at 0.574 ms", "X: 0.574"            -> the number is X's, not
                                                                           another item's

Values are compared with `lower_is_better` (times, costs) or its reverse (scores). Reading is
by heuristics, so it errs towards silence: a sentence it cannot read makes no claim. Sentences
with a turn ("but", "however", "excluded") make no superlative claim, since they often say that
the best value is ruled out for another reason.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_LOWER = r"faster|quicker|smaller|lower|less|shorter|cheaper"          # subject's value is lower
_HIGHER = r"slower|larger|higher|more|longer|bigger|greater"             # subject's value is higher
_MIN = r"fastest|quickest|smallest|lowest|least|shortest|cheapest|minimum"
_MAX = r"slowest|largest|highest|longest|biggest|greatest|maximum"
_TURN = re.compile(r"\b(but|however|although|though|excluded|ineligible|not eligible|does not count|"
                   r"doesn't count|exceeds|except|unless|if)\b", re.I)
_NEG = re.compile(r"\b(not|isn't|is not|n't|never|no)\b", re.I)
_SENT = re.compile(r"(?<=[.!?;])\s+")
_NUM = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)")


@dataclass
class Claim:
    kind: str                      # "superlative", "comparative" or "attribution"
    text: str                      # the sentence it was read from
    subject: str                   # the item the claim is about
    others: list[str] = field(default_factory=list)
    ok: bool = True
    why: str = ""


def _hits(sentence: str, aliases: dict[str, str]) -> list[tuple[int, int, str]]:
    """Every mention of an item, longest first where two overlap ("Weighted A*" over "A*")."""
    raw = [(m.start(), m.end(), name) for name, pat in aliases.items() for m in re.finditer(pat, sentence, re.I)]
    raw.sort(key=lambda h: (h[0], -(h[1] - h[0])))
    out, end = [], -1
    for h in raw:
        if h[0] >= end:
            out.append(h)
            end = h[1]
    return out


def _close(x: float, y: float, rel: float = 1e-9) -> bool:
    return abs(x - y) <= rel * max(1.0, abs(x), abs(y))


def _stated_matches(token: str, value: float) -> bool:
    dec = len(token.split(".")[1]) if "." in token else 0
    return abs(float(token) - value) <= 0.5 * 10 ** (-dec) + 1e-9


def check_comparisons(text: str, values: dict[str, float], aliases: dict[str, str],
                      lower_is_better: bool = True,
                      attribution_values: dict[str, list[float]] | None = None,
                      other_measures: str | None = None) -> list[Claim]:
    """Read the comparative, superlative and attribution claims in `text` and check each.

    values               the value each item is compared on (e.g. median ms per query)
    aliases              item name -> regex that finds a mention of it
    attribution_values   every number that belongs to each item (all its row's fields); a number
                         stated right after an item's name that is none of its numbers but is
                         one of another item's is a misattribution. Defaults to `values`.
    other_measures       regex for words naming other measures ("gap|nodes"): a superlative or
                         comparative followed closely by one ("the highest gap") is about that
                         measure, not about `values`, and is not read.
    Returns every claim read; the false ones have ok=False and a `why`."""
    attr = attribution_values or {k: [v] for k, v in values.items()}
    claims: list[Claim] = []
    for sent in _SENT.split(text or ""):
        hits = _hits(sent, aliases)
        if not hits:
            continue
        # comparative: "<X> ... faster than <Y>[, <Z> and <W>]"
        for m in re.finditer(rf"\b(?P<cmp>{_LOWER}|{_HIGHER})\b(?P<mid>[^.;]{{0,40}}?)\bthan\b", sent, re.I):
            before = [h for h in hits if h[1] <= m.start()]
            after = [h for h in hits if h[0] >= m.end()]
            if not before or not after:
                continue
            if other_measures and re.search(other_measures, sent[m.end():m.end() + 30], re.I):
                continue
            subj = before[-1]
            # objects: the names after "than", until another comparative or superlative word
            stop = re.search(rf"\b({_LOWER}|{_HIGHER}|{_MIN}|{_MAX})\b", sent[m.end():], re.I)
            limit = m.end() + stop.start() if stop else len(sent)
            objs = [h for h in after if h[0] < limit and h[2] != subj[2]]
            if not objs or subj[2] not in values:
                continue
            says_lower = (re.fullmatch(_LOWER, m.group("cmp"), re.I) is not None) != bool(
                _NEG.search(sent[subj[1]:m.start()]))
            s_val = values[subj[2]]
            wrong = [o[2] for o in objs if o[2] in values and
                     ((s_val >= values[o[2]]) if says_lower else (s_val <= values[o[2]]))]
            claims.append(Claim("comparative", sent.strip(), subj[2], [o[2] for o in objs], not wrong,
                                (f"{subj[2]} ({s_val:g}) is not {'below' if says_lower else 'above'} "
                                 + ", ".join(f"{w} ({values[w]:g})" for w in wrong)) if wrong else ""))
        # superlative: "<X> is/has the fastest/smallest ..."
        if not _TURN.search(sent):
            for m in re.finditer(rf"\b(?P<sup>{_MIN}|{_MAX}|(?<=the )best|(?<=the )worst)\b", sent, re.I):
                if re.search(r"\b(next|second|third)\s+$", sent[max(0, m.start() - 12):m.start()], re.I):
                    continue          # "the next best option", "the second fastest"
                if other_measures and re.search(other_measures, sent[m.end():m.end() + 30], re.I):
                    continue          # "the highest gap": another measure
                before = [h for h in hits if h[1] <= m.start()]
                subj = before[-1] if before else min(hits)
                if subj[2] not in values or (before and _NEG.search(sent[subj[1]:m.start()])):
                    continue
                word = m.group("sup").lower()
                wants_min = (re.fullmatch(_MIN, word) is not None or (word == "best") == lower_is_better
                             ) if word in ("best", "worst") else re.fullmatch(_MIN, word) is not None
                if word in ("best", "worst"):
                    wants_min = (word == "best") == lower_is_better
                target = min(values.values()) if wants_min else max(values.values())
                ok = _close(values[subj[2]], target)
                holder = [k for k, v in values.items() if _close(v, target)]
                claims.append(Claim("superlative", sent.strip(), subj[2], holder, ok,
                                    "" if ok else f"{subj[2]} ({values[subj[2]]:g}) is not the {word}; "
                                    f"{', '.join(holder)} ({target:g}) is"))
                break
        # attribution: "<X> (0.574 ms)", "<X> at 0.574", "<X>: 0.574", "<X> is 0.574"
        for i, h in enumerate(hits):
            nxt = hits[i + 1][0] if i + 1 < len(hits) else len(sent)
            m = re.match(r"\s*(?:\(|:|=|,?\s*(?:is|at|with|of|has(?: a)?)\b)\s*(?:only\s+|about\s+|a median[^0-9]{0,30}?)?"
                         r"(?P<num>\d+(?:\.\d+)?)", sent[h[1]:nxt])
            if not m:
                continue
            tok = m.group("num")
            own = attr.get(h[2], [])
            if any(_stated_matches(tok, v) for v in own):
                continue
            theirs = [k for k, vs in attr.items() if k != h[2] and any(_stated_matches(tok, v) for v in vs)]
            if theirs:
                claims.append(Claim("attribution", sent.strip(), h[2], theirs, False,
                                    f"{tok} is credited to {h[2]} but belongs to {', '.join(theirs)}"))
    return claims
