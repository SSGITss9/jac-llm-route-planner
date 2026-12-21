"""Quantities in prose, and whether they match the facts up to display rounding."""
from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import ROUND_HALF_DOWN, ROUND_HALF_UP, Decimal

# A number, optionally followed by a unit: "5.1 min", "5.1-minute", "1,200 m", "12%".
NUM_UNIT = re.compile(
    r"(?<![\w.])(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?:\s*-\s*|\s*)"
    r"(?P<unit>km/h|kph|kmh|kilomet(?:er|re)s?|km|met(?:er|re)s?|m(?![a-z])|minutes?|mins?|min|"
    r"seconds?|secs?|s(?![a-z])|ms|milliseconds?|hours?|hrs?|h(?![a-z])|%|percent)?",
    re.I,
)


@dataclass(frozen=True)
class Unit:
    family: str      # which list of allowed values a quantity is checked against
    scale: float     # base units per one of this unit (km -> 1000 m, min -> 60 s)


UNITS: dict[str, Unit] = {}
for _names, _unit in [
    (("km", "kilometer", "kilometers", "kilometre", "kilometres"), Unit("distance", 1000.0)),
    (("m", "meter", "meters", "metre", "metres"), Unit("distance", 1.0)),
    (("min", "mins", "minute", "minutes"), Unit("time", 60.0)),
    (("s", "sec", "secs", "second", "seconds"), Unit("time", 1.0)),
    (("h", "hr", "hrs", "hour", "hours"), Unit("time", 3600.0)),
    (("km/h", "kph", "kmh"), Unit("speed", 1.0)),
    (("ms", "millisecond", "milliseconds"), Unit("ms", 1.0)),
    (("%", "percent"), Unit("percent", 1.0)),
]:
    for _n in _names:
        UNITS[_n] = _unit


@dataclass(frozen=True)
class Quantity:
    text: str        # as written, e.g. "5.1 min"
    value: float     # 5.1
    decimals: int    # 1: the precision it was stated to
    unit: str        # "min" ("" for a bare number)
    family: str      # "time" ("plain" for a bare number)
    scale: float     # 60.0
    start: int
    end: int


def unit_of(unit: str) -> Unit:
    """The Unit for a unit as written (case-insensitive); a bare number is family 'plain'."""
    u = unit.lower()
    if u in UNITS:
        return UNITS[u]
    if u.startswith(("minute", "min")):
        return UNITS["min"]
    if u.startswith(("hour", "hr")):
        return UNITS["h"]
    return Unit("plain", 1.0)


def extract_quantities(text: str) -> list[Quantity]:
    """Every number in `text`, with its unit if one follows. Mask names that contain numbers
    ("6th Avenue", "G65") before calling: they are not quantities."""
    out = []
    for m in NUM_UNIT.finditer(text):
        raw, unit = m.group("num"), m.group("unit") or ""
        u = unit_of(unit)
        out.append(Quantity(m.group(0).strip(), float(raw.replace(",", "")),
                            len(raw.split(".")[1]) if "." in raw else 0,
                            unit.lower(), u.family, u.scale, m.start(), m.end()))
    return out


def round_half(x: float, decimals: int, mode: str = "up") -> float:
    """Round half up (or down) in decimal, not binary: 6.25 -> 6.3 (up) or 6.2 (down)."""
    r = ROUND_HALF_UP if mode == "up" else ROUND_HALF_DOWN
    return float(Decimal(repr(x)).quantize(Decimal(1).scaleb(-decimals), rounding=r))


def matches(value: float, decimals: int, candidates: list[float], scale: float = 1.0,
            display_decimals: int | None = None) -> bool:
    """True if a stated `value` (in a display unit, stated to `decimals` places) matches a
    candidate (in the base unit) up to display rounding.

    Accepted: the candidate rounded to the decimals stated (3.43 km as 3.4 km), "about" rounding
    to a whole display unit (21.7 min as 22 min), and, where the facts are shown to
    `display_decimals` places, a number rounded from that display (6.25 shown, stated 6.3 or 6.2).
    Rejected: everything else, including rounding coarser than shown that lands elsewhere."""
    tol = 0.5 * 10 ** (-decimals) + 1e-9
    for c in candidates:
        shown = c / scale
        if abs(shown - value) <= tol or (decimals == 0 and abs(round(shown) - value) < 1e-9):
            return True
        if display_decimals is not None and 0 <= decimals < display_decimals:
            disp = round_half(shown, display_decimals)
            if any(abs(round_half(disp, decimals, mode) - value) < 1e-9 for mode in ("up", "down")):
                return True
    return False


def matches_exactly(value: float, decimals: int, candidates: list[float], scale: float = 1.0,
                    display_decimals: int | None = None) -> bool:
    """The strict exact-match baseline: the number must be stated exactly as the facts are
    displayed (to `display_decimals` places, 0 if None), with no further rounding."""
    d = display_decimals or 0
    return decimals == d and any(abs(round_half(c / scale, d) - value) < 1e-9 for c in candidates)
