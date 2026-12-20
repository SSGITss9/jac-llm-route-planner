"""Talking layer for the route planner (PLAN item 1.4), the part that does not need a model.

The language model gets two narrow jobs, and code checks both:
1. Parse a typed request into a RouteRequest (city, origin, destination, fastest/shortest,
   number of alternatives). Code then checks that both places exist on the map; if the
   model's parse fails, a deterministic parser is tried.
2. Explain the planned route using only the facts object from routes/planner.py. Code then
   checks every number and every road name in the explanation against the facts. If the
   check fails, the model gets one retry with the problems listed; if that fails too, a
   template explanation built from the facts is used instead.

Everything here is plain Python so it can be tested without a model: `answer()` takes the
two model calls as functions. routes/planner_talk.jac supplies real ones (byllm); tests supply fakes.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable

from routes import planner as P

CITIES = {
    "sugar_land": ["sugar land", "sugarland", "texas", "houston"],
    "manhattan": ["manhattan", "new york", "nyc"],
    "pune_central": ["pune", "poona"],
    "chongqing_core": ["chongqing", "重庆", "chungking"],
}


@dataclass
class RouteRequest:
    city: str = ""                 # one of CITIES, or "" if not stated
    origin: str = ""
    destination: str = ""
    optimise: str = "fastest"      # fastest (travel time) | shortest (distance)
    alternatives: int = 0          # 0-3
    stops: list = field(default_factory=list)   # places to visit on the way (a multi-stop trip)
    return_to_start: bool = False  # trip ends back at the origin
    keep_order: bool = False       # visit the stops in the order given


# ---------------------------------------------------------------------------
# 1. parsing
# ---------------------------------------------------------------------------
_FROM_TO = [
    re.compile(r"\bfrom\s+(?P<o>.+?)\s+to\s+(?P<d>.+?)(?:[?.!,]|\s+(?:in|on|by|via|with|and)\b|$)", re.I),
    re.compile(r"\bto\s+(?P<d>.+?)\s+from\s+(?P<o>.+?)(?:[?.!,]|\s+(?:in|on|by|via|with|and)\b|$)", re.I),
    re.compile(r"\bbetween\s+(?P<o>.+?)\s+and\s+(?P<d>.+?)(?:[?.!,]|\s+(?:in|on|by|via|with)\b|$)", re.I),
    re.compile(r"^(?P<o>[^,?]+?)\s+(?:to|->|→)\s+(?P<d>[^,?]+?)(?:[?.!,]|\s+(?:in|on|by|via|with)\b|$)", re.I),
]
_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "a couple of": 2, "a few": 3}


def known_city(key: str) -> bool:
    """A map the planner can load: one of the four cities, or any cached/built map."""
    from routes import map_service as ms
    return key in CITIES or key in ms._CACHE or (bool(key) and (ms.MAPS_DIR / f"{key}.graphml").exists())


def detect_city(text: str) -> str:
    t = text.lower()
    for key, words in CITIES.items():
        if any(w in t for w in words):
            return key
    return ""


def _split_list(s: str) -> list[str]:
    parts = re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+|\s*;\s*", s.strip())
    return [p.strip(" '\".") for p in parts if p.strip(" '\".")]


_TRIP_PATTERNS = [
    # "from X via A, B and C to Y"
    re.compile(r"\bfrom\s+(?P<o>.+?)\s+via\s+(?P<s>.+?)\s+to\s+(?P<d>.+?)(?:[?.!]|$)", re.I),
    # "visit A, B and C starting from X" / "stops at A, B, C, start at X"
    re.compile(r"\b(?:visit|stop at|stops at|deliver to|go to)\s+(?P<s>.+?)[,;]?\s+(?:starting|start|leaving|beginning)\s+(?:from|at)\s+(?P<o>.+?)(?:[?.!]|\s+and\s+(?:come\s+)?back|$)", re.I),
    # "starting from X, visit A, B and C"
    re.compile(r"\b(?:starting|start|leaving)\s+(?:from|at)\s+(?P<o>.+?)[,;]\s*(?:then\s+)?(?:visit|stop at|go to)\s+(?P<s>.+?)(?:[?.!]|\s+and\s+(?:come\s+)?back|$)", re.I),
    # "from X to A, B and C" (several destinations)
    re.compile(r"\bfrom\s+(?P<o>.+?)\s+to\s+(?P<s>[^,]+?(?:,\s*[^,]+?)+?(?:,?\s+and\s+[^,?.!]+))(?:[?.!]|\s+and\s+(?:come\s+)?back|$)", re.I),
]


MAX_REQUEST_CHARS = 400


def deterministic_parse(text: str, default_city: str = "") -> RouteRequest:
    """A rule-based parser: good enough for 'from A to B' phrasing, used when the model fails."""
    text = text[:MAX_REQUEST_CHARS]  # bounds the cost of the backtracking trip patterns
    req = RouteRequest(city=detect_city(text) or default_city)
    t_low = text.lower()
    req.return_to_start = bool(re.search(r"\b(and (?:come )?back|round trip|return to (?:the )?start|back to (?:the )?start)\b", t_low))
    req.keep_order = bool(re.search(r"\bin (?:this|that|the given) order\b|\bin order\b", t_low))
    clean_t = re.sub(r"\s+in\s+(sugar land|manhattan|new york|nyc|pune|chongqing)\b", "", text, flags=re.I)
    clean_t = re.sub(r"\s*,?\s*\bin (?:this|that|the given) order\b", "", clean_t, flags=re.I)
    for pat in _TRIP_PATTERNS:
        m = pat.search(clean_t.strip())
        if m:
            stops = _split_list(m.group("s"))
            if len(stops) >= 2 or "d" in m.groupdict() and m.groupdict().get("d"):
                req.origin = m.group("o").strip(" '\"")
                req.destination = (m.groupdict().get("d") or "").strip(" '\"")
                req.stops = stops
                if not req.destination and not req.return_to_start and pat is _TRIP_PATTERNS[3]:
                    req.destination = ""          # several destinations, end anywhere
                _parse_options(req, text)
                return req
    return _parse_simple(req, text)


def _parse_options(req: RouteRequest, text: str) -> None:
    t = text.lower()
    if re.search(r"\bshortest\b|\bdistance\b|\bfewest (km|kilomet|miles)\b|\bleast (distance|km)\b", t):
        req.optimise = "shortest"
    m = re.search(r"(\d|one|two|three|a couple of|a few)\s+(other\s+)?(alternative|alternatives|options|other routes|routes)", t)
    if m:
        n = m.group(1)
        req.alternatives = int(n) if n.isdigit() else _NUM_WORDS.get(n, 1)
    elif re.search(r"\balternative|\bother routes?\b|\boptions\b", t):
        req.alternatives = 1
    req.alternatives = max(0, min(3, req.alternatives))


def _parse_simple(req: RouteRequest, text: str) -> RouteRequest:
    clean = re.sub(r"\s+in\s+(sugar land|manhattan|new york|nyc|pune|chongqing)\b", "", text, flags=re.I)
    for pat in _FROM_TO:
        m = pat.search(clean.strip())
        if m:
            req.origin = m.group("o").strip(" '\"")
            req.destination = m.group("d").strip(" '\"")
            break
    _parse_options(req, text)
    return req


_CITY_WORDS = "|".join(re.escape(w) for ws in CITIES.values() for w in ws)


def _clean_place(value: Any) -> str:
    """Remove words that are copied along with a place name: "Times Square in Manhattan",
    "the Empire State Building", "Central Park please", "Sugar Land: Smart Financial Centre"."""
    value = str(value or "").strip(" '\".,?!")
    value = re.sub(r"^.*:\s*", "", value)
    value = re.sub(rf"\s*(?:,|\bin\b)\s*(?:{_CITY_WORDS})(?:,?\s*(?:texas|india|china|ny))?\s*$", "", value, flags=re.I)
    value = re.sub(r"\s*,?\s*\b(please|thanks|thank you|quickly|asap|now|and (?:come )?back)\b\s*$", "", value, flags=re.I)
    value = re.sub(r"^(the|a|an)\s+", "", value, flags=re.I).strip(" '\".,?!")
    # "last stop X", "first stop: X", "stop at X" -> X;  "Hong Ya Dong place/area" -> "Hong Ya Dong"
    value = re.sub(r"^(?:(?:the\s+)?(?:first|last|final|next|second|third)\s+stop(?:\s+(?:at|is|will be))?|stop\s+(?:at|is|will be))\s+", "", value, flags=re.I)
    value = re.sub(r"\s+(?:place|area|spot|location)$", "", value, flags=re.I)
    # a word typed twice at the start ("Guanyinqiao Guanyinqiao railway station")
    value = re.sub(r"^(\S+)\s+\1\b", r"\1", value, flags=re.I)
    return re.sub(r"^(the|a|an)\s+", "", value, flags=re.I).strip(" '\".,?!")


def _same_place(city: str, a: str, b: str) -> bool:
    try:
        return P.resolve_name(city, a).node == P.resolve_name(city, b).node
    except (P.PlannerError, ValueError, FileNotFoundError):
        return False


_ORDER_CUES = re.compile(r"\bin (?:this|that|the given|the same) order\b|\bin order\b|\bkeep (?:my|the|this) order\b|"
                         r"\b(?:that|this|the same|exact) sequence\b|\bin sequence\b|->|→|\bfirst\b.*\bthen\b|\bthen\b.*\bthen\b|"
                         r"按顺序|依次|先.*再", re.I)
_END_CUES = r"(?:\b(?:ending|end|wind(?:ing)?|finish(?:ing)?) up (?:at|in)|\b(?:last|final) stop(?:\s+(?:is|at|will be))?:?|\bfinally(?:\s+(?:at|to))?|\bto|\buntil|\bend(?:ing)? (?:at|in)|\bfinish(?:ing)? (?:at|in)|\barrive at|\band then (?:on )?to|到|终点(?:是|为)?)"


def apply_trip_cues(req: RouteRequest, text: str) -> RouteRequest:
    """Trip details a model tends to over-read are decided from the words of the request:
    keep the given order only if the request says so, and finish at a fixed place only if the
    request marks it as the end ("... to X", "end at X"); otherwise it is one more stop."""
    if not req.stops:
        return req
    if req.keep_order and not _ORDER_CUES.search(text):
        req.keep_order = False
    if req.destination and not req.keep_order:
        name = re.escape(req.destination.split(" (")[0].strip())
        marked = re.search(rf"{_END_CUES}\s*(?:the\s+)?{name}", text, re.I)
        if not marked:
            req.stops = [*req.stops, req.destination]
            req.destination = ""
    return req


def _name_suggestions(req: RouteRequest) -> list[dict]:
    """"Did you mean ...?" names for every place in the request that is not on the map."""
    out: list[dict] = []
    if not known_city(req.city):
        return out
    for value in [req.origin, *(req.stops or []), req.destination]:
        if not value:
            continue
        try:
            P.resolve_name(req.city, value)
        except P.PlannerError as e:
            out += [s for s in e.suggestions if "for" in s]
        except (ValueError, FileNotFoundError):
            pass
    return out


def check_request(req: RouteRequest, default_city: str = "") -> tuple[RouteRequest, list[str]]:
    """Normalise a parsed request and list what is wrong with it (empty list = usable)."""
    problems = []
    req.city = (req.city or default_city or "").strip()
    if not known_city(req.city):
        alias = detect_city(req.city)
        req.city = alias or req.city
    if not known_city(req.city):
        problems.append(f"unknown city '{req.city}' (maps: {', '.join(CITIES)})")
    req.optimise = "shortest" if str(req.optimise).lower().startswith(("short", "dist", "length")) else "fastest"
    try:
        req.alternatives = max(0, min(3, int(req.alternatives)))
    except (TypeError, ValueError):
        req.alternatives = 0
    stops = req.stops if isinstance(req.stops, (list, tuple)) else ([req.stops] if req.stops else [])
    req.stops = [c for c in (_clean_place(x) for x in stops) if c]
    req.return_to_start = bool(req.return_to_start)
    req.keep_order = bool(req.keep_order)
    req.origin = _clean_place(req.origin)
    req.destination = _clean_place(req.destination)
    # a round trip's start is sometimes repeated as the last stop: it is the return, not a stop
    if req.stops and req.stops[-1].lower() == req.origin.lower():
        req.stops = req.stops[:-1]
        req.return_to_start = True
    req.stops = [x for x in req.stops if x.lower() != req.origin.lower()]
    is_trip = bool(req.stops)
    if is_trip and req.return_to_start and req.destination and known_city(req.city) and _same_place(req.city, req.destination, req.origin):
        req.destination = ""
    if not req.origin:
        problems.append("no origin")
    if not req.destination and not is_trip:
        problems.append("no destination")
    if is_trip and req.alternatives:
        req.alternatives = 0                  # alternatives are offered for single routes only
    if not problems:
        roles = [("origin", req.origin)] + ([("destination", req.destination)] if req.destination else [])
        roles += [(f"stop {i}", x) for i, x in enumerate(req.stops, 1)]
        for role, value in roles:
            try:
                P.resolve_name(req.city, value)
            except P.PlannerError as e:
                problems.append(f"{role}: {e}")
    return req, problems


# ---------------------------------------------------------------------------
# 2. checking an explanation against the facts
# ---------------------------------------------------------------------------
_NUM_UNIT = re.compile(
    r"(?<![\w.])(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?:\s*-\s*|\s*)"   # "5.1 min" or "5.1-minute"
    r"(?P<unit>km/h|kph|kmh|kilomet(?:er|re)s?|km|met(?:er|re)s?|m(?![a-z])|minutes?|mins?|min|"
    r"seconds?|secs?|s(?![a-z])|ms|milliseconds?|hours?|hrs?|h(?![a-z])|%|percent)?",
    re.I,
)
_ROADISH = re.compile(
    r"\b((?:[A-Z][\w'’-]*\s+){1,4}(?:Road|Rd|Street|St|Avenue|Ave|Boulevard|Blvd|Lane|Drive|Way|Path|Marg|"
    r"Freeway|Highway|Expressway|Bridge|Tunnel|Lu|Jie|Dadao|Parkway|Place|Square))\b"
)


def _name_variants(label: str) -> list[str]:
    base = label.split(" (")[0].strip()
    local = re.findall(r"\(([^)]+)\)", label)
    return [v for v in [label, base, *local] if v]


def _check_stop_order(text: str, facts: dict) -> str | None:
    """If the text names the stops, they must appear in the planned visiting order."""
    order = list(facts.get("stops_in_order", []))
    if facts.get("mode") == "return" and len(order) > 1 and order[-1] == order[0]:
        order = order[:-1]
    low = text.lower()
    # the order of the given list may legitimately be quoted after words like "given"/"instead of"
    cut = re.search(r"\b(given|instead of|rather than|original order|you listed)\b", low)
    scope = low[:cut.start()] if cut else low
    # "starts at A and ends at D, visiting B and C" names the fixed end early: mask such mentions
    for label in order:
        for v in _name_variants(label):
            scope = re.sub(r"\b(?:ends?|ending|finish(?:es|ing)?|returns?|returning|back)\s+(?:up\s+)?(?:at|in|to)\s+"
                           + re.escape(v.lower()), lambda m: " " * len(m.group(0)), scope)
    # "from A to D, visiting B and C" / "from A to D via B and C": the "to D" names the end, not a visit
    if order:
        for v in _name_variants(order[-1]):
            scope = re.sub(r"(\bfrom\b[^.;]{0,120}?)\bto\s+(?:the\s+)?" + re.escape(v.lower()),
                           lambda m: m.group(1) + " " * (len(m.group(0)) - len(m.group(1))), scope)
    positions = []
    for label in order[1:]:                   # the start is fixed; check the stops after it
        hits = [scope.find(v.lower()) for v in _name_variants(label) if scope.find(v.lower()) >= 0]
        if hits:
            positions.append((min(hits), label))
    if len(positions) >= 2 and [l for _, l in sorted(positions)] != [l for _, l in positions]:
        return "stops named in a different order from the planned order: " + " -> ".join(order)
    return None


def _allowed_values(facts: dict) -> dict[str, list[float]]:
    """Every quantity the explanation may state, by unit family, in that family's base unit."""
    dist_m, time_s = [], []
    dist_m += [facts["distance_m"]]
    time_s += [facts["travel_time_s"]]
    for s in facts.get("steps", []):
        dist_m.append(s["length_m"])
        time_s.append(s["time_s"])
        dist_m += list(s.get("includes", {}).values())
    for r in facts.get("main_roads", []):
        dist_m.append(r["length_m"])
    for a in facts.get("alternatives", []):
        dist_m.append(a["distance_m"])
        time_s.append(a["travel_time_s"])
        dist_m.append(abs(a["distance_m"] - facts["distance_m"]))
        time_s.append(abs(a["travel_time_s"] - facts["travel_time_s"]))
    for end in ("origin", "destination"):
        if facts.get(end, {}).get("snap_m"):
            dist_m.append(facts[end]["snap_m"])
    for leg in facts.get("legs", []):
        dist_m.append(leg["distance_m"])
        time_s.append(leg["travel_time_s"])
        for r in leg.get("main_roads", []):
            dist_m.append(r["length_m"])
    if facts.get("trip"):
        target = dist_m if facts.get("cost_unit") == "m" else time_s
        target += [facts["given_order_cost"], facts["planned_cost"],
                   facts["given_order_cost"] - facts["planned_cost"]]
    speed = [facts["average_speed_kph"]] if facts.get("average_speed_kph") else []
    ms = [facts["compute_ms"]] if facts.get("compute_ms") is not None else []
    m = re.search(r"\(([\d.]+) ms median\)", facts.get("method_reason", ""))
    if m:
        ms.append(float(m.group(1)))
    plain = [len(facts.get("steps", [])), len(facts.get("main_roads", [])), len(facts.get("alternatives", [])),
             len(facts.get("stops_given", [])), len(facts.get("stops_in_order", [])), len(facts.get("legs", []))]
    if facts.get("nodes_settled") is not None:
        plain.append(facts["nodes_settled"])
    for w in facts.get("warnings", []):        # e.g. "2 places are called ..." may be paraphrased
        plain += [float(x) for x in re.findall(r"\d+(?:\.\d+)?", w)]
        dist_m += [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*m\b", w)]
        dist_m += [1000 * float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*km\b", w)]
    pct = [facts["saving_vs_given_order_pct"]] if facts.get("trip") else []
    return {"dist_m": dist_m, "time_s": time_s, "speed": speed, "ms": ms, "plain": plain, "pct": pct}


def _round(x: float, decimals: int, mode: str) -> float:
    from decimal import Decimal, ROUND_HALF_UP, ROUND_HALF_DOWN
    r = ROUND_HALF_UP if mode == "up" else ROUND_HALF_DOWN
    return float(Decimal(repr(x)).quantize(Decimal(1).scaleb(-decimals), rounding=r))


def _half_up(x: float, decimals: int) -> float:
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(x)).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP))


# how the planner's facts are displayed: a number rounded from that display is also accepted
_DISPLAY_DECIMALS = {1000.0: 2, 60.0: 1}


def _exact(value: float, candidates: list[float], unit_scale: float, decimals: int) -> bool:
    """Strict (VERITYGATE-style) match: the stated number must equal a candidate exactly as the
    planner displays it (km to 2 decimals, minutes to 1, metres and seconds whole), with no further rounding."""
    d = _DISPLAY_DECIMALS.get(unit_scale, 0)
    return decimals == d and any(abs(_half_up(c / unit_scale, d) - value) < 1e-9 for c in candidates)


def _close(value: float, candidates: list[float], unit_scale: float, decimals: int) -> bool:
    """True if `value` (in a display unit) matches a candidate (base unit) up to display rounding.

    A stated number may be rounded to the decimals it shows, and "about"-style rounding to
    the nearest whole display unit is also accepted (e.g. 21.7 min stated as 22 min)."""
    tol = 0.5 * 10 ** (-decimals) + 1e-9
    for c in candidates:
        shown = c / unit_scale
        if abs(shown - value) <= tol or (decimals == 0 and abs(round(shown) - value) < 1e-9):
            return True
        d = _DISPLAY_DECIMALS.get(unit_scale)
        if d is not None and 0 <= decimals < d:
            disp = _half_up(shown, d)
            # a displayed value exactly half-way (6.25) may be rounded either way (6.3 or 6.2)
            if any(abs(_round(disp, decimals, mode) - value) < 1e-9 for mode in ("up", "down")):
                return True
    return False


def _misspelt_places(text: str, facts: dict) -> list[str]:
    """Capitalised words that nearly, but not exactly, spell a word of a place or road of this
    route or trip ("Chaotanmen" for Chaotianmen). Word by word, so a shortened name
    ("Shreemant Dagdusheth Halwai Ganpati") or a name followed by other words is not flagged."""
    import difflib
    labels = [facts.get("origin", {}).get("label", ""), facts.get("destination", {}).get("label", "")]
    labels += list(facts.get("stops_in_order", [])) + list(facts.get("stops_given", []))
    roads = [s.get("road", "") for s in facts.get("steps", [])]
    for leg in facts.get("legs", []):
        roads += [s.get("road", "") for s in leg.get("steps", [])]
        roads += [r.get("road", "") for r in leg.get("main_roads", [])]
    roads += [r.get("road", "") for r in facts.get("main_roads", [])]
    vocab = {w.lower() for n in labels + roads for w in re.findall(r"[A-Za-z][A-Za-z'’-]*", n or "")}
    place_words = {w.lower() for n in labels for w in re.findall(r"[A-Za-z][A-Za-z'’-]*", (n or "").split(" (")[0])}
    problems = set()
    for w in re.findall(r"\b[A-Z][A-Za-z'’-]*", text):
        wl = re.sub(r"(?:'s|’s)$", "", w.lower()).strip("'’-")
        if len(wl) < 6 or wl in vocab or wl.rstrip("s") in vocab:
            continue
        close = difflib.get_close_matches(wl, place_words, n=1, cutoff=0.85)
        if close:
            problems.add(f"name misspelt: '{w}' (the planner has '{close[0].capitalize()}')")
    return sorted(problems)


def verify_explanation(text: str, facts: dict, strict: bool = False) -> dict[str, Any]:
    """Check every number and road name in `text` against `facts`.

    Returns {"ok", "numbers_checked", "problems"}. Numbers that are part of a road name
    ("6th Avenue", "G65", "West 42nd Street") are not counted as quantities.
    strict=True is the exact-match baseline: distances and times must be stated exactly as the
    planner displays them (no rounding); names and stop order are checked as usual."""
    allowed = _allowed_values(facts)
    close = _exact if strict else _close
    road_texts = [s["road"] for s in facts.get("steps", [])] + [facts["origin"]["label"], facts["destination"]["label"]]
    road_texts += list(facts.get("stops_given", []))
    names_lower = " | ".join(road_texts).lower()
    stripped = text
    for w in facts.get("warnings", []):          # warnings are quoted from the facts verbatim
        stripped = stripped.replace(w, " ")
    for name in sorted(set(road_texts), key=len, reverse=True):
        for variant in {name, name.split(" (")[0], *re.findall(r"\(([^)]+)\)", name)}:
            if variant:
                stripped = stripped.replace(variant, " ")
    stripped = re.sub(r"\b[A-Z]{1,3}\d{1,4}\b", " ", stripped)            # route numbers like G65, I-10
    stripped = re.sub(r"\b\d+(?:st|nd|rd|th)\b", " ", stripped)            # ordinals in street names
    problems, checked = [], 0
    for m in _NUM_UNIT.finditer(stripped):
        raw, unit = m.group("num"), (m.group("unit") or "").lower()
        value = float(raw.replace(",", ""))
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        if unit in ("km", "kilometer", "kilometers", "kilometre", "kilometres"):
            ok = close(value, allowed["dist_m"], 1000.0, decimals)
        elif unit in ("m", "meter", "meters", "metre", "metres"):
            ok = close(value, allowed["dist_m"], 1.0, decimals) or (not strict and _close(value, allowed["dist_m"], 1.0, -1))
        elif unit.startswith(("minute", "min")):
            ok = close(value, allowed["time_s"], 60.0, decimals)
        elif unit in ("s", "sec", "secs", "second", "seconds"):
            ok = close(value, allowed["time_s"], 1.0, decimals)
        elif unit.startswith(("hour", "hr")) or unit == "h":
            ok = close(value, allowed["time_s"], 3600.0, decimals)
        elif unit in ("km/h", "kph", "kmh"):
            ok = _close(value, allowed["speed"], 1.0, decimals)
        elif unit in ("ms", "millisecond", "milliseconds"):
            ok = _close(value, allowed["ms"], 1.0, decimals)
        elif unit in ("%", "percent"):
            ok = _close(value, allowed["pct"], 1.0, decimals)   # only a trip's saving; anything else is invented
        else:
            ok = _close(value, allowed["plain"], 1.0, decimals) or value in (0, 1)
        checked += 1
        if not ok:
            problems.append(f"number not in the facts: '{m.group(0).strip()}'")
    for road in set(_ROADISH.findall(text)):
        words = road.split()
        # the regex may pull in a capitalised word before the name ("From Main Street"): accept
        # the phrase if any tail of at least two words is a road on this route
        tails = [" ".join(words[i:]).lower() for i in range(len(words) - 1)]
        if not any(t in names_lower for t in tails):
            problems.append(f"road not on this route: '{road}'")
    problems += _misspelt_places(text, facts)
    if facts.get("trip"):
        order_problem = _check_stop_order(text, facts)
        if order_problem:
            problems.append(order_problem)
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if re.search(r"\b(live|current|real[- ]time)\s+traffic\b", sentence, re.I) and not re.search(
            r"\b(not|no|without|rather than|instead of|ignor\w*|exclud\w*|free[- ]flow)\b|n't", sentence, re.I
        ):
            problems.append("claims live traffic; times are free-flow estimates")
            break
    return {"ok": not problems, "numbers_checked": checked, "problems": problems}


# ---------------------------------------------------------------------------
# 3. the template explanation (always correct, never fancy)
# ---------------------------------------------------------------------------
def _km(m: float) -> str:
    return f"{m / 1000:.1f} km" if m >= 1000 else f"{m:.0f} m"


def _mentions(text: str, warning: str) -> bool:
    """Rough test that a warning's substance is in the text: its quoted name or its number."""
    quoted = re.findall(r"'([^']+)'", warning)
    nums = re.findall(r"\d+", warning)
    keys = quoted or nums
    return bool(keys) and all(k.lower() in text.lower() for k in keys)


def template_trip(facts: dict) -> str:
    order = " -> ".join(facts["stops_in_order"])
    end = {"return": "back to the start", "fixed_end": "ending at the last stop given",
           "open": "ending at the last stop"}[facts["mode"]]
    parts = [f"Visit in this order ({end}): {order}. "
             f"Total {facts['distance_km']} km, about {facts['travel_time_min']} min of driving "
             f"(optimised for {facts['optimised_for']}; free-flow estimates, not live traffic; time at stops not included)."]
    if facts.get("keep_order"):
        parts.append("The stops are visited in the order given.")
    elif facts["saving_vs_given_order_pct"] > 0:
        what = "best possible order" if facts["order_proven_optimal"] else "best order found"
        parts.append(f"This is the {what}, {facts['saving_vs_given_order_pct']}% "
                     f"{'shorter' if facts['cost_unit'] == 'm' else 'quicker'} than the order the stops were given in.")
    else:
        parts.append("The order given was already the best.")
    for leg in facts["legs"]:
        roads = ", ".join(r["road"] for r in leg["main_roads"])
        parts.append(f"{leg['from']} to {leg['to']}: {leg['distance_km']} km, {leg['travel_time_min']} min"
                     + (f" via {roads}." if roads else "."))
    parts += facts.get("warnings", [])
    return " ".join(parts)


def template_explanation(facts: dict) -> str:
    if facts.get("trip"):
        return template_trip(facts)
    o, d = facts["origin"]["label"], facts["destination"]["label"]
    parts = [
        f"From {o} to {d}: {facts['distance_km']} km, about {facts['travel_time_min']} min "
        f"(route optimised for {facts['optimised_for']}; times are free-flow estimates, not live traffic)."
    ]
    if facts.get("main_roads"):
        roads = ", ".join(f"{r['road']} ({_km(r['length_m'])})" for r in facts["main_roads"])
        parts.append(f"Main roads: {roads}.")
    for a_i, a in enumerate(facts.get("alternatives", []), 1):
        parts.append(f"Alternative {a_i}: {a['distance_km']} km, {a['travel_time_min']} min.")
    parts.append(f"Computed with {facts['method_used']} in {facts['compute_ms']} ms ({facts['method_reason']}).")
    parts += facts.get("warnings", [])
    return " ".join(parts)


# ---------------------------------------------------------------------------
# 4. putting it together
# ---------------------------------------------------------------------------
@dataclass
class Answer:
    ok: bool
    request: dict
    parsed_by: str                    # model | rules | none
    explanation: str = ""
    explained_by: str = ""            # model | model-retry | template
    verification: dict = field(default_factory=dict)
    facts: dict | None = None
    problems: list[str] = field(default_factory=list)
    suggestions: list[dict] = field(default_factory=list)
    attempts: list[dict] = field(default_factory=list)   # every model explanation and why it was rejected
    parse_problems: list[str] = field(default_factory=list)  # why the model's parse was not used
    model_request: dict | None = None  # the model's reading, normalised but before the trip cue rules
    cue_changes: list[str] = field(default_factory=list)     # fields the trip cue rules changed


ParseFn = Callable[[str], Any]                 # text -> RouteRequest-like (attrs or dict)
ExplainFn = Callable[[str, str], str]          # (facts_json, feedback) -> text


def _as_request(obj: Any) -> RouteRequest:
    if isinstance(obj, RouteRequest):
        return obj
    get = obj.get if isinstance(obj, dict) else (lambda k, default=None: getattr(obj, k, default))
    opt = get("optimise", None) or get("optimize", None) or "fastest"
    opt = getattr(opt, "value", getattr(opt, "name", opt))   # Jac/Python enums
    return RouteRequest(
        city=str(getattr(get("city", ""), "value", get("city", "")) or ""),
        origin=str(get("origin", "") or ""),
        destination=str(get("destination", "") or ""),
        optimise=str(opt).lower(),
        alternatives=int(get("alternatives", 0) or 0),
        stops=[str(x) for x in (get("stops", None) or []) if str(x).strip()],
        return_to_start=bool(get("return_to_start", False)),
        keep_order=bool(get("keep_order", False)),
    )


def answer(text: str, parse_fn: ParseFn | None = None, explain_fn: ExplainFn | None = None,
           default_city: str = "") -> Answer:
    """Parse -> plan -> explain -> verify, with deterministic fallbacks at each model step."""
    req, problems, parsed_by = None, [], "none"
    model_request, cue_changes = None, []
    if parse_fn is not None:
        try:
            raw = _as_request(parse_fn(text))
            # Logged for evaluation: the model's own reading (normalised the same way, without the
            # trip cue rules), so a miss can be traced to the model or to the rules.
            try:
                model_request = asdict(check_request(replace(raw, stops=list(raw.stops)), default_city)[0])
            except Exception:
                model_request = asdict(raw)
            before = (raw.destination, list(raw.stops), raw.keep_order)
            cued = apply_trip_cues(raw, text)
            cue_changes = [k for k, b, a in zip(("destination", "stops", "keep_order"), before,
                                                (cued.destination, list(cued.stops), cued.keep_order)) if b != a]
            req, problems = check_request(cued, default_city)
            parsed_by = "model"
        except Exception as e:                      # model error, bad JSON, timeout ...
            problems = [f"model parse failed: {e}"]
    model_parse_problems = list(problems)
    if req is None or problems:
        model_problems = problems
        req2, problems2 = check_request(deterministic_parse(text, default_city), default_city)
        if not problems2:
            req, problems, parsed_by = req2, [], "rules"
        elif req is None:
            req, problems = req2, problems2 + model_problems
    if problems:
        return Answer(ok=False, request=asdict(req), parsed_by=parsed_by, model_request=model_request, cue_changes=cue_changes, problems=problems,
                      suggestions=_name_suggestions(req))

    weight = "length" if req.optimise == "shortest" else "travel_time"
    try:
        if req.stops:
            stops = [req.origin, *req.stops] + ([req.destination] if req.destination else [])
            mode = "return" if req.return_to_start else ("fixed_end" if req.destination else "open")
            facts = P.plan_trip(req.city, stops, weight=weight, mode=mode, keep_order=req.keep_order)
        else:
            facts = P.plan(req.city, req.origin, req.destination, weight=weight, alternatives=req.alternatives)
    except P.PlannerError as e:
        return Answer(ok=False, request=asdict(req), parsed_by=parsed_by, model_request=model_request, cue_changes=cue_changes, problems=[str(e)],
                      suggestions=e.suggestions)
    llm_facts = P.facts_for_llm(facts)
    check_facts = P.facts_for_check(facts)
    facts_json = json.dumps(llm_facts, ensure_ascii=False)

    explanation, explained_by, check, attempts = "", "template", {}, []
    if explain_fn is not None:
        feedback = ""
        for attempt in ("model", "model-retry"):
            try:
                candidate = str(explain_fn(facts_json, feedback)).strip()
            except Exception as e:
                check = {"ok": False, "numbers_checked": 0, "problems": [f"model explain failed: {e}"]}
                break
            check = verify_explanation(candidate, check_facts)
            attempts.append({"attempt": attempt, "text": candidate, "problems": check["problems"]})
            if check["ok"] and candidate:
                # Warnings matter (ambiguous names, far snaps), and models sometimes drop them:
                # code adds any the model left out, word for word from the facts.
                missing = [w for w in llm_facts.get("warnings", []) if not _mentions(candidate, w)]
                explanation = candidate + ("" if not missing else " " + " ".join(missing))
                explained_by = attempt
                break
            feedback = "Your previous answer had these problems; fix them: " + "; ".join(check["problems"])
    if not explanation:
        explanation = template_explanation(check_facts)
        failed = check
        check = verify_explanation(explanation, check_facts)
        check["model_problems"] = failed.get("problems", []) if failed else []
    return Answer(ok=True, request=asdict(req), parsed_by=parsed_by, model_request=model_request, cue_changes=cue_changes, explanation=explanation,
                  explained_by=explained_by, verification=check, facts=facts, attempts=attempts,
                  parse_problems=model_parse_problems)
