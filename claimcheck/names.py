"""Names that are nearly, but not exactly, right."""
from __future__ import annotations

import difflib
import re

_WORD = re.compile(r"[A-Za-z][A-Za-z'’-]*")


def misspelt_words(text: str, names: list[str], vocabulary: list[str] | None = None,
                   cutoff: float = 0.85, min_len: int = 6) -> list[tuple[str, str]]:
    """Capitalised words in `text` that nearly spell a word of one of `names` but are not a word
    of `names` or `vocabulary`: [(word as written, the word it nearly spells)].

    Word by word, so a shortened name, or a name followed by other words, is not flagged.
    `vocabulary` holds further correct words (road names, say) that are not to be suggested."""
    known = {w.lower() for n in list(names) + list(vocabulary or []) for w in _WORD.findall(n or "")}
    targets = sorted({w.lower() for n in names for w in _WORD.findall(n or "")})
    found = {}
    for w in re.findall(r"\b[A-Z][A-Za-z'’-]*", text):
        wl = re.sub(r"(?:'s|’s)$", "", w.lower()).strip("'’-")
        if len(wl) < min_len or wl in known or wl.rstrip("s") in known:
            continue
        close = difflib.get_close_matches(wl, targets, n=1, cutoff=cutoff)
        if close:
            found[w] = close[0]
    return sorted(found.items())
