"""claimcheck: check the claims in model-written prose against facts computed by code.

The pattern this package serves is "let code compute, let the model talk": code computes every
fact, a language model writes the prose, and before the prose is shown a checker reads it and
accepts it only if every claim it makes is true of the facts. Display rounding that a careful
reader would accept is accepted (3.43 km stated as "3.4 km"); wrong rounding, invented numbers,
numbers credited to the wrong thing and false comparisons are rejected.

Pieces (each usable alone):

    quantities - find quantities with units in prose; match them to allowed values up to display
                rounding (`matches`, or the strict exact-match baseline `matches_exactly`)
    names     - capitalised words that nearly, but not exactly, spell a known name
    compare   - comparative and superlative claims about named items ("X is faster than Y",
                "X has the smallest median"), and numbers credited to the wrong item
    guard     - generate, check, retry once, then fall back to a template

No dependencies beyond the standard library. MIT licence, part of jac-llm-route-planner.
"""
from .quantities import Quantity, UNITS, Unit, extract_quantities, matches, matches_exactly, round_half
from .names import misspelt_words
from .compare import Claim, check_comparisons
from .guard import Checked, checked_generate

__all__ = ["Quantity", "UNITS", "Unit", "extract_quantities", "matches", "matches_exactly", "round_half",
           "misspelt_words", "Claim", "check_comparisons", "Checked", "checked_generate"]
__version__ = "0.1.0"
