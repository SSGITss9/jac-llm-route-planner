"""Generate, check, retry once, then fall back to a template."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Checked:
    text: str                  # what to show
    source: str                # "model", "model_retry" or "template"
    attempts: int              # model calls made
    problems: list[list[str]] = field(default_factory=list)   # the problems of each rejected attempt


def checked_generate(generate: Callable[[list[str]], str], check: Callable[[str], list[str]],
                     template: Callable[[], str], retries: int = 1) -> Checked:
    """Call `generate` (given the problems of the previous attempt, empty at first), check its
    text with `check` (a list of problems, empty if the text is right), and retry up to `retries`
    times; if no attempt passes, return `template()`, which must be right by construction.
    An exception from `generate` counts as a failed attempt."""
    history: list[list[str]] = []
    feedback: list[str] = []
    for attempt in range(1 + retries):
        try:
            text = generate(feedback)
        except Exception as exc:          # a model call that fails is a failed attempt, not a crash
            history.append([f"generation failed: {exc}"])
            continue
        problems = check(text)
        if not problems:
            return Checked(text, "model" if attempt == 0 else "model_retry", attempt + 1, history)
        history.append(problems)
        feedback = problems
    return Checked(template(), "template", 1 + retries, history)
