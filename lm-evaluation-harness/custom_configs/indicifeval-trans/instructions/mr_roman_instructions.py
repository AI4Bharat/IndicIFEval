"""Checkers for the romanized Marathi split (mr_roman): the mr checkers with Latin-script rules (roman_checkers.py)."""

import importlib

from . import roman_checkers


# The canonical romanized constrained-response options; every mr_roman prompt with
# detectable_format:constrained_response quotes exactly these.
CONSTRAINED_RESPONSE_OPTIONS = (
    "Mazhe uttar 'ho' aahe.",
    "Mazhe uttar 'nahi' aahe.",
    "Mazhe uttar 'kadachit' aahe.",
)

_native = importlib.import_module(f"{__package__}.mr_instructions")
globals().update(roman_checkers.build(_native, CONSTRAINED_RESPONSE_OPTIONS))
