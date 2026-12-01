"""Checkers for the romanized Odia split (or_roman): the or checkers with Latin-script rules (roman_checkers.py)."""

import importlib

from . import roman_checkers


# The canonical romanized constrained-response options; every or_roman prompt with
# detectable_format:constrained_response quotes exactly these.
CONSTRAINED_RESPONSE_OPTIONS = (
    "Mor uttar 'han' ate.",
    "Mor uttar 'na' ate.",
    "Mor uttar 'sambhavatah' ate.",
)

_native = importlib.import_module(f"{__package__}.or_instructions")
globals().update(roman_checkers.build(_native, CONSTRAINED_RESPONSE_OPTIONS))
