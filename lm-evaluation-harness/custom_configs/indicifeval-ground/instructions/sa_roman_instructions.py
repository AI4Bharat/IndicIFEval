"""Checkers for the romanized Sanskrit split (sa_roman): the sa checkers with Latin-script rules (roman_checkers.py)."""

import importlib

from . import roman_checkers


# The canonical romanized constrained-response options; every sa_roman prompt with
# detectable_format:constrained_response quotes exactly these.
CONSTRAINED_RESPONSE_OPTIONS = (
    "Mama uttaram 'aam' asti.",
    "Mama uttaram 'na' asti.",
    "Mama uttaram 'sambhavatah' asti.",
)

_native = importlib.import_module(f"{__package__}.sa_instructions")
globals().update(roman_checkers.build(_native, CONSTRAINED_RESPONSE_OPTIONS))
