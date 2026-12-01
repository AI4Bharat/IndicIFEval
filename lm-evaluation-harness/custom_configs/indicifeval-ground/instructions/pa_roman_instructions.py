"""Checkers for the romanized Punjabi split (pa_roman): the pa checkers with Latin-script rules (roman_checkers.py)."""

import importlib

from . import roman_checkers


# The canonical romanized constrained-response options; every pa_roman prompt with
# detectable_format:constrained_response quotes exactly these.
CONSTRAINED_RESPONSE_OPTIONS = (
    "Mera javab 'haan' hai.",
    "Mera javab 'nahin' hai.",
    "Mera javab 'shayad' hai.",
)

_native = importlib.import_module(f"{__package__}.pa_instructions")
globals().update(roman_checkers.build(_native, CONSTRAINED_RESPONSE_OPTIONS))
