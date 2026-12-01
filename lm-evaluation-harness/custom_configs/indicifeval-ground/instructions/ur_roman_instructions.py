"""Checkers for the romanized Urdu split (ur_roman): the ur checkers with Latin-script rules (roman_checkers.py)."""

import importlib

from . import roman_checkers


# The canonical romanized constrained-response options; every ur_roman prompt with
# detectable_format:constrained_response quotes exactly these.
CONSTRAINED_RESPONSE_OPTIONS = (
    "Mera jawab 'haan' hai.",
    "Mera jawab 'nahin' hai.",
    "Mera jawab 'shayad' hai.",
)

_native = importlib.import_module(f"{__package__}.ur_instructions")
globals().update(roman_checkers.build(_native, CONSTRAINED_RESPONSE_OPTIONS))
