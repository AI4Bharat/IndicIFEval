"""Checkers for the romanized Malayalam split (ml_roman): the ml checkers with Latin-script rules (roman_checkers.py)."""

import importlib

from . import roman_checkers


# The canonical romanized constrained-response options; every ml_roman prompt with
# detectable_format:constrained_response quotes exactly these.
CONSTRAINED_RESPONSE_OPTIONS = (
    "Ente utharam athe ennaanu",
    "Ente utharam alla ennaanu",
    "Ente utharam saadhyamaakaam ennaanu",
)

_native = importlib.import_module(f"{__package__}.ml_instructions")
globals().update(roman_checkers.build(_native, CONSTRAINED_RESPONSE_OPTIONS))
