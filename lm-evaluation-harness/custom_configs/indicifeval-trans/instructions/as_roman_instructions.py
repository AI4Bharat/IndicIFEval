"""Checkers for the romanized Assamese split (as_roman): the as checkers with Latin-script rules (roman_checkers.py)."""

import importlib

from . import roman_checkers


# The canonical romanized constrained-response options; every as_roman prompt with
# detectable_format:constrained_response quotes exactly these.
CONSTRAINED_RESPONSE_OPTIONS = (
    "Mur uttor-to 'hoy'.",
    "Mur uttor-to 'nohoi'.",
    "Mur uttor-to 'hoyto'.",
)

_native = importlib.import_module(f"{__package__}.as_instructions")
globals().update(roman_checkers.build(_native, CONSTRAINED_RESPONSE_OPTIONS))
