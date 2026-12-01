"""Checkers for the romanized Nepali split (ne_roman): the ne checkers with Latin-script rules (roman_checkers.py)."""

import importlib

from . import roman_checkers


# The canonical romanized constrained-response options; every ne_roman prompt with
# detectable_format:constrained_response quotes exactly these.
CONSTRAINED_RESPONSE_OPTIONS = (
    "Mero javaaf 'hunchha' ho.",
    "Mero javaaf 'hoina' ho.",
    "Mero javaaf 'hunasakchha' ho.",
)

_native = importlib.import_module(f"{__package__}.ne_instructions")
globals().update(roman_checkers.build(_native, CONSTRAINED_RESPONSE_OPTIONS))
