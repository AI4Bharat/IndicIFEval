"""Checkers for the romanized Hindi split (hi_roman): the hi checkers with Latin-script rules (roman_checkers.py)."""

import importlib

from . import roman_checkers


# The canonical romanized constrained-response options; every hi_roman prompt with
# detectable_format:constrained_response quotes exactly these.
CONSTRAINED_RESPONSE_OPTIONS = (
    "Mera jawab hai, haan",
    "Mera jawab hai, nahin",
    "Mera jawab hai, shayad",
)

_native = importlib.import_module(f"{__package__}.hi_instructions")
globals().update(roman_checkers.build(_native, CONSTRAINED_RESPONSE_OPTIONS))
