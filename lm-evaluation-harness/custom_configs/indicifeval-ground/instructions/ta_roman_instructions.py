"""Checkers for the romanized Tamil split (ta_roman): the ta checkers with Latin-script rules (roman_checkers.py)."""

import importlib

from . import roman_checkers


# The canonical romanized constrained-response options; every ta_roman prompt with
# detectable_format:constrained_response quotes exactly these.
CONSTRAINED_RESPONSE_OPTIONS = (
    "En bathil 'aam'",
    "En bathil 'illai'",
    "En bathil 'irukkalaam'",
)

_native = importlib.import_module(f"{__package__}.ta_instructions")
globals().update(roman_checkers.build(_native, CONSTRAINED_RESPONSE_OPTIONS))
