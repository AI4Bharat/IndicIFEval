"""Checkers for the romanized Bengali split (bn_roman): the bn checkers with Latin-script rules (roman_checkers.py)."""

import importlib

from . import roman_checkers


# The canonical romanized constrained-response options; every bn_roman prompt with
# detectable_format:constrained_response quotes exactly these.
CONSTRAINED_RESPONSE_OPTIONS = (
    "Amar uttor 'hyan'.",
    "Amar uttor 'na'.",
    "Amar uttor 'somvoboto'.",
)

_native = importlib.import_module(f"{__package__}.bn_instructions")
globals().update(roman_checkers.build(_native, CONSTRAINED_RESPONSE_OPTIONS))
