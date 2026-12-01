"""Checkers for the romanized Kannada split (kn_roman): the kn checkers with Latin-script rules (roman_checkers.py)."""

import importlib

from . import roman_checkers


# The canonical romanized constrained-response options; every kn_roman prompt with
# detectable_format:constrained_response quotes exactly these.
CONSTRAINED_RESPONSE_OPTIONS = (
    "Nanna uttara haudu.",
    "Nanna uttara illa.",
    "Nanna uttara bahushaha haudu.",
)

_native = importlib.import_module(f"{__package__}.kn_instructions")
globals().update(roman_checkers.build(_native, CONSTRAINED_RESPONSE_OPTIONS))
