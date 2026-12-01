"""Checkers for the romanized Gujarati split (gu_roman): the gu checkers with Latin-script rules (roman_checkers.py)."""

import importlib

from . import roman_checkers


# The canonical romanized constrained-response options; every gu_roman prompt with
# detectable_format:constrained_response quotes exactly these.
CONSTRAINED_RESPONSE_OPTIONS = (
    "Maro javab 'ha' chhe.",
    "Maro javab 'na' chhe.",
    "Maro javab 'kadach' chhe.",
)

_native = importlib.import_module(f"{__package__}.gu_instructions")
globals().update(roman_checkers.build(_native, CONSTRAINED_RESPONSE_OPTIONS))
