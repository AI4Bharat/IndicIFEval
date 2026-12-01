"""Checkers for the romanized Telugu split (te_roman): the te checkers with Latin-script rules (roman_checkers.py)."""

import importlib

from . import roman_checkers


# The canonical romanized constrained-response options; every te_roman prompt with
# detectable_format:constrained_response quotes exactly these.
CONSTRAINED_RESPONSE_OPTIONS = (
    "Na samadhanam 'avunu'",
    "Na samadhanam 'kaadu'",
    "Na samadhanam 'kaavachu'",
)

_native = importlib.import_module(f"{__package__}.te_instructions")
globals().update(roman_checkers.build(_native, CONSTRAINED_RESPONSE_OPTIONS))
