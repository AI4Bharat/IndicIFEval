"""Tests for the romanized-split checkers (custom_configs/*/instructions/roman_checkers.py).

Run from lm-evaluation-harness/:  pytest tests/test_roman_checkers.py
The English sentence splitter needs NLTK's punkt data (as the `en` split does).
Set INDICIFEVAL_DATA_DIR to a local copy of the dataset (with <config>/<lang>_roman-*.parquet) to also run the
smoke test over every romanized row.
"""

import glob
import importlib
import os
import pathlib
import sys

import pytest


CONFIGS = pathlib.Path(__file__).resolve().parents[1] / "custom_configs"
SUBSETS = ("indicifeval-ground", "indicifeval-trans")
LANGS = ("as", "bn", "gu", "hi", "kn", "ml", "mr", "ne", "or", "pa", "sa", "ta", "te", "ur")


def _load(subset):
    """Import a subset's utils.py in isolation (both subsets use the same module names)."""
    for name in list(sys.modules):
        if name in ("utils", "instructions_registry", "instructions") or name.startswith("instructions."):
            del sys.modules[name]
    path = str(CONFIGS / subset)
    sys.path[:] = [p for p in sys.path if not p.startswith(str(CONFIGS))]
    sys.path.insert(0, path)
    return importlib.import_module("utils")


@pytest.fixture(scope="module", params=SUBSETS)
def subset(request):
    utils = _load(request.param)
    return request.param, utils, importlib.import_module("instructions_registry")


def _check(utils, lang, instruction_id, kwargs, response, prompt="prompt"):
    doc = {"key": 1, "instruction_id_list": [instruction_id], "prompt": prompt, "kwargs": [kwargs]}
    return utils.process_results(doc, [response], lang)["inst_level_strict_acc"][0]


def _roman(subset_name):
    return importlib.import_module("instructions.roman_checkers")


@pytest.mark.parametrize("lang", ["en", "hi", "hi_roman"])
def test_explicit_zero_bullet_count(subset, lang):
    _, utils, _ = subset
    doc = {
        "key": 1,
        "instruction_id_list": ["detectable_format:number_bullet_lists"],
        "prompt": "Use no bullet points.",
        "kwargs": [{"num_bullets": 0, "num_sentences": None}],
    }
    result = utils.process_results(doc, ["A plain sentence."], lang)
    assert result["inst_level_strict_acc"] == [True]
    assert result["inst_level_loose_acc"] == [True]
    assert utils.process_results(doc, ["- A bullet"], lang)["inst_level_strict_acc"] == [False]


def test_normalize_roman(subset):
    rc = _roman(subset[0])
    assert rc.normalize_roman("Kitaab") == rc.normalize_roman("kitab") == "kitab"
    assert rc.normalize_roman("Sheesha") == "shisha"
    assert rc.normalize_roman("Doodh") == rc.normalize_roman("duudh") == "dudh"
    assert rc.normalize_roman("Āsānī") == "asani"
    assert rc.normalize_roman("मेरा जवाब") == "मेरा जवाब"  # native script untouched
    assert rc.normalize_roman("क़िला") == "क़िला"


def test_every_roman_language_is_registered(subset):
    _, _, registry = subset
    for lang in LANGS:
        assert f"{lang}_roman" in registry.INSTRUCTION_DICT
        assert set(registry.INSTRUCTION_DICT[f"{lang}_roman"]) == set(registry.INSTRUCTION_DICT[lang])


def test_native_checkers_unchanged(subset):
    _, _, registry = subset
    for lang in LANGS:
        for cls in registry.INSTRUCTION_DICT[lang].values():
            assert cls.__module__ == f"instructions.{lang}_instructions"


@pytest.mark.parametrize("lang", LANGS)
def test_constrained_response_uses_canonical_options(subset, lang):
    _, utils, _ = subset
    options = importlib.import_module(f"instructions.{lang}_roman_instructions").CONSTRAINED_RESPONSE_OPTIONS
    cid = "detectable_format:constrained_response"
    for option in options:
        assert _check(utils, f"{lang}_roman", cid, {}, f"Some reasoning.\n{option}")
        assert _check(utils, f"{lang}_roman", cid, {}, f"{option.upper().rstrip('.')}")  # case / final stop
    assert not _check(utils, f"{lang}_roman", cid, {}, "Something unrelated.")


def test_keyword_spelling_variants(subset):
    _, utils, _ = subset
    lang = "hi_roman"
    assert _check(utils, lang, "keywords:existence", {"keywords": ["kitaab"]}, "Yeh meri kitab hai.")
    assert not _check(utils, lang, "keywords:existence", {"keywords": ["kitaab"]}, "Yeh mera ghar hai.")
    freq = {"keyword": "Shabd", "frequency": 2, "relation": "at least"}
    assert _check(utils, lang, "keywords:frequency", freq, "Ek shabd, doosra SHABD.")
    assert not _check(utils, lang, "keywords:frequency", freq, "Ek shabd.")
    forbidden = {"forbidden_words": ["paani"]}
    assert not _check(utils, lang, "keywords:forbidden_words", forbidden, "Mujhe pani chahiye.")
    assert _check(utils, lang, "keywords:forbidden_words", forbidden, "Mujhe chai chahiye.")


def test_end_and_postscript(subset):
    _, utils, _ = subset
    lang = "hi_roman"
    assert _check(utils, lang, "startend:end_checker", {"end_phrase": "Kya aur kuchh?"}, "Uttar.\nKya aur kuchh?")
    assert _check(utils, lang, "detectable_content:postscript", {"postscript_marker": "Punashch"},
                  "Uttar.\n\npunashch: dhanyavaad")
    assert _check(utils, lang, "detectable_content:postscript", {"postscript_marker": "P.S."}, "Uttar.\n\nP. S. ok")
    assert not _check(utils, lang, "detectable_content:postscript", {"postscript_marker": "Punashch"}, "Uttar.")


def test_letter_frequency_counts_ascii_letter(subset):
    _, utils, _ = subset
    kw = {"letter": "k", "let_frequency": 3, "let_relation": "at least"}
    assert _check(utils, "hi_roman", "keywords:letter_frequency", kw, "Kal kya kiya?")
    assert not _check(utils, "hi_roman", "keywords:letter_frequency", kw, "Aaj kya?")


def test_sentence_and_word_counts(subset):
    _, utils, _ = subset
    text = "Mera naam Ram hai। Main Dilli mein rehta hoon. Kya aap bhi?"
    assert _check(utils, "hi_roman", "length_constraints:number_sentences",
                  {"num_sentences": 3, "relation": "at least"}, text)
    assert not _check(utils, "hi_roman", "length_constraints:number_sentences",
                      {"num_sentences": 4, "relation": "at least"}, text)
    assert _check(utils, "hi_roman", "length_constraints:number_words", {"num_words": 12, "relation": "at least"}, text)
    assert not _check(utils, "hi_roman", "length_constraints:number_words",
                      {"num_words": 13, "relation": "at least"}, text)


DATA_DIR = os.environ.get("INDICIFEVAL_DATA_DIR")


@pytest.mark.skipif(not DATA_DIR, reason="set INDICIFEVAL_DATA_DIR to run over the dataset")
def test_every_roman_row_evaluates(subset):
    import pyarrow.parquet as pq

    name, utils, _ = subset
    for lang in LANGS:
        (path,) = glob.glob(f"{DATA_DIR}/{name}/{lang}_roman-*.parquet")
        for row in pq.read_table(path).to_pylist():
            out = utils.process_results(row, [row["prompt"]], f"{lang}_roman")
            assert len(out["inst_level_strict_acc"]) == len(row["instruction_id_list"])
