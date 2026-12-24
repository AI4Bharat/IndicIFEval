"""Both task families can be selected in a single lm_eval invocation."""

import importlib.util
from pathlib import Path

import pytest

CONFIGS = Path(__file__).resolve().parents[1] / "custom_configs"


def load_utils(subset):
    spec = importlib.util.spec_from_file_location(subset, CONFIGS / subset / "utils.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("first", ["indicifeval-ground", "indicifeval-trans"])
def test_combined_paragraph_rules(first):
    other = "indicifeval-trans" if first == "indicifeval-ground" else "indicifeval-ground"
    tasks = {subset: load_utils(subset) for subset in (first, other)}
    doc = {
        "key": 1,
        "prompt": "test",
        "instruction_id_list": ["length_constraints:number_paragraphs"],
        "kwargs": [{"num_paragraphs": 2}],
    }

    for subset, task in tasks.items():
        for separator in ("\n\n", "\n***\n"):
            scores = task.process_results_hi(doc, ["one" + separator + "two"])
            expected = (separator == "\n\n") == (subset == "indicifeval-ground")
            assert scores["prompt_level_strict_acc"] == expected
