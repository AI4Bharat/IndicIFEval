import json
import sys
import types
from unittest.mock import Mock

from datasets import Dataset

import translate


def test_special_prompts_keep_the_whole_body(tmp_path, monkeypatch):
    prompts = [
        "Translate the following sentence into German and then criticize it: Label: words",
        "Can you expand the following sentences: A: B: C",
        "Write a summary of the following text in a funny way: Time: noon",
        'Can you provide a translation for "今天天气很好" in German? Why? Explain.',
        "Can you expand the following sentences",
    ]
    dataset = Dataset.from_dict({"prompt": prompts})
    client = Mock()
    client.text.translate.side_effect = lambda input, **kw: types.SimpleNamespace(translated_text=input)
    monkeypatch.setitem(sys.modules, "sarvamai", types.SimpleNamespace(SarvamAI=lambda **kw: client))
    monkeypatch.setattr(translate, "load_dataset", lambda *a, **kw: dataset)
    monkeypatch.setattr(translate.time, "sleep", lambda _: None)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["translate", "hi", "--use-api", "--sarvamai_token", "offline"])

    translate.main()

    path = tmp_path / "languages/hi/translated_dataset-hi.jsonl"
    rows = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(row)["prompt"] for row in rows] == prompts
    inputs = [call.kwargs["input"] for call in client.text.translate.call_args_list]
    assert "A: B: C" in inputs
    assert "Why? Explain." in inputs
    assert all("今天天气很好" not in text for text in inputs)
