import json

import config
from core import tree_index


def test_toc_detection_and_structure_generation_disable_thinking(monkeypatch):
    calls = []

    def fake_generate(model, system, messages, max_tokens=4096, disable_thinking=False):
        calls.append(disable_thinking)
        return json.dumps({"has_toc": False}), None

    monkeypatch.setattr(tree_index, "_generate", fake_generate)
    tree_index._detect_toc([{"page_num": 1, "text": "no toc here"}])
    assert calls == [True]


def test_structure_generation_disables_thinking(monkeypatch):
    calls = []

    def fake_generate(model, system, messages, max_tokens=4096, disable_thinking=False):
        calls.append(disable_thinking)
        return json.dumps({"sections": []}), None

    monkeypatch.setattr(tree_index, "_generate", fake_generate)
    tree_index._generate_structure([{"page_num": 1, "text": "x"}])
    assert calls == [True]


def test_subdivision_keeps_thinking_enabled(monkeypatch):
    # Regression guard: with thinking off, subdivision was observed to hallucinate
    # a whole second table of contents as "children" of a small, unrelated leaf.
    calls = []

    def fake_generate(model, system, messages, max_tokens=4096, disable_thinking=False):
        calls.append(disable_thinking)
        return json.dumps({"subsections": []}), None

    monkeypatch.setattr(tree_index, "_generate", fake_generate)
    section = {"title": "Donations", "start_page": 43, "end_page": 43}
    tree_index._subdivide_section(section, [{"page_num": 43, "text": "x"}])
    assert calls == [False]
