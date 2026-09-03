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


def test_tree_section_selection_keeps_thinking_on_with_a_trace_sized_budget(monkeypatch):
    # Selection is a relevance judgment, so thinking stays on and the budget must hold
    # the trace (2048 came back empty on deepseek-v4-flash). Captured at the call site.
    from core import tree_retrieval
    calls = []

    def fake_generate(model, system, messages, max_tokens=4096, disable_thinking=False):
        calls.append((max_tokens, disable_thinking))
        return json.dumps({"selections": []}), None

    monkeypatch.setattr(tree_retrieval, "_generate", fake_generate)
    monkeypatch.setattr(tree_retrieval, "_get_model", lambda role: "stub")
    monkeypatch.setattr(tree_retrieval, "_cached_summary_chunk", lambda q, f: None)
    monkeypatch.setattr(tree_retrieval, "list_tree_indexed_sources", lambda: ["a.pdf"])
    monkeypatch.setattr(tree_retrieval, "load_tree_index",
                        lambda n: {"total_pages": 3, "structure": [
                            {"title": "S", "summary": "", "start_page": 1, "end_page": 3, "children": []}]})
    monkeypatch.setattr(tree_retrieval, "output_budget",
                        lambda preferred, minimum=2048: max(minimum, min(preferred, 65536 // 4)))

    tree_retrieval.tree_search("q")

    assert calls == [(8192, False)]


def test_output_budget_shrinks_on_small_contexts(monkeypatch):
    # An 8192 reserve on an 8192-token server would leave the prompt no room at all.
    from core import generation
    monkeypatch.setattr(generation, "_context_limit_tokens", lambda: 8192)
    assert generation.output_budget(8192) == 2048
    monkeypatch.setattr(generation, "_context_limit_tokens", lambda: 65536)
    assert generation.output_budget(8192) == 8192
    monkeypatch.setattr(generation, "_context_limit_tokens", lambda: 180_000)
    assert generation.output_budget(8192) == 8192  # never above the preferred value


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
