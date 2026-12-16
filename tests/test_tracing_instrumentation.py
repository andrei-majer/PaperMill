import pytest

import config
from core import generation, paper_structure, retrieval, tracing, tree_retrieval, wiki_retrieval
from tests.test_tracing import FakeSdk, _on  # noqa: F401

CANARY = "CANARY_SECRET_TEXT"


@pytest.fixture(autouse=True)
def _reset():
    tracing._reset_for_tests()
    yield
    tracing._reset_for_tests()


@pytest.fixture(autouse=True)
def _outline(monkeypatch):
    monkeypatch.setattr(paper_structure, "_OUTLINE_INDEX", {"ch1": ("T", 100)})


def _stats(exact=True):
    n = 7 if exact else 0
    return generation.GenerationStats(provider="ollama", model="m", prompt_tokens=n,
                                      completion_tokens=n, total_tokens=2 * n,
                                      elapsed_sec=1.0, tokens_per_sec=7.0)


@pytest.fixture
def fake_llm(monkeypatch):
    monkeypatch.setattr(generation, "get_prompt", lambda name, **kw: f"{name} {CANARY} {kw.get('context', '')}")
    monkeypatch.setattr(generation, "scan_chat_input", lambda m: [CANARY, "x"])
    state = {"exact": True}
    monkeypatch.setattr(generation, "_dispatch",
                        lambda *a, **k: (f"answer {CANARY}", _stats(state["exact"])))
    return state


def _chunks():
    return [{"text": CANARY, "source_pdf": "C:/papers/a.pdf", "page_start": 1, "page_end": 2,
             "section_hint": CANARY, "chunk_index": 0, "_distance": 0.5}]


def _by(sdk, name):
    return [s for s in sdk.spans if s.name == name]


def test_cli_chat_trace_tree(monkeypatch, fake_llm):
    from interfaces import cli
    sdk = FakeSdk()
    _on(monkeypatch, sdk)
    monkeypatch.setattr(retrieval, "_search_impl", lambda q, k, f: _chunks())
    monkeypatch.setattr(cli, "_search_with_mode", lambda q, top_k=8: retrieval.search(q, top_k))
    monkeypatch.setattr(cli, "_save_chat_history", lambda h: None)
    cli.handle_chat(CANARY, [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}])
    root = _by(sdk, "answer")[0]
    assert root.attrs["entry"] == "cli_chat"
    assert root.attrs["history_turns"] == 1
    assert root.attrs["input_warnings"] == 2
    assert root.attrs["prompt_template"] == "chat_context_template"
    kids = [s.name for s in sdk.spans if s.parent is root]
    assert kids == ["retrieve", "build_prompt", "generate"]


def test_retrieve_span_chunk_meta(monkeypatch):
    sdk = FakeSdk()
    _on(monkeypatch, sdk)
    monkeypatch.setattr(retrieval, "_search_impl", lambda q, k, f: _chunks() * 2)
    with tracing.answer_trace("cli_chat"):
        retrieval.search(CANARY, top_k=5, source_filter=["a.pdf", "b.pdf"])
    r = _by(sdk, "retrieve")[0]
    assert r.attrs["n_chunks"] == 2 and r.attrs["top_k"] == 5
    assert r.attrs["source_filter_count"] == 2
    assert r.attrs["chunks"][0] == {"kind": "vector", "source_pdf": "a.pdf", "page_start": 1,
                                    "chunk_index": 0, "distance": 0.5}


def test_tree_and_wiki_substeps(monkeypatch, fake_llm):
    sdk = FakeSdk()
    _on(monkeypatch, sdk)
    monkeypatch.setattr(tree_retrieval, "_cached_summary_chunk", lambda q, f: None)
    monkeypatch.setattr(tree_retrieval, "list_tree_indexed_sources", lambda: ["a.pdf"])
    monkeypatch.setattr(tree_retrieval, "load_tree_index", lambda n: {"total_pages": 3, "sections": []})
    monkeypatch.setattr(tree_retrieval, "_format_tree_for_prompt", lambda t: "t")
    monkeypatch.setattr(tree_retrieval, "_safety_scan", lambda c, q: c)
    monkeypatch.setattr(tree_retrieval, "_parse_selections", lambda t: [])
    monkeypatch.setattr(wiki_retrieval.wm, "load_manifest", lambda: {"pages": {"k/s": {"title": "t"}}})
    monkeypatch.setattr(wiki_retrieval, "_select_candidates", lambda q, m: m["pages"])
    with tracing.answer_trace("cli_chat", mode="tree"):
        tree_retrieval.tree_search(CANARY)
    with tracing.answer_trace("cli_chat", mode="wiki"):
        wiki_retrieval.wiki_search(CANARY)
    rs = _by(sdk, "retrieve")
    assert len(rs) == 2
    for r in rs:
        calls = [s for s in sdk.spans if s.parent is r]
        assert [c.name for c in calls] == ["llm_call"]
        assert calls[0].attrs["prompt_tokens"] == 7
        assert calls[0].attrs["max_tokens"] > 0


def test_generate_span_fields(monkeypatch, fake_llm):
    sdk = FakeSdk()
    _on(monkeypatch, sdk)
    for prov, bill in [("ollama", "local"), ("lmstudio", "local"), ("claude", "api"),
                       ("openai", "api"), ("openrouter", "api"), ("weird", "unknown")]:
        monkeypatch.setattr(config, "LLM_PROVIDER", prov)
        with tracing.answer_trace("cli_chat"):
            generation._generate("mm", "sys", [{"role": "user", "content": "q"}], max_tokens=99)
        g = _by(sdk, "generate")[-1]
        assert g.attrs["billing"] == bill
        assert g.attrs["provider"] == "ollama" and g.attrs["model"] == "m"
        assert g.attrs["prompt_tokens"] == 7 and g.attrs["completion_tokens"] == 7
        assert g.attrs["tokens_exact"] is True and g.attrs["max_tokens"] == 99


def test_generate_span_omits_tokens_when_inexact(monkeypatch, fake_llm):
    sdk = FakeSdk()
    _on(monkeypatch, sdk)
    fake_llm["exact"] = False
    with tracing.answer_trace("cli_chat"):
        generation._generate("mm", "s", [{"role": "user", "content": "q"}])
    g = _by(sdk, "generate")[0]
    assert g.attrs["tokens_exact"] is False
    assert "prompt_tokens" not in g.attrs and "completion_tokens" not in g.attrs


def test_truncation_flag(monkeypatch, fake_llm):
    sdk = FakeSdk()
    _on(monkeypatch, sdk)
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(config, "OLLAMA_CONTEXT_TOKENS", 1000)
    with tracing.answer_trace("cli_chat"):
        monkeypatch.setattr(generation, "format_chunks_as_context", lambda c, for_chat=False: "x" * 50000)
        generation.chat("q", _chunks())
    b = _by(sdk, "build_prompt")[0]
    assert b.attrs["context_truncated"] is True
    assert b.attrs["context_chars"] == 50000
    assert b.attrs["est_prompt_tokens"] > 1000


def test_draft_section_root_has_section_id(monkeypatch, fake_llm):
    sdk = FakeSdk()
    _on(monkeypatch, sdk)
    monkeypatch.setattr(generation, "get_section_title", lambda s: "T")
    monkeypatch.setattr(generation, "get_section_target_words", lambda s: 100)
    monkeypatch.setattr(generation, "format_refs_for_prompt", lambda: "")
    monkeypatch.setattr(generation, "save_section", lambda *a, **k: None)
    monkeypatch.setattr(generation, "load_section", lambda s: {"text": CANARY})
    generation.draft_section("ch1", _chunks())
    generation.rewrite_section("ch1", chunks=_chunks())
    roots = _by(sdk, "answer")
    assert [r.attrs["entry"] for r in roots] == ["draft_section", "rewrite_section"]
    assert all(r.attrs["section_id"] == "ch1" for r in roots)
    for r in roots:
        assert [s.name for s in sdk.spans if s.parent is r] == ["build_prompt", "generate"]


def test_no_text_in_any_span(monkeypatch, fake_llm):
    from interfaces import cli
    sdk = FakeSdk()
    _on(monkeypatch, sdk)
    monkeypatch.setattr(retrieval, "_search_impl", lambda q, k, f: _chunks())
    monkeypatch.setattr(cli, "_search_with_mode", lambda q, top_k=8: retrieval.search(q, top_k))
    monkeypatch.setattr(cli, "_save_chat_history", lambda h: None)
    monkeypatch.setattr(generation, "get_section_title", lambda s: "T")
    monkeypatch.setattr(generation, "get_section_target_words", lambda s: 100)
    monkeypatch.setattr(generation, "format_refs_for_prompt", lambda: "")
    monkeypatch.setattr(generation, "save_section", lambda *a, **k: None)
    monkeypatch.setattr(generation, "load_section", lambda s: {"text": CANARY})
    cli.handle_chat(CANARY, [])
    generation.draft_section("s", _chunks(), instructions=CANARY)
    generation.rewrite_section("s", instructions=CANARY, chunks=_chunks())
    assert sdk.spans
    assert CANARY not in repr([s.attrs for s in sdk.spans])


def test_disabled_makes_no_spans(monkeypatch, fake_llm):
    monkeypatch.delenv("PAPERMILL_TRACING", raising=False)
    text, stats, warns = generation.chat("q", _chunks())
    assert text.startswith("answer") and stats.prompt_tokens == 7


def test_retrieve_without_root_makes_no_span(monkeypatch):
    sdk = FakeSdk()
    _on(monkeypatch, sdk)
    monkeypatch.setattr(retrieval, "_search_impl", lambda q, k, f: _chunks())
    assert retrieval.search("q") == _chunks()
    assert sdk.spans == []


def test_draft_inside_existing_root_keeps_template_meta(monkeypatch, fake_llm):
    sdk = FakeSdk()
    _on(monkeypatch, sdk)
    monkeypatch.setattr(generation, "get_section_title", lambda s: "T")
    monkeypatch.setattr(generation, "get_section_target_words", lambda s: 100)
    monkeypatch.setattr(generation, "format_refs_for_prompt", lambda: "")
    monkeypatch.setattr(generation, "save_section", lambda *a, **k: None)
    with tracing.answer_trace("draft_section"):
        generation.draft_section("ch1", _chunks())
    roots = _by(sdk, "answer")
    assert len(roots) == 1
    assert roots[0].attrs["section_id"] == "ch1"
    assert roots[0].attrs["prompt_template"] == "section_draft_template"
    assert roots[0].attrs["prompt_hash"]


def test_cli_cmd_draft_single_trace(monkeypatch, fake_llm):
    from interfaces import cli
    sdk = FakeSdk()
    _on(monkeypatch, sdk)
    monkeypatch.setattr(retrieval, "_search_impl", lambda q, k, f: _chunks())
    monkeypatch.setattr(cli, "_search_with_mode", lambda q, top_k=8: retrieval.search(q, top_k))
    monkeypatch.setattr(cli, "get_section_title", lambda s: "T")
    monkeypatch.setattr(generation, "get_section_title", lambda s: "T")
    monkeypatch.setattr(generation, "get_section_target_words", lambda s: 100)
    monkeypatch.setattr(generation, "format_refs_for_prompt", lambda: "")
    monkeypatch.setattr(generation, "save_section", lambda *a, **k: None)
    cli.cmd_draft("ch1")
    roots = [s for s in sdk.spans if s.parent is None]
    assert [r.name for r in roots] == ["answer"]
    assert [s.name for s in sdk.spans if s.parent is roots[0]] == ["retrieve", "build_prompt", "generate"]
    assert roots[0].attrs["prompt_template"] == "section_draft_template"


def test_cli_draft_free_text_section_id_not_recorded(monkeypatch, fake_llm):
    from interfaces import cli
    sdk = FakeSdk()
    _on(monkeypatch, sdk)
    monkeypatch.setattr(cli, "_search_with_mode", lambda q, top_k=8: _chunks())
    monkeypatch.setattr(generation, "get_section_target_words", lambda s: 100)
    monkeypatch.setattr(generation, "format_refs_for_prompt", lambda: "")
    monkeypatch.setattr(generation, "save_section", lambda *a, **k: None)
    cli.cmd_draft(CANARY)
    roots = _by(sdk, "answer")
    assert roots and all("section_id" not in r.attrs for r in roots)
    assert CANARY not in repr([s.attrs for s in sdk.spans])


def test_cli_draft_known_section_id_recorded(monkeypatch, fake_llm):
    from interfaces import cli
    sdk = FakeSdk()
    _on(monkeypatch, sdk)
    monkeypatch.setattr(cli, "_search_with_mode", lambda q, top_k=8: _chunks())
    monkeypatch.setattr(generation, "format_refs_for_prompt", lambda: "")
    monkeypatch.setattr(generation, "save_section", lambda *a, **k: None)
    cli.cmd_draft("ch1")
    assert _by(sdk, "answer")[0].attrs["section_id"] == "ch1"
