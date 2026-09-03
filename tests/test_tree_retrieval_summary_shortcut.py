from core import tree_retrieval


def test_whole_document_phrases_match():
    for q in [
        "Summarize the whole document",
        "summarize the entire document",
        "Give me an overview of the document",
        "summarize this paper",
        "summarize everything",
        "document summary please",
        "summarize the pdf",
    ]:
        assert tree_retrieval._WHOLE_DOCUMENT_PATTERNS.search(q), q


def test_narrow_questions_do_not_match():
    # These must fall through to normal section-selection retrieval, not the
    # fixed cached summary — a false positive here would answer the wrong thing.
    for q in [
        "What does section 3.4 say about the timeline?",
        "Summarize the risk scoring methodology",
        "What are the reporting deadlines?",
        "Summarize this",
    ]:
        assert not tree_retrieval._WHOLE_DOCUMENT_PATTERNS.search(q), q


def test_shortcut_returns_none_when_query_does_not_match(monkeypatch):
    monkeypatch.setattr(tree_retrieval, "list_tree_indexed_sources", lambda: ["a.pdf"])
    assert tree_retrieval._cached_summary_chunk("what about section 2?", None) is None


def test_shortcut_returns_none_when_multiple_candidates_and_no_filter(monkeypatch):
    monkeypatch.setattr(tree_retrieval, "list_tree_indexed_sources", lambda: ["a.pdf", "b.pdf"])
    assert tree_retrieval._cached_summary_chunk("summarize the whole document", None) is None


def test_shortcut_returns_none_when_no_summary_cached(monkeypatch):
    monkeypatch.setattr(tree_retrieval, "list_tree_indexed_sources", lambda: ["a.pdf"])
    monkeypatch.setattr(tree_retrieval, "get_document_summary", lambda n: None)
    assert tree_retrieval._cached_summary_chunk("summarize the whole document", None) is None


def test_shortcut_returns_the_cached_summary_as_one_chunk(monkeypatch):
    monkeypatch.setattr(tree_retrieval, "list_tree_indexed_sources", lambda: ["a.pdf"])
    monkeypatch.setattr(tree_retrieval, "get_document_summary", lambda n: {"text": "S.", "model": "m"})
    out = tree_retrieval._cached_summary_chunk("summarize the whole document", None)
    assert len(out) == 1
    assert out[0]["text"] == "S."
    assert out[0]["source_pdf"] == "a.pdf"


def test_shortcut_honors_explicit_source_filter_even_with_multiple_indexed(monkeypatch):
    monkeypatch.setattr(tree_retrieval, "list_tree_indexed_sources", lambda: ["a.pdf", "b.pdf"])
    monkeypatch.setattr(tree_retrieval, "get_document_summary", lambda n: {"text": f"S({n})", "model": "m"})
    out = tree_retrieval._cached_summary_chunk("summarize the whole document", "b.pdf")
    assert out[0]["source_pdf"] == "b.pdf"
    assert out[0]["text"] == "S(b.pdf)"


def test_tree_search_uses_the_shortcut_and_skips_the_llm_selection_call(monkeypatch):
    monkeypatch.setattr(tree_retrieval, "list_tree_indexed_sources", lambda: ["a.pdf"])
    monkeypatch.setattr(tree_retrieval, "get_document_summary", lambda n: {"text": "S.", "model": "m"})
    monkeypatch.setattr(tree_retrieval, "_safety_scan", lambda chunks, query: chunks)

    def fail_generate(*a, **k):
        raise AssertionError("tree_search should not call the LLM when the summary shortcut applies")
    monkeypatch.setattr(tree_retrieval, "_generate", fail_generate)

    out = tree_retrieval.tree_search("summarize the whole document")
    assert out == [{
        "text": "S.", "source_pdf": "a.pdf", "page_start": 1, "page_end": None,
        "section_hint": "Whole-document summary", "chunk_index": 0,
    }]
