"""Cold-start full-compile: compile_all must run Pass 1 for ingested sources
that lack a current extraction, then aggregate. Also covers the no-tree-index
full-PDF fallback in _load_doc_text. These paths are NOT exercised by the other
wiki tests, which pre-seed extraction JSON."""

import core.db as db_module
from core import wiki_compile


def test_compile_all_extracts_then_aggregates(monkeypatch):
    monkeypatch.setattr(db_module, "list_sources", lambda: ["a.pdf", "b.pdf"])
    monkeypatch.setattr(wiki_compile, "_needs_extraction", lambda n: True)

    extracted = []
    monkeypatch.setattr(wiki_compile, "extract_doc",
                        lambda n: extracted.append(n) or {"pdf_name": n})

    built = {}

    def fake_build(only_slugs=None):
        built["called"] = True
        return {"pages_written": 2, "skipped_min_sources": 0}
    monkeypatch.setattr(wiki_compile, "build_wiki", fake_build)

    stats = wiki_compile.compile_all()

    assert extracted == ["a.pdf", "b.pdf"]
    assert built.get("called") is True
    assert stats["docs_extracted"] == 2
    assert stats["pages_written"] == 2


def test_compile_all_skips_up_to_date_sources(monkeypatch):
    monkeypatch.setattr(db_module, "list_sources", lambda: ["fresh.pdf", "stale.pdf"])
    # fresh.pdf already current; stale.pdf needs extraction
    monkeypatch.setattr(wiki_compile, "_needs_extraction", lambda n: n == "stale.pdf")

    extracted = []
    monkeypatch.setattr(wiki_compile, "extract_doc",
                        lambda n: extracted.append(n) or {"pdf_name": n})
    monkeypatch.setattr(wiki_compile, "build_wiki",
                        lambda only_slugs=None: {"pages_written": 0, "skipped_min_sources": 0})

    stats = wiki_compile.compile_all()

    assert extracted == ["stale.pdf"]
    assert stats["docs_extracted"] == 1


def test_load_doc_text_falls_back_to_full_pdf_without_tree(monkeypatch):
    captured = {}
    monkeypatch.setattr(wiki_compile, "load_tree_index", lambda n: None)
    monkeypatch.setattr(wiki_compile, "_pdf_page_count", lambda n: 3)
    monkeypatch.setattr(wiki_compile, "_extract_pages_text",
                        lambda pdf, start, end: captured.update(args=(pdf, start, end)) or "text")

    wiki_compile._load_doc_text("a.pdf")

    assert captured["args"] == ("a.pdf", 1, 3)  # whole PDF, not just page 1


def test_load_doc_text_prefers_tree_page_count(monkeypatch):
    captured = {}
    monkeypatch.setattr(wiki_compile, "load_tree_index", lambda n: {"total_pages": 5})
    monkeypatch.setattr(wiki_compile, "_pdf_page_count",
                        lambda n: (_ for _ in ()).throw(AssertionError("should not be called")))
    monkeypatch.setattr(wiki_compile, "_extract_pages_text",
                        lambda pdf, start, end: captured.update(args=(pdf, start, end)) or "text")

    wiki_compile._load_doc_text("a.pdf")

    assert captured["args"] == ("a.pdf", 1, 5)
