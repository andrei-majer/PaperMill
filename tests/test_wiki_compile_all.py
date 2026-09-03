"""Cold-start full-compile: compile_all must run Pass 1 for ingested sources
that lack a current extraction, then aggregate. These paths are NOT exercised by
the other wiki tests, which pre-seed extraction JSON."""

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


def test_needs_extraction_retries_a_partial_extraction(monkeypatch):
    # A chunk that failed to parse must not leave the doc "current" forever.
    monkeypatch.setattr(wiki_compile, "load_rules_version", lambda: "1.0")
    monkeypatch.setattr(wiki_compile, "load_extraction",
                        lambda n: {"rules_version": "1.0", "incomplete_ranges": [[21, 40]]})
    assert wiki_compile._needs_extraction("a.pdf") is True

    monkeypatch.setattr(wiki_compile, "load_extraction", lambda n: {"rules_version": "1.0"})
    assert wiki_compile._needs_extraction("a.pdf") is False
