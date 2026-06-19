import config

# NOTE: import core.ingestion lazily inside each test, not at module top.
# Importing it at collection time binds ingestion's `embed_passages` to the real
# function before tests/test_reingest.py can patch it, breaking that test in the
# full-suite run.


def test_auto_compile_called_when_enabled(monkeypatch):
    from core import ingestion, wiki_compile
    called = {}
    monkeypatch.setattr(config, "WIKI_AUTO_COMPILE", True)
    monkeypatch.setattr(wiki_compile, "incremental_update", lambda n: called.setdefault("n", n))
    ingestion._maybe_wiki_autocompile("a.pdf")
    assert called["n"] == "a.pdf"


def test_auto_compile_skipped_when_disabled(monkeypatch):
    from core import ingestion, wiki_compile
    called = {}
    monkeypatch.setattr(config, "WIKI_AUTO_COMPILE", False)
    monkeypatch.setattr(wiki_compile, "incremental_update", lambda n: called.setdefault("n", n))
    ingestion._maybe_wiki_autocompile("a.pdf")
    assert "n" not in called
