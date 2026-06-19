import config
from core import ingestion


def test_auto_compile_called_when_enabled(monkeypatch):
    called = {}
    monkeypatch.setattr(config, "WIKI_AUTO_COMPILE", True)
    from core import wiki_compile
    monkeypatch.setattr(wiki_compile, "incremental_update", lambda n: called.setdefault("n", n))
    ingestion._maybe_wiki_autocompile("a.pdf")
    assert called["n"] == "a.pdf"


def test_auto_compile_skipped_when_disabled(monkeypatch):
    called = {}
    monkeypatch.setattr(config, "WIKI_AUTO_COMPILE", False)
    from core import wiki_compile
    monkeypatch.setattr(wiki_compile, "incremental_update", lambda n: called.setdefault("n", n))
    ingestion._maybe_wiki_autocompile("a.pdf")
    assert "n" not in called
