# NOTE: import interfaces.cli / core.wiki_compile lazily inside each test, not at
# module top. `from interfaces import cli` pulls in core.ingestion at collection
# time, which binds ingestion's `embed_passages` to the real function before
# tests/test_reingest.py can patch it, breaking that test in the full-suite run.


def test_cmd_wiki_compile_full(monkeypatch, capsys):
    from interfaces import cli
    from core import wiki_compile
    monkeypatch.setattr(wiki_compile, "compile_all",
                        lambda: {"pages_written": 3, "skipped_min_sources": 1, "docs_extracted": 2})
    cli.cmd_wiki_compile("--full")
    out = capsys.readouterr().out
    assert "3" in out


def test_cmd_wiki_compile_single_doc(monkeypatch, capsys):
    from interfaces import cli
    from core import wiki_compile
    captured = {}
    def fake_incremental(n):
        captured["n"] = n
        return {"pages_written": 1, "skipped_min_sources": 0}
    monkeypatch.setattr(wiki_compile, "incremental_update", fake_incremental)
    cli.cmd_wiki_compile("a.pdf")
    assert captured["n"] == "a.pdf"
    assert "1" in capsys.readouterr().out
