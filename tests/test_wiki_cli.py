from interfaces import cli
from core import wiki_compile


def test_cmd_wiki_compile_full(monkeypatch, capsys):
    monkeypatch.setattr(wiki_compile, "build_wiki", lambda only_slugs=None: {"pages_written": 3, "skipped_min_sources": 1})
    cli.cmd_wiki_compile("--full")
    out = capsys.readouterr().out
    assert "3" in out


def test_cmd_wiki_compile_single_doc(monkeypatch, capsys):
    captured = {}
    def fake_incremental(n):
        captured["n"] = n
        return {"pages_written": 1, "skipped_min_sources": 0}
    monkeypatch.setattr(wiki_compile, "incremental_update", fake_incremental)
    cli.cmd_wiki_compile("a.pdf")
    assert captured["n"] == "a.pdf"
    assert "1" in capsys.readouterr().out
