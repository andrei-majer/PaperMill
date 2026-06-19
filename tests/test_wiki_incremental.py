import config
from core import wiki_compile


def test_incremental_only_rebuilds_affected(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WIKI_MANIFEST_PATH", tmp_path / "manifest.json")
    captured = {}
    ex = {"pdf_name": "a.pdf", "rules_version": "1",
          "concepts": [{"name": "X", "raw_slug": "x", "canonical_slug": "x", "snippet": "s", "pages": [1]}],
          "entities": [], "summary": "", "contradiction_candidates": []}
    monkeypatch.setattr(wiki_compile, "extract_doc", lambda n: ex)
    monkeypatch.setattr(wiki_compile, "canonicalize", lambda m, e: {"concepts": {"x": "X"}, "entities": {}})
    monkeypatch.setattr(wiki_compile, "build_wiki", lambda only_slugs=None: captured.update({"slugs": only_slugs}) or {"pages_written": 0, "skipped_min_sources": 0})

    wiki_compile.incremental_update("a.pdf")
    assert "x" in captured["slugs"]
    assert "doc/a.pdf" in captured["slugs"]
