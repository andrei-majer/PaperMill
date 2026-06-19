import config
from core import wiki_retrieval
from core import wiki_manifest as wm


def test_wiki_search_returns_source_resolved_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WIKI_MANIFEST_PATH", tmp_path / "manifest.json")
    monkeypatch.setattr(config, "WIKI_CONCEPTS_DIR", tmp_path / "concepts")
    config.WIKI_CONCEPTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.WIKI_CONCEPTS_DIR / "x.md").write_text(
        "# X\n\nbody\n\n## Sources\n\n- [[doc:a.pdf]] pp. 1-2\n  > snippet text\n", encoding="utf-8")
    m = wm.load_manifest()
    m["pages"]["concepts/x"] = {"title": "X", "kind": "concepts", "sources": ["a.pdf"], "rules_version": "1"}
    m["concepts"]["x"] = {"canonical_name": "X", "aliases": []}
    wm.save_manifest(m)

    monkeypatch.setattr(wiki_retrieval, "_get_model", lambda role: "stub")
    monkeypatch.setattr(wiki_retrieval, "_generate", lambda *a, **k: ('{"slugs": ["concepts/x"]}', None))
    monkeypatch.setattr(wiki_retrieval, "_safety_scan", lambda chunks, q: chunks)

    chunks = wiki_retrieval.wiki_search("what is X")
    assert chunks and chunks[0]["source_pdf"] == "a.pdf"
    assert chunks[0]["section_hint"] == "wiki:concepts/x"
    assert chunks[0]["page_start"] == 1 and chunks[0]["page_end"] == 2


def test_source_filter(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WIKI_MANIFEST_PATH", tmp_path / "manifest.json")
    monkeypatch.setattr(config, "WIKI_CONCEPTS_DIR", tmp_path / "concepts")
    config.WIKI_CONCEPTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.WIKI_CONCEPTS_DIR / "x.md").write_text(
        "# X\n\nbody\n\n## Sources\n\n- [[doc:a.pdf]] pp. 1-2\n  > s\n", encoding="utf-8")
    m = wm.load_manifest()
    m["pages"]["concepts/x"] = {"title": "X", "kind": "concepts", "sources": ["a.pdf"], "rules_version": "1"}
    wm.save_manifest(m)
    monkeypatch.setattr(wiki_retrieval, "_get_model", lambda role: "stub")
    monkeypatch.setattr(wiki_retrieval, "_generate", lambda *a, **k: ('{"slugs": ["concepts/x"]}', None))
    monkeypatch.setattr(wiki_retrieval, "_safety_scan", lambda chunks, q: chunks)
    assert wiki_retrieval.wiki_search("q", source_filter="b.pdf") == []
