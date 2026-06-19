import config
from core import wiki_retrieval
from core import wiki_manifest as wm


def test_flagged_chunk_dropped(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WIKI_MANIFEST_PATH", tmp_path / "manifest.json")
    monkeypatch.setattr(config, "WIKI_CONCEPTS_DIR", tmp_path / "concepts")
    config.WIKI_CONCEPTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.WIKI_CONCEPTS_DIR / "x.md").write_text(
        "# X\n\nbody\n\n## Sources\n\n- [[doc:a.pdf]] pp. 1-1\n  > bad\n", encoding="utf-8")
    m = wm.load_manifest()
    m["pages"]["concepts/x"] = {"title": "X", "kind": "concepts", "sources": ["a.pdf"], "rules_version": "1"}
    wm.save_manifest(m)
    monkeypatch.setattr(wiki_retrieval, "_get_model", lambda role: "stub")
    monkeypatch.setattr(wiki_retrieval, "_generate", lambda *a, **k: ('{"slugs": ["concepts/x"]}', None))
    monkeypatch.setattr(wiki_retrieval, "_safety_scan", lambda chunks, q: [])  # scanner drops everything
    assert wiki_retrieval.wiki_search("q") == []
