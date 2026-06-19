import json
import config
from core import wiki_compile
from core import wiki_manifest as wm


def test_purge_doc_removes_extraction_and_rebuilds(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WIKI_EXTRACTIONS_DIR", tmp_path / "_ex")
    monkeypatch.setattr(config, "WIKI_DOCS_DIR", tmp_path / "docs")
    monkeypatch.setattr(config, "WIKI_MANIFEST_PATH", tmp_path / "manifest.json")
    config.WIKI_EXTRACTIONS_DIR.mkdir(parents=True, exist_ok=True)
    config.WIKI_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (config.WIKI_EXTRACTIONS_DIR / "a.pdf_extract.json").write_text("{}", encoding="utf-8")
    (config.WIKI_DOCS_DIR / "a.pdf.md").write_text("x", encoding="utf-8")

    m = wm.load_manifest()
    wm.set_doc_contributions(m, "a.pdf", ["x"], ["bert"])
    wm.save_manifest(m)

    rebuilt = {}
    monkeypatch.setattr(wiki_compile, "build_wiki", lambda only_slugs=None: rebuilt.update({"slugs": only_slugs}) or {})

    touched = wiki_compile.purge_doc("a.pdf")
    assert touched == {"x", "bert"}
    assert not (config.WIKI_EXTRACTIONS_DIR / "a.pdf_extract.json").exists()
    assert not (config.WIKI_DOCS_DIR / "a.pdf.md").exists()
    assert "a.pdf" not in wm.load_manifest()["docs"]
