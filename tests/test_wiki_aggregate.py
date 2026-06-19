import json
import config
from core import wiki_compile
from core import wiki_manifest as wm


def _seed(tmp_path, monkeypatch, extractions):
    monkeypatch.setattr(config, "WIKI_EXTRACTIONS_DIR", tmp_path / "_ex")
    monkeypatch.setattr(config, "WIKI_CONCEPTS_DIR", tmp_path / "concepts")
    monkeypatch.setattr(config, "WIKI_ENTITIES_DIR", tmp_path / "entities")
    monkeypatch.setattr(config, "WIKI_DOCS_DIR", tmp_path / "docs")
    monkeypatch.setattr(config, "WIKI_CONTRADICTIONS_PATH", tmp_path / "contradictions.md")
    monkeypatch.setattr(config, "WIKI_MANIFEST_PATH", tmp_path / "manifest.json")
    monkeypatch.setattr(config, "WIKI_MIN_SOURCES", 2)
    for d in (config.WIKI_EXTRACTIONS_DIR, config.WIKI_CONCEPTS_DIR,
              config.WIKI_ENTITIES_DIR, config.WIKI_DOCS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    for name, data in extractions.items():
        (config.WIKI_EXTRACTIONS_DIR / f"{name}_extract.json").write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(wiki_compile, "_get_model", lambda role: "stub")
    monkeypatch.setattr(wiki_compile, "_generate", lambda *a, **k: ("synthesized body [[bert]]", None))


def _concept(name, slug, snippet, pages, pdf):
    return {"name": name, "raw_slug": slug, "claim": "c", "snippet": snippet, "pages": pages, "_pdf": pdf}


def test_concept_merged_across_docs_meets_min_sources(tmp_path, monkeypatch):
    ex = {
        "a.pdf": {"pdf_name": "a.pdf", "rules_version": "1",
                  "concepts": [_concept("Transformers", "transformers", "s1", [1], "a.pdf")],
                  "entities": [], "summary": "sa", "contradiction_candidates": []},
        "b.pdf": {"pdf_name": "b.pdf", "rules_version": "1",
                  "concepts": [_concept("transformers", "transformers", "s2", [2], "b.pdf")],
                  "entities": [], "summary": "sb", "contradiction_candidates": []},
    }
    _seed(tmp_path, monkeypatch, ex)
    monkeypatch.setattr(wiki_compile, "_generate", lambda *a, **k: ("body", None))
    monkeypatch.setattr(wiki_compile, "_canonicalize_one", lambda m, k, n, r: "transformers")

    stats = wiki_compile.build_wiki()
    page = (config.WIKI_CONCEPTS_DIR / "transformers.md").read_text(encoding="utf-8")
    assert "Sources" in page and "a.pdf" in page and "b.pdf" in page
    assert stats["pages_written"] >= 1


def test_single_source_concept_skipped(tmp_path, monkeypatch):
    ex = {"a.pdf": {"pdf_name": "a.pdf", "rules_version": "1",
                    "concepts": [_concept("Solo", "solo", "s1", [1], "a.pdf")],
                    "entities": [], "summary": "sa", "contradiction_candidates": []}}
    _seed(tmp_path, monkeypatch, ex)
    monkeypatch.setattr(wiki_compile, "_canonicalize_one", lambda m, k, n, r: "solo")
    stats = wiki_compile.build_wiki()
    assert not (config.WIKI_CONCEPTS_DIR / "solo.md").exists()
    assert stats["skipped_min_sources"] >= 1
