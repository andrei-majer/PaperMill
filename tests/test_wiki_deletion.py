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


def _setup_dirs(tmp_path, monkeypatch):
    """Wire all config dirs to tmp_path subdirs and return them."""
    ex_dir = tmp_path / "_ex"
    concepts_dir = tmp_path / "concepts"
    entities_dir = tmp_path / "entities"
    docs_dir = tmp_path / "docs"
    contra_path = tmp_path / "contradictions.md"
    manifest_path = tmp_path / "manifest.json"
    for d in (ex_dir, concepts_dir, entities_dir, docs_dir):
        d.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "WIKI_EXTRACTIONS_DIR", ex_dir)
    monkeypatch.setattr(config, "WIKI_CONCEPTS_DIR", concepts_dir)
    monkeypatch.setattr(config, "WIKI_ENTITIES_DIR", entities_dir)
    monkeypatch.setattr(config, "WIKI_DOCS_DIR", docs_dir)
    monkeypatch.setattr(config, "WIKI_CONTRADICTIONS_PATH", contra_path)
    monkeypatch.setattr(config, "WIKI_MANIFEST_PATH", manifest_path)
    monkeypatch.setattr(config, "WIKI_MIN_SOURCES", 2)
    return concepts_dir, entities_dir, manifest_path


def _make_extraction(pdf_name, concept_slug):
    return {
        "pdf_name": pdf_name,
        "rules_version": "1",
        "concepts": [{"name": concept_slug, "raw_slug": concept_slug,
                      "claim": "c", "snippet": "s", "pages": [1],
                      "canonical_slug": concept_slug}],
        "entities": [],
        "summary": "",
        "contradiction_candidates": [],
    }


def test_below_min_page_removed_on_purge(tmp_path, monkeypatch):
    """Purging one of two contributor docs drops slug below WIKI_MIN_SOURCES=2.
    The stale page file and manifest entry must both be deleted by build_wiki."""
    concepts_dir, _, manifest_path = _setup_dirs(tmp_path, monkeypatch)

    # Seed two extractions both contributing slug "alpha"
    ex_dir = config.WIKI_EXTRACTIONS_DIR
    (ex_dir / "a.pdf_extract.json").write_text(
        json.dumps(_make_extraction("a.pdf", "alpha")), encoding="utf-8")
    (ex_dir / "b.pdf_extract.json").write_text(
        json.dumps(_make_extraction("b.pdf", "alpha")), encoding="utf-8")

    # Seed a pre-existing page and manifest entry (simulates a prior full build)
    page_file = concepts_dir / "alpha.md"
    page_file.write_text("# alpha\n\nbody\n", encoding="utf-8")
    m = wm.load_manifest()
    m["pages"]["concepts/alpha"] = {"title": "alpha", "kind": "concepts",
                                    "sources": ["a.pdf", "b.pdf"], "rules_version": "1"}
    m["concepts"]["alpha"] = {"canonical_name": "alpha", "aliases": []}
    wm.set_doc_contributions(m, "a.pdf", ["alpha"], [])
    wm.set_doc_contributions(m, "b.pdf", ["alpha"], [])
    wm.save_manifest(m)

    # Monkeypatch LLM calls so build_wiki never calls the real model
    monkeypatch.setattr(wiki_compile, "_get_model", lambda role: "stub")
    monkeypatch.setattr(wiki_compile, "_generate", lambda *a, **k: ("body", None))
    monkeypatch.setattr(wiki_compile, "_canonicalize_one", lambda m, k, n, r: "alpha")

    # Purge b.pdf — alpha now has only 1 contributor, below WIKI_MIN_SOURCES=2
    wiki_compile.purge_doc("b.pdf")

    assert not page_file.exists(), "stale page file must be deleted when slug drops below min"
    assert "concepts/alpha" not in wm.load_manifest()["pages"], \
        "manifest entry must be removed when slug drops below min"


def test_zero_contributor_page_removed_on_purge(tmp_path, monkeypatch):
    """Purging the ONLY contributor doc leaves slug with zero contributors.
    The slug never appears in groups, so the zero-contributor pruning path fires."""
    concepts_dir, _, manifest_path = _setup_dirs(tmp_path, monkeypatch)

    ex_dir = config.WIKI_EXTRACTIONS_DIR
    (ex_dir / "a.pdf_extract.json").write_text(
        json.dumps(_make_extraction("a.pdf", "beta")), encoding="utf-8")

    # Seed page + manifest as if a prior build ran when there were 2 contributors
    page_file = concepts_dir / "beta.md"
    page_file.write_text("# beta\n\nbody\n", encoding="utf-8")
    m = wm.load_manifest()
    m["pages"]["concepts/beta"] = {"title": "beta", "kind": "concepts",
                                   "sources": ["a.pdf", "gone.pdf"], "rules_version": "1"}
    m["concepts"]["beta"] = {"canonical_name": "beta", "aliases": []}
    wm.set_doc_contributions(m, "a.pdf", ["beta"], [])
    wm.save_manifest(m)

    monkeypatch.setattr(wiki_compile, "_get_model", lambda role: "stub")
    monkeypatch.setattr(wiki_compile, "_generate", lambda *a, **k: ("body", None))
    monkeypatch.setattr(wiki_compile, "_canonicalize_one", lambda m, k, n, r: "beta")

    # Purge a.pdf — beta now has zero contributors (gone.pdf was never ingested)
    wiki_compile.purge_doc("a.pdf")

    # After purge, the extraction for a.pdf is gone, so build_wiki sees no contributors for beta.
    # The zero-contributor branch should remove the page.
    assert not page_file.exists(), "stale page file must be deleted when slug drops to zero contributors"
    assert "concepts/beta" not in wm.load_manifest()["pages"], \
        "manifest entry must be removed when slug drops to zero contributors"
