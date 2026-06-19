import config
from core import wiki_compile
from core import wiki_manifest as wm


def test_alias_match_merges_without_llm(monkeypatch):
    m = {"concepts": {}, "entities": {}, "pages": {}, "docs": {}}
    wm.register_canonical(m, "concepts", "transformer-architecture", "Transformer Architecture")
    wm.add_alias(m, "concepts", "transformer-architecture", "Transformers")

    def _boom(*a, **k):
        raise AssertionError("LLM should not be called on alias hit")
    monkeypatch.setattr(wiki_compile, "_generate", _boom)

    extraction = {"concepts": [{"name": "transformers", "raw_slug": "transformers"}], "entities": []}
    out = wiki_compile.canonicalize(m, extraction)
    assert "transformer-architecture" in out["concepts"]
    assert extraction["concepts"][0]["canonical_slug"] == "transformer-architecture"


def test_llm_routes_new_vs_existing(monkeypatch):
    m = {"concepts": {}, "entities": {}, "pages": {}, "docs": {}}
    monkeypatch.setattr(wiki_compile, "_get_model", lambda role: "stub")
    monkeypatch.setattr(wiki_compile, "_generate", lambda *a, **k: ('{"match": "NEW"}', None))
    extraction = {"concepts": [{"name": "Diffusion Models", "raw_slug": "diffusion-models"}], "entities": []}
    out = wiki_compile.canonicalize(m, extraction)
    assert "diffusion-models" in out["concepts"]
    assert m["concepts"]["diffusion-models"]["canonical_name"] == "Diffusion Models"
