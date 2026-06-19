import importlib
import config
from core import wiki_manifest as wm


def _fresh_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WIKI_MANIFEST_PATH", tmp_path / "manifest.json")
    return wm.load_manifest()


def test_slugify():
    assert wm.slugify("Transformer Architecture!") == "transformer-architecture"


def test_register_and_resolve_by_name_and_alias(tmp_path, monkeypatch):
    m = _fresh_manifest(tmp_path, monkeypatch)
    wm.register_canonical(m, "concepts", "transformer-architecture", "Transformer Architecture")
    wm.add_alias(m, "concepts", "transformer-architecture", "Transformers")
    assert wm.resolve_canonical(m, "concepts", "Transformer Architecture", "x") == "transformer-architecture"
    assert wm.resolve_canonical(m, "concepts", "transformers", "x") == "transformer-architecture"
    assert wm.resolve_canonical(m, "concepts", "Diffusion Models", "diffusion") is None


def test_save_and_load_round_trip(tmp_path, monkeypatch):
    m = _fresh_manifest(tmp_path, monkeypatch)
    wm.register_canonical(m, "entities", "bert", "BERT")
    wm.save_manifest(m)
    reloaded = wm.load_manifest()
    assert "bert" in reloaded["entities"]


def test_remove_doc_returns_touched_slugs(tmp_path, monkeypatch):
    m = _fresh_manifest(tmp_path, monkeypatch)
    wm.set_doc_contributions(m, "a.pdf", ["transformer-architecture"], ["bert"])
    touched = wm.remove_doc(m, "a.pdf")
    assert touched == {"transformer-architecture", "bert"}
    assert "a.pdf" not in m["docs"]
