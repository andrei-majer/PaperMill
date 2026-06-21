import re
from pathlib import Path
from fastapi.testclient import TestClient
import config
from interfaces.api.app import create_app
H = {"X-API-Token": "t0ken"}


def _c(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken"); return TestClient(create_app())


def test_pages_and_graph(monkeypatch):
    from core import wiki_manifest
    manifest = {
        "concepts": {"dora": {"canonical_name": "DORA", "aliases": []}},
        "entities": {"eba": {"canonical_name": "EBA", "aliases": []}},
        "pages": {"concepts/dora": {"title": "DORA", "kind": "concepts", "sources": ["x.pdf"]}},
        "docs": {},
    }
    monkeypatch.setattr(wiki_manifest, "load_manifest", lambda: manifest)
    from interfaces.api.routers import wiki as wikimod
    monkeypatch.setattr(wikimod, "_page_wikilinks", lambda key: ["eba"])  # dora -> eba edge
    c = _c(monkeypatch)
    assert "concepts/dora" in c.get("/api/wiki/pages", headers=H).json()
    g = c.get("/api/wiki/graph", headers=H).json()
    assert {"source": "dora", "target": "eba", "etype": "link"} in g["edges"]


def test_compile_dispatches_job(monkeypatch):
    from core import wiki_compile
    monkeypatch.setattr(wiki_compile, "compile_all", lambda: {"pages_written": 1, "skipped_min_sources": 0, "docs_extracted": 1})
    c = _c(monkeypatch)
    r = c.post("/api/wiki/compile", json={"scope": "full"}, headers=H)
    assert "job_id" in r.json()


def test_compile_doc_requires_name(monkeypatch):
    c = _c(monkeypatch)
    r = c.post("/api/wiki/compile", json={"scope": "doc"}, headers=H)
    assert r.status_code == 400


def test_graph_includes_doc_nodes_and_contrib_edges(monkeypatch):
    from core import wiki_manifest
    manifest = {
        "concepts": {"dora": {"canonical_name": "DORA", "aliases": []}},
        "entities": {"eba": {"canonical_name": "EBA", "aliases": []}},
        "pages": {"concepts/dora": {"title": "DORA", "kind": "concepts", "sources": ["a.pdf"]}},
        "docs": {"a.pdf": {"concepts": ["dora"], "entities": ["eba"]}},
    }
    monkeypatch.setattr(wiki_manifest, "load_manifest", lambda: manifest)
    from interfaces.api.routers import wiki as wikimod
    monkeypatch.setattr(wikimod, "_page_wikilinks", lambda key: [])
    c = _c(monkeypatch)
    g = c.get("/api/wiki/graph", headers=H).json()
    by_id = {n["id"]: n for n in g["nodes"]}
    assert by_id["a.pdf"]["kind"] == "docs"
    assert by_id["a.pdf"]["label"] == "a.pdf"
    assert {"source": "a.pdf", "target": "dora", "etype": "contrib"} in g["edges"]
    assert {"source": "a.pdf", "target": "eba", "etype": "contrib"} in g["edges"]
    assert by_id["a.pdf"]["degree"] == 2
    assert by_id["dora"]["degree"] == 1


def test_graph_drops_dangling_contrib_edges(monkeypatch):
    from core import wiki_manifest
    manifest = {"concepts": {}, "entities": {}, "pages": {},
                "docs": {"a.pdf": {"concepts": ["ghost"], "entities": []}}}
    monkeypatch.setattr(wiki_manifest, "load_manifest", lambda: manifest)
    from interfaces.api.routers import wiki as wikimod
    monkeypatch.setattr(wikimod, "_page_wikilinks", lambda key: [])
    c = _c(monkeypatch)
    g = c.get("/api/wiki/graph", headers=H).json()
    assert [n["id"] for n in g["nodes"]] == ["a.pdf"]
    assert g["edges"] == []  # ghost target is not a node → edge dropped


def test_open_doc_page(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "WIKI_DOCS_DIR", tmp_path)
    (tmp_path / "a.pdf.md").write_text("# a.pdf\n\nsummary body\n", encoding="utf-8")
    c = _c(monkeypatch)
    r = c.get("/api/wiki/pages/docs/a.pdf", headers=H)
    assert r.status_code == 200
    assert "summary body" in r.json()["markdown"]


def test_page_wikilinks_reads_real_file(monkeypatch, tmp_path):
    from interfaces.api.routers import wiki as wikimod
    monkeypatch.setattr(config, "WIKI_CONCEPTS_DIR", tmp_path)
    (tmp_path / "x.md").write_text("body with [[eba]] wikilink")
    assert wikimod._page_wikilinks("concepts/x") == ["eba"]
