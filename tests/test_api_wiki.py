import re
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
    assert {"source": "dora", "target": "eba"} in g["edges"]


def test_compile_dispatches_job(monkeypatch):
    from core import wiki_compile
    monkeypatch.setattr(wiki_compile, "compile_all", lambda: {"pages_written": 1, "skipped_min_sources": 0, "docs_extracted": 1})
    c = _c(monkeypatch)
    r = c.post("/api/wiki/compile", json={"scope": "full"}, headers=H)
    assert "job_id" in r.json()
