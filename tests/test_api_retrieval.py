from fastapi.testclient import TestClient
import config
from interfaces.api.app import create_app

H = {"X-API-Token": "t0ken"}


def _client(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    return TestClient(create_app())


def test_retrieve_routes_mode(monkeypatch):
    from core import tree_retrieval
    monkeypatch.setattr(tree_retrieval, "tree_search", lambda q, source_filter=None: [{"text": "x", "source_pdf": "a.pdf", "page_start": 1, "page_end": 1, "section_hint": "", "chunk_index": 0}])
    c = _client(monkeypatch)
    r = c.post("/api/retrieve", json={"query": "q", "mode": "tree"}, headers=H)
    assert r.status_code == 200 and r.json()[0]["source_pdf"] == "a.pdf"


def test_unknown_mode_422(monkeypatch):
    c = _client(monkeypatch)
    r = c.post("/api/retrieve", json={"query": "q", "mode": "bogus"}, headers=H)
    assert r.status_code == 422


def test_vector_passes_source_filter_as_kwarg(monkeypatch):
    from core import retrieval
    captured = {}
    def rec(query, top_k=8, source_filter=None):
        captured["top_k"] = top_k
        captured["source_filter"] = source_filter
        return []
    monkeypatch.setattr(retrieval, "search", rec)
    c = _client(monkeypatch)
    r = c.post("/api/retrieve", json={"query": "q", "mode": "vector", "source_filter": "a.pdf"}, headers=H)
    assert r.status_code == 200
    assert captured["source_filter"] == "a.pdf"
    assert captured["top_k"] == 8
