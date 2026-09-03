from fastapi.testclient import TestClient
import config
from interfaces.api.app import create_app
from core import db, tree_index

H = {"X-API-Token": "t0ken"}


def _client(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    return TestClient(create_app())


def test_list_sources_with_flags(monkeypatch):
    monkeypatch.setattr(db, "list_sources", lambda: ["a.pdf"])
    monkeypatch.setattr(tree_index, "has_tree_index", lambda n: True)
    monkeypatch.setattr(tree_index, "has_document_summary", lambda n: True)
    c = _client(monkeypatch)
    r = c.get("/api/sources", headers=H)
    assert r.status_code == 200
    assert r.json()[0]["name"] == "a.pdf"
    assert r.json()[0]["tree_indexed"] is True
    assert r.json()[0]["summary_cached"] is True


def test_summarize_requires_tree_index_first(monkeypatch):
    monkeypatch.setattr(tree_index, "has_tree_index", lambda n: False)
    c = _client(monkeypatch)
    r = c.post("/api/sources/summarize", params={"name": "a.pdf"}, headers=H)
    assert r.status_code == 409


def test_summarize_submits_a_job_when_tree_exists(monkeypatch):
    monkeypatch.setattr(tree_index, "has_tree_index", lambda n: True)
    c = _client(monkeypatch)
    r = c.post("/api/sources/summarize", params={"name": "a.pdf"}, headers=H)
    assert r.status_code == 200
    assert "job_id" in r.json()


def test_get_summary_404_when_none_cached(monkeypatch):
    monkeypatch.setattr(tree_index, "get_document_summary", lambda n: None)
    c = _client(monkeypatch)
    r = c.get("/api/sources/summary", params={"name": "a.pdf"}, headers=H)
    assert r.status_code == 404


def test_get_summary_returns_cached_value(monkeypatch):
    monkeypatch.setattr(tree_index, "get_document_summary", lambda n: {"text": "S.", "model": "m", "section_count": 2})
    c = _client(monkeypatch)
    r = c.get("/api/sources/summary", params={"name": "a.pdf"}, headers=H)
    assert r.status_code == 200
    assert r.json()["text"] == "S."


def test_delete_uses_query_param(monkeypatch):
    called = {}
    monkeypatch.setattr(tree_index, "delete_tree_index", lambda n: called.setdefault("tree", n))
    from core import wiki_compile
    monkeypatch.setattr(wiki_compile, "purge_doc", lambda n: called.setdefault("wiki", n) or set())
    monkeypatch.setattr("interfaces.api.routers.sources._delete_source_chunks", lambda n: called.setdefault("db", n))
    c = _client(monkeypatch)
    r = c.delete("/api/sources", params={"name": "NIS2 vs DORA.pdf"}, headers=H)
    assert r.status_code == 200
    assert called["wiki"] == "NIS2 vs DORA.pdf"
