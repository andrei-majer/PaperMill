import io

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


def _no_background_ingest(monkeypatch):
    """Uploads are saved synchronously, then handed to a worker thread. Stub the
    worker out: a real ingest would load the embedder and leak model state into
    later tests."""
    from interfaces.api import jobs
    monkeypatch.setattr(jobs, "submit", lambda fn, *a, **k: "job-stub")


def test_pdf_upload_lands_in_pdf_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PDF_DIR", tmp_path / "pdfs")
    monkeypatch.setattr(config, "IMAGE_DIR", tmp_path / "images")
    _no_background_ingest(monkeypatch)
    c = _client(monkeypatch)
    r = c.post("/api/sources/ingest",
               files={"files": ("a.pdf", io.BytesIO(b"%PDF-1.4"), "application/pdf")}, headers=H)
    assert r.status_code == 200
    assert (tmp_path / "pdfs" / "a.pdf").exists()
    assert not (tmp_path / "images" / "a.pdf").exists()


def test_image_upload_lands_in_image_dir(monkeypatch, tmp_path):
    """Images in PDF_DIR are invisible to reingest_all's *.pdf glob — they must
    go to IMAGE_DIR or a re-ingest silently drops them."""
    monkeypatch.setattr(config, "PDF_DIR", tmp_path / "pdfs")
    monkeypatch.setattr(config, "IMAGE_DIR", tmp_path / "images")
    _no_background_ingest(monkeypatch)
    c = _client(monkeypatch)
    r = c.post("/api/sources/ingest-images",
               files={"files": ("fig1.png", io.BytesIO(bytes([0x89]) + b"PNG"), "image/png")}, headers=H)
    assert r.status_code == 200
    assert (tmp_path / "images" / "fig1.png").exists()
    assert not (tmp_path / "pdfs" / "fig1.png").exists()
