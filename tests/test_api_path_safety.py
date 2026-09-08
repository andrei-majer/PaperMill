"""Path-traversal rejection across the API surface (sources + wiki)."""
import io

import pytest
from fastapi.testclient import TestClient

import config
from interfaces.api.app import create_app
from interfaces.api.safety import safe_name, safe_page_path

H = {"X-API-Token": "t0ken"}


def _client(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    return TestClient(create_app())


@pytest.mark.parametrize("bad", ["../evil.pdf", "..\\evil.pdf", "a/b.pdf", "/etc/passwd", ".hidden", "..", "", "x\x00.pdf"])
def test_safe_name_rejects_traversal(tmp_path, bad):
    with pytest.raises(Exception):
        safe_name(bad, tmp_path)


def test_safe_name_allows_plain_name_with_space(tmp_path):
    assert safe_name("NIS2 vs DORA.pdf", tmp_path) == "NIS2 vs DORA.pdf"


@pytest.mark.parametrize("kind,slug", [("../etc", "passwd"), ("concepts", "../x"), ("concepts", "a/b"), ("other", "x"), ("concepts", "Bad_Slug")])
def test_safe_page_path_rejects(tmp_path, kind, slug):
    with pytest.raises(Exception):
        safe_page_path(kind, slug, concepts_dir=tmp_path / "concepts", entities_dir=tmp_path / "entities")


def test_safe_page_path_ok(tmp_path):
    p = safe_page_path("concepts", "dora", concepts_dir=tmp_path / "concepts", entities_dir=tmp_path / "entities")
    assert p.name == "dora.md"


def test_upload_rejects_traversal_filename(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PDF_DIR", tmp_path)
    c = _client(monkeypatch)
    r = c.post("/api/sources/ingest", files={"files": ("../escape.pdf", io.BytesIO(b"x"), "application/pdf")}, headers=H)
    assert r.status_code == 400
    assert not (tmp_path.parent / "escape.pdf").exists()


def test_build_tree_rejects_traversal(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PDF_DIR", tmp_path)
    c = _client(monkeypatch)
    r = c.post("/api/sources/tree", params={"name": "../../secret.pdf"}, headers=H)
    assert r.status_code == 400


def test_wiki_page_rejects_traversal(monkeypatch):
    c = _client(monkeypatch)
    r = c.get("/api/wiki/pages/concepts/..%2f..%2fmanifest", headers=H)
    assert r.status_code in (400, 404)
    r2 = c.get("/api/wiki/pages/other/dora", headers=H)
    assert r2.status_code == 400


def test_safe_page_path_docs_ok(tmp_path):
    p = safe_page_path("docs", "NIS2 vs DORA.pdf",
                       concepts_dir=tmp_path / "c", entities_dir=tmp_path / "e",
                       docs_dir=tmp_path / "docs")
    assert p.name == "NIS2 vs DORA.pdf.md"
    assert p.parent == (tmp_path / "docs").resolve()


@pytest.mark.parametrize("bad", ["../x.pdf", "a/b.pdf", "x\x00.pdf", "..", ".hidden", ""])
def test_safe_page_path_docs_rejects(tmp_path, bad):
    with pytest.raises(Exception):
        safe_page_path("docs", bad,
                       concepts_dir=tmp_path / "c", entities_dir=tmp_path / "e",
                       docs_dir=tmp_path / "docs")


def test_safe_page_path_docs_requires_dir(tmp_path):
    with pytest.raises(Exception):
        safe_page_path("docs", "a.pdf",
                       concepts_dir=tmp_path / "c", entities_dir=tmp_path / "e")


def test_wiki_compile_doc_rejects_traversal(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PDF_DIR", tmp_path)
    c = _client(monkeypatch)
    r = c.post("/api/wiki/compile", json={"scope": "doc", "name": "../../secret.pdf"}, headers=H)
    assert r.status_code == 400


@pytest.mark.parametrize("bad", ["../x.pdf", "a/b.pdf", r"..\x.pdf", "x\x00.pdf", "..", ".hidden", ""])
def test_wiki_compile_core_rejects_traversal(bad):
    """Defence in depth: core rejects an unsafe name even without the API layer."""
    from core import wiki_compile
    with pytest.raises(ValueError):
        wiki_compile._safe_doc_name(bad)
    with pytest.raises(ValueError):
        wiki_compile._extraction_path(bad)
    with pytest.raises(ValueError):
        wiki_compile._doc_page_path(bad)


def test_wiki_compile_core_allows_plain_name():
    from core import wiki_compile
    assert wiki_compile._safe_doc_name("NIS2 vs DORA.pdf") == "NIS2 vs DORA.pdf"
