from pathlib import Path
from fastapi.testclient import TestClient
import config
from interfaces.api.app import create_app

H = {"X-API-Token": "t0ken"}


def test_export_docx(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    from core import docexport
    def fake_export(out: Path, section_ids=None) -> Path:
        out.write_bytes(b"PK\x03\x04docx"); return out
    monkeypatch.setattr(docexport, "export_full_paper", fake_export)
    c = TestClient(create_app())
    r = c.post("/api/export/docx", headers=H)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/vnd.openxmlformats")
    assert r.content.startswith(b"PK")


def test_concurrent_exports_get_distinct_temp_files(monkeypatch):
    """A fixed temp filename let one export overwrite another's document."""
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    from core import docexport
    seen = []

    def fake_export(out: Path, section_ids=None) -> Path:
        seen.append(Path(out))
        out.write_bytes(b"PK" + str(len(seen)).encode())
        return out

    monkeypatch.setattr(docexport, "export_full_paper", fake_export)
    c = TestClient(create_app())
    first = c.post("/api/export/docx", headers=H)
    second = c.post("/api/export/docx", headers=H)

    assert len(set(seen)) == 2, "both exports shared one temp path"
    assert first.content != second.content
    for path in seen:
        assert not path.exists(), "temp export file was not cleaned up"


def test_failed_export_does_not_orphan_its_temp_file(monkeypatch):
    """mkstemp creates the file up front; the cleanup BackgroundTask only runs
    on a sent response, so a raising export must unlink it itself."""
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    from core import docexport
    seen = []

    def boom(out: Path, section_ids=None):
        seen.append(Path(out))
        raise RuntimeError("export blew up")

    monkeypatch.setattr(docexport, "export_full_paper", boom)
    c = TestClient(create_app(), raise_server_exceptions=False)
    r = c.post("/api/export/docx", headers=H)

    assert r.status_code >= 500
    assert seen and not seen[0].exists(), "temp file left behind after a failed export"
