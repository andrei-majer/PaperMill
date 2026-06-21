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
