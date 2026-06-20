# tests/test_api_paper_sources.py
from fastapi.testclient import TestClient
import config
from interfaces.api.app import create_app
from core import db

H = {"X-API-Token": "t0ken"}


def _client(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    (tmp_path / "settings.json").write_text('{"api_token": "t0ken"}', encoding="utf-8")
    monkeypatch.setattr(db, "list_sources", lambda: ["a.pdf", "b.pdf"])
    return TestClient(create_app())


def test_put_filters_unknown_and_persists(monkeypatch, tmp_path):
    c = _client(monkeypatch, tmp_path)
    r = c.put("/api/paper-sources", json={"sources": ["a.pdf", "ghost.pdf"]}, headers=H)
    assert r.status_code == 200
    assert r.json()["sources"] == ["a.pdf"]            # ghost dropped
    assert config.PAPER_SOURCES == ["a.pdf"]            # global refreshed
    assert c.get("/api/paper-sources", headers=H).json()["sources"] == ["a.pdf"]


def test_get_requires_token(monkeypatch, tmp_path):
    c = _client(monkeypatch, tmp_path)
    assert c.get("/api/paper-sources").status_code == 401
