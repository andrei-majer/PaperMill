# tests/test_api_outline.py
from fastapi.testclient import TestClient
import config
from interfaces.api.app import create_app

H = {"X-API-Token": "t0ken"}


def _client(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    (tmp_path / "settings.json").write_text('{"api_token": "t0ken"}', encoding="utf-8")
    return TestClient(create_app())


def test_put_outline_slugifies_blank_id(monkeypatch, tmp_path):
    c = _client(monkeypatch, tmp_path)
    r = c.put("/api/outline", json={"outline": [{"id": "", "title": "My Intro!", "words": 300}]}, headers=H)
    assert r.status_code == 200
    assert r.json() == [{"id": "my-intro", "title": "My Intro!", "words": 300}]
    assert c.get("/api/outline", headers=H).json()[0]["id"] == "my-intro"


def test_put_outline_rejects_duplicate_ids(monkeypatch, tmp_path):
    c = _client(monkeypatch, tmp_path)
    body = {"outline": [{"id": "a", "title": "A", "words": 100}, {"id": "a", "title": "B", "words": 100}]}
    assert c.put("/api/outline", json=body, headers=H).status_code == 400
