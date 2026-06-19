from fastapi.testclient import TestClient
import config
from interfaces.api.app import create_app


def _client(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    return TestClient(create_app())


def test_health_open(monkeypatch):
    assert _client(monkeypatch).get("/api/health").status_code == 200


def test_authcheck_open_validates(monkeypatch):
    c = _client(monkeypatch)
    assert c.post("/api/auth/check", json={"token": "t0ken"}).json()["ok"] is True
    assert c.post("/api/auth/check", json={"token": "nope"}).json()["ok"] is False


def test_protected_requires_token(monkeypatch):
    c = _client(monkeypatch)
    # /api/health is open; add a probe route via settings GET (Task 14) — here use a known protected path
    r = c.get("/api/settings")
    assert r.status_code == 401
    r2 = c.get("/api/settings", headers={"X-API-Token": "t0ken"})
    assert r2.status_code in (200, 404)  # 404 acceptable until settings router exists
