from fastapi.testclient import TestClient
import config
from interfaces.api.app import create_app

H = {"X-API-Token": "t0ken"}


def test_rules_and_allowlist(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    from core import scanner
    monkeypatch.setattr(scanner, "load_rules", lambda: [{"name": "r1"}])
    monkeypatch.setattr(scanner, "load_allowlist", lambda: {"hash1"})
    monkeypatch.setattr(scanner, "add_to_allowlist", lambda h, n, r: None)
    c = TestClient(create_app())
    assert c.get("/api/scanner/rules", headers=H).json()[0]["name"] == "r1"
    assert "hash1" in c.get("/api/scanner/allowlist", headers=H).json()
    assert c.post("/api/scanner/allowlist", json={"file_hash": "h", "filename": "f", "reason": "ok"}, headers=H).status_code == 200
