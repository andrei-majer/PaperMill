from fastapi.testclient import TestClient
import config
from interfaces.api.app import create_app

H = {"X-API-Token": "t0ken"}


def test_refs_crud(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    from core import bibliography
    monkeypatch.setattr(bibliography, "list_references", lambda: [{"key": "Smith2024"}])
    monkeypatch.setattr(bibliography, "add_reference", lambda doi="": {"key": "New2025", "doi": doi})
    monkeypatch.setattr(bibliography, "remove_reference", lambda k: True)
    c = TestClient(create_app())
    assert c.get("/api/refs", headers=H).json()[0]["key"] == "Smith2024"
    assert c.post("/api/refs", json={"doi": "10.x/y"}, headers=H).json()["key"] == "New2025"
    assert c.request("DELETE", "/api/refs", params={"key": "New2025"}, headers=H).json()["removed"] is True
