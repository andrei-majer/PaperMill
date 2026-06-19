# tests/test_api_chat.py
from fastapi.testclient import TestClient
import config
from interfaces.api.app import create_app
H = {"X-API-Token": "t0ken"}


def test_chat_streams(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    from interfaces.api.routers import chat as chatmod
    monkeypatch.setattr(chatmod, "_build_chat_iter", lambda q, mode: (iter(["A", "B"]), lambda: {"text": "AB"}))
    c = TestClient(create_app())
    with c.stream("POST", "/api/chat", json={"question": "hi", "mode": "vector"}, headers=H) as r:
        body = "".join(r.iter_text())
    assert "event: token" in body and "event: done" in body
