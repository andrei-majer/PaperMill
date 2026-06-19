"""Tests for global exception handlers: ContentBlockedError→422, ValueError→400, RuntimeError→502."""
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi import APIRouter, Depends
from fastapi.testclient import TestClient

import config
from interfaces.api.app import create_app
from interfaces.api.deps import require_token

H = {"X-API-Token": "t0ken"}


def _make_client(monkeypatch, routes):
    """Build a TestClient with extra routes injected after create_app.

    The SPA StaticFiles mount is suppressed so routes added after create_app()
    are reachable (StaticFiles mounted last would otherwise shadow them).
    """
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    # Suppress SPA mount so dynamic test routes aren't shadowed
    with patch("interfaces.api.app._SPA_DIR", Path("/nonexistent-spa-dir")):
        app = create_app()
    r = APIRouter(prefix="/api", dependencies=[Depends(require_token)])
    for path, fn in routes:
        r.add_api_route(path, fn, methods=["GET"])
    app.include_router(r)
    return TestClient(app, raise_server_exceptions=False)


def test_content_blocked_maps_422(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    from core.scanner import ContentBlockedError
    with patch("interfaces.api.app._SPA_DIR", Path("/nonexistent-spa-dir")):
        app = create_app()
    r = APIRouter(prefix="/api", dependencies=[Depends(require_token)])

    @r.get("/boom")
    async def boom():
        raise ContentBlockedError("blocked", Path("rep.md"))

    app.include_router(r)
    c = TestClient(app, raise_server_exceptions=False)
    resp = c.get("/api/boom", headers=H)
    assert resp.status_code == 422
    assert "blocked" in resp.json()["detail"]


def test_value_error_maps_400(monkeypatch):
    async def boom_value():
        raise ValueError("bad input")

    c = _make_client(monkeypatch, [("/boom-value", boom_value)])
    resp = c.get("/api/boom-value", headers=H)
    assert resp.status_code == 400
    assert "bad input" in resp.json()["detail"]


def test_runtime_error_maps_502(monkeypatch):
    async def boom_runtime():
        raise RuntimeError("Ollama unreachable")

    c = _make_client(monkeypatch, [("/boom-runtime", boom_runtime)])
    resp = c.get("/api/boom-runtime", headers=H)
    assert resp.status_code == 502
    assert "Ollama unreachable" in resp.json()["detail"]
