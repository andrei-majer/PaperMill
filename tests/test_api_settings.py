from fastapi.testclient import TestClient
import config
from interfaces.api.app import create_app

H = {"X-API-Token": "t0ken"}


def test_get_masks_secrets(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    monkeypatch.setattr(
        config,
        "_load_settings",
        lambda: {
            "llm_provider": "ollama",
            "anthropic_api_key": "sk-secret",
            "api_token": "t0ken",
        },
    )
    c = TestClient(create_app())
    body = c.get("/api/settings", headers=H).json()
    assert body["llm_provider"] == "ollama"
    assert body["anthropic_api_key"] == "set"  # masked, never the value
    assert body["api_token"] == "set"


def test_put_calls_save(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    saved = {}
    monkeypatch.setattr(config, "save_settings", lambda d: saved.update(d))
    c = TestClient(create_app())
    r = c.put("/api/settings", json={"llm_provider": "claude"}, headers=H)
    assert r.status_code == 200 and saved["llm_provider"] == "claude"


def test_get_defaults_openai_base_url_when_unset(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    monkeypatch.setattr(config, "_load_settings", lambda: {"llm_provider": "ollama"})
    c = TestClient(create_app())
    body = c.get("/api/settings", headers=H).json()
    assert body["openai_base_url"] == ""
    assert body["openai_draft_model"] == "gpt-5.4-mini"
    assert body["openai_polish_model"] == "gpt-5.5"


def test_get_defaults_unsaved_api_keys_to_unset(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    monkeypatch.setattr(config, "_load_settings", lambda: {"llm_provider": "ollama"})
    c = TestClient(create_app())
    body = c.get("/api/settings", headers=H).json()
    assert body["openai_api_key"] == "unset"
    assert body["openrouter_api_key"] == "unset"
    assert body["embedding_api_key"] == "unset"
    assert body["anthropic_api_key"] == "unset"


def test_get_prefers_persisted_openai_base_url(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    monkeypatch.setattr(
        config,
        "_load_settings",
        lambda: {"llm_provider": "openai", "openai_base_url": "https://api.deepseek.com/v1"},
    )
    c = TestClient(create_app())
    body = c.get("/api/settings", headers=H).json()
    assert body["openai_base_url"] == "https://api.deepseek.com/v1"
