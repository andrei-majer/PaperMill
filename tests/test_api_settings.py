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
    # Nothing persisted and no env vars → the built-in defaults from config.py.
    monkeypatch.setattr(config, "_load_settings", lambda: {"llm_provider": "ollama"})
    for var in ("OPENAI_BASE_URL", "OPENAI_DRAFT_MODEL", "OPENAI_POLISH_MODEL"):
        monkeypatch.delenv(var, raising=False)
    config._reload_settings()
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")  # after reload, which resets it
    try:
        c = TestClient(create_app())
        body = c.get("/api/settings", headers=H).json()
        assert body["openai_base_url"] == ""
        assert body["openai_draft_model"] == "gpt-5.4-mini"
        assert body["openai_polish_model"] == "gpt-5.5"
    finally:
        monkeypatch.undo()
        config._reload_settings()


def test_get_defaults_unsaved_api_keys_to_unset(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    monkeypatch.setattr(config, "_load_settings", lambda: {"llm_provider": "ollama"})
    c = TestClient(create_app())
    body = c.get("/api/settings", headers=H).json()
    assert body["openai_api_key"] == "unset"
    assert body["openrouter_api_key"] == "unset"
    assert body["embedding_api_key"] == "unset"
    assert body["anthropic_api_key"] == "unset"


def test_get_prefills_env_supplied_provider_values_when_unset(monkeypatch):
    # Not persisted yet → the value config resolved from the env var is shown, so it
    # can be persisted from the Settings page with one Save.
    monkeypatch.setattr(config, "_load_settings", lambda: {"llm_provider": "lmstudio"})
    monkeypatch.setenv("LMSTUDIO_URL", "http://envhost:9999/v1")
    monkeypatch.setenv("OLLAMA_DRAFT_MODEL", "env-draft")
    monkeypatch.setenv("OPENROUTER_POLISH_MODEL", "env/polish")
    config._reload_settings()
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")  # after reload, which resets it
    try:
        c = TestClient(create_app())
        body = c.get("/api/settings", headers=H).json()
        assert body["lmstudio_url"] == "http://envhost:9999/v1"
        assert body["ollama_draft_model"] == "env-draft"
        assert body["openrouter_polish_model"] == "env/polish"
        assert body["lmstudio_draft_model"] == ""  # no env, no file → built-in default
    finally:
        monkeypatch.undo()
        config._reload_settings()


def test_get_fresh_install_still_exposes_provider_selectors(monkeypatch):
    # A new settings.json holds only api_token; the selectors must still come back or
    # the SPA renders an empty Language Models card with nothing to choose from.
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    monkeypatch.setattr(config, "_load_settings", lambda: {"api_token": "t0ken"})
    c = TestClient(create_app())
    body = c.get("/api/settings", headers=H).json()
    assert body["llm_provider"] == config.LLM_PROVIDER
    assert body["embedding_provider"] == config.EMBEDDING_PROVIDER


def test_get_prefers_persisted_lmstudio_keys(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    monkeypatch.setattr(
        config,
        "_load_settings",
        lambda: {
            "llm_provider": "lmstudio",
            "lmstudio_url": "http://localhost:8585/v1",
            "lmstudio_draft_model": "qwen-27b",
            "lmstudio_polish_model": "qwen-27b",
        },
    )
    c = TestClient(create_app())
    body = c.get("/api/settings", headers=H).json()
    assert body["lmstudio_url"] == "http://localhost:8585/v1"
    assert body["lmstudio_draft_model"] == "qwen-27b"
    assert body["lmstudio_polish_model"] == "qwen-27b"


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
