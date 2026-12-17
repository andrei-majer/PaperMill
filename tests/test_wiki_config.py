import json

import pytest


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    """config bound to an empty temporary settings.json — the real data/settings.json
    is never read or written, and config is reloaded from the real file afterwards."""
    import config
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    config._reload_settings()
    yield config
    monkeypatch.undo()
    config._reload_settings()


def test_wiki_paths_and_defaults_exist(isolated_settings):
    config = isolated_settings
    assert config.WIKI_DIR.name == "wiki"
    assert config.WIKI_EXTRACTIONS_DIR == config.WIKI_DIR / "_extractions"
    assert config.WIKI_MANIFEST_PATH == config.WIKI_DIR / "manifest.json"
    assert config.WIKI_DIR.exists()
    assert config.WIKI_EXTRACTIONS_DIR.exists()
    assert config.WIKI_AUTO_COMPILE is False
    assert config.WIKI_COMPILE_MODEL_ROLE == "polish"
    assert config.WIKI_MIN_SOURCES == 2


def test_wiki_settings_reload_round_trip(isolated_settings):
    config = isolated_settings
    config.save_settings({"wiki_auto_compile": True, "wiki_min_sources": 3})
    assert config.WIKI_AUTO_COMPILE is True
    assert config.WIKI_MIN_SOURCES == 3


def test_openai_base_url_settings_reload_round_trip(isolated_settings):
    config = isolated_settings
    config.save_settings({
        "openai_base_url": "https://api.deepseek.com/v1",
        "openai_draft_model": "deepseek-v4-flash",
        "openai_polish_model": "deepseek-v4-pro",
    })
    assert config.OPENAI_BASE_URL == "https://api.deepseek.com/v1"
    assert config.OPENAI_DRAFT_MODEL == "deepseek-v4-flash"
    assert config.OPENAI_POLISH_MODEL == "deepseek-v4-pro"


def test_lmstudio_settings_reload_round_trip(isolated_settings):
    config = isolated_settings
    config.save_settings({
        "lmstudio_url": "http://localhost:8585/v1",
        "lmstudio_draft_model": "qwen-27b",
        "lmstudio_polish_model": "qwen-27b-polish",
    })
    assert config.LMSTUDIO_URL == "http://localhost:8585/v1"
    assert config.LMSTUDIO_DRAFT_MODEL == "qwen-27b"
    assert config.LMSTUDIO_POLISH_MODEL == "qwen-27b-polish"


def test_lmstudio_context_tokens_round_trip_and_default(isolated_settings):
    config = isolated_settings
    assert config.LMSTUDIO_CONTEXT_TOKENS == 0  # unset -> generation.py falls back to MAX_CONTEXT_TOKENS
    config.save_settings({"lmstudio_context_tokens": 65536})
    assert config.LMSTUDIO_CONTEXT_TOKENS == 65536
    config.save_settings({"lmstudio_context_tokens": 0})
    assert config.LMSTUDIO_CONTEXT_TOKENS == 0


def test_ollama_context_tokens_round_trip_and_default(isolated_settings, monkeypatch):
    monkeypatch.delenv("OLLAMA_CONTEXT_TOKENS", raising=False)
    config = isolated_settings
    config._reload_settings()
    assert config.OLLAMA_CONTEXT_TOKENS == 32768
    config.save_settings({"ollama_context_tokens": 65536})
    assert config.OLLAMA_CONTEXT_TOKENS == 65536
    config.save_settings({"ollama_context_tokens": 0})  # 0 = let the server decide
    assert config.OLLAMA_CONTEXT_TOKENS == 0


def test_ollama_thinking_round_trip_and_default(isolated_settings, monkeypatch):
    monkeypatch.delenv("OLLAMA_THINKING", raising=False)
    config = isolated_settings
    config._reload_settings()
    assert config.OLLAMA_THINKING is True
    config.save_settings({"ollama_thinking": False})
    assert config.OLLAMA_THINKING is False


def test_ollama_and_openrouter_settings_reload_round_trip(isolated_settings):
    config = isolated_settings
    config.save_settings({
        "ollama_url": "http://127.0.0.1:11434",
        "ollama_draft_model": "llama3.1:latest",
        "ollama_polish_model": "gemma4:e4b",
        "openrouter_draft_model": "openai/gpt-5.4-mini",
        "openrouter_polish_model": "anthropic/claude-opus-4-7",
    })
    assert config.OLLAMA_URL == "http://127.0.0.1:11434"
    assert config.OLLAMA_DRAFT_MODEL == "llama3.1:latest"
    assert config.OLLAMA_POLISH_MODEL == "gemma4:e4b"
    assert config.OPENROUTER_DRAFT_MODEL == "openai/gpt-5.4-mini"
    assert config.OPENROUTER_POLISH_MODEL == "anthropic/claude-opus-4-7"


def test_saving_empty_string_removes_key_and_restores_fallback(isolated_settings, monkeypatch):
    # Clearing a field on the Settings page must not persist "" (which would break every
    # consumer of the URL); it removes the key so the env var / default applies again.
    config = isolated_settings
    monkeypatch.setenv("OLLAMA_URL", "http://envhost:11434")
    config.save_settings({"ollama_url": "http://custom:1"})
    assert config.OLLAMA_URL == "http://custom:1"
    config.save_settings({"ollama_url": ""})
    assert "ollama_url" not in json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8"))
    assert config.OLLAMA_URL == "http://envhost:11434"
