import importlib, json


def test_api_defaults_exist(tmp_path, monkeypatch):
    import config
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    config._reload_settings()
    assert config.API_HOST == "127.0.0.1"
    assert isinstance(config.API_PORT, int)
    assert hasattr(config, "API_TOKEN")
    assert hasattr(config, "API_CORS_ORIGINS")


def test_ensure_api_token_generates_and_persists(tmp_path, monkeypatch):
    import config; importlib.reload(config)
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(config, "API_TOKEN", "")
    tok = config.ensure_api_token()
    assert tok and len(tok) >= 16
    saved = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
    assert saved["api_token"] == tok
    assert config.API_TOKEN == tok  # in-memory updated


def test_ensure_api_token_keeps_existing(monkeypatch):
    import config; importlib.reload(config)
    monkeypatch.setattr(config, "API_TOKEN", "preset-token-value")
    assert config.ensure_api_token() == "preset-token-value"
