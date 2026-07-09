import importlib


def test_wiki_paths_and_defaults_exist():
    import config
    importlib.reload(config)
    assert config.WIKI_DIR.name == "wiki"
    assert config.WIKI_EXTRACTIONS_DIR == config.WIKI_DIR / "_extractions"
    assert config.WIKI_MANIFEST_PATH == config.WIKI_DIR / "manifest.json"
    assert config.WIKI_DIR.exists()
    assert config.WIKI_EXTRACTIONS_DIR.exists()
    assert config.WIKI_AUTO_COMPILE is False
    assert config.WIKI_COMPILE_MODEL_ROLE == "polish"
    assert config.WIKI_MIN_SOURCES == 2


def test_wiki_settings_reload_round_trip():
    import config
    importlib.reload(config)
    original = config._load_settings()
    try:
        config.save_settings({"wiki_auto_compile": True, "wiki_min_sources": 3})
        assert config.WIKI_AUTO_COMPILE is True
        assert config.WIKI_MIN_SOURCES == 3
    finally:
        config.SETTINGS_PATH.write_text(__import__("json").dumps(original, indent=2), encoding="utf-8")
        config._reload_settings()


def test_openai_base_url_settings_reload_round_trip():
    import config
    importlib.reload(config)
    original = config._load_settings()
    try:
        config.save_settings({
            "openai_base_url": "https://api.deepseek.com/v1",
            "openai_draft_model": "deepseek-v4-flash",
            "openai_polish_model": "deepseek-v4-pro",
        })
        assert config.OPENAI_BASE_URL == "https://api.deepseek.com/v1"
        assert config.OPENAI_DRAFT_MODEL == "deepseek-v4-flash"
        assert config.OPENAI_POLISH_MODEL == "deepseek-v4-pro"
    finally:
        config.SETTINGS_PATH.write_text(__import__("json").dumps(original, indent=2), encoding="utf-8")
        config._reload_settings()
