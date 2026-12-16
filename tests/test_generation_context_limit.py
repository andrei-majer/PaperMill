import config
from core import generation


def test_context_limit_uses_ollama_context_tokens(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(config, "OLLAMA_CONTEXT_TOKENS", 32768)
    assert generation._context_limit_tokens() == 32768


def test_context_limit_defaults_to_max_context_tokens_when_ollama_unset(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(config, "OLLAMA_CONTEXT_TOKENS", 0)
    monkeypatch.setattr(config, "LMSTUDIO_CONTEXT_TOKENS", 0)
    monkeypatch.setattr(config, "MAX_CONTEXT_TOKENS", 180_000)
    assert generation._context_limit_tokens() == 180_000


def test_context_limit_ignores_lmstudio_context_tokens_for_other_providers(monkeypatch):
    # The value only applies while lmstudio is the active provider.
    monkeypatch.setattr(config, "LLM_PROVIDER", "claude")
    monkeypatch.setattr(config, "LMSTUDIO_CONTEXT_TOKENS", 8192)
    monkeypatch.setattr(config, "MAX_CONTEXT_TOKENS", 180_000)
    assert generation._context_limit_tokens() == 180_000


def test_context_limit_uses_lmstudio_context_tokens_when_set(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "lmstudio")
    monkeypatch.setattr(config, "LMSTUDIO_CONTEXT_TOKENS", 65536)
    monkeypatch.setattr(config, "MAX_CONTEXT_TOKENS", 180_000)
    assert generation._context_limit_tokens() == 65536


def test_context_limit_falls_back_when_lmstudio_context_tokens_unset(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "lmstudio")
    monkeypatch.setattr(config, "LMSTUDIO_CONTEXT_TOKENS", 0)
    monkeypatch.setattr(config, "MAX_CONTEXT_TOKENS", 180_000)
    assert generation._context_limit_tokens() == 180_000


def test_generate_truncates_against_the_lmstudio_limit_not_max_context_tokens(monkeypatch):
    # A prompt that fits under MAX_CONTEXT_TOKENS but overflows the local server's
    # real context must still get truncated, or llama-server errors/silently drops it.
    monkeypatch.setattr(config, "LLM_PROVIDER", "lmstudio")
    monkeypatch.setattr(config, "LMSTUDIO_CONTEXT_TOKENS", 100)  # tiny, for a fast test
    monkeypatch.setattr(config, "MAX_CONTEXT_TOKENS", 180_000)

    captured = {}

    def fake_openai_compat(model, system, messages, max_tokens, **kw):
        captured["messages"] = messages
        return "ok", generation.GenerationStats()

    monkeypatch.setattr(generation, "_generate_openai_compat", fake_openai_compat)

    long_content = "word " * 1000  # ~5000 chars, way over a 100-token budget
    generation._generate("m", "sys", [{"role": "user", "content": long_content}], max_tokens=50)

    sent_len = len(captured["messages"][0]["content"])
    assert sent_len < len(long_content)
