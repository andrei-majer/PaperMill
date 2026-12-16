import config
from core import generation


def test_disable_thinking_adds_chat_template_kwargs_for_lmstudio(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "lmstudio")
    monkeypatch.setattr(config, "LMSTUDIO_URL", "http://localhost:8585/v1")
    monkeypatch.setattr(config, "LMSTUDIO_CONTEXT_TOKENS", 0)
    monkeypatch.setattr(config, "MAX_CONTEXT_TOKENS", 180_000)

    captured = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            class Msg: content = "ok"
            class Choice: message = Msg()
            class Usage: prompt_tokens = 1; completion_tokens = 1
            class Resp: choices = [Choice()]; usage = Usage()
            return Resp()

    class FakeChat:
        completions = FakeCompletions()

    class FakeClient:
        chat = FakeChat()

    import openai
    monkeypatch.setattr(openai, "OpenAI", lambda **kw: FakeClient())

    generation._generate("m", "sys", [{"role": "user", "content": "hi"}], disable_thinking=True)
    assert captured.get("extra_body") == {"chat_template_kwargs": {"enable_thinking": False}}


def test_thinking_enabled_by_default_sends_no_extra_body(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "lmstudio")
    monkeypatch.setattr(config, "LMSTUDIO_URL", "http://localhost:8585/v1")
    monkeypatch.setattr(config, "LMSTUDIO_CONTEXT_TOKENS", 0)
    monkeypatch.setattr(config, "MAX_CONTEXT_TOKENS", 180_000)

    captured = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            class Msg: content = "ok"
            class Choice: message = Msg()
            class Usage: prompt_tokens = 1; completion_tokens = 1
            class Resp: choices = [Choice()]; usage = Usage()
            return Resp()

    class FakeChat:
        completions = FakeCompletions()

    class FakeClient:
        chat = FakeChat()

    import openai
    monkeypatch.setattr(openai, "OpenAI", lambda **kw: FakeClient())

    generation._generate("m", "sys", [{"role": "user", "content": "hi"}])  # disable_thinking defaults False
    assert "extra_body" not in captured


def _fake_openai(monkeypatch, captured, content="ok", finish_reason="stop", reasoning_tokens=None):
    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            class Msg: pass
            Msg.content = content
            class Choice: message = Msg()
            Choice.finish_reason = finish_reason
            class Details: pass
            Details.reasoning_tokens = reasoning_tokens
            class Usage: prompt_tokens = 1; completion_tokens = 1
            Usage.completion_tokens_details = Details()
            class Resp: choices = [Choice()]; usage = Usage()
            return Resp()

    class FakeChat:
        completions = FakeCompletions()

    class FakeClient:
        chat = FakeChat()

    import openai
    monkeypatch.setattr(openai, "OpenAI", lambda **kw: FakeClient())


def _openai_provider(monkeypatch, base_url):
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(config, "OPENAI_API_KEY", "k")
    monkeypatch.setattr(config, "OPENAI_BASE_URL", base_url)
    monkeypatch.setattr(config, "MAX_CONTEXT_TOKENS", 180_000)


def test_disable_thinking_is_not_sent_to_real_openai(monkeypatch):
    # api.openai.com rejects unknown request arguments — no flag for the default endpoint.
    _openai_provider(monkeypatch, "")
    captured = {}
    _fake_openai(monkeypatch, captured)

    generation._generate("m", "sys", [{"role": "user", "content": "hi"}], disable_thinking=True)
    assert "extra_body" not in captured


def test_disable_thinking_uses_deepseek_thinking_flag_on_deepseek_endpoint(monkeypatch):
    # Verified live on deepseek-v4-flash: reasoning_tokens drop to 0, content intact.
    # llama.cpp's chat_template_kwargs is ignored by DeepSeek, so it must not be reused.
    _openai_provider(monkeypatch, "https://api.deepseek.com/v1")
    captured = {}
    _fake_openai(monkeypatch, captured)

    generation._generate("m", "sys", [{"role": "user", "content": "hi"}], disable_thinking=True)
    assert captured.get("extra_body") == {"thinking": {"type": "disabled"}}


def test_deepseek_endpoint_without_disable_thinking_sends_no_flag(monkeypatch):
    _openai_provider(monkeypatch, "https://api.deepseek.com/v1")
    captured = {}
    _fake_openai(monkeypatch, captured)

    generation._generate("m", "sys", [{"role": "user", "content": "hi"}])
    assert "extra_body" not in captured


def test_empty_content_after_full_budget_logs_a_warning_for_any_provider(monkeypatch, caplog):
    # The failure that produced a one-node "Full Document" tree: the model reasoned
    # until max_tokens ran out and returned "", which callers fall back on silently.
    # The check lives in _generate (after dispatch), so it covers Ollama/Claude too.
    import logging
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(config, "MAX_CONTEXT_TOKENS", 180_000)
    monkeypatch.setattr(generation, "_generate_ollama",
                        lambda model, system, messages, max_tokens, **kw:
                        ("", generation.GenerationStats(provider="ollama", model=model, prompt_tokens=10,
                                                        completion_tokens=max_tokens, total_tokens=max_tokens + 10,
                                                        elapsed_sec=1.0, tokens_per_sec=1.0)))

    with caplog.at_level(logging.WARNING, logger="core.generation"):
        text, _ = generation._generate("qwen3", "sys", [{"role": "user", "content": "hi"}], max_tokens=4096)

    assert text == ""
    assert any("returned no content" in r.message and "max_tokens=4096" in r.message
               for r in caplog.records)


def test_empty_content_below_budget_does_not_warn(monkeypatch, caplog):
    # A legitimately empty reply that did NOT hit the budget is not the thinking failure.
    import logging
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(config, "MAX_CONTEXT_TOKENS", 180_000)
    monkeypatch.setattr(generation, "_generate_ollama",
                        lambda model, system, messages, max_tokens, **kw:
                        ("", generation.GenerationStats(provider="ollama", model=model, prompt_tokens=10,
                                                        completion_tokens=3, total_tokens=13,
                                                        elapsed_sec=1.0, tokens_per_sec=1.0)))

    with caplog.at_level(logging.WARNING, logger="core.generation"):
        generation._generate("m", "sys", [{"role": "user", "content": "hi"}], max_tokens=4096)

    assert not any("returned no content" in r.message for r in caplog.records)
