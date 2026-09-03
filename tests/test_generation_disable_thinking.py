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


def test_disable_thinking_is_not_sent_to_other_providers(monkeypatch):
    # Not a standard OpenAI field — only send it to lmstudio, which we've verified
    # honors it via llama.cpp's chat-template extension.
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(config, "OPENAI_API_KEY", "k")
    monkeypatch.setattr(config, "OPENAI_BASE_URL", "")
    monkeypatch.setattr(config, "MAX_CONTEXT_TOKENS", 180_000)
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai", raising=False)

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
    assert "extra_body" not in captured
