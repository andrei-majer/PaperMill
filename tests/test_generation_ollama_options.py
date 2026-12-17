"""Ollama requests must carry the context size and honor disable_thinking."""
import json

import pytest

import config
from core import generation, scanner


@pytest.fixture
def sent(monkeypatch):
    """Capture every Ollama request body; reply with a minimal valid answer."""
    bodies = []

    class FakeResp:
        _line = json.dumps({"message": {"content": '{"is_threat": false}'}, "done": True}).encode()

        def read(self): return self._line
        def __iter__(self): return iter([self._line])
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_urlopen(req, timeout=None):
        bodies.append(json.loads(req.data))
        return FakeResp()

    monkeypatch.setattr(generation.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(config, "OLLAMA_CONTEXT_TOKENS", 16384)
    monkeypatch.setattr(config, "OLLAMA_THINKING", True)
    return bodies


MSGS = [{"role": "user", "content": "hi"}]


def test_generate_sends_context_size_and_leaves_thinking_to_the_model(sent):
    generation._generate("m", "sys", MSGS, max_tokens=100)
    assert sent[0]["options"] == {"num_predict": 100, "num_ctx": 16384}
    assert "think" not in sent[0]


def test_generate_disable_thinking_sends_think_false(sent):
    generation._generate("m", "sys", MSGS, disable_thinking=True)
    assert sent[0]["think"] is False


def test_stream_sends_context_size(sent):
    list(generation._generate_stream("m", "sys", MSGS, max_tokens=100))
    assert sent[0]["options"] == {"num_predict": 100, "num_ctx": 16384}
    assert "think" not in sent[0]


def test_thinking_setting_off_applies_to_every_call(sent, monkeypatch):
    monkeypatch.setattr(config, "OLLAMA_THINKING", False)
    generation._generate("m", "sys", MSGS)
    list(generation._generate_stream("m", "sys", MSGS))
    assert [b["think"] for b in sent] == [False, False]


def test_zero_context_leaves_the_size_to_the_server(sent, monkeypatch):
    monkeypatch.setattr(config, "OLLAMA_CONTEXT_TOKENS", 0)
    generation._generate("m", "sys", MSGS, max_tokens=100)
    assert sent[0]["options"] == {"num_predict": 100}


def test_generate_truncates_to_the_ollama_context(sent):
    long = "word " * 40_000  # ~50k tokens: under MAX_CONTEXT_TOKENS, over 16384
    generation._generate("m", "sys", [{"role": "user", "content": long}], max_tokens=1000)
    assert len(sent[0]["messages"][1]["content"]) <= (16384 - 1000) * 4


def test_scanner_classifier_disables_thinking_and_shares_the_context_size(sent):
    # 256 output tokens: a reasoning trace would eat them all, and the empty reply
    # is reported as a "parse failure" threat on clean text.
    result = scanner.OllamaClassifierBackend().scan("text", "doc.pdf", "p1")
    assert result.threats == []
    assert sent[0]["think"] is False
    assert sent[0]["options"] == {"num_predict": 256, "num_ctx": 16384}
