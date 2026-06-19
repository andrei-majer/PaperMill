# tests/test_generation_stream.py
import io, json
import config
from core import generation


def test_stream_dispatch_ollama(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(generation, "_stream_ollama", lambda *a, **k: iter(["He", "llo"]))
    assert list(generation._generate_stream("m", "s", [{"role": "user", "content": "x"}])) == ["He", "llo"]


def test_stream_ollama_parses_ndjson(monkeypatch):
    lines = [
        json.dumps({"message": {"content": "Hel"}}).encode(),
        json.dumps({"message": {"content": "lo"}}).encode(),
        json.dumps({"done": True}).encode(),
    ]
    class FakeResp:
        def __iter__(self): return iter(lines)
        def __enter__(self): return self
        def __exit__(self, *a): return False
    monkeypatch.setattr(generation.urllib.request, "urlopen", lambda *a, **k: FakeResp())
    out = list(generation._stream_ollama("m", "s", [{"role": "user", "content": "x"}], 128))
    assert "".join(out) == "Hello"


def test_stream_openai_compat(monkeypatch):
    class Delta:                     # mimic SDK stream chunks
        def __init__(self, c): self.choices = [type("C", (), {"delta": type("D", (), {"content": c})()})()]
    def fake_create(**kw): return iter([Delta("Hel"), Delta("lo"), Delta(None)])
    monkeypatch.setattr(generation, "_openai_client", lambda: type("X", (), {"chat": type("Y", (), {"completions": type("Z", (), {"create": staticmethod(fake_create)})()})()})())
    out = list(generation._stream_openai_compat("m", "s", [{"role": "user", "content": "x"}], 128))
    assert "".join(out) == "Hello"
