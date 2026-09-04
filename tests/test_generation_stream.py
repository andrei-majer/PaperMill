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


def _chunk(content=None, reasoning=None, finish=None):
    # mimic SDK stream chunks; reasoning_content is DeepSeek's/llama.cpp's non-standard field
    delta = type("D", (), {"content": content, "reasoning_content": reasoning, "model_extra": None})()
    choice = type("C", (), {"delta": delta, "finish_reason": finish})()
    return type("Ch", (), {"choices": [choice]})()


def _client_yielding(monkeypatch, chunks):
    def fake_create(**kw): return iter(chunks)
    monkeypatch.setattr(generation, "_openai_client", lambda: type("X", (), {"chat": type("Y", (), {"completions": type("Z", (), {"create": staticmethod(fake_create)})()})()})())


def test_stream_openai_compat(monkeypatch):
    _client_yielding(monkeypatch, [_chunk("Hel"), _chunk("lo"), _chunk(None)])
    out = list(generation._stream_openai_compat("m", "s", [{"role": "user", "content": "x"}], 128))
    assert "".join(out) == "Hello"


def test_stream_openai_compat_reports_reasoning_as_activity_not_text(monkeypatch):
    # A thinking model streams its trace first; it must reach on_activity/stats but
    # never the answer text.
    _client_yielding(monkeypatch, [_chunk(reasoning="Let me think..."), _chunk(reasoning=" more"),
                                   _chunk("Answer"), _chunk(None, finish="stop")])
    monkeypatch.setattr(generation._ActivityReporter, "_INTERVAL", 0)
    events, stats = [], {}
    out = list(generation._stream_openai_compat("m", "s", [{"role": "user", "content": "x"}], 128,
                                                stats=stats, on_activity=events.append))
    assert "".join(out) == "Answer"
    assert events[0] == {"phase": "thinking", "reasoning_chars": len("Let me think...")}
    assert events[-1]["phase"] == "writing"
    assert stats["reasoning_chars"] == len("Let me think... more")
    assert stats["finish_reason"] == "stop"


def test_stream_openai_compat_all_reasoning_no_text_leaves_a_trace_in_stats(monkeypatch):
    # The empty-draft failure: budget exhausted by reasoning, finish_reason=length, no content.
    _client_yielding(monkeypatch, [_chunk(reasoning="x" * 500), _chunk(None, finish="length")])
    stats = {}
    out = list(generation._stream_openai_compat("m", "s", [{"role": "user", "content": "x"}], 128, stats=stats))
    assert out == []
    assert stats == {"reasoning_chars": 500, "finish_reason": "length"}


def test_stream_ollama_reports_thinking_field_as_activity(monkeypatch):
    lines = [
        json.dumps({"message": {"thinking": "hmm", "content": ""}}).encode(),
        json.dumps({"message": {"content": "Hi"}}).encode(),
        json.dumps({"done": True, "eval_count": 3}).encode(),
    ]
    class FakeResp:
        def __iter__(self): return iter(lines)
        def __enter__(self): return self
        def __exit__(self, *a): return False
    monkeypatch.setattr(generation.urllib.request, "urlopen", lambda *a, **k: FakeResp())
    monkeypatch.setattr(generation._ActivityReporter, "_INTERVAL", 0)
    events, stats = [], {}
    out = list(generation._stream_ollama("m", "s", [{"role": "user", "content": "x"}], 128, stats, events.append))
    assert "".join(out) == "Hi"
    assert [e["phase"] for e in events] == ["thinking", "writing"]
    assert stats["reasoning_chars"] == 3
