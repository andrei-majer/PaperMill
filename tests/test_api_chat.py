# tests/test_api_chat.py
import json
from fastapi.testclient import TestClient
import config
from interfaces.api.app import create_app
H = {"X-API-Token": "t0ken"}


def test_chat_done_includes_inference_stats(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    from interfaces.api.routers import chat as chatmod
    from core import generation
    monkeypatch.setattr(chatmod, "_retrieve", lambda q, mode: [])
    monkeypatch.setattr(generation, "_get_model", lambda role: "gemma4:12b")
    monkeypatch.setattr(generation, "get_prompt",
                        lambda k, **f: "{context}{question}".format(**f) if k == "chat_context_template" else "sys")
    monkeypatch.setattr(generation, "format_chunks_as_context", lambda chunks, for_chat=False: "")

    def fake_stream(model, system, messages, max_tokens=4096, stats=None, on_activity=None):
        for p in ["Hello ", "world"]:
            yield p
        if stats is not None:
            stats["tokens"] = 1637
            stats["eval_ns"] = 26_000_000_000  # 26 s -> ~63 tok/s

    monkeypatch.setattr(generation, "_generate_stream", fake_stream)
    c = TestClient(create_app())
    with c.stream("POST", "/api/chat", json={"question": "hi", "mode": "vector"}, headers=H) as r:
        body = "".join(r.iter_text())
    done = json.loads([l for l in body.splitlines() if l.startswith("data:")][-1][5:].strip())
    assert done["text"] == "Hello world"
    assert done["model"] == "ollama/gemma4:12b"
    assert done["tokens"] == 1637
    assert done["tps"] == 63
    assert done["exact"] is True
    assert done["mode"] == "vector" and done["chunks"] == 0  # answer type shown in the message footer


def test_chat_streams(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    from interfaces.api.routers import chat as chatmod
    monkeypatch.setattr(chatmod, "_build_chat_iter", lambda q, mode: (iter(["A", "B"]), lambda: {"text": "AB"}, None))
    c = TestClient(create_app())
    with c.stream("POST", "/api/chat", json={"question": "hi", "mode": "vector"}, headers=H) as r:
        body = "".join(r.iter_text())
    assert "event: token" in body and "event: done" in body
