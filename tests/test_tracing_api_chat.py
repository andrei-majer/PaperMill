import json
import threading

import pytest
from fastapi.testclient import TestClient

import config
from core import generation, paper_structure, retrieval, tracing
from interfaces.api.app import create_app
from interfaces.api.routers import chat as chatmod
from interfaces.api.routers import writing
from tests.test_tracing import FakeSdk, _on  # noqa: F401

H = {"X-API-Token": "t0ken"}
CANARY = "CANARY_SECRET_TEXT"


@pytest.fixture(autouse=True)
def _reset():
    tracing._reset_for_tests()
    yield
    tracing._reset_for_tests()


@pytest.fixture(autouse=True)
def _outline(monkeypatch):
    monkeypatch.setattr(paper_structure, "_OUTLINE_INDEX", {"ch1": ("T", 100)})


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(retrieval, "_search_impl", lambda q, k, f: [
        {"text": CANARY, "source_pdf": "C:/p/a.pdf", "page_start": 1, "chunk_index": 0, "_distance": 0.4}])
    monkeypatch.setattr(generation, "_get_model", lambda role: "m1")
    monkeypatch.setattr(generation, "get_prompt", lambda k, **f: f"{k} {CANARY}")
    monkeypatch.setattr(generation, "format_chunks_as_context", lambda chunks, for_chat=False: CANARY)
    state = {"exact": True}

    def fake_stream(model, system, messages, max_tokens=4096, stats=None, on_activity=None):
        for p in ["Hello ", CANARY]:
            yield p
        if stats is not None and state["exact"]:
            stats["tokens"] = 100
            stats["eval_ns"] = 2_000_000_000
    monkeypatch.setattr(generation, "_generate_stream", fake_stream)
    return state


def _by(sdk, name):
    return [s for s in sdk.spans if s.name == name]


def _no_text(sdk):
    for s in sdk.spans:
        assert CANARY not in json.dumps(s.attrs, default=str)


def _post(path, body):
    c = TestClient(create_app())
    with c.stream("POST", path, json=body, headers=H) as r:
        return "".join(r.iter_text())


def test_spa_chat_trace_tree(monkeypatch, fake):
    sdk = FakeSdk()
    _on(monkeypatch, sdk)
    body = _post("/api/chat", {"question": CANARY, "mode": "vector"})
    assert "event: done" in body
    root = _by(sdk, "answer")[0]
    assert root.attrs["entry"] == "spa_chat" and root.attrs["mode"] == "vector"
    assert [s.name for s in sdk.spans if s.parent is root] == ["retrieve", "build_prompt", "generate"]
    g = _by(sdk, "generate")[0]
    assert g.attrs["provider"] == "ollama" and g.attrs["model"] == "m1"
    assert g.attrs["billing"] == "local" and g.attrs["max_tokens"] == 4096
    assert g.attrs["ttft_ms"] >= 0 and g.attrs["tokens_per_sec"] == 50
    assert g.attrs["completion_tokens"] == 100 and g.attrs["tokens_exact"] is True
    assert all(s.ended for s in sdk.spans) and all(s.status is None for s in sdk.spans)
    assert tracing.current() is None
    _no_text(sdk)


def test_spa_chat_inexact_omits_counts(monkeypatch, fake):
    sdk = FakeSdk()
    _on(monkeypatch, sdk)
    fake["exact"] = False
    _post("/api/chat", {"question": "q"})
    g = _by(sdk, "generate")[0]
    assert g.attrs["tokens_exact"] is False and "ttft_ms" in g.attrs
    assert "completion_tokens" not in g.attrs and "tokens_per_sec" not in g.attrs


def test_stream_disconnect_closes_spans(monkeypatch, fake):
    sdk = FakeSdk()
    _on(monkeypatch, sdk)
    it, _done, _act = chatmod._build_chat_iter(CANARY, "vector")
    assert next(it) == "Hello "
    it.close()  # client went away mid-stream
    root, g = _by(sdk, "answer")[0], _by(sdk, "generate")[0]
    for s in (root, g):
        assert s.ended and s.status == "ERROR" and s.attrs["error_class"] == "GeneratorExit"
    assert tracing.current() is None
    sdk.spans.clear()
    _post("/api/chat", {"question": "q"})
    assert [s.name for s in sdk.spans if s.parent is None] == ["answer"]


def test_two_concurrent_answers_separate_traces(monkeypatch, fake):
    sdk = FakeSdk()
    _on(monkeypatch, sdk)
    built, barrier = [], threading.Barrier(2)

    def build(mode):
        barrier.wait()
        built.append(chatmod._build_chat_iter("q", mode))
    ts = [threading.Thread(target=build, args=("vector",)) for _ in range(2)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    its = [b[0] for b in built]
    next(its[0]); next(its[1])  # interleave the two streams
    for it in its:
        list(it)
    roots = _by(sdk, "answer")
    assert len(roots) == 2
    for r in roots:
        assert [s.name for s in sdk.spans if s.parent is r] == ["retrieve", "build_prompt", "generate"]
    assert all(s.parent in roots for s in sdk.spans if s.name != "answer")


def test_tracing_off_sse_identical(monkeypatch, fake):
    monkeypatch.delenv("PAPERMILL_TRACING", raising=False)
    off = _post("/api/chat", {"question": "q"})
    sdk = FakeSdk()
    _on(monkeypatch, sdk)
    on = _post("/api/chat", {"question": "q"})
    assert off == on and sdk.spans


def test_api_retrieve_has_no_trace(monkeypatch, fake):
    sdk = FakeSdk()
    _on(monkeypatch, sdk)
    TestClient(create_app()).post("/api/retrieve", json={"query": "q"}, headers=H)
    assert sdk.spans == []


@pytest.mark.parametrize("path,entry,template", [
    ("/api/draft", "draft_section", "section_draft_template"),
    ("/api/rewrite", "rewrite_section", "rewrite_template")])
def test_spa_draft_rewrite_trace(monkeypatch, fake, path, entry, template):
    sdk = FakeSdk()
    _on(monkeypatch, sdk)
    monkeypatch.setattr(paper_structure, "get_section_title", lambda s: "T")
    monkeypatch.setattr(paper_structure, "get_section_target_words", lambda s: 100)
    monkeypatch.setattr(paper_structure, "load_section", lambda s: {"text": CANARY})
    monkeypatch.setattr(paper_structure, "save_section", lambda *a, **k: None)
    monkeypatch.setattr(writing, "output_budget", lambda n: 999)
    body = _post(path, {"section_id": "ch1", "instructions": CANARY})
    assert "event: done" in body
    root = _by(sdk, "answer")[0]
    assert root.attrs["entry"] == entry and root.attrs["section_id"] == "ch1"
    assert root.attrs["prompt_template"] == template and root.attrs["prompt_hash"]
    kids = [s.name for s in sdk.spans if s.parent is root]
    assert kids == (["retrieve", "build_prompt", "generate"] if entry == "draft_section"
                    else ["build_prompt", "generate"])
    assert _by(sdk, "generate")[0].attrs["max_tokens"] == 999
    assert all(s.ended for s in sdk.spans)
    _no_text(sdk)


@pytest.mark.parametrize("path", ["/api/draft", "/api/rewrite"])
def test_spa_free_text_section_id_not_recorded(monkeypatch, fake, path):
    sdk = FakeSdk()
    _on(monkeypatch, sdk)
    monkeypatch.setattr(paper_structure, "get_section_target_words", lambda s: 100)
    monkeypatch.setattr(paper_structure, "load_section", lambda s: {"text": "x"})
    monkeypatch.setattr(paper_structure, "save_section", lambda *a, **k: None)
    monkeypatch.setattr(writing, "output_budget", lambda n: 999)
    _post(path, {"section_id": CANARY, "instructions": "i"})
    root = _by(sdk, "answer")[0]
    assert "section_id" not in root.attrs
    assert CANARY not in repr([s.attrs for s in sdk.spans])
