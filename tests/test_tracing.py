import logging
import subprocess
import sys

import pytest

from core import tracing


class FakeSpan:
    def __init__(self, name, parent=None, attributes=None):
        self.name, self.parent = name, parent
        self.attrs = dict(attributes or {})
        self.status = None
        self.ended = False

    def set_attribute(self, k, v):
        self.attrs[k] = v

    def set_status(self, s):
        self.status = s

    def end(self):
        self.ended = True


class FakeSdk:
    def __init__(self, fail=False):
        self.spans, self.fail = [], fail

    def start_span(self, name, parent=None, attributes=None):
        if self.fail:
            raise RuntimeError("boom")
        s = FakeSpan(name, parent, attributes)
        self.spans.append(s)
        return s


@pytest.fixture(autouse=True)
def _reset():
    tracing._reset_for_tests()
    yield
    tracing._reset_for_tests()


def _on(monkeypatch, sdk):
    monkeypatch.setenv("PAPERMILL_TRACING", "1")
    tracing._set_sdk(sdk)


def test_disabled_is_noop_and_no_import(monkeypatch):
    monkeypatch.delenv("PAPERMILL_TRACING", raising=False)
    assert tracing.enabled() is False
    with tracing.answer_trace("spa_chat", mode="vector") as a:
        with tracing.step("retrieve", top_k=5) as s:
            s.set(n_chunks=1)
        a.set(history_turns=2)
    code = ("import os;os.environ.pop('PAPERMILL_TRACING',None);"
            "from core import tracing\n"
            "with tracing.answer_trace('spa_chat'):\n"
            " with tracing.step('retrieve'): pass\n"
            "import sys;sys.exit(1 if 'mlflow' in sys.modules else 0)")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_enabled_without_sdk_is_noop(monkeypatch, caplog):
    monkeypatch.setenv("PAPERMILL_TRACING", "1")
    monkeypatch.setattr(tracing, "_load_sdk", lambda: None)
    with caplog.at_level(logging.WARNING, logger="core.tracing"):
        for _ in range(3):
            assert tracing.enabled() is False
            with tracing.answer_trace("cli_chat"):
                pass
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1


def test_spans_nest_and_carry_allowed_meta(monkeypatch):
    sdk = FakeSdk()
    _on(monkeypatch, sdk)
    with tracing.answer_trace("spa_chat", mode="vector") as a:
        with tracing.step("retrieve", top_k=5) as s:
            s.set(n_chunks=3)
        with tracing.step("generate", parent=a, provider="ollama") as g:
            g.set(tokens_exact=False)
    root, ret, gen = sdk.spans
    assert root.name == "answer" and root.attrs["entry"] == "spa_chat"
    assert ret.parent is root and ret.attrs == {"top_k": 5, "n_chunks": 3}
    assert gen.parent is root and gen.attrs["provider"] == "ollama"
    assert all(s.ended for s in sdk.spans)


def test_set_meta_drops_unknown_keys(monkeypatch):
    sp = FakeSpan("retrieve")
    tracing.set_meta(sp, top_k=5, question=5, query_text="x")
    assert sp.attrs == {"top_k": 5}
    sp2 = FakeSpan("answer")
    tracing.set_meta(sp2, top_k=5)
    assert sp2.attrs == {}


def test_set_meta_rejects_long_or_free_strings():
    sp = FakeSpan("generate")
    tracing.set_meta(sp, model="m" * 129, provider="ollama", max_tokens="free text")
    assert sp.attrs == {"provider": "ollama"}
    a = FakeSpan("answer")
    tracing.set_meta(a, entry="not_an_entry", mode="vector", history_turns="abc")
    assert a.attrs == {"mode": "vector"}


def test_chunk_meta_nulls_missing_fields():
    out = tracing.chunk_meta([{"source_pdf": "a.pdf", "page_start": 2, "text": "SECRET"}], "wiki")
    assert out == [{"kind": "wiki", "source_pdf": "a.pdf", "page_start": 2,
                    "chunk_index": None, "distance": None}]
    out = tracing.chunk_meta([{"_distance": 0.25, "chunk_index": 4}], "vector")
    assert out[0]["distance"] == 0.25 and out[0]["source_pdf"] is None


def test_chunks_in_set_meta_are_sanitized():
    sp = FakeSpan("retrieve")
    tracing.set_meta(sp, chunks=[{"kind": "vector", "source_pdf": "a.pdf", "text": "SECRET"}])
    assert sp.attrs["chunks"] == [{"kind": "vector", "source_pdf": "a.pdf"}]


def test_errors_never_raise(monkeypatch):
    _on(monkeypatch, FakeSdk(fail=True))
    ran = []
    with tracing.answer_trace("spa_chat") as a:
        with tracing.step("retrieve", parent=a) as s:
            s.set(top_k=1)
            ran.append(1)
    assert ran == [1]


def test_error_status_class_only(monkeypatch):
    sdk = FakeSdk()
    _on(monkeypatch, sdk)
    with pytest.raises(ValueError):
        with tracing.answer_trace("spa_chat"):
            with tracing.step("generate"):
                raise ValueError("my secret question text")
    for sp in sdk.spans:
        assert "secret" not in repr(sp.attrs) and "secret" not in repr(sp.status)
        assert sp.attrs.get("error_class") == "ValueError"
        assert sp.status == "ERROR"


def test_prompt_hash_is_12_hex():
    h = tracing.prompt_hash("CHAT_CONTEXT_TEMPLATE")
    assert len(h) == 12 and int(h, 16) >= 0
    assert tracing.prompt_hash("NOPE") == ""


class _FakeMlflow:
    def __init__(self, fail=False):
        self.fail, self.started = fail, []

    def set_experiment(self, name):
        if self.fail:
            raise ConnectionError("down")

    def start_span_no_context(self, name, parent_span=None, attributes=None):
        self.started.append((name, parent_span))
        return FakeSpan(name, parent_span, attributes)


def test_adapter_gates_spans_until_experiment_ready():
    m = _FakeMlflow()
    a = tracing._MlflowAdapter(m)
    with pytest.raises(RuntimeError):
        a.start_span("answer")
    a.resolve()
    assert a.start_span("answer").name == "answer"
    with pytest.raises(RuntimeError):
        a.start_span("build_prompt")  # never a root
    assert [n for n, _ in m.started] == ["answer"]


def test_adapter_experiment_failure_stays_off(monkeypatch):
    monkeypatch.setenv("PAPERMILL_TRACING", "1")
    a = tracing._MlflowAdapter(_FakeMlflow(fail=True))
    a.resolve()
    assert a.failed and not a.ready.is_set()
    tracing._set_sdk(a)
    with tracing.answer_trace("cli_chat") as h:
        assert h.span is None
