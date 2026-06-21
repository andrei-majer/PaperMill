import config
from core import retrieval
from interfaces.api.routers import writing, chat


def test_draft_retrieval_scopes_to_paper_sources(monkeypatch):
    captured = {}
    monkeypatch.setattr(retrieval, "search", lambda q, **kw: captured.update(kw) or [])
    monkeypatch.setattr(config, "PAPER_SOURCES", ["a.pdf"])
    writing._retrieve_for("intro")
    assert captured.get("source_filter") == ["a.pdf"]


def test_draft_retrieval_unscoped_when_empty(monkeypatch):
    captured = {}
    monkeypatch.setattr(retrieval, "search", lambda q, **kw: captured.update(kw) or [])
    monkeypatch.setattr(config, "PAPER_SOURCES", [])
    writing._retrieve_for("intro")
    assert captured.get("source_filter") is None


def test_chat_vector_scopes(monkeypatch):
    captured = {}
    monkeypatch.setattr(retrieval, "search", lambda q, **kw: captured.update(kw) or [])
    monkeypatch.setattr(config, "PAPER_SOURCES", ["a.pdf"])
    chat._retrieve("q", "vector")
    assert captured.get("source_filter") == ["a.pdf"]
