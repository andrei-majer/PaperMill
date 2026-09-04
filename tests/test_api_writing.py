# tests/test_api_writing.py
from fastapi.testclient import TestClient
import config
from interfaces.api.app import create_app

H = {"X-API-Token": "t0ken"}


def _client(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    return TestClient(create_app())


def test_sections_list(monkeypatch):
    from core import paper_structure
    monkeypatch.setattr(paper_structure, "list_sections_status", lambda: [{"id": "abstract", "title": "Abstract", "status": "empty"}])
    c = _client(monkeypatch)
    assert c.get("/api/sections", headers=H).json()[0]["id"] == "abstract"


def test_sections_get_found(monkeypatch):
    from core import paper_structure
    monkeypatch.setattr(paper_structure, "load_section", lambda sid: {"id": sid, "title": "Abstract", "text": "hello", "status": "draft"})
    c = _client(monkeypatch)
    r = c.get("/api/sections/abstract", headers=H)
    assert r.status_code == 200
    assert r.json()["text"] == "hello"


def test_sections_get_404(monkeypatch):
    from core import paper_structure
    monkeypatch.setattr(paper_structure, "load_section", lambda sid: None)
    c = _client(monkeypatch)
    assert c.get("/api/sections/missing", headers=H).status_code == 404


def test_sections_put(monkeypatch):
    from core import paper_structure
    saved = {}
    monkeypatch.setattr(paper_structure, "get_section_title", lambda sid: "Abstract")
    monkeypatch.setattr(paper_structure, "save_section", lambda sid, title, text, status: saved.update({"sid": sid, "text": text, "status": status}))
    c = _client(monkeypatch)
    r = c.put("/api/sections/abstract", json={"text": "new content"}, headers=H)
    assert r.status_code == 200
    assert saved["text"] == "new content"
    assert saved["status"] == "draft"


def test_outline(monkeypatch):
    from core import paper_structure
    monkeypatch.setattr(paper_structure, "_load_outline", lambda: [("abstract", "Abstract", 300), ("intro", "Introduction", 800)])
    c = _client(monkeypatch)
    data = c.get("/api/outline", headers=H).json()
    assert data[0]["id"] == "abstract"
    assert data[1]["words"] == 800


def test_versions_list(monkeypatch):
    from core import versioning
    monkeypatch.setattr(versioning, "list_versions", lambda: [{"id": 1, "label": "v1"}])
    c = _client(monkeypatch)
    assert c.get("/api/versions", headers=H).json()[0]["id"] == 1


def test_versions_post(monkeypatch):
    from core import versioning
    monkeypatch.setattr(versioning, "save_version", lambda label="": {"id": 2, "label": label})
    c = _client(monkeypatch)
    r = c.post("/api/versions", json={"label": "checkpoint"}, headers=H)
    assert r.status_code == 200
    assert r.json()["label"] == "checkpoint"


def test_versions_diff(monkeypatch):
    from core import versioning
    monkeypatch.setattr(versioning, "compare_versions", lambda a, b: "--- a\n+++ b\n")
    c = _client(monkeypatch)
    r = c.get("/api/versions/diff", params={"a": 1, "b": 2}, headers=H)
    assert "diff" in r.json()


def test_draft_streams_tokens_then_done(monkeypatch):
    from interfaces.api.routers import writing
    monkeypatch.setattr(writing, "_build_draft_iter", lambda section_id, instructions: (iter(["Hel", "lo"]), lambda: {"text": "Hello", "section_id": section_id}, None))
    c = _client(monkeypatch)
    with c.stream("POST", "/api/draft", json={"section_id": "abstract", "instructions": ""}, headers=H) as r:
        body = "".join(chunk for chunk in r.iter_text())
    assert "event: token" in body and "Hel" in body
    assert "event: done" in body and "Hello" in body


def test_rewrite_404_no_draft(monkeypatch):
    from core import paper_structure
    monkeypatch.setattr(paper_structure, "load_section", lambda sid: None)
    c = _client(monkeypatch)
    r = c.post("/api/rewrite", json={"section_id": "abstract", "instructions": ""}, headers=H)
    assert r.status_code == 404


def test_rewrite_streams_tokens_then_done(monkeypatch):
    from interfaces.api.routers import writing
    from core import paper_structure
    monkeypatch.setattr(paper_structure, "load_section", lambda sid: {"id": sid, "title": "Abstract", "text": "old text", "status": "draft"})
    monkeypatch.setattr(writing, "_build_rewrite_iter", lambda section_id, instructions: (iter(["Re", "done"]), lambda: {"text": "Redone", "section_id": section_id}, None))
    c = _client(monkeypatch)
    with c.stream("POST", "/api/rewrite", json={"section_id": "abstract", "instructions": ""}, headers=H) as r:
        body = "".join(chunk for chunk in r.iter_text())
    assert "event: token" in body and "Re" in body
    assert "event: done" in body and "Redone" in body


def _stub_draft_prompt(monkeypatch):
    from interfaces.api.routers import writing
    from core import paper_structure, generation
    monkeypatch.setattr(paper_structure, "get_section_title", lambda sid: "Chapter 1")
    monkeypatch.setattr(paper_structure, "get_section_target_words", lambda sid: 800)
    monkeypatch.setattr(writing, "_retrieve_for", lambda q: [])
    monkeypatch.setattr(generation, "get_prompt", lambda k, **f: "prompt")
    monkeypatch.setattr(generation, "_get_model", lambda role: "m")


def test_draft_with_no_output_is_an_error_not_an_empty_save(monkeypatch):
    # The Chapter-1 failure: the model spent the whole budget reasoning, streamed no text,
    # and the UI said "Done" while an empty section was saved as a draft.
    from core import paper_structure, generation
    _stub_draft_prompt(monkeypatch)
    saved = []
    monkeypatch.setattr(paper_structure, "save_section", lambda *a, **k: saved.append(a))

    def fake_stream(model, system, messages, max_tokens=4096, stats=None, on_activity=None):
        if stats is not None:
            stats["reasoning_chars"] = 30000
        return iter([])
    monkeypatch.setattr(generation, "_generate_stream", fake_stream)

    c = _client(monkeypatch)
    with c.stream("POST", "/api/draft", json={"section_id": "ch1", "instructions": ""}, headers=H) as r:
        body = "".join(r.iter_text())

    assert "event: error" in body and "reasoning" in body and "30,000" in body
    assert "event: done" not in body
    assert saved == []  # nothing written


def test_draft_forwards_activity_frames_and_uses_writing_budget(monkeypatch):
    from core import paper_structure, generation
    from interfaces.api.routers import writing
    _stub_draft_prompt(monkeypatch)
    monkeypatch.setattr(paper_structure, "save_section", lambda *a, **k: None)
    monkeypatch.setattr(writing, "output_budget", lambda preferred, minimum=2048: preferred)
    seen = {}

    def fake_stream(model, system, messages, max_tokens=4096, stats=None, on_activity=None):
        seen["max_tokens"] = max_tokens
        on_activity({"phase": "thinking", "reasoning_chars": 1200})
        on_activity({"phase": "writing", "reasoning_chars": 1200})
        return iter(["Hello"])
    monkeypatch.setattr(generation, "_generate_stream", fake_stream)

    c = _client(monkeypatch)
    with c.stream("POST", "/api/draft", json={"section_id": "ch1", "instructions": ""}, headers=H) as r:
        body = "".join(r.iter_text())

    assert seen["max_tokens"] == writing.WRITING_MAX_TOKENS
    assert 'event: activity\ndata: {"phase": "thinking", "reasoning_chars": 1200}' in body
    assert body.index("event: activity") < body.index("event: token")
    assert "event: done" in body


def test_sections_requires_token(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    c = TestClient(create_app())
    assert c.get("/api/sections").status_code == 401
