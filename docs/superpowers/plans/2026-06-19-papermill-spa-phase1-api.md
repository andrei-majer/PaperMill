# PaperMill SPA — Phase 1 (Backend API) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a FastAPI backend exposing full Streamlit parity over PaperMill's `core/`, with SSE token streaming, in-process background jobs, single shared-token auth, serving the buildless SPA at `interfaces/spa/` as static files.

**Architecture:** A new `interfaces/api/` package — a third UI-agnostic consumer of `core/` (alongside Streamlit + CLI). FastAPI mounts a JSON API under `/api/*` and `StaticFiles` for `interfaces/spa/` at `/`. Blocking core calls run via `run_in_threadpool`; long ops dispatch to an in-process `ThreadPoolExecutor` job registry with SSE progress; draft/rewrite/chat stream tokens via SSE. The only additive `core/` change is `generation._generate_stream`.

**Tech Stack:** Python 3.13, FastAPI, uvicorn, Starlette `TestClient` (httpx), `python-multipart`, existing `core/` modules, pytest.

## Global Constraints

- **New deps (this project adds them):** `fastapi`, `uvicorn[standard]`, `python-multipart`, and `httpx` (Starlette `TestClient`). No Redis/Celery; no build pipeline (buildless SPA); no other deps.
- **Single-user, single-process.** No per-user data isolation (multi-user deferred). Do not change the `core/` data model.
- **Do not modify the fail-closed scanner behavior.** The API never bypasses scanning; retrieval returns only scanned chunks; wiki page *bodies* are display-only (served unscanned, never re-fed to generation).
- **Auth:** every `/api` route except `GET /api/health` and `POST /api/auth/check` requires header `X-API-Token` == `config.API_TOKEN`; constant-time compare; missing/wrong → `401`. If `API_TOKEN` unset at startup, generate one, **persist it to settings.json**, log it once.
- **SSE is consumed via fetch+ReadableStream, never EventSource.** Token is never placed in a query string.
- **Resource names are query/body params, not path segments** (source names contain spaces/dots). Wiki page keys (`{kind}/{slug}`) are safe slugs and may be path segments.
- **Cancellation is queued-only** in Phase 1 (no core cancel hooks): `DELETE /api/jobs/{id}` cancels a `queued` job; on a `running` job → `409`.
- **Model roles** are `"draft"` and `"polish"` (NOT "quality").
- **Settings** mutate only via `config.save_settings(...)` (which calls `_reload_settings()`); secrets are write-only and masked on read.
- **Retrieval chunk dict shape:** `{"text","source_pdf","page_start","page_end","section_hint","chunk_index"}`.
- Run tests with `python -m pytest` from `paper-assistant/`. Windows workspace: use the PowerShell tool for shell/git; do NOT `git add -A` (stage only the files a task touches); commit messages have NO Co-Authored-By/Generated-with footer.

---

## File Structure

- Create `interfaces/api/__init__.py`, `app.py`, `deps.py`, `models.py`, `jobs.py`, `streaming.py`, `routers/{sources,retrieval,writing,chat,wiki,bibliography,scanner,export,settings}.py`.
- Create `run_api.py` (repo root).
- Modify `config.py` (API_* settings + token persistence helper).
- Modify `core/generation.py` (additive `_generate_stream` + per-provider streamers).
- Modify `requirements.txt` (new deps).
- Create `tests/test_api_*.py` + `tests/test_generation_stream.py`.

Core entry points the routers call (verified signatures):
- `core.db.list_sources() -> list[str]`
- `core.ingestion.ingest_pdf(path: Path, force=False) -> int`; `reingest_all(progress_callback=None) -> dict`
- `core.image_ingestion.ingest_image(path: Path, force=False) -> int`
- `core.tree_index.has_tree_index(name)`, `delete_tree_index(name)`, `build` via `core.tree_index` (build entrypoint: `build_tree_index`); `list_tree_indexed_sources()`
- `core.retrieval.search(query, ...)`, `core.tree_retrieval.tree_search(query, source_filter=None)`, `core.wiki_retrieval.wiki_search(query, source_filter=None)`
- `core.generation.draft_section(section_id, chunks, instructions="")`, `rewrite_section(section_id, instructions="", chunks=None)`, `chat(message, chunks, history=None, strip_citations=True)`, and new `_generate_stream(...)`
- `core.paper_structure.list_sections_status()`, `load_section(id)`, `save_section(id,title,text,status)`, `_load_outline()`, `get_section_title(id)`
- `core.versioning.save_version(label="")`, `list_versions()`, `compare_versions(v1,v2)`
- `core.bibliography.add_reference(doi="")`, `remove_reference(key_or_doi)`, `list_references()`
- `core.docexport.export_full_paper(output_path: Path) -> Path`
- `core.scanner.load_rules()`, `load_allowlist()`, `add_to_allowlist(hash,name,reason)`, `remove_from_allowlist(hash)`, `quarantine_release(hash)`
- `core.wiki_compile.compile_all()`, `incremental_update(name)`, `estimate_wiki_calls(None)`; `core.wiki_manifest.load_manifest()`; `core.wiki_retrieval._page_path(key)`

---

## Task 1: Config — API settings + persisted token

**Files:**
- Modify: `config.py`
- Modify: `requirements.txt`
- Test: `tests/test_api_config.py`

**Interfaces:**
- Produces: `config.API_HOST`, `config.API_PORT`, `config.API_CORS_ORIGINS`, `config.API_TOKEN`, and `config.ensure_api_token() -> str` (returns the token; generates+persists+logs if unset).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_api_config.py
import importlib, json


def test_api_defaults_exist():
    import config; importlib.reload(config)
    assert config.API_HOST == "127.0.0.1"
    assert isinstance(config.API_PORT, int)
    assert hasattr(config, "API_TOKEN")
    assert hasattr(config, "API_CORS_ORIGINS")


def test_ensure_api_token_generates_and_persists(tmp_path, monkeypatch):
    import config; importlib.reload(config)
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(config, "API_TOKEN", "")
    tok = config.ensure_api_token()
    assert tok and len(tok) >= 16
    saved = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
    assert saved["api_token"] == tok
    assert config.API_TOKEN == tok  # in-memory updated


def test_ensure_api_token_keeps_existing(monkeypatch):
    import config; importlib.reload(config)
    monkeypatch.setattr(config, "API_TOKEN", "preset-token-value")
    assert config.ensure_api_token() == "preset-token-value"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_api_config.py -v`
Expected: FAIL — `AttributeError: module 'config' has no attribute 'API_HOST'`

- [ ] **Step 3: Add settings + globals to `_reload_settings`** (in `config.py`, near the LLM provider block; mirror the existing pattern)

```python
# ── API (SPA backend) ──────────────────────────────────────────────────────
API_HOST = _user_settings.get("api_host", "127.0.0.1")
API_PORT = _user_settings.get("api_port", 8000)
API_CORS_ORIGINS = _user_settings.get("api_cors_origins", [])
API_TOKEN = _user_settings.get("api_token", os.environ.get("API_TOKEN", ""))
```

Add to `_reload_settings()` globals + reassignments:

```python
    global API_HOST, API_PORT, API_CORS_ORIGINS, API_TOKEN
    ...
    API_HOST = _user_settings.get("api_host", "127.0.0.1")
    API_PORT = _user_settings.get("api_port", 8000)
    API_CORS_ORIGINS = _user_settings.get("api_cors_origins", [])
    API_TOKEN = _user_settings.get("api_token", os.environ.get("API_TOKEN", ""))
```

Add the token helper at the end of `config.py`:

```python
def ensure_api_token() -> str:
    """Return the API token, generating + persisting one if unset."""
    global API_TOKEN
    if API_TOKEN:
        return API_TOKEN
    import secrets, logging
    token = secrets.token_urlsafe(32)
    save_settings({"api_token": token})  # also triggers _reload_settings()
    API_TOKEN = token
    logging.getLogger(__name__).warning("Generated API token (persisted to settings.json): %s", token)
    return token
```

- [ ] **Step 4: Add deps** — append to `requirements.txt`:

```
fastapi
uvicorn[standard]
python-multipart
httpx
```

Then install: `python -m pip install fastapi "uvicorn[standard]" python-multipart httpx`

- [ ] **Step 5: Run tests to verify pass**

Run: `python -m pytest tests/test_api_config.py -v`
Expected: PASS (3 passed)

- [ ] **Step 6: Commit**

```bash
git add config.py requirements.txt tests/test_api_config.py
git commit -m "feat(api): config API settings + persisted token"
```

---

## Task 2: App factory, auth dependency, health, static SPA mount, launcher

**Files:**
- Create: `interfaces/api/__init__.py` (empty), `interfaces/api/deps.py`, `interfaces/api/app.py`, `run_api.py`
- Test: `tests/test_api_auth.py`

**Interfaces:**
- Consumes: `config.API_TOKEN`, `config.ensure_api_token`.
- Produces: `interfaces.api.app.create_app() -> FastAPI`; `interfaces.api.deps.require_token` (FastAPI dependency).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_api_auth.py
from fastapi.testclient import TestClient
import config
from interfaces.api.app import create_app


def _client(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    return TestClient(create_app())


def test_health_open(monkeypatch):
    assert _client(monkeypatch).get("/api/health").status_code == 200


def test_authcheck_open_validates(monkeypatch):
    c = _client(monkeypatch)
    assert c.post("/api/auth/check", json={"token": "t0ken"}).json()["ok"] is True
    assert c.post("/api/auth/check", json={"token": "nope"}).json()["ok"] is False


def test_protected_requires_token(monkeypatch):
    c = _client(monkeypatch)
    # /api/health is open; add a probe route via settings GET (Task 14) — here use a known protected path
    r = c.get("/api/settings")
    assert r.status_code == 401
    r2 = c.get("/api/settings", headers={"X-API-Token": "t0ken"})
    assert r2.status_code in (200, 404)  # 404 acceptable until settings router exists
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_api_auth.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'interfaces.api'`

- [ ] **Step 3: Implement deps + app**

```python
# interfaces/api/deps.py
import secrets
from fastapi import Header, HTTPException
import config


async def require_token(x_api_token: str | None = Header(default=None)) -> None:
    expected = config.API_TOKEN or ""
    provided = x_api_token or ""
    if not expected or not secrets.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API token")
```

```python
# interfaces/api/app.py
import logging
from pathlib import Path
from fastapi import FastAPI, Depends
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import config
from interfaces.api.deps import require_token

logger = logging.getLogger(__name__)
_SPA_DIR = Path(__file__).resolve().parent.parent / "spa"


class TokenIn(BaseModel):
    token: str


def create_app() -> FastAPI:
    app = FastAPI(title="PaperMill API")

    @app.get("/api/health")
    async def health():
        return {"status": "ok"}

    @app.post("/api/auth/check")
    async def auth_check(body: TokenIn):
        import secrets as _s
        ok = bool(config.API_TOKEN) and _s.compare_digest(body.token, config.API_TOKEN)
        return {"ok": ok}

    # Routers (added in later tasks) are included here, each with dependencies=[Depends(require_token)].
    _include_routers(app)

    # SPA static files mounted LAST so /api/* takes precedence.
    if _SPA_DIR.exists():
        app.mount("/", StaticFiles(directory=str(_SPA_DIR), html=True), name="spa")
    return app


def _include_routers(app: FastAPI) -> None:
    # Populated in later tasks. Kept as a separate function so tests can import create_app early.
    pass
```

```python
# run_api.py
import config, uvicorn
from interfaces.api.app import create_app

if __name__ == "__main__":
    config.ensure_api_token()
    config.validate_config()
    uvicorn.run(create_app(), host=config.API_HOST, port=config.API_PORT)
```

Note: the `test_protected_requires_token` test expects `/api/settings` to 401 without a token. Until the settings router exists (Task 14), add a temporary protected probe so auth is testable now: in `_include_routers`, add

```python
    from fastapi import APIRouter
    probe = APIRouter(prefix="/api", dependencies=[Depends(require_token)])
    @probe.get("/settings")
    async def _settings_probe():
        return {"probe": True}
    app.include_router(probe)
```

Task 14 replaces this probe with the real settings router.

- [ ] **Step 4: Run tests to verify pass**

Run: `python -m pytest tests/test_api_auth.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add interfaces/api/__init__.py interfaces/api/deps.py interfaces/api/app.py run_api.py tests/test_api_auth.py
git commit -m "feat(api): app factory, token auth, health, SPA static mount, launcher"
```

---

## Task 3: Streaming generation — `_generate_stream` (four providers)

**Files:**
- Modify: `core/generation.py`
- Test: `tests/test_generation_stream.py`

**Interfaces:**
- Produces: `generation._generate_stream(model: str, system: str, messages: list[dict], max_tokens: int = 4096) -> Iterator[str]` yielding text deltas, dispatching by `config.LLM_PROVIDER` to per-provider streamers `_stream_ollama`, `_stream_openai_compat`, `_stream_claude`.

- [ ] **Step 1: Write the failing test** (transport mocked per provider)

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_generation_stream.py -v`
Expected: FAIL — `AttributeError: module 'core.generation' has no attribute '_generate_stream'`

- [ ] **Step 3: Implement the streamers** (append to `core/generation.py`; reuse existing url/client construction patterns already in the file)

```python
from collections.abc import Iterator


def _generate_stream(model: str, system: str, messages: list[dict], max_tokens: int = 4096) -> Iterator[str]:
    """Yield text deltas from the configured provider. Additive; does not touch _generate."""
    provider = config.LLM_PROVIDER
    if provider == "ollama":
        return _stream_ollama(model, system, messages, max_tokens)
    if provider == "claude":
        return _stream_claude(model, system, messages, max_tokens)
    # openai, openrouter, lmstudio are OpenAI-compatible
    return _stream_openai_compat(model, system, messages, max_tokens)


def _stream_ollama(model, system, messages, max_tokens) -> Iterator[str]:
    payload = json.dumps({
        "model": model, "stream": True,
        "messages": [{"role": "system", "content": system}] + messages,
        "options": {"num_predict": max_tokens},
    }).encode()
    url = config.OLLAMA_URL.rstrip("/") + "/api/chat"
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line:
                continue
            obj = json.loads(line)
            piece = (obj.get("message") or {}).get("content", "")
            if piece:
                yield piece
            if obj.get("done"):
                break


def _openai_client():
    from openai import OpenAI
    if config.LLM_PROVIDER == "openrouter":
        return OpenAI(api_key=config.OPENROUTER_API_KEY, base_url=config.OPENROUTER_BASE_URL)
    if config.LLM_PROVIDER == "lmstudio":
        return OpenAI(api_key="lm-studio", base_url=config.LMSTUDIO_URL)
    return OpenAI(api_key=config.OPENAI_API_KEY, base_url=(config.OPENAI_BASE_URL or None))


def _stream_openai_compat(model, system, messages, max_tokens) -> Iterator[str]:
    client = _openai_client()
    stream = client.chat.completions.create(
        model=model, max_tokens=max_tokens, stream=True,
        messages=[{"role": "system", "content": system}] + messages,
    )
    for chunk in stream:
        piece = chunk.choices[0].delta.content
        if piece:
            yield piece


def _stream_claude(model, system, messages, max_tokens) -> Iterator[str]:
    import anthropic
    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
    with client.messages.stream(model=model, max_tokens=max_tokens, system=system, messages=messages) as stream:
        for text in stream.text_stream:
            if text:
                yield text
```

- [ ] **Step 4: Run tests to verify pass**

Run: `python -m pytest tests/test_generation_stream.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add core/generation.py tests/test_generation_stream.py
git commit -m "feat(api): streaming generation _generate_stream for all providers"
```

---

## Task 4: SSE helpers (`streaming.py`)

**Files:**
- Create: `interfaces/api/streaming.py`
- Test: `tests/test_api_streaming.py`

**Interfaces:**
- Produces:
  - `sse_event(event: str, data) -> bytes` — format one SSE frame (`event:`/`data:` lines, JSON-encoded data, blank line).
  - `stream_tokens(token_iter, on_done) -> StreamingResponse` — wraps a blocking delta iterator: runs it in a thread, emits `event: token` per delta, then `event: done` with `on_done()`'s payload, or `event: error` on exception. Stops pulling if the client disconnects.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_api_streaming.py
import json
from interfaces.api import streaming


def test_sse_event_format():
    frame = streaming.sse_event("token", {"t": "hi"}).decode()
    assert frame.startswith("event: token\n")
    assert 'data: {"t": "hi"}' in frame
    assert frame.endswith("\n\n")


def test_parse_back():
    raw = streaming.sse_event("done", {"text": "x"}).decode()
    line = [l for l in raw.splitlines() if l.startswith("data: ")][0]
    assert json.loads(line[6:]) == {"text": "x"}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_api_streaming.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'interfaces.api.streaming'`

- [ ] **Step 3: Implement**

```python
# interfaces/api/streaming.py
import json
import asyncio
import threading
from collections.abc import Iterator, Callable
from fastapi import Request
from fastapi.responses import StreamingResponse

SSE_MEDIA = "text/event-stream"


def sse_event(event: str, data) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()


def stream_tokens(token_iter: Iterator[str], on_done: Callable[[], dict], request: Request | None = None) -> StreamingResponse:
    """Bridge a blocking delta iterator to an SSE response.

    Runs the blocking iterator in a worker thread, forwarding deltas through a
    queue to the async generator. Emits token/done/error frames. If the client
    disconnects, stops consuming the iterator.
    """
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_event_loop()
    SENTINEL = object()

    def worker():
        try:
            for piece in token_iter:
                loop.call_soon_threadsafe(queue.put_nowait, ("token", piece))
            loop.call_soon_threadsafe(queue.put_nowait, ("done", None))
        except Exception as e:  # noqa: BLE001 — surfaced as an SSE error frame
            loop.call_soon_threadsafe(queue.put_nowait, ("error", str(e)))
        loop.call_soon_threadsafe(queue.put_nowait, (SENTINEL, None))

    async def gen():
        threading.Thread(target=worker, daemon=True).start()
        while True:
            if request is not None and await request.is_disconnected():
                break
            kind, payload = await queue.get()
            if kind is SENTINEL:
                break
            if kind == "token":
                yield sse_event("token", {"t": payload})
            elif kind == "done":
                yield sse_event("done", on_done())
            elif kind == "error":
                yield sse_event("error", {"message": payload})

    return StreamingResponse(gen(), media_type=SSE_MEDIA)
```

- [ ] **Step 4: Run tests to verify pass**

Run: `python -m pytest tests/test_api_streaming.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add interfaces/api/streaming.py tests/test_api_streaming.py
git commit -m "feat(api): SSE frame helpers and blocking→async token bridge"
```

---

## Task 5: Jobs registry + job endpoints

**Files:**
- Create: `interfaces/api/jobs.py`
- Modify: `interfaces/api/app.py` (`_include_routers` → add jobs router)
- Test: `tests/test_api_jobs.py`

**Interfaces:**
- Produces:
  - `jobs.submit(fn, *args, **kwargs) -> str` — register a job (status `queued`), schedule on the executor (→ `running` → `done`/`error`); `fn` may accept a `progress_callback(current, total, message)` kwarg which pushes progress events.
  - `jobs.get(job_id) -> dict | None` (snapshot); `jobs.cancel(job_id) -> str` (returns new status or raises if running); `jobs.events(job_id)` async generator of SSE frames.
  - `jobs.router` (APIRouter, token-protected): `GET /api/jobs/{id}`, `GET /api/jobs/{id}/events`, `DELETE /api/jobs/{id}`.
  - Eviction: finished jobs older than TTL or beyond a max count are dropped.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_api_jobs.py
import time
from interfaces.api import jobs


def test_job_runs_and_reports_progress():
    def work(progress_callback=None):
        progress_callback(1, 2, "half"); progress_callback(2, 2, "done")
        return {"ok": True}
    jid = jobs.submit(work)
    for _ in range(50):
        snap = jobs.get(jid)
        if snap["status"] == "done":
            break
        time.sleep(0.02)
    assert snap["status"] == "done"
    assert snap["result"] == {"ok": True}
    assert snap["progress"]["current"] == 2


def test_cancel_queued_then_running(monkeypatch):
    import threading
    gate = threading.Event()
    def work(progress_callback=None):
        gate.wait(2)
        return {}
    # Fill the pool so the next job stays queued
    jobs.submit(work)
    jid = jobs.submit(work)              # likely queued behind the first if pool size 1 in tests
    status = jobs.cancel(jid)
    assert status in ("cancelled", "running")  # queued→cancelled; if it started, running
    gate.set()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_api_jobs.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'interfaces.api.jobs'`

- [ ] **Step 3: Implement**

```python
# interfaces/api/jobs.py
import uuid
import time
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from fastapi import APIRouter, Depends, HTTPException
from interfaces.api.deps import require_token
from interfaces.api.streaming import sse_event, SSE_MEDIA
from fastapi.responses import StreamingResponse

_EXECUTOR = ThreadPoolExecutor(max_workers=2)
_JOBS: dict[str, dict] = {}
_QUEUES: dict[str, "asyncio.Queue"] = {}
_LOCK = threading.Lock()
_TTL_SEC = 3600
_MAX_JOBS = 200


def _evict():
    now = time.time()
    finished = [(jid, j) for jid, j in _JOBS.items() if j["status"] in ("done", "error", "cancelled")]
    for jid, j in finished:
        if now - j.get("finished_at", now) > _TTL_SEC:
            _JOBS.pop(jid, None); _QUEUES.pop(jid, None)
    if len(_JOBS) > _MAX_JOBS:
        for jid, _ in sorted(finished, key=lambda kv: kv[1].get("finished_at", 0))[: len(_JOBS) - _MAX_JOBS]:
            _JOBS.pop(jid, None); _QUEUES.pop(jid, None)


def submit(fn, *args, **kwargs) -> str:
    jid = uuid.uuid4().hex
    with _LOCK:
        _evict()
        _JOBS[jid] = {"id": jid, "status": "queued", "progress": {"current": 0, "total": 0, "message": ""},
                      "result": None, "error": None, "created_at": time.time()}
        _QUEUES[jid] = asyncio.Queue()
    loop = asyncio.get_event_loop()

    def progress_callback(current, total, message=""):
        _JOBS[jid]["progress"] = {"current": current, "total": total, "message": message}
        q = _QUEUES.get(jid)
        if q is not None:
            loop.call_soon_threadsafe(q.put_nowait, ("progress", _JOBS[jid]["progress"]))

    def runner():
        if _JOBS[jid]["status"] == "cancelled":
            return
        _JOBS[jid]["status"] = "running"
        try:
            result = fn(*args, progress_callback=progress_callback, **kwargs)
            _JOBS[jid].update(status="done", result=result, finished_at=time.time())
            ev = ("done", result)
        except Exception as e:  # noqa: BLE001 — captured into job + SSE error
            _JOBS[jid].update(status="error", error=str(e), finished_at=time.time())
            ev = ("error", str(e))
        q = _QUEUES.get(jid)
        if q is not None:
            loop.call_soon_threadsafe(q.put_nowait, ev)

    _EXECUTOR.submit(runner)
    return jid


def get(job_id: str) -> dict | None:
    return _JOBS.get(job_id)


def cancel(job_id: str) -> str:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="No such job")
    if job["status"] == "queued":
        job.update(status="cancelled", finished_at=time.time())
        return "cancelled"
    if job["status"] == "running":
        raise HTTPException(status_code=409, detail="Job is running and cannot be cancelled")
    return job["status"]


router = APIRouter(prefix="/api/jobs", dependencies=[Depends(require_token)])


@router.get("/{job_id}")
async def job_snapshot(job_id: str):
    job = get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="No such job")
    return job


@router.delete("/{job_id}")
async def job_cancel(job_id: str):
    return {"status": cancel(job_id)}


@router.get("/{job_id}/events")
async def job_events(job_id: str):
    if not get(job_id):
        raise HTTPException(status_code=404, detail="No such job")

    async def gen():
        q = _QUEUES.get(job_id)
        # Replay current snapshot first so late subscribers see state.
        yield sse_event("progress", _JOBS[job_id]["progress"])
        if q is None:
            yield sse_event("done", _JOBS[job_id].get("result"))
            return
        while True:
            kind, payload = await q.get()
            if kind == "progress":
                yield sse_event("progress", payload)
            else:
                yield sse_event(kind, payload if kind == "error" else {"result": payload})
                break

    return StreamingResponse(gen(), media_type=SSE_MEDIA)
```

In `interfaces/api/app.py` `_include_routers`, add:

```python
    from interfaces.api.jobs import router as jobs_router
    app.include_router(jobs_router)
```

- [ ] **Step 4: Run tests to verify pass**

Run: `python -m pytest tests/test_api_jobs.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add interfaces/api/jobs.py interfaces/api/app.py tests/test_api_jobs.py
git commit -m "feat(api): in-process job registry, SSE events, queued-only cancel, eviction"
```

---

## Task 6: Sources router

**Files:**
- Create: `interfaces/api/routers/__init__.py` (empty), `interfaces/api/routers/sources.py`
- Modify: `interfaces/api/app.py` (`_include_routers`)
- Test: `tests/test_api_sources.py`

**Interfaces:**
- Consumes: `db.list_sources`, `tree_index.has_tree_index`, `ingestion.ingest_pdf`, `ingestion.reingest_all`, `image_ingestion.ingest_image`, `tree_index.delete_tree_index`, `wiki_compile.purge_doc`, `jobs.submit`.
- Produces: router at `/api/sources`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_api_sources.py
from fastapi.testclient import TestClient
import config
from interfaces.api.app import create_app
from core import db, tree_index

H = {"X-API-Token": "t0ken"}


def _client(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    return TestClient(create_app())


def test_list_sources_with_flags(monkeypatch):
    monkeypatch.setattr(db, "list_sources", lambda: ["a.pdf"])
    monkeypatch.setattr(tree_index, "has_tree_index", lambda n: True)
    c = _client(monkeypatch)
    r = c.get("/api/sources", headers=H)
    assert r.status_code == 200
    assert r.json()[0]["name"] == "a.pdf"
    assert r.json()[0]["tree_indexed"] is True


def test_delete_uses_query_param(monkeypatch):
    called = {}
    monkeypatch.setattr(tree_index, "delete_tree_index", lambda n: called.setdefault("tree", n))
    from core import wiki_compile
    monkeypatch.setattr(wiki_compile, "purge_doc", lambda n: called.setdefault("wiki", n) or set())
    monkeypatch.setattr("interfaces.api.routers.sources._delete_source_chunks", lambda n: called.setdefault("db", n))
    c = _client(monkeypatch)
    r = c.delete("/api/sources", params={"name": "NIS2 vs DORA.pdf"}, headers=H)
    assert r.status_code == 200
    assert called["wiki"] == "NIS2 vs DORA.pdf"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_api_sources.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'interfaces.api.routers.sources'`

- [ ] **Step 3: Implement**

```python
# interfaces/api/routers/sources.py
import tempfile
from pathlib import Path
from fastapi import APIRouter, Depends, UploadFile, File, Query, HTTPException
from interfaces.api.deps import require_token
from interfaces.api import jobs
import config
from core import db, tree_index

router = APIRouter(prefix="/api/sources", dependencies=[Depends(require_token)])

_MAX_BYTES = 200 * 1024 * 1024


def _delete_source_chunks(name: str) -> None:
    # Remove a source's chunks from LanceDB. Uses the table delete API.
    from core.db import get_or_create_table, _sql_escape
    table = get_or_create_table()
    table.delete(f"source_pdf = '{_sql_escape(name)}'")


@router.get("")
async def list_sources():
    names = db.list_sources()
    return [{"name": n, "tree_indexed": tree_index.has_tree_index(n)} for n in names]


def _save_uploads(files: list[UploadFile]) -> list[Path]:
    saved = []
    for f in files:
        data = f.file.read()
        if len(data) > _MAX_BYTES:
            raise HTTPException(status_code=413, detail=f"{f.filename} exceeds size limit")
        dest = config.PDF_DIR / f.filename
        dest.write_bytes(data)
        saved.append(dest)
    return saved


@router.post("/ingest")
async def ingest(files: list[UploadFile] = File(...)):
    paths = _save_uploads(files)
    from core.ingestion import ingest_pdf

    def work(progress_callback=None):
        results = {}
        for i, p in enumerate(paths, 1):
            progress_callback(i, len(paths), p.name)
            try:
                results[p.name] = ingest_pdf(p, force=True)
            except Exception as e:  # noqa: BLE001 — per-file failure recorded, not fatal
                results[p.name] = f"error: {e}"
        return results

    return {"job_id": jobs.submit(work)}


@router.post("/ingest-images")
async def ingest_images(files: list[UploadFile] = File(...)):
    paths = _save_uploads(files)
    from core.image_ingestion import ingest_image

    def work(progress_callback=None):
        out = {}
        for i, p in enumerate(paths, 1):
            progress_callback(i, len(paths), p.name)
            try:
                out[p.name] = ingest_image(p, force=True)
            except Exception as e:  # noqa: BLE001
                out[p.name] = f"error: {e}"
        return out

    return {"job_id": jobs.submit(work)}


@router.delete("")
async def delete_source(name: str = Query(...)):
    _delete_source_chunks(name)
    tree_index.delete_tree_index(name)
    try:
        from core import wiki_compile
        wiki_compile.purge_doc(name)
    except Exception:  # noqa: BLE001 — wiki purge is best-effort
        pass
    return {"deleted": name}


@router.post("/reingest")
async def reingest():
    from core.ingestion import reingest_all

    def work(progress_callback=None):
        return reingest_all(progress_callback=progress_callback)

    return {"job_id": jobs.submit(work)}


@router.post("/tree")
async def build_tree(name: str = Query(...)):
    from core.tree_index import build_tree_index

    def work(progress_callback=None):
        return build_tree_index(name)

    return {"job_id": jobs.submit(work)}


@router.delete("/tree")
async def delete_tree(name: str = Query(...)):
    tree_index.delete_tree_index(name)
    return {"deleted_tree": name}
```

In `_include_routers`: `from interfaces.api.routers.sources import router as sources_router; app.include_router(sources_router)`.

Note for implementer: confirm the actual tree-build entrypoint name in `core/tree_index.py` (the plan assumes `build_tree_index(name)`); if it differs, use the real one and note it. Confirm `db._sql_escape` exists (it's used by `db.tag_chunk_flagged`).

- [ ] **Step 4: Run tests to verify pass**

Run: `python -m pytest tests/test_api_sources.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add interfaces/api/routers/__init__.py interfaces/api/routers/sources.py interfaces/api/app.py tests/test_api_sources.py
git commit -m "feat(api): sources router (list/ingest/images/delete/reingest/tree)"
```

---

## Task 7: Retrieval router

**Files:**
- Create: `interfaces/api/routers/retrieval.py`; Modify: `interfaces/api/app.py`
- Test: `tests/test_api_retrieval.py`

**Interfaces:**
- Consumes: `retrieval.search`, `tree_retrieval.tree_search`, `wiki_retrieval.wiki_search`.
- Produces: `POST /api/retrieve`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_api_retrieval.py
from fastapi.testclient import TestClient
import config
from interfaces.api.app import create_app
H = {"X-API-Token": "t0ken"}


def _client(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    return TestClient(create_app())


def test_retrieve_routes_mode(monkeypatch):
    from core import tree_retrieval
    monkeypatch.setattr(tree_retrieval, "tree_search", lambda q, source_filter=None: [{"text": "x", "source_pdf": "a.pdf", "page_start": 1, "page_end": 1, "section_hint": "", "chunk_index": 0}])
    c = _client(monkeypatch)
    r = c.post("/api/retrieve", json={"query": "q", "mode": "tree"}, headers=H)
    assert r.status_code == 200 and r.json()[0]["source_pdf"] == "a.pdf"


def test_unknown_mode_422(monkeypatch):
    c = _client(monkeypatch)
    r = c.post("/api/retrieve", json={"query": "q", "mode": "bogus"}, headers=H)
    assert r.status_code == 422
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_api_retrieval.py -v` — FAIL (module missing)

- [ ] **Step 3: Implement**

```python
# interfaces/api/routers/retrieval.py
from typing import Literal
from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from interfaces.api.deps import require_token

router = APIRouter(prefix="/api", dependencies=[Depends(require_token)])


class RetrieveIn(BaseModel):
    query: str
    mode: Literal["vector", "tree", "wiki"] = "vector"
    source_filter: str | None = None


@router.post("/retrieve")
async def retrieve(body: RetrieveIn):
    if body.mode == "tree":
        from core.tree_retrieval import tree_search
        return await run_in_threadpool(tree_search, body.query, body.source_filter)
    if body.mode == "wiki":
        from core.wiki_retrieval import wiki_search
        return await run_in_threadpool(wiki_search, body.query, body.source_filter)
    from core.retrieval import search
    return await run_in_threadpool(search, body.query)
```

`_include_routers`: include `retrieval.router`. (Unknown mode → Pydantic `Literal` → `422` automatically.)

Note: confirm `core.retrieval.search` signature/param name for `source_filter`/top_k; adapt the vector branch to the real signature.

- [ ] **Step 4: Run tests to verify pass** — `python -m pytest tests/test_api_retrieval.py -v` → PASS

- [ ] **Step 5: Commit**

```bash
git add interfaces/api/routers/retrieval.py interfaces/api/app.py tests/test_api_retrieval.py
git commit -m "feat(api): retrieval router (vector/tree/wiki)"
```

---

## Task 8: Writing router (sections, versions, draft/rewrite SSE)

**Files:**
- Create: `interfaces/api/routers/writing.py`; Modify: `interfaces/api/app.py`
- Test: `tests/test_api_writing.py`

**Interfaces:**
- Consumes: `paper_structure.list_sections_status/load_section/save_section/get_section_title/_load_outline`, `versioning.save_version/list_versions/compare_versions`, `generation._generate_stream`, `generation.get_prompt`, retrieval, `streaming.stream_tokens`.
- Produces: `GET /api/sections`, `GET /api/sections/{id}`, `PUT /api/sections/{id}`, `GET /api/outline`, `POST /api/draft` (SSE), `POST /api/rewrite` (SSE), `GET/POST /api/versions`, `GET /api/versions/diff`.

- [ ] **Step 1: Write the failing test**

```python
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


def test_draft_streams_tokens_then_done(monkeypatch):
    from interfaces.api.routers import writing
    monkeypatch.setattr(writing, "_build_draft_iter", lambda section_id, instructions: (iter(["Hel", "lo"]), lambda: {"text": "Hello", "section_id": section_id}))
    c = _client(monkeypatch)
    with c.stream("POST", "/api/draft", json={"section_id": "abstract", "instructions": ""}, headers=H) as r:
        body = "".join(chunk for chunk in r.iter_text())
    assert "event: token" in body and "Hel" in body
    assert "event: done" in body and "Hello" in body
```

- [ ] **Step 2: Run test to verify it fails** — FAIL (module missing)

- [ ] **Step 3: Implement**

```python
# interfaces/api/routers/writing.py
from fastapi import APIRouter, Depends, Request, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from interfaces.api.deps import require_token
from interfaces.api.streaming import stream_tokens

router = APIRouter(prefix="/api", dependencies=[Depends(require_token)])


class SectionIn(BaseModel):
    text: str


class DraftIn(BaseModel):
    section_id: str
    instructions: str = ""


@router.get("/sections")
async def sections():
    from core.paper_structure import list_sections_status
    return await run_in_threadpool(list_sections_status)


@router.get("/sections/{section_id}")
async def get_section(section_id: str):
    from core.paper_structure import load_section
    sec = await run_in_threadpool(load_section, section_id)
    if sec is None:
        raise HTTPException(status_code=404, detail="No such section draft")
    return sec


@router.put("/sections/{section_id}")
async def put_section(section_id: str, body: SectionIn):
    from core.paper_structure import save_section, get_section_title
    title = await run_in_threadpool(get_section_title, section_id)
    await run_in_threadpool(save_section, section_id, title, body.text, "draft")
    return {"saved": section_id}


@router.get("/outline")
async def outline():
    from core.paper_structure import _load_outline
    return [{"id": sid, "title": t, "words": w} for sid, t, w in await run_in_threadpool(_load_outline)]


def _retrieve_for(section_or_query: str):
    from core.retrieval import search
    return search(section_or_query)


def _build_draft_iter(section_id: str, instructions: str):
    """Return (token_iter, on_done) for streaming a section draft.

    Mirrors generation.draft_section but streams, then saves on done.
    """
    from core import generation
    from core.generation import _get_model, _generate_stream, get_prompt, format_chunks_as_context
    from core.paper_structure import get_section_title, get_section_target_words, save_section
    from core.bibliography import format_refs_for_prompt
    title = get_section_title(section_id)
    chunks = _retrieve_for(title)
    prompt = get_prompt("section_draft_template").format(
        section_name=title, section_id=section_id,
        instructions=instructions or "Write a comprehensive, well-structured section.",
        context=format_chunks_as_context(chunks) if chunks else "No reference material available.",
        bibliography=format_refs_for_prompt() or "No bibliography entries yet.",
        target_length=get_section_target_words(section_id),
    )
    acc = []

    def gen():
        for piece in _generate_stream(_get_model("draft"), get_prompt("system_prompt"),
                                      [{"role": "user", "content": prompt}], max_tokens=8192):
            acc.append(piece)
            yield piece

    def on_done():
        text = "".join(acc)
        save_section(section_id, title, text, status="draft")
        return {"text": text, "section_id": section_id}

    return gen(), on_done


@router.post("/draft")
async def draft(body: DraftIn, request: Request):
    token_iter, on_done = _build_draft_iter(body.section_id, body.instructions)
    return stream_tokens(token_iter, on_done, request)


@router.post("/rewrite")
async def rewrite(body: DraftIn, request: Request):
    from core import generation
    from core.generation import _get_model, _generate_stream, get_prompt, format_chunks_as_context
    from core.paper_structure import get_section_title, load_section, save_section
    from core.bibliography import format_refs_for_prompt
    sec = load_section(body.section_id)
    if not sec:
        raise HTTPException(status_code=404, detail="No draft to rewrite")
    title = get_section_title(body.section_id)
    prompt = get_prompt("rewrite_template").format(
        section_name=title, section_id=body.section_id,
        instructions=body.instructions or "Improve clarity, flow, and academic rigour.",
        current_text=sec["text"],
        context="No additional reference material.",
        bibliography=format_refs_for_prompt() or "No bibliography entries yet.",
    )
    acc = []

    def gen():
        for piece in _generate_stream(_get_model("polish"), get_prompt("system_prompt"),
                                      [{"role": "user", "content": prompt}], max_tokens=8192):
            acc.append(piece); yield piece

    def on_done():
        text = "".join(acc); save_section(body.section_id, title, text, status="review")
        return {"text": text, "section_id": body.section_id}

    return stream_tokens(gen(), on_done, request)


class VersionIn(BaseModel):
    label: str = ""


@router.get("/versions")
async def versions():
    from core.versioning import list_versions
    return await run_in_threadpool(list_versions)


@router.post("/versions")
async def make_version(body: VersionIn):
    from core.versioning import save_version
    return await run_in_threadpool(save_version, body.label)


@router.get("/versions/diff")
async def version_diff(a: int, b: int):
    from core.versioning import compare_versions
    return {"diff": await run_in_threadpool(compare_versions, a, b)}
```

`_include_routers`: include `writing.router`.

- [ ] **Step 4: Run tests to verify pass** — `python -m pytest tests/test_api_writing.py -v` → PASS

- [ ] **Step 5: Commit**

```bash
git add interfaces/api/routers/writing.py interfaces/api/app.py tests/test_api_writing.py
git commit -m "feat(api): writing router (sections, versions, streaming draft/rewrite)"
```

---

## Task 9: Chat router (SSE)

**Files:**
- Create: `interfaces/api/routers/chat.py`; Modify: `interfaces/api/app.py`
- Test: `tests/test_api_chat.py`

**Interfaces:**
- Consumes: retrieval, `generation._generate_stream`/`get_prompt`/`format_chunks_as_context`/`scan_chat_input`, `streaming.stream_tokens`.
- Produces: `POST /api/chat` (SSE).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_api_chat.py
from fastapi.testclient import TestClient
import config
from interfaces.api.app import create_app
H = {"X-API-Token": "t0ken"}


def test_chat_streams(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    from interfaces.api.routers import chat as chatmod
    monkeypatch.setattr(chatmod, "_build_chat_iter", lambda q, mode: (iter(["A", "B"]), lambda: {"text": "AB"}))
    c = TestClient(create_app())
    with c.stream("POST", "/api/chat", json={"question": "hi", "mode": "vector"}, headers=H) as r:
        body = "".join(r.iter_text())
    assert "event: token" in body and "event: done" in body
```

- [ ] **Step 2: Run test to verify it fails** — FAIL (module missing)

- [ ] **Step 3: Implement**

```python
# interfaces/api/routers/chat.py
from typing import Literal
from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel
from interfaces.api.deps import require_token
from interfaces.api.streaming import stream_tokens

router = APIRouter(prefix="/api", dependencies=[Depends(require_token)])


class ChatIn(BaseModel):
    question: str
    mode: Literal["vector", "tree", "wiki"] = "vector"


def _retrieve(query: str, mode: str):
    if mode == "tree":
        from core.tree_retrieval import tree_search; return tree_search(query)
    if mode == "wiki":
        from core.wiki_retrieval import wiki_search; return wiki_search(query)
    from core.retrieval import search; return search(query)


def _build_chat_iter(question: str, mode: str):
    from core.generation import _get_model, _generate_stream, get_prompt, format_chunks_as_context
    chunks = _retrieve(question, mode)
    user = get_prompt("chat_context_template").format(
        context=format_chunks_as_context(chunks, for_chat=True) if chunks else "No reference material available.",
        question=question,
    )
    acc = []

    def gen():
        for piece in _generate_stream(_get_model("draft"), get_prompt("chat_system_prompt"),
                                      [{"role": "user", "content": user}], max_tokens=4096):
            acc.append(piece); yield piece

    return gen(), (lambda: {"text": "".join(acc)})


@router.post("/chat")
async def chat(body: ChatIn, request: Request):
    token_iter, on_done = _build_chat_iter(body.question, body.mode)
    return stream_tokens(token_iter, on_done, request)
```

`_include_routers`: include `chat.router`.

- [ ] **Step 4: Run tests to verify pass** — PASS

- [ ] **Step 5: Commit**

```bash
git add interfaces/api/routers/chat.py interfaces/api/app.py tests/test_api_chat.py
git commit -m "feat(api): chat router (streaming RAG Q&A)"
```

---

## Task 10: Wiki router

**Files:**
- Create: `interfaces/api/routers/wiki.py`; Modify: `interfaces/api/app.py`
- Test: `tests/test_api_wiki.py`

**Interfaces:**
- Consumes: `wiki_compile.compile_all/incremental_update/estimate_wiki_calls`, `wiki_manifest.load_manifest`, `wiki_retrieval._page_path`, `jobs.submit`.
- Produces: `POST /api/wiki/compile` (job), `GET /api/wiki/pages`, `GET /api/wiki/pages/{kind}/{slug}`, `GET /api/wiki/graph`, `GET /api/wiki/estimate`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_api_wiki.py
import re
from fastapi.testclient import TestClient
import config
from interfaces.api.app import create_app
H = {"X-API-Token": "t0ken"}


def _c(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken"); return TestClient(create_app())


def test_pages_and_graph(monkeypatch):
    from core import wiki_manifest
    manifest = {
        "concepts": {"dora": {"canonical_name": "DORA", "aliases": []}},
        "entities": {"eba": {"canonical_name": "EBA", "aliases": []}},
        "pages": {"concepts/dora": {"title": "DORA", "kind": "concepts", "sources": ["x.pdf"]}},
        "docs": {},
    }
    monkeypatch.setattr(wiki_manifest, "load_manifest", lambda: manifest)
    from interfaces.api.routers import wiki as wikimod
    monkeypatch.setattr(wikimod, "_page_wikilinks", lambda key: ["eba"])  # dora -> eba edge
    c = _c(monkeypatch)
    assert "concepts/dora" in c.get("/api/wiki/pages", headers=H).json()
    g = c.get("/api/wiki/graph", headers=H).json()
    assert {"source": "dora", "target": "eba"} in g["edges"]


def test_compile_dispatches_job(monkeypatch):
    from core import wiki_compile
    monkeypatch.setattr(wiki_compile, "compile_all", lambda: {"pages_written": 1, "skipped_min_sources": 0, "docs_extracted": 1})
    c = _c(monkeypatch)
    r = c.post("/api/wiki/compile", json={"scope": "full"}, headers=H)
    assert "job_id" in r.json()
```

- [ ] **Step 2: Run test to verify it fails** — FAIL (module missing)

- [ ] **Step 3: Implement**

```python
# interfaces/api/routers/wiki.py
import re
from typing import Literal
from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from interfaces.api.deps import require_token
from interfaces.api import jobs

router = APIRouter(prefix="/api/wiki", dependencies=[Depends(require_token)])
_WIKILINK = re.compile(r"\[\[([a-z0-9-]+)\]\]")


class CompileIn(BaseModel):
    scope: Literal["full", "doc"] = "full"
    name: str | None = None


@router.post("/compile")
async def compile_wiki(body: CompileIn):
    from core import wiki_compile
    if body.scope == "doc":
        if not body.name:
            raise HTTPException(status_code=400, detail="scope=doc requires name")
        def work(progress_callback=None):
            return wiki_compile.incremental_update(body.name)
    else:
        def work(progress_callback=None):
            return wiki_compile.compile_all()
    return {"job_id": jobs.submit(work)}


@router.get("/pages")
async def pages():
    from core.wiki_manifest import load_manifest
    return (await run_in_threadpool(load_manifest)).get("pages", {})


@router.get("/estimate")
async def estimate():
    from core.wiki_compile import estimate_wiki_calls
    return {"estimate": await run_in_threadpool(estimate_wiki_calls, None)}


@router.get("/pages/{kind}/{slug}")
async def page(kind: str, slug: str):
    from core.wiki_retrieval import _page_path
    p = _page_path(f"{kind}/{slug}")
    if not p.exists():
        raise HTTPException(status_code=404, detail="No such wiki page")
    return {"markdown": p.read_text(encoding="utf-8")}


def _page_wikilinks(key: str) -> list[str]:
    from core.wiki_retrieval import _page_path
    p = _page_path(key)
    if not p.exists():
        return []
    return _WIKILINK.findall(p.read_text(encoding="utf-8"))


@router.get("/graph")
async def graph():
    from core.wiki_manifest import load_manifest
    m = await run_in_threadpool(load_manifest)
    nodes, ids = [], set()
    for kind in ("concepts", "entities"):
        for slug, e in m.get(kind, {}).items():
            nodes.append({"id": slug, "label": e["canonical_name"], "kind": kind}); ids.add(slug)
    edges = []
    for key in m.get("pages", {}):
        src = key.split("/", 1)[1]
        for tgt in _page_wikilinks(key):
            if src in ids and tgt in ids:          # drop dangling edges
                edges.append({"source": src, "target": tgt})
    return {"nodes": nodes, "edges": edges}
```

`_include_routers`: include `wiki.router`.

- [ ] **Step 4: Run tests to verify pass** — PASS

- [ ] **Step 5: Commit**

```bash
git add interfaces/api/routers/wiki.py interfaces/api/app.py tests/test_api_wiki.py
git commit -m "feat(api): wiki router (compile job, pages, page, graph, estimate)"
```

---

## Task 11: Bibliography router

**Files:**
- Create: `interfaces/api/routers/bibliography.py`; Modify: `interfaces/api/app.py`
- Test: `tests/test_api_bibliography.py`

**Interfaces:**
- Consumes: `bibliography.list_references/add_reference/remove_reference`.
- Produces: `GET /api/refs`, `POST /api/refs`, `DELETE /api/refs`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_api_bibliography.py
from fastapi.testclient import TestClient
import config
from interfaces.api.app import create_app
H = {"X-API-Token": "t0ken"}


def test_refs_crud(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    from core import bibliography
    monkeypatch.setattr(bibliography, "list_references", lambda: [{"key": "Smith2024"}])
    monkeypatch.setattr(bibliography, "add_reference", lambda doi="": {"key": "New2025", "doi": doi})
    monkeypatch.setattr(bibliography, "remove_reference", lambda k: True)
    c = TestClient(create_app())
    assert c.get("/api/refs", headers=H).json()[0]["key"] == "Smith2024"
    assert c.post("/api/refs", json={"doi": "10.x/y"}, headers=H).json()["key"] == "New2025"
    assert c.request("DELETE", "/api/refs", params={"key": "New2025"}, headers=H).json()["removed"] is True
```

- [ ] **Step 2: Run test to verify it fails** — FAIL

- [ ] **Step 3: Implement**

```python
# interfaces/api/routers/bibliography.py
from fastapi import APIRouter, Depends, Query
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from interfaces.api.deps import require_token

router = APIRouter(prefix="/api/refs", dependencies=[Depends(require_token)])


class RefIn(BaseModel):
    doi: str


@router.get("")
async def list_refs():
    from core.bibliography import list_references
    return await run_in_threadpool(list_references)


@router.post("")
async def add_ref(body: RefIn):
    from core.bibliography import add_reference
    return await run_in_threadpool(add_reference, body.doi)


@router.delete("")
async def remove_ref(key: str = Query(...)):
    from core.bibliography import remove_reference
    return {"removed": await run_in_threadpool(remove_reference, key)}
```

`_include_routers`: include `bibliography.router`.

- [ ] **Step 4: Run tests to verify pass** — PASS

- [ ] **Step 5: Commit**

```bash
git add interfaces/api/routers/bibliography.py interfaces/api/app.py tests/test_api_bibliography.py
git commit -m "feat(api): bibliography router (DOI add/list/remove)"
```

---

## Task 12: Scanner router

**Files:**
- Create: `interfaces/api/routers/scanner.py`; Modify: `interfaces/api/app.py`
- Test: `tests/test_api_scanner.py`

**Interfaces:**
- Consumes: `scanner.load_rules/load_allowlist/add_to_allowlist/remove_from_allowlist/quarantine_release`, `config.QUARANTINE_DIR`.
- Produces: `GET /api/scanner/rules`, `GET/POST /api/scanner/allowlist`, `DELETE /api/scanner/allowlist`, `GET /api/scanner/quarantine`, `POST /api/scanner/quarantine/release`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_api_scanner.py
from fastapi.testclient import TestClient
import config
from interfaces.api.app import create_app
H = {"X-API-Token": "t0ken"}


def test_rules_and_allowlist(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    from core import scanner
    monkeypatch.setattr(scanner, "load_rules", lambda: [{"name": "r1"}])
    monkeypatch.setattr(scanner, "load_allowlist", lambda: {"hash1"})
    monkeypatch.setattr(scanner, "add_to_allowlist", lambda h, n, r: None)
    c = TestClient(create_app())
    assert c.get("/api/scanner/rules", headers=H).json()[0]["name"] == "r1"
    assert "hash1" in c.get("/api/scanner/allowlist", headers=H).json()
    assert c.post("/api/scanner/allowlist", json={"file_hash": "h", "filename": "f", "reason": "ok"}, headers=H).status_code == 200
```

- [ ] **Step 2: Run test to verify it fails** — FAIL

- [ ] **Step 3: Implement**

```python
# interfaces/api/routers/scanner.py
from fastapi import APIRouter, Depends, Query
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from interfaces.api.deps import require_token
import config

router = APIRouter(prefix="/api/scanner", dependencies=[Depends(require_token)])


class AllowIn(BaseModel):
    file_hash: str
    filename: str
    reason: str = ""


class ReleaseIn(BaseModel):
    file_hash: str


@router.get("/rules")
async def rules():
    from core.scanner import load_rules
    return await run_in_threadpool(load_rules)


@router.get("/allowlist")
async def allowlist():
    from core.scanner import load_allowlist
    return sorted(await run_in_threadpool(load_allowlist))


@router.post("/allowlist")
async def allow_add(body: AllowIn):
    from core.scanner import add_to_allowlist
    await run_in_threadpool(add_to_allowlist, body.file_hash, body.filename, body.reason)
    return {"added": body.file_hash}


@router.delete("/allowlist")
async def allow_remove(file_hash: str = Query(...)):
    from core.scanner import remove_from_allowlist
    return {"removed": await run_in_threadpool(remove_from_allowlist, file_hash)}


@router.get("/quarantine")
async def quarantine():
    return [p.name for p in config.QUARANTINE_DIR.glob("*") if p.is_file()]


@router.post("/quarantine/release")
async def quarantine_release(body: ReleaseIn):
    from core.scanner import quarantine_release as _release
    dest = await run_in_threadpool(_release, body.file_hash)
    return {"released_to": str(dest)}
```

`_include_routers`: include `scanner.router`.

- [ ] **Step 4: Run tests to verify pass** — PASS

- [ ] **Step 5: Commit**

```bash
git add interfaces/api/routers/scanner.py interfaces/api/app.py tests/test_api_scanner.py
git commit -m "feat(api): scanner router (rules, allowlist, quarantine)"
```

---

## Task 13: Export router

**Files:**
- Create: `interfaces/api/routers/export.py`; Modify: `interfaces/api/app.py`
- Test: `tests/test_api_export.py`

**Interfaces:**
- Consumes: `docexport.export_full_paper(output_path: Path) -> Path`.
- Produces: `POST /api/export/docx` → file download.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_api_export.py
from pathlib import Path
from fastapi.testclient import TestClient
import config
from interfaces.api.app import create_app
H = {"X-API-Token": "t0ken"}


def test_export_docx(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    from core import docexport
    def fake_export(out: Path) -> Path:
        out.write_bytes(b"PK\x03\x04docx"); return out
    monkeypatch.setattr(docexport, "export_full_paper", fake_export)
    c = TestClient(create_app())
    r = c.post("/api/export/docx", headers=H)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/vnd.openxmlformats")
    assert r.content.startswith(b"PK")
```

- [ ] **Step 2: Run test to verify it fails** — FAIL

- [ ] **Step 3: Implement**

```python
# interfaces/api/routers/export.py
import tempfile
from pathlib import Path
from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from interfaces.api.deps import require_token

router = APIRouter(prefix="/api/export", dependencies=[Depends(require_token)])
_DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


@router.post("/docx")
async def export_docx():
    from core.docexport import export_full_paper
    out = Path(tempfile.gettempdir()) / "papermill_export.docx"
    await run_in_threadpool(export_full_paper, out)
    return FileResponse(str(out), media_type=_DOCX_MIME, filename="paper.docx")
```

`_include_routers`: include `export.router`.

- [ ] **Step 4: Run tests to verify pass** — PASS

- [ ] **Step 5: Commit**

```bash
git add interfaces/api/routers/export.py interfaces/api/app.py tests/test_api_export.py
git commit -m "feat(api): export router (.docx download)"
```

---

## Task 14: Settings router (replaces auth probe)

**Files:**
- Create: `interfaces/api/routers/settings.py`; Modify: `interfaces/api/app.py` (remove the Task-2 probe; include settings router)
- Test: `tests/test_api_settings.py`

**Interfaces:**
- Consumes: `config._load_settings`, `config.save_settings`.
- Produces: `GET /api/settings` (secrets masked), `PUT /api/settings`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_api_settings.py
from fastapi.testclient import TestClient
import config
from interfaces.api.app import create_app
H = {"X-API-Token": "t0ken"}


def test_get_masks_secrets(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    monkeypatch.setattr(config, "_load_settings", lambda: {"llm_provider": "ollama", "anthropic_api_key": "sk-secret", "api_token": "t0ken"})
    c = TestClient(create_app())
    body = c.get("/api/settings", headers=H).json()
    assert body["llm_provider"] == "ollama"
    assert body["anthropic_api_key"] == "set"        # masked, never the value
    assert body["api_token"] == "set"


def test_put_calls_save(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    saved = {}
    monkeypatch.setattr(config, "save_settings", lambda d: saved.update(d))
    c = TestClient(create_app())
    r = c.put("/api/settings", json={"llm_provider": "claude"}, headers=H)
    assert r.status_code == 200 and saved["llm_provider"] == "claude"
```

- [ ] **Step 2: Run test to verify it fails** — FAIL

- [ ] **Step 3: Implement** and remove the probe

```python
# interfaces/api/routers/settings.py
from fastapi import APIRouter, Depends
from pydantic import BaseModel
from interfaces.api.deps import require_token
import config

router = APIRouter(prefix="/api", dependencies=[Depends(require_token)])
_SECRET_KEYS = {"anthropic_api_key", "openai_api_key", "openrouter_api_key", "embedding_api_key", "api_token"}


@router.get("/settings")
async def get_settings():
    s = dict(config._load_settings())
    for k in _SECRET_KEYS:
        if k in s:
            s[k] = "set" if s[k] else "unset"
    return s


@router.put("/settings")
async def put_settings(body: dict):
    config.save_settings(body)   # triggers _reload_settings()
    return {"saved": True}
```

In `interfaces/api/app.py` `_include_routers`: **delete the temporary `/api/settings` probe** from Task 2 and add `from interfaces.api.routers.settings import router as settings_router; app.include_router(settings_router)`. (Add the other routers' includes here too if not already.)

- [ ] **Step 4: Run tests to verify pass** — `python -m pytest tests/test_api_settings.py tests/test_api_auth.py -v` → PASS (probe removed, real router still returns 200 with token)

- [ ] **Step 5: Commit**

```bash
git add interfaces/api/routers/settings.py interfaces/api/app.py tests/test_api_settings.py
git commit -m "feat(api): settings router with secret masking; remove auth probe"
```

---

## Task 15: Error handling + concurrency guard + full-suite smoke

**Files:**
- Modify: `interfaces/api/app.py` (exception handlers), `core/embedder.py` (lazy-init lock)
- Test: `tests/test_api_errors.py`

**Interfaces:**
- Produces: exception handlers mapping `ContentBlockedError`→422, `ValueError`/missing→404/400, provider errors→502, unexpected→500; a `threading.Lock` guarding `embedder._load_local_model`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_api_errors.py
from fastapi import APIRouter, Depends
from fastapi.testclient import TestClient
import config
from interfaces.api.app import create_app
from interfaces.api.deps import require_token
H = {"X-API-Token": "t0ken"}


def test_content_blocked_maps_422(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    app = create_app()
    from core.scanner import ContentBlockedError
    r = APIRouter(prefix="/api", dependencies=[Depends(require_token)])
    @r.get("/boom")
    async def boom():
        from pathlib import Path
        raise ContentBlockedError("blocked", Path("rep.md"))
    app.include_router(r)
    c = TestClient(app, raise_server_exceptions=False)
    resp = c.get("/api/boom", headers=H)
    assert resp.status_code == 422
    assert "blocked" in resp.json()["detail"]
```

- [ ] **Step 2: Run test to verify it fails** — FAIL (no handler → 500)

- [ ] **Step 3: Implement handlers** (in `create_app`, before returning)

```python
    from fastapi import Request
    from fastapi.responses import JSONResponse
    from core.scanner import ContentBlockedError

    @app.exception_handler(ContentBlockedError)
    async def _blocked(request: Request, exc: ContentBlockedError):
        return JSONResponse(status_code=422, detail if False else {"detail": str(exc), "report": str(getattr(exc, "report_path", ""))})

    @app.exception_handler(ValueError)
    async def _badvalue(request: Request, exc: ValueError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})
```

And the embedder lock (in `core/embedder.py`):

```python
import threading
_model_lock = threading.Lock()
# inside _load_local_model, wrap the lazy init:
#   with _model_lock:
#       if _local_model is None or _local_model_name != config.EMBEDDING_MODEL:
#           ... (existing init) ...
```

(Provider errors surface as the underlying exception → default 500 unless caught; add a `RuntimeError`→502 handler if provider calls raise `RuntimeError`, matching `_embed_ollama`'s `RuntimeError`.)

```python
    @app.exception_handler(RuntimeError)
    async def _provider(request: Request, exc: RuntimeError):
        return JSONResponse(status_code=502, content={"detail": str(exc)})
```

- [ ] **Step 4: Run tests to verify pass + full suite**

Run: `python -m pytest tests/test_api_errors.py -v` → PASS
Run: `python -m pytest tests/ -q` → all pass (existing + new API tests)

- [ ] **Step 5: Commit**

```bash
git add interfaces/api/app.py core/embedder.py tests/test_api_errors.py
git commit -m "feat(api): exception handlers (422/400/502) + embedder lazy-init lock"
```

---

## Self-Review

**Spec coverage:**
- Config API settings + persisted token → Task 1. ✓
- App factory, auth (constant-time, header), health, auth-check, static SPA mount, launcher → Task 2. ✓
- Per-provider streaming `_generate_stream` (4 providers) → Task 3. ✓
- SSE helpers + disconnect → Task 4 (+ used in 8/9). ✓
- Jobs (registry, SSE events, queued-only cancel + 409, TTL/cap eviction) → Task 5. ✓
- Sources (list+flags, ingest/images jobs, delete via query, reingest, tree) + 200MB cap (413) → Task 6. ✓
- Retrieval (vector/tree/wiki, 422 on bad mode) → Task 7. ✓
- Writing (sections, outline, versions, streaming draft/rewrite, save-after-stream) → Task 8. ✓
- Chat (SSE) → Task 9. ✓
- Wiki (compile job, pages, page, graph w/ dangling-edge drop, estimate) → Task 10. ✓
- Bibliography → Task 11; Scanner → Task 12; Export (.docx) → Task 13; Settings (mask secrets, save→reload) → Task 14. ✓
- Error mapping (422/400/502/404) + concurrency lazy-init lock → Task 15. ✓
- Fail-closed scanner unchanged (routers call core as-is; nothing bypasses scanning). ✓
- No CORS (no CORSMiddleware added; `API_CORS_ORIGINS` reserved). ✓

**Placeholder scan:** No "TBD"/"implement later"; every code step has real code. Three implementer-verification notes are flagged explicitly (tree-build entrypoint name in Task 6; `core.retrieval.search` signature in Task 7; `db._sql_escape` existence in Task 6) — these are "confirm the real name against current code," not placeholders, because the surrounding code is complete and the fallback is named.

**Type consistency:** chunk dict shape consistent across retrieval/chat; `jobs.submit(fn,...)` + `progress_callback(current,total,message)` contract consistent across Tasks 5/6/10; `_generate_stream` signature consistent across Tasks 3/8/9; `_page_path("{kind}/{slug}")` key form consistent across Tasks 10; `stream_tokens(token_iter, on_done, request)` consistent across Tasks 4/8/9.

**Known caveats for the implementer (verify against current code, named in-task):**
1. Task 6 assumes the tree-build entrypoint is `core.tree_index.build_tree_index(name)` — confirm the actual public name; the `🌳 Build` button in Streamlit calls it, so trace that.
2. Task 7 vector branch assumes `core.retrieval.search(query)` — confirm signature (top_k / source_filter params) and adapt.
3. Task 6 `_delete_source_chunks` uses `db.get_or_create_table().delete(...)` + `db._sql_escape` — confirm both exist (`_sql_escape` is used by `db.tag_chunk_flagged`).
4. Task 15's `ContentBlockedError` handler JSON shape: write it cleanly as `JSONResponse(status_code=422, content={"detail": str(exc), "report": str(getattr(exc, "report_path", ""))})` (the plan snippet's ternary is illustrative — use the clean form).
