# PaperMill SPA — UX Features Batch Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add six usability features to the PaperMill SPA — outline editor, per-paper source scoping, markdown rendering, wiki/settings polish, and quality-of-life (chat history, draft confirm, DOCX section selection, dark/light theme).

**Architecture:** Six small contained backend changes (TDD with pytest) in `core/` + `interfaces/api/`, then frontend Alpine views + one vendored library (`marked.min.js`). Buildless preserved.

**Tech Stack:** FastAPI, LanceDB, Alpine.js (vendored), marked.js (vendored, NEW). Backend `python run_api.py`.

**Spec:** `docs/superpowers/specs/2026-06-21-papermill-spa-ux-features-design.md`

## Global Constraints

- BUILDLESS: no npm/bundler. Plain JS + vendored `<script>`/`<link>` only; new deps in `interfaces/spa/vendor/`.
- **No `EventSource`** anywhere; SSE via `fetch`+`ReadableStream`.
- Windows-only, no WSL. Paths under `C:\Users\xndre\OneDrive\Claude\paper-assistant`. PowerShell for shell/git. Vendor downloads via `Invoke-WebRequest` — never `certutil`.
- Secrets render only as `set`/`unset`; never echo raw secret values.
- **Access refreshed config as `config.X` attribute — never `from config import X`** (binds a stale copy).
- Scoping is **vector-only** this batch (tree/wiki search take a single `str` filter and are left unscoped).
- Backend run command for UI tests: `OLLAMA_URL=http://127.0.0.1:11434 python run_api.py` → `http://127.0.0.1:8000`. Token in `data/settings.json` key `api_token`.
- Testing: pytest for backend; agent-browser for UI (dot-source `C:\Users\xndre\OneDrive\Claude\ai-agent\ab.ps1`; `ab open/snapshot/click/fill/eval`; quote refs `"@e45"`; JS files are browser-cached — after editing a `js/*` file, the test must hard-load: clear cache or kill agent-browser Chrome under `C:\Users\xndre\.agent-browser\` before re-snapshot).
- Git: stage only the task's files (no `git add -A`); no commit footers; `git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" ...` (never chain `Set-Location` with git). `docs/` gitignored.
- pytest runs via `C:\Python\python.exe -m pytest tests/ -q`. Existing 158 tests must stay green.

---

## Task 1: `save_outline` rebuilds the outline cache (F1 backend)

**Files:**
- Modify: `core/paper_structure.py` (`save_outline`, ~line 79-82)
- Test: `tests/test_outline_persist.py` (create)

**Interfaces:**
- Produces: `save_outline(outline)` now refreshes module-level `PAPER_OUTLINE` / `_OUTLINE_INDEX` so `get_section_title` / `get_section_target_words` reflect the new outline without a process restart.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_outline_persist.py
import config
from core import paper_structure as ps


def test_save_outline_rebuilds_index(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    ps.save_outline([("xsec", "X Section", 123)])
    assert ps.get_section_title("xsec") == "X Section"
    assert ps.get_section_target_words("xsec") == 123
```

- [ ] **Step 2: Run test to verify it fails**

Run: `C:\Python\python.exe -m pytest tests/test_outline_persist.py -v`
Expected: FAIL — `get_section_title("xsec")` returns `"xsec"` (stale `_OUTLINE_INDEX` fallback), not `"X Section"`.

- [ ] **Step 3: Implement**

In `core/paper_structure.py`, change `save_outline` to rebuild the index after writing:

```python
def save_outline(outline: list[tuple[str, str, int]]) -> None:
    """Persist the paper outline to settings and refresh the in-process cache."""
    serialized = [{"id": sid, "title": title, "words": words} for sid, title, words in outline]
    save_settings({"paper_outline": serialized})
    _rebuild_index()
```

(`_rebuild_index` is already defined later in the module; calling it here is safe — it reads from disk via `_load_outline`.)

- [ ] **Step 4: Run test to verify it passes**

Run: `C:\Python\python.exe -m pytest tests/test_outline_persist.py -v`
Expected: PASS (1 passed).

- [ ] **Step 5: Commit**

```powershell
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" add core/paper_structure.py tests/test_outline_persist.py
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" commit -m "fix(outline): save_outline rebuilds in-process cache; no restart needed"
```

---

## Task 2: `search()` accepts a list source filter (F2 backend)

**Files:**
- Modify: `core/retrieval.py` (`search`, lines 27-69)
- Test: `tests/test_retrieval_source_filter.py` (create)

**Interfaces:**
- Produces: `search(query, top_k=8, source_filter: str | list[str] | None = None)`; and a pure helper `_source_clause(source_filter) -> str | None` building the SQL restriction. A list yields `source_pdf IN ('a','b')`; a string yields `source_pdf = 'a'`; `None`/empty → `None`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_retrieval_source_filter.py
from core.retrieval import _source_clause


def test_source_clause_none():
    assert _source_clause(None) is None
    assert _source_clause([]) is None
    assert _source_clause("") is None


def test_source_clause_string():
    assert _source_clause("a.pdf") == "source_pdf = 'a.pdf'"


def test_source_clause_list():
    assert _source_clause(["a.pdf", "b.pdf"]) == "source_pdf IN ('a.pdf', 'b.pdf')"


def test_source_clause_escapes_quotes():
    assert _source_clause("O'Brien.pdf") == "source_pdf = 'O''Brien.pdf'"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `C:\Python\python.exe -m pytest tests/test_retrieval_source_filter.py -v`
Expected: FAIL — `ImportError: cannot import name '_source_clause'`.

- [ ] **Step 3: Implement**

In `core/retrieval.py`, add the helper above `search` and rewire the where-clause. Replace the signature and the `has_safety_flag` block:

```python
def _source_clause(source_filter) -> str | None:
    """Build a SQL source restriction from a str, list[str], or None."""
    if not source_filter:
        return None
    if isinstance(source_filter, str):
        return f"source_pdf = '{_sql_escape(source_filter)}'"
    names = [n for n in source_filter if n]
    if not names:
        return None
    joined = ", ".join(f"'{_sql_escape(n)}'" for n in names)
    return f"source_pdf IN ({joined})"


def search(
    query: str,
    top_k: int = 8,
    source_filter: "str | list[str] | None" = None,
) -> list[dict]:
```

Then replace the where-clause block (was lines 60-69) with:

```python
    src_clause = _source_clause(source_filter)
    if has_safety_flag:
        safety_filter = "safety_flag = '' OR safety_flag IS NULL"
        if src_clause:
            results = results.where(f"({src_clause}) AND ({safety_filter})")
        else:
            results = results.where(safety_filter)
    elif src_clause:
        results = results.where(src_clause)
```

Update the `source_filter` docstring line to: `source_filter: Optional PDF filename, or list of filenames, to restrict search to.`

- [ ] **Step 4: Run test to verify it passes**

Run: `C:\Python\python.exe -m pytest tests/test_retrieval_source_filter.py -v`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```powershell
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" add core/retrieval.py tests/test_retrieval_source_filter.py
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" commit -m "feat(retrieval): search source_filter accepts a list (source_pdf IN ...)"
```

---

## Task 3: `config.PAPER_SOURCES` + paper-sources endpoints (F2 backend)

**Files:**
- Modify: `config.py` (module-init block ~line 114; `_reload_settings` ~line 52-87)
- Modify: `interfaces/api/routers/sources.py`
- Test: `tests/test_api_paper_sources.py` (create)

**Interfaces:**
- Produces: `config.PAPER_SOURCES: list[str]` (default `[]`), refreshed by `_reload_settings()`. Endpoints `GET /api/paper-sources` → `{"sources": [...]}` and `PUT /api/paper-sources` body `{"sources":[...]}` → validates against `db.list_sources()`, persists, returns `{"sources":[...]}`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_api_paper_sources.py
from fastapi.testclient import TestClient
import config
from interfaces.api.app import create_app
from core import db

H = {"X-API-Token": "t0ken"}


def _client(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(db, "list_sources", lambda: ["a.pdf", "b.pdf"])
    return TestClient(create_app())


def test_put_filters_unknown_and_persists(monkeypatch, tmp_path):
    c = _client(monkeypatch, tmp_path)
    r = c.put("/api/paper-sources", json={"sources": ["a.pdf", "ghost.pdf"]}, headers=H)
    assert r.status_code == 200
    assert r.json()["sources"] == ["a.pdf"]            # ghost dropped
    assert config.PAPER_SOURCES == ["a.pdf"]            # global refreshed
    assert c.get("/api/paper-sources", headers=H).json()["sources"] == ["a.pdf"]


def test_get_requires_token(monkeypatch, tmp_path):
    c = _client(monkeypatch, tmp_path)
    assert c.get("/api/paper-sources").status_code == 401
```

- [ ] **Step 2: Run test to verify it fails**

Run: `C:\Python\python.exe -m pytest tests/test_api_paper_sources.py -v`
Expected: FAIL — 404 (routes absent) / `AttributeError: PAPER_SOURCES`.

- [ ] **Step 3: Implement**

In `config.py` module-init block (near `EMBEDDING_PROVIDER = ...`, ~line 114) add:

```python
PAPER_SOURCES = _user_settings.get("paper_sources", [])
```

In `_reload_settings()` add `PAPER_SOURCES` to the `global` line and re-read it:

```python
    global _user_settings, PAPER_TITLE, DOCX_FONT, DOCX_FONT_SIZE_PT, PAPER_SOURCES
    ...
    PAPER_SOURCES = _user_settings.get("paper_sources", [])
```

(Add the assignment alongside the other re-reads inside `_reload_settings`.)

In `interfaces/api/routers/sources.py`, add a Pydantic model and two routes (the router already exists with `prefix="/api/sources"` — but paper-sources is a sibling path, so add a SEPARATE router OR add to the existing app; simplest: add routes on a new router with `prefix="/api/paper-sources"` and include it). Add at the end of the file:

```python
from pydantic import BaseModel

class PaperSourcesIn(BaseModel):
    sources: list[str]

ps_router = APIRouter(prefix="/api/paper-sources", dependencies=[Depends(require_token)])


@ps_router.get("")
async def get_paper_sources():
    return {"sources": config.PAPER_SOURCES}


@ps_router.put("")
async def put_paper_sources(body: PaperSourcesIn):
    known = set(await run_in_threadpool(db.list_sources))
    cleaned = [s for s in body.sources if s in known]
    config.save_settings({"paper_sources": cleaned})
    return {"sources": config.PAPER_SOURCES}
```

Add the imports at the top of `sources.py` if missing: `from fastapi.concurrency import run_in_threadpool`. Then register `ps_router` in `interfaces/api/app.py` `_include_routers`:

```python
    from interfaces.api.routers.sources import ps_router as paper_sources_router
    app.include_router(paper_sources_router)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `C:\Python\python.exe -m pytest tests/test_api_paper_sources.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```powershell
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" add config.py interfaces/api/routers/sources.py interfaces/api/app.py tests/test_api_paper_sources.py
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" commit -m "feat(api): paper-sources subset (config global + GET/PUT endpoints)"
```

---

## Task 4: `PUT /api/outline` endpoint (F1 backend)

**Files:**
- Modify: `interfaces/api/routers/writing.py`
- Test: `tests/test_api_outline.py` (create)

**Interfaces:**
- Consumes: `paper_structure.save_outline`, `paper_structure._validate_section_id`.
- Produces: `PUT /api/outline` body `{"outline":[{"id","title","words"}]}` → slugifies blank ids, rejects duplicates (400), persists, returns `[{"id","title","words"}]` (same shape as `GET /api/outline`). Helper `_slugify(title) -> str`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_api_outline.py
from fastapi.testclient import TestClient
import config
from interfaces.api.app import create_app

H = {"X-API-Token": "t0ken"}


def _client(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    return TestClient(create_app())


def test_put_outline_slugifies_blank_id(monkeypatch, tmp_path):
    c = _client(monkeypatch, tmp_path)
    r = c.put("/api/outline", json={"outline": [{"id": "", "title": "My Intro!", "words": 300}]}, headers=H)
    assert r.status_code == 200
    assert r.json() == [{"id": "my-intro", "title": "My Intro!", "words": 300}]
    assert c.get("/api/outline", headers=H).json()[0]["id"] == "my-intro"


def test_put_outline_rejects_duplicate_ids(monkeypatch, tmp_path):
    c = _client(monkeypatch, tmp_path)
    body = {"outline": [{"id": "a", "title": "A", "words": 100}, {"id": "a", "title": "B", "words": 100}]}
    assert c.put("/api/outline", json=body, headers=H).status_code == 400
```

- [ ] **Step 2: Run test to verify it fails**

Run: `C:\Python\python.exe -m pytest tests/test_api_outline.py -v`
Expected: FAIL — 405/404 (no PUT handler).

- [ ] **Step 3: Implement**

In `interfaces/api/routers/writing.py`, add near the top (after imports):

```python
import re as _re
from pydantic import BaseModel

class OutlineRow(BaseModel):
    id: str = ""
    title: str
    words: int = 1000

class OutlineIn(BaseModel):
    outline: list[OutlineRow]

def _slugify(title: str) -> str:
    s = _re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return s or "section"
```

Add the route (after the existing `GET /outline`):

```python
@router.put("/outline")
async def put_outline(body: OutlineIn):
    from core.paper_structure import save_outline, _validate_section_id
    rows, seen = [], set()
    for i, row in enumerate(body.outline):
        sid = row.id.strip() or _slugify(row.title)
        try:
            sid = _validate_section_id(sid)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        if sid in seen:
            raise HTTPException(status_code=400, detail=f"Duplicate section id: {sid}")
        seen.add(sid)
        rows.append((sid, row.title, int(row.words)))
    await run_in_threadpool(save_outline, rows)
    return [{"id": s, "title": t, "words": w} for s, t, w in rows]
```

(`HTTPException` and `run_in_threadpool` are already imported in this router.)

- [ ] **Step 4: Run test to verify it passes**

Run: `C:\Python\python.exe -m pytest tests/test_api_outline.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```powershell
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" add interfaces/api/routers/writing.py tests/test_api_outline.py
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" commit -m "feat(api): PUT /api/outline (slugify blank ids, reject duplicates)"
```

---

## Task 5: Scope draft/chat/inspect retrieval to paper sources (F2 backend)

**Files:**
- Modify: `interfaces/api/routers/writing.py` (`_retrieve_for`)
- Modify: `interfaces/api/routers/chat.py` (`_retrieve`)
- Modify: `interfaces/api/routers/retrieval.py` (vector branch)
- Test: `tests/test_retrieval_scoping.py` (create)

**Interfaces:**
- Consumes: `config.PAPER_SOURCES`, `core.retrieval.search`.
- Produces: drafting + vector-mode chat/inspect pass `config.PAPER_SOURCES or None` as `source_filter`; tree/wiki modes unchanged.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_retrieval_scoping.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `C:\Python\python.exe -m pytest tests/test_retrieval_scoping.py -v`
Expected: FAIL — `source_filter` not passed (current code calls `search(query)` / `search(query)` with no filter).

- [ ] **Step 3: Implement**

`interfaces/api/routers/writing.py` — replace `_retrieve_for`:

```python
def _retrieve_for(section_or_query: str):
    from core.retrieval import search
    import config
    return search(section_or_query, source_filter=config.PAPER_SOURCES or None)
```

`interfaces/api/routers/chat.py` — replace `_retrieve`:

```python
def _retrieve(query: str, mode: str):
    if mode == "tree":
        from core.tree_retrieval import tree_search; return tree_search(query)
    if mode == "wiki":
        from core.wiki_retrieval import wiki_search; return wiki_search(query)
    from core.retrieval import search
    import config
    return search(query, source_filter=config.PAPER_SOURCES or None)
```

`interfaces/api/routers/retrieval.py` — the vector branch (last `return`) becomes:

```python
    from core.retrieval import search
    return await run_in_threadpool(lambda: search(body.query, source_filter=(body.source_filter or config.PAPER_SOURCES or None)))
```

Add `import config` at the top of `retrieval.py` if absent. (An explicit `source_filter` in the request still wins; otherwise the paper scope applies.)

- [ ] **Step 4: Run test to verify it passes**

Run: `C:\Python\python.exe -m pytest tests/test_retrieval_scoping.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```powershell
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" add interfaces/api/routers/writing.py interfaces/api/routers/chat.py interfaces/api/routers/retrieval.py tests/test_retrieval_scoping.py
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" commit -m "feat(api): scope draft + vector chat/inspect retrieval to paper sources"
```

---

## Task 6: Export section subset (F6 backend)

**Files:**
- Modify: `core/docexport.py` (`export_full_paper`, line 173)
- Modify: `interfaces/api/routers/export.py`
- Test: `tests/test_export_subset.py` (create)

**Interfaces:**
- Produces: `export_full_paper(output_path, section_ids: list[str] | None = None)` — only those outline sections (outline order) when given; `None` = all. `POST /api/export/docx` accepts optional body `{"section_ids":[...]}`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_export_subset.py
import config
from pathlib import Path
from docx import Document
from core import docexport
from core import paper_structure as ps


def test_export_subset_includes_only_selected(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(config, "SECTIONS_DIR", tmp_path / "sections")
    (tmp_path / "sections").mkdir()
    monkeypatch.setattr(ps, "SECTIONS_DIR", tmp_path / "sections")
    ps.save_outline([("intro", "Introduction", 100), ("methods", "Methods", 100)])
    ps.save_section("intro", "Introduction", "Intro body text.", "draft")
    ps.save_section("methods", "Methods", "Methods body text.", "draft")
    out = tmp_path / "p.docx"
    docexport.export_full_paper(out, section_ids=["intro"])
    text = "\n".join(p.text for p in Document(str(out)).paragraphs)
    assert "Introduction" in text and "Intro body text." in text
    assert "Methods body text." not in text
```

- [ ] **Step 2: Run test to verify it fails**

Run: `C:\Python\python.exe -m pytest tests/test_export_subset.py -v`
Expected: FAIL — `TypeError: export_full_paper() got an unexpected keyword argument 'section_ids'`.

- [ ] **Step 3: Implement**

In `core/docexport.py`, change the signature and the loop:

```python
def export_full_paper(output_path: Path, section_ids: "list[str] | None" = None) -> Path:
    """Assemble drafted sections into a single .docx (all, or a subset)."""
```

In the loop, skip sections not in the subset:

```python
    selected = set(section_ids) if section_ids else None
    for section_id, title, _ in _load_outline():
        if selected is not None and section_id not in selected:
            continue
        section = load_section(section_id)
        if not section:
            continue
```

In `interfaces/api/routers/export.py`, accept an optional body:

```python
from pydantic import BaseModel

class ExportIn(BaseModel):
    section_ids: list[str] | None = None

@router.post("/docx")
async def export_docx(body: ExportIn | None = None):
    from core.docexport import export_full_paper
    out = Path(tempfile.gettempdir()) / "papermill_export.docx"
    section_ids = body.section_ids if body else None
    await run_in_threadpool(export_full_paper, out, section_ids)
    return FileResponse(str(out), media_type=_DOCX_MIME, filename="paper.docx")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `C:\Python\python.exe -m pytest tests/test_export_subset.py -v`
Expected: PASS (1 passed).

- [ ] **Step 5: Commit**

```powershell
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" add core/docexport.py interfaces/api/routers/export.py tests/test_export_subset.py
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" commit -m "feat(export): optional section subset for DOCX export"
```

---

## Task 7: App-shell foundations — marked.js, renderMd(), theme toggle (F3/F6 frontend)

**Files:**
- Create (download): `interfaces/spa/vendor/marked.min.js`
- Modify: `interfaces/spa/index.html` (VIEW SCRIPTS block; sidebar footer; theme apply-on-load)
- Modify: `interfaces/spa/js/app.js`

**Interfaces:**
- Produces: `window.renderMd(text)` → sanitized-enough markdown HTML + `[Ref N]` → `<a href="#ref-N" class="cite">[Ref N]</a>`. `$store.app.toggleTheme()` + persisted `papermill_theme`; `body.dark-mode` applied on load.

- [ ] **Step 1: Vendor marked.js**

```powershell
Invoke-WebRequest -Uri "https://cdn.jsdelivr.net/npm/marked@14.1.4/marked.min.js" -OutFile "C:\Users\xndre\OneDrive\Claude\paper-assistant\interfaces\spa\vendor\marked.min.js"
```
Verify: `(Get-Item ...\vendor\marked.min.js).Length -gt 20000` → True.

- [ ] **Step 2: Add `renderMd` + theme to `js/app.js`**

At the end of `app.js` (outside `alpine:init`), add:

```javascript
window.renderMd = function(text) {
  if (!text) return '';
  let html = window.marked ? marked.parse(text, {breaks:true}) : text;
  return html.replace(/\[Ref (\d+)\]/g, '<a href="#ref-$1" class="cite">[Ref $1]</a>');
};
```

Inside the `Alpine.store('app', {...})` object, add a theme field + toggle:

```javascript
    theme: localStorage.getItem('papermill_theme') || 'light',
    toggleTheme() {
      this.theme = this.theme === 'dark' ? 'light' : 'dark';
      localStorage.setItem('papermill_theme', this.theme);
      document.body.classList.toggle('dark-mode', this.theme === 'dark');
    },
```

In the `apply()` function (runs on init + hashchange), ensure the class matches the stored theme — add at the top of `apply`:

```javascript
    document.body.classList.toggle('dark-mode', (Alpine.store('app').theme === 'dark'));
```

- [ ] **Step 3: Wire script tag + theme button in `index.html`**

Add to the VIEW SCRIPTS block (before `js/app.js`): `<script src="vendor/marked.min.js"></script>`

In the `.sidebar-footer` (currently `<div class="sidebar-footer"><span class="copyright">PaperMill</span></div>`), add a toggle button:

```html
<div class="sidebar-footer">
  <button class="btn btn-sm btn-secondary" @click="$store.app.toggleTheme()" x-text="$store.app.theme==='dark' ? '☀ Light' : '☾ Dark'"></button>
  <span class="copyright">PaperMill</span>
</div>
```

- [ ] **Step 4: Verify (agent-browser)**

```powershell
. C:\Users\xndre\OneDrive\Claude\ai-agent\ab.ps1
# bust JS cache: kill agent-browser chrome so it cold-loads
Get-Process chrome -ErrorAction SilentlyContinue | Where-Object { $_.Path -like '*\.agent-browser\*' } | Stop-Process -Force
$tok = (Get-Content C:\Users\xndre\OneDrive\Claude\paper-assistant\data\settings.json | ConvertFrom-Json).api_token
ab open "http://127.0.0.1:8000/" | Out-Null
ab eval "localStorage.setItem('papermill_token','$tok')" | Out-Null
ab eval "location.reload()" | Out-Null
Start-Sleep -Seconds 3
ab eval "typeof window.renderMd + ' | ' + renderMd('# Hi **bold** [Ref 2]')"
```
Expected: `function | <h1>Hi <strong>bold</strong> <a href="#ref-2" class="cite">[Ref 2]</a></h1>` (or similar). Then toggle theme:
```powershell
ab snapshot   # find the Dark/Light button ref, then:
ab click "<theme button ref>"
ab eval "document.body.classList.contains('dark-mode') + ' theme=' + Alpine.store('app').theme"
```
Expected: `true theme=dark`; reload and confirm it persists (`document.body.classList.contains('dark-mode')` stays true).

- [ ] **Step 5: Commit**

```powershell
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" add interfaces/spa/vendor/marked.min.js interfaces/spa/js/app.js interfaces/spa/index.html
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" commit -m "spa: vendor marked.js + renderMd helper + dark/light theme toggle"
```

---

## Task 8: Markdown rendering in chat, wiki, writing preview (F3 frontend)

**Files:**
- Modify: `interfaces/spa/index.html` (chat messages, wiki page panel, writing editor)
- Modify: `interfaces/spa/js/views/writing.js` (preview toggle state)

**Interfaces:**
- Consumes: `window.renderMd` (Task 7).
- Produces: chat answers + wiki page + writing preview render markdown; writing gains `preview` toggle.

- [ ] **Step 1: Chat — render assistant messages as markdown**

In `index.html` chat messages-log, change the assistant branch to `x-html`. Replace:

```html
<div :class="m.role==='user'?'chat-rail-label':'chat-pending'" style="white-space:pre-wrap"><span x-text="m.text || (streaming && i===messages.length-1 ? '…' : '')"></span></div>
```
with:
```html
<div :class="m.role==='user'?'chat-rail-label':'chat-pending'">
  <span x-show="m.role==='user'" style="white-space:pre-wrap" x-text="m.text"></span>
  <div x-show="m.role==='assistant'" x-html="renderMd(m.text) || (streaming && i===messages.length-1 ? '…' : '')"></div>
</div>
```

- [ ] **Step 2: Wiki — render page markdown**

In `index.html` wiki page panel, replace:
```html
<div class="card-body"><pre class="docs-pre" x-text="pageMarkdown || 'Click a node to view its page.'"></pre></div>
```
with:
```html
<div class="card-body"><div class="docs-pre" x-html="renderMd(pageMarkdown) || 'Click a node to view its page.'"></div></div>
```

- [ ] **Step 3: Writing — preview toggle**

In `js/views/writing.js`, add `preview: false,` to the state object (next to `instructions`). Add a toggle method after `targetWords()`:

```javascript
    togglePreview() { this.preview = !this.preview; },
```

In `index.html` writing editor card, add a Preview button in `header-actions` (before Save):

```html
<button class="btn btn-secondary" @click="togglePreview()" x-text="preview ? 'Edit' : 'Preview'"></button>
```

And make the card-body switch between textarea and rendered preview:

```html
<div class="card-body">
  <textarea x-show="!preview" class="content-body" x-model="text" rows="24" style="width:100%"></textarea>
  <div x-show="preview" class="content-body docs-pre" x-html="renderMd(text)"></div>
</div>
```

- [ ] **Step 4: Verify (agent-browser)**

```powershell
. C:\Users\xndre\OneDrive\Claude\ai-agent\ab.ps1
Get-Process chrome -ErrorAction SilentlyContinue | Where-Object { $_.Path -like '*\.agent-browser\*' } | Stop-Process -Force
$tok = (Get-Content C:\Users\xndre\OneDrive\Claude\paper-assistant\data\settings.json | ConvertFrom-Json).api_token
ab open "http://127.0.0.1:8000/#/write" | Out-Null
ab eval "localStorage.setItem('papermill_token','$tok')" | Out-Null
ab eval "location.reload()" | Out-Null
Start-Sleep -Seconds 3
ab snapshot   # select a drafted section, click Preview
```
Expected: after selecting a section and clicking Preview, the panel shows rendered headings (not raw `###`). Check wiki: open `#/wiki`, click a node → page renders as formatted HTML. Check chat: ask a question → answer renders with headings/bold, `[Ref n]` appears as a link.

- [ ] **Step 5: Commit**

```powershell
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" add interfaces/spa/index.html interfaces/spa/js/views/writing.js
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" commit -m "spa: render markdown in chat, wiki page, and writing preview"
```

---

## Task 9: Outline editor UI (F1 frontend)

**Files:**
- Modify: `interfaces/spa/js/views/writing.js`
- Modify: `interfaces/spa/index.html` (Sections card)

**Interfaces:**
- Consumes: `GET /api/outline`, `PUT /api/outline` (Task 4).
- Produces: outline edit mode in `writingView` (`editingOutline`, `draftOutline`, `loadOutline()`, `addRow()`, `removeRow(i)`, `moveRow(i,delta)`, `saveOutline()`).

- [ ] **Step 1: Add editor state/methods to `js/views/writing.js`**

Add to the state object: `editingOutline: false, draftOutline: [],`. Add methods:

```javascript
    async loadOutline() {
      try { this.draftOutline = (await API.req('GET','/api/outline')).map(o => ({...o})); this.editingOutline = true; }
      catch(e){ this.$store.app.notify('error', e.message); }
    },
    addRow() { this.draftOutline.push({id:'', title:'New section', words:500}); },
    removeRow(i) { this.draftOutline.splice(i, 1); },
    moveRow(i, d) { const j=i+d; if (j<0||j>=this.draftOutline.length) return; const a=this.draftOutline; [a[i],a[j]]=[a[j],a[i]]; },
    async saveOutline() {
      try {
        await API.req('PUT','/api/outline', {outline: this.draftOutline});
        this.editingOutline = false; this.$store.app.notify('success','Outline saved'); this.load();
      } catch(e){ this.$store.app.notify('error', e.message); }
    },
```

- [ ] **Step 2: Add the editor UI to `index.html`**

In the Sections card header, add an Edit button:
```html
<div class="card-header"><div class="card-title">Sections</div>
  <button class="btn btn-sm" @click="editingOutline ? editingOutline=false : loadOutline()" x-text="editingOutline ? 'Close' : 'Edit outline'"></button>
</div>
```

In the Sections card-body, show the editor when `editingOutline`, else the existing section buttons:
```html
<div class="card-body">
  <template x-if="!editingOutline">
    <div>
      <template x-for="s in sections" :key="s.id">
        <button class="chat-topic-btn" :class="{active: current===s.id}" @click="select(s.id)">
          <span x-text="s.title"></span>
          <span class="badge" :class="s.status==='empty'?'badge-warning':'badge-success'" x-text="s.status"></span>
        </button>
      </template>
    </div>
  </template>
  <template x-if="editingOutline">
    <div>
      <template x-for="(row,i) in draftOutline" :key="i">
        <div class="auth-input-row">
          <input x-model="row.title" placeholder="Section title" />
          <input type="number" x-model.number="row.words" style="width:6rem" />
          <button class="btn btn-sm" @click="moveRow(i,-1)">↑</button>
          <button class="btn btn-sm" @click="moveRow(i,1)">↓</button>
          <button class="btn btn-sm btn-remove-staged" @click="removeRow(i)">✕</button>
        </div>
      </template>
      <button class="btn btn-secondary btn-sm" @click="addRow()">+ Add section</button>
      <button class="btn btn-primary btn-sm" @click="saveOutline()">Save outline</button>
    </div>
  </template>
</div>
```

- [ ] **Step 3: Verify (agent-browser)**

```powershell
. C:\Users\xndre\OneDrive\Claude\ai-agent\ab.ps1
Get-Process chrome -ErrorAction SilentlyContinue | Where-Object { $_.Path -like '*\.agent-browser\*' } | Stop-Process -Force
$tok = (Get-Content C:\Users\xndre\OneDrive\Claude\paper-assistant\data\settings.json | ConvertFrom-Json).api_token
ab open "http://127.0.0.1:8000/#/write" | Out-Null
ab eval "localStorage.setItem('papermill_token','$tok')" | Out-Null
ab eval "location.reload()" | Out-Null
Start-Sleep -Seconds 3
ab snapshot   # click "Edit outline", add a row, set title, Save outline
```
Expected: editor lists current sections as editable rows; after Add + Save, `GET /api/outline` includes the new section and the Sections list shows it. Verify:
```powershell
ab eval "(async()=>{const o=await API.req('GET','/api/outline');return o.map(x=>x.id).join(',');})()"
```

- [ ] **Step 4: Commit**

```powershell
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" add interfaces/spa/js/views/writing.js interfaces/spa/index.html
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" commit -m "spa: outline editor (add/rename/reorder/remove/save) in Writing view"
```

---

## Task 10: Source scoping UI (F2 frontend)

**Files:**
- Modify: `interfaces/spa/js/views/sources.js`
- Modify: `interfaces/spa/js/views/chat.js`
- Modify: `interfaces/spa/index.html` (Sources table, Chat header)

**Interfaces:**
- Consumes: `GET/PUT /api/paper-sources` (Task 3).
- Produces: `sourcesView` gains `paperSources`, `inPaper(name)`, `togglePaper(name)`, `useAllSources()`; `chatView` gains `scopeCount`.

- [ ] **Step 1: Sources view — membership state**

In `js/views/sources.js` add `paperSources: [],` to state. In `load()`, after fetching sources, also load paper-sources:

```javascript
    async load() {
      try {
        this.sources = await API.req('GET','/api/sources');
        this.paperSources = (await API.req('GET','/api/paper-sources')).sources;
      } catch(e){ this.$store.app.notify('error', e.message); }
    },
    inPaper(name) { return this.paperSources.includes(name); },
    async togglePaper(name) {
      const next = this.inPaper(name) ? this.paperSources.filter(n=>n!==name) : [...this.paperSources, name];
      try { this.paperSources = (await API.req('PUT','/api/paper-sources', {sources: next})).sources; }
      catch(e){ this.$store.app.notify('error', e.message); }
    },
    async useAllSources() {
      try { this.paperSources = (await API.req('PUT','/api/paper-sources', {sources: []})).sources; }
      catch(e){ this.$store.app.notify('error', e.message); }
    },
```

- [ ] **Step 2: Sources table — add a "Paper" checkbox column**

In `index.html` sources table header add a column: `<th>Paper</th>` (before Name or after Tree index). In the row, add a cell:
```html
<td><input type="checkbox" :checked="inPaper(s.name)" @change="togglePaper(s.name)" /></td>
```
In the header-actions add: `<button class="btn btn-secondary" @click="useAllSources()">Use all</button>` and a hint `<span x-show="paperSources.length" x-text="'scoped: '+paperSources.length+'/'+sources.length"></span>`.

- [ ] **Step 3: Chat — show scope hint**

In `js/views/chat.js` add `scopeCount: 0,` to state and an `init()`:
```javascript
    async init() { try { this.scopeCount = (await API.req('GET','/api/paper-sources')).sources.length; } catch(_){} },
```
In `index.html` chat main-header `<p>`, append a scope hint span:
```html
<span x-show="scopeCount" x-text="' · scoped to '+scopeCount+' sources'"></span>
```

- [ ] **Step 4: Verify (agent-browser)**

```powershell
. C:\Users\xndre\OneDrive\Claude\ai-agent\ab.ps1
Get-Process chrome -ErrorAction SilentlyContinue | Where-Object { $_.Path -like '*\.agent-browser\*' } | Stop-Process -Force
$tok = (Get-Content C:\Users\xndre\OneDrive\Claude\paper-assistant\data\settings.json | ConvertFrom-Json).api_token
ab open "http://127.0.0.1:8000/#/sources" | Out-Null
ab eval "localStorage.setItem('papermill_token','$tok')" | Out-Null
ab eval "location.reload()" | Out-Null
Start-Sleep -Seconds 3
ab snapshot   # tick the two CAP PDFs only
ab eval "(async()=>{return (await API.req('GET','/api/paper-sources')).sources.join(',');})()"
```
Expected: the PUT persisted the ticked sources; `/api/paper-sources` returns them. Then a vector chat question only retrieves from ticked docs (Inspect shows only those source_pdf names).

- [ ] **Step 5: Commit**

```powershell
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" add interfaces/spa/js/views/sources.js interfaces/spa/js/views/chat.js interfaces/spa/index.html
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" commit -m "spa: per-paper source scoping UI (Sources checkboxes + Chat scope hint)"
```

---

## Task 11: Wiki polish (F4 frontend)

**Files:**
- Modify: `interfaces/spa/js/views/wiki.js`
- Modify: `interfaces/spa/index.html` (wiki header)

**Interfaces:**
- Consumes: existing wiki endpoints.
- Produces: Compile disabled while a job runs; estimate auto-loads; node/edge counts shown.

- [ ] **Step 1: Auto-estimate + counts in `js/views/wiki.js`**

Add `counts: {nodes:0, edges:0},` to state. In `load()`, after building the graph, set counts and call estimate:
```javascript
    async load() {
      try {
        this.pages = await API.req('GET','/api/wiki/pages');
        const g = await API.req('GET','/api/wiki/graph');
        this.counts = {nodes: g.nodes.length, edges: g.edges.length};
        this.$nextTick(() => this.mountGraph(g));
        this.getEstimate();
      } catch(e){ this.$store.app.notify('error', e.message); }
    },
```

- [ ] **Step 2: Header in `index.html`**

In the wiki header-actions, disable Compile during a job and show counts:
```html
<span x-text="counts.nodes+' nodes · '+counts.edges+' edges'"></span>
<button class="btn btn-secondary" @click="getEstimate()">Estimate</button>
<span x-show="estimate!==null" x-text="'~'+estimate+' calls'"></span>
<button class="btn btn-primary" @click="compile()" :disabled="progress!==null">Compile / Refresh</button>
```

- [ ] **Step 3: Verify (agent-browser)**

```powershell
. C:\Users\xndre\OneDrive\Claude\ai-agent\ab.ps1
Get-Process chrome -ErrorAction SilentlyContinue | Where-Object { $_.Path -like '*\.agent-browser\*' } | Stop-Process -Force
$tok = (Get-Content C:\Users\xndre\OneDrive\Claude\paper-assistant\data\settings.json | ConvertFrom-Json).api_token
ab open "http://127.0.0.1:8000/#/wiki" | Out-Null
ab eval "localStorage.setItem('papermill_token','$tok')" | Out-Null
ab eval "location.reload()" | Out-Null
Start-Sleep -Seconds 3
ab snapshot
```
Expected: header shows "N nodes · M edges" and the estimate without clicking; Compile button present. (Do not actually compile.)

- [ ] **Step 4: Commit**

```powershell
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" add interfaces/spa/js/views/wiki.js interfaces/spa/index.html
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" commit -m "spa: wiki polish — auto-estimate, node/edge counts, disable Compile during job"
```

---

## Task 12: Settings UX — dropdowns, grouping, labels (F5 frontend)

**Files:**
- Modify: `interfaces/spa/js/views/settings.js`
- Modify: `interfaces/spa/index.html` (settings section)

**Interfaces:**
- Consumes: `GET/PUT /api/settings`.
- Produces: `settingsView` gains `providers`, `isProvider(key)`, `label(key)`, `group(key)`, `groups`; grouped rendering with provider dropdowns.

- [ ] **Step 1: Add metadata helpers to `js/views/settings.js`**

Add to state and methods:
```javascript
    providers: ['ollama','claude','openai','openrouter','lmstudio'],
    isProvider(k) { return k==='llm_provider' || k==='embedding_provider'; },
    label(k) { return k.replace(/_/g,' ').replace(/\b\w/g, c=>c.toUpperCase()); },
    group(k) {
      if (this.isProvider(k) || k.endsWith('_model')) return 'Providers & models';
      if (this.secretKeys.includes(k)) return 'API keys';
      if (k.startsWith('docx_') || k.startsWith('api_')) return 'Export & server';
      return 'Other';
    },
    groupKeys(g) { return Object.keys(this.settings).filter(k => this.group(k)===g); },
    groups: ['Providers & models','API keys','Export & server','Other'],
```

- [ ] **Step 2: Group + dropdown rendering in `index.html`**

Replace the settings card-body `<template x-for="key in Object.keys(settings)">` block with grouped rendering:
```html
<template x-for="g in groups" :key="g">
  <div x-show="groupKeys(g).length">
    <div class="card-title" x-text="g"></div>
    <template x-for="key in groupKeys(g)" :key="key">
      <div class="coefficient-row">
        <label class="coefficient-label" x-text="label(key)"></label>
        <template x-if="isProvider(key)">
          <select x-model="settings[key]"><template x-for="p in providers" :key="p"><option :value="p" x-text="p"></option></template></select>
        </template>
        <template x-if="!isProvider(key) && isSecret(key)">
          <input type="password" :placeholder="settings[key]==='set'?'•••• (set)':'unset'" x-model="secretEdits[key]" />
        </template>
        <template x-if="!isProvider(key) && !isSecret(key)">
          <input x-model="settings[key]" />
        </template>
      </div>
    </template>
  </div>
</template>
```

- [ ] **Step 3: Verify (agent-browser)**

```powershell
. C:\Users\xndre\OneDrive\Claude\ai-agent\ab.ps1
Get-Process chrome -ErrorAction SilentlyContinue | Where-Object { $_.Path -like '*\.agent-browser\*' } | Stop-Process -Force
$tok = (Get-Content C:\Users\xndre\OneDrive\Claude\paper-assistant\data\settings.json | ConvertFrom-Json).api_token
ab open "http://127.0.0.1:8000/#/settings" | Out-Null
ab eval "localStorage.setItem('papermill_token','$tok')" | Out-Null
ab eval "location.reload()" | Out-Null
Start-Sleep -Seconds 3
ab snapshot
```
Expected: grouped headings (Providers & models / API keys / Export & server / Other); `llm_provider` + `embedding_provider` are dropdowns; secret keys remain password fields showing set/unset; no raw secret values.

- [ ] **Step 4: Commit**

```powershell
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" add interfaces/spa/js/views/settings.js interfaces/spa/index.html
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" commit -m "spa: settings UX — provider dropdowns, grouped & labeled fields"
```

---

## Task 13: QoL — chat history, draft confirm, export section selection (F6 frontend)

**Files:**
- Modify: `interfaces/spa/js/views/chat.js`
- Modify: `interfaces/spa/js/views/writing.js`
- Modify: `interfaces/spa/js/views/export.js`
- Modify: `interfaces/spa/index.html` (chat clear button, export section list)

**Interfaces:**
- Consumes: `GET /api/outline`, `POST /api/export/docx {section_ids}` (Task 6).
- Produces: chat history persisted + `clearChat()`; draft/rewrite confirm-on-overwrite; export `pickSections` with per-section checkboxes.

- [ ] **Step 1: Chat history persistence + clear (`js/views/chat.js`)**

Extend `init()` to restore + persist on change, and add `clearChat()`:
```javascript
    async init() {
      try { this.messages = JSON.parse(localStorage.getItem('papermill_chat') || '[]'); } catch(_){}
      this.$watch('messages', () => localStorage.setItem('papermill_chat', JSON.stringify(this.messages)));
      try { this.scopeCount = (await API.req('GET','/api/paper-sources')).sources.length; } catch(_){}
    },
    clearChat() { this.messages = []; localStorage.removeItem('papermill_chat'); },
```
(If Task 10 already added `init()` with scopeCount, merge — restore-history lines go first.)

Add a Clear button in `index.html` chat-input-bar: `<button class="btn btn-sm" @click="clearChat()">Clear</button>`.

- [ ] **Step 2: Draft-overwrite confirm (`js/views/writing.js`)**

In `_stream(path)`, before wiping text, guard:
```javascript
    _stream(path) {
      if (!this.current) { this.$store.app.notify('error','Select a section first'); return; }
      if (this.text.trim() && !confirm('Replace the current draft of this section?')) return;
      this.streaming = true; this.text = ''; this._abort = new AbortController();
      ...
```

- [ ] **Step 3: Export section selection (`js/views/export.js` + `index.html`)**

In `export.js` add state + load:
```javascript
    outline: [], picked: {},
```
Extend `load()`:
```javascript
    async load() {
      try {
        this.versions = await API.req('GET','/api/versions');
        this.outline = await API.req('GET','/api/outline');
        this.picked = {}; this.outline.forEach(o => this.picked[o.id] = true);
      } catch(e){ this.$store.app.notify('error', e.message); }
    },
```
Change `downloadDocx()` to send the subset (omit body when all selected):
```javascript
    async downloadDocx() {
      try {
        const ids = this.outline.filter(o => this.picked[o.id]).map(o => o.id);
        const all = ids.length === this.outline.length;
        const res = await fetch('/api/export/docx', {method:'POST', headers:{'X-API-Token': this.$store.app.token, 'Content-Type':'application/json'}, body: all ? null : JSON.stringify({section_ids: ids})});
        if (res.status === 401) { this.$store.app.setToken(''); throw new Error('Unauthorized'); }
        if (!res.ok) { let d; try { d=(await res.json()).detail; } catch(_){} throw new Error(d || ('Export failed ('+res.status+')')); }
        const blob = await res.blob(); const url = URL.createObjectURL(blob);
        const a = document.createElement('a'); a.href=url; a.download='paper.docx'; a.click(); URL.revokeObjectURL(url);
      } catch(e){ this.$store.app.notify('error', e.message); }
    },
```
In `index.html` export section, add a section picker before the Download button:
```html
<div class="card"><div class="card-header"><div class="card-title">Sections to export</div></div>
  <div class="card-body">
    <template x-for="o in outline" :key="o.id">
      <label class="coefficient-row"><input type="checkbox" x-model="picked[o.id]" /> <span x-text="o.title"></span></label>
    </template>
  </div>
</div>
```

- [ ] **Step 4: Verify (agent-browser)**

```powershell
. C:\Users\xndre\OneDrive\Claude\ai-agent\ab.ps1
Get-Process chrome -ErrorAction SilentlyContinue | Where-Object { $_.Path -like '*\.agent-browser\*' } | Stop-Process -Force
$tok = (Get-Content C:\Users\xndre\OneDrive\Claude\paper-assistant\data\settings.json | ConvertFrom-Json).api_token
ab open "http://127.0.0.1:8000/#/chat" | Out-Null
ab eval "localStorage.setItem('papermill_token','$tok')" | Out-Null
ab eval "location.reload()" | Out-Null
Start-Sleep -Seconds 3
ab snapshot
```
Expected: ask a chat question, reload the page → the conversation persists; Clear empties it. On Export, the section checklist appears (all checked); unchecking one and Download posts `{section_ids}` (verify the docx omits the unchecked section, or at least the request succeeds 200). Writing: with a drafted section, clicking Draft prompts a confirm.

- [ ] **Step 5: Commit**

```powershell
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" add interfaces/spa/js/views/chat.js interfaces/spa/js/views/writing.js interfaces/spa/js/views/export.js interfaces/spa/index.html
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" commit -m "spa: QoL — chat history persistence + clear, draft-overwrite confirm, export section selection"
```

---

## Final Whole-Branch Review

After Task 13: run the full suite (`C:\Python\python.exe -m pytest tests/ -q` — expect 158 + the new backend tests, all green), then dispatch the final code review and use superpowers:finishing-a-development-branch. Confirm before merge:
- All 6 features work end-to-end against the live backend (agent-browser).
- No `EventSource`; secrets still masked; `from config import` not used for `PAPER_SOURCES`.
- Markdown renders (chat/wiki/preview); `[Ref n]` links present.
- Outline editor round-trips via `PUT /api/outline`; source scoping restricts vector retrieval; export subset works; theme persists.
- Streamlit still runs (`python run_streamlit.py`).
