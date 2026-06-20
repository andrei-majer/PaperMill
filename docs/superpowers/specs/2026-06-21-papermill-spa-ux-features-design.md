# PaperMill SPA — UX Features Batch Design

**Status:** Approved 2026-06-21
**Depends on:** SPA Phase 2 frontend (merged to `main`, commit `237cb59`) + UX pass (`5bf3bab`)
**Builds on specs:** `2026-06-20-papermill-spa-phase2-frontend-design.md`, `2026-06-19-papermill-spa-phase1-api-design.md`

## 1. Goal & Scope

Six cohesive usability features for the PaperMill SPA, closing the gaps found in the student walkthrough. The headline gap: a user currently cannot create or edit a paper's outline from the UI at all. The batch is mostly frontend (Alpine views + one vendored library) plus four small, contained, unit-testable backend changes.

Features:
1. **Outline editor** — create/rename/remove/reorder paper sections in the UI.
2. **Per-paper source scoping** — restrict retrieval (drafting + chat) to a chosen subset of ingested PDFs.
3. **Markdown rendering** — render LLM/wiki markdown (headings, bold, lists, tables, code) and make `[Ref n]` citations clickable.
4. **Wiki polish** — disable Compile while a job runs; auto-show the call estimate; show node/edge counts.
5. **Settings UX** — provider dropdowns, grouped & labeled fields, secrets stay masked.
6. **Quality-of-life** — chat history persistence, draft-overwrite confirm, DOCX section selection, dark/light toggle.

### Locked decisions (brainstorming)
- **F2 model:** a *saved paper-sources subset* (a `paper_sources` list in settings). Both drafting and chat scope retrieval to it; empty = all sources.
- **F3 renderer:** vendor `marked.min.js` (buildless, ~35KB), raw-HTML disabled.

### Global constraints (unchanged)
- BUILDLESS: plain JS + vendored `<script>`/`<link>` only; no npm/bundler.
- **No `EventSource`** anywhere; all SSE via `fetch`+`ReadableStream`.
- Auth: `X-API-Token` header; secrets render only as `set`/`unset`.
- Streamlit untouched; the diff changes only `interfaces/spa/`, `interfaces/api/`, and `core/` (the four backend points below).
- Windows-only, PowerShell, no WSL; agent-browser for UI tests; `OLLAMA_URL=http://127.0.0.1:11434` when running the backend on this host.

## 2. Backend changes (contained, TDD)

### 2.1 Outline persistence + endpoint (F1)
- **`core/paper_structure.py`:** `save_outline()` must call `_rebuild_index()` at the end so the module-level `PAPER_OUTLINE` / `_OUTLINE_INDEX` caches refresh — otherwise `get_section_title`/`get_section_target_words` return stale values until a process restart.
- **`interfaces/api/routers/writing.py`:** add `PUT /api/outline` with body `{"outline": [{"id": str, "title": str, "words": int}]}`. Validation: each `id` runs through `paper_structure._validate_section_id`; if a row's `id` is blank, derive it by slugifying the title (`[a-z0-9-]`, collapse repeats, fallback `section-N`); reject duplicate ids (400). On success call `save_outline([(id,title,words)...])` (run_in_threadpool) and return the saved outline (same shape as `GET /api/outline`).

### 2.2 List source filter + paper-sources (F2)
- **`core/retrieval.py`:** `search()` `source_filter` accepts `str | list[str] | None`. For a list, build `source_pdf IN ('a','b',...)` (each value `_sql_escape`-d); a single string keeps the existing `=` behavior; `None`/empty list → no source restriction. The safety filter composition (when present) is preserved: `(<source clause>) AND (<safety>)`.
- **`config.py` / settings:** add a `PAPER_SOURCES` module global (list of filenames, default `[]`) in BOTH the module-init block AND inside `_reload_settings()` — exactly like the existing keys — reading `_user_settings.get("paper_sources", [])`. Because `save_settings()` calls `_reload_settings()`, a `PUT` that persists `paper_sources` refreshes the global in-process. **Callers MUST access it as `config.PAPER_SOURCES` (attribute), never `from config import PAPER_SOURCES`** (that binds a stale copy — known gotcha). Empty/absent = all sources.
- **`interfaces/api/routers/sources.py`:** add `GET /api/paper-sources` → `{"sources": [...]}` (returns `config.PAPER_SOURCES`) and `PUT /api/paper-sources` body `{"sources": [...]}` → validates each name is a known ingested source (`db.list_sources()`), drops unknowns, persists via `config.save_settings({"paper_sources": cleaned})`, returns the stored list.
- **Scoping is vector-only this batch.** `interfaces/api/routers/writing.py` `_retrieve_for()` (drafting always uses vector `search()`) passes `config.PAPER_SOURCES or None` as `source_filter`. `interfaces/api/routers/chat.py` `_retrieve()` and `interfaces/api/routers/retrieval.py` pass `config.PAPER_SOURCES or None` **only in vector mode**; tree/wiki modes call `tree_search`/`wiki_search` unchanged (their `source_filter` is a single `str` and cannot take a list — extending them is out of scope §6). Net effect: drafting and vector-mode chat/inspect are scoped; tree/wiki chat stays global.

### 2.3 Export section subset (F6)
- **`core/docexport.py`:** `export_full_paper(output_path, section_ids: list[str] | None = None)`. When `section_ids` is provided, only those outline sections are assembled (in outline order); `None` = all (current behavior). Unknown ids are skipped.
- **`interfaces/api/routers/export.py`:** `POST /api/export/docx` accepts an optional JSON body `{"section_ids": [...]}`; passes it through. No body = full paper (backward compatible).

## 3. Frontend

### 3.1 Vendored library
- `interfaces/spa/vendor/marked.min.js` (pinned release, downloaded via `Invoke-WebRequest`, committed). Add `<script src="vendor/marked.min.js"></script>` to the VIEW SCRIPTS block before `js/app.js`.
- **`js/app.js` helper:** `window.renderMd(text)` → guards falsy input (returns `''`), then `marked.parse(text, {breaks:true})` using marked's default options. After parsing, linkify citations: replace `[Ref N]` with `<a href="#ref-N" class="cite">[Ref N]</a>`. We do not add a separate HTML-sanitizer: all rendered content originates from the user's own corpus and their chosen LLM on a single-user localhost app, so the residual XSS surface is accepted and documented (§6). This is the meaning of the "raw-HTML disabled" locked decision: we render markdown only and add no `dangerouslySetInnerHTML`-style escape hatch beyond marked itself.

### 3.2 Outline editor (F1) — Writing view
- Add an **Outline** panel/toggle in the Writing view (button "Edit outline" in the Sections card header).
- Editor state in `writingView`: `editingOutline` (bool), `draftOutline` (array of `{id,title,words}` copied from `/api/outline`).
- UI rows: title `<input>`, words `<input type=number>`, **↑/↓** reorder buttons, **✕** remove. A footer "Add section" appends a blank row; "Save outline" → `PUT /api/outline` with `draftOutline` → on success reload `sections` and exit edit mode; "Cancel" discards.
- New rows have blank `id` (backend slugifies from title). Reorder is array splice via up/down (no drag dependency).

### 3.3 Source scoping (F2) — Sources view
- `sourcesView` gains `paperSources` (array) loaded from `GET /api/paper-sources`.
- Each source row gets a checkbox bound to membership; header gets "Use all" (clear list) and the count "scoped: N / total". Toggling persists via `PUT /api/paper-sources` (debounced or on each change — on each change is fine).
- Chat view shows a small hint: "Retrieval scoped to N sources" when `paperSources` non-empty (read via a lightweight `GET /api/paper-sources` on chat load).

### 3.4 Markdown rendering (F3)
- **Chat:** assistant messages render with `x-html="renderMd(m.text)"` (user messages stay `x-text`). Streaming still appends to `m.text`; the bubble re-renders each token (acceptable for these sizes).
- **Wiki page panel:** replace the `<pre x-text>` with `<div x-html="renderMd(pageMarkdown)">`.
- **Writing preview:** add a **Preview/Edit** toggle on the editor card; Preview shows `x-html="renderMd(text)"`, Edit shows the textarea. Default Edit.
- `[Ref n]` anchors: the references block at the bottom of a draft (`[Ref N | file, pp. x-y]`) gets `id="ref-N"` wrappers via `renderMd` post-processing so inline `[Ref N]` links scroll to it.

### 3.5 Wiki polish (F4)
- Compile button `:disabled="progress!==null"`.
- `init()`/`load()` calls `getEstimate()` so the estimate shows without a manual click.
- Header shows `nodes / edges` counts from the loaded graph.

### 3.6 Settings UX (F5)
- `settingsView` renders known keys with **humanized labels** and **grouping**: Providers & models, API keys (secret, masked), Document export, Other (anything not in the first three groups, rendered generically so nothing is lost).
- `llm_provider` and `embedding_provider` render as `<select>` with options `ollama / claude / openai / openrouter / lmstudio`. Model fields stay text inputs (installed models vary by host). Secret handling unchanged (password inputs, `secretEdits`, only-send-if-typed, defensive mask on load).

### 3.7 QoL (F6)
- **Chat history:** persist `messages` to `localStorage` key `papermill_chat` on change; restore on `chatView` init; "Clear chat" button empties both.
- **Draft-overwrite confirm:** in `writingView._stream()`, if `this.text.trim()` is non-empty, `confirm('Replace the current draft?')` before wiping; abort if declined.
- **DOCX section selection:** Export view gains a checkbox list of outline sections (loaded from `/api/outline`, default all checked) + the existing Download button now posts `{section_ids}` (omit when all selected). Keep the raw-fetch blob download with 401 handling.
- **Dark/light toggle:** a button in the sidebar footer toggles `document.body.classList.toggle('dark-mode')`; persist to `localStorage` key `papermill_theme`; apply on app load in `app.js` before render.

## 4. Error handling
- All new API calls surface failures via `$store.app.notify('error', …)` (existing pattern).
- `PUT /api/outline` validation errors (duplicate/empty after slug) return 400 with `detail`; the editor shows the toast and stays in edit mode (no data loss).
- `renderMd` never throws on bad input (guards falsy; marked tolerates partial markdown mid-stream).

## 5. Testing
- **pytest (backend, TDD):**
  - `save_outline` rebuilds the index (assert `get_section_title` reflects a new outline without restart).
  - `search()` with a list filter builds an `IN` restriction and returns only those sources; single-string path unchanged; empty/None unchanged.
  - `PUT /api/outline` slugifies blank ids, rejects duplicates (400), persists.
  - `GET/PUT /api/paper-sources` validate against known sources and persist.
  - `export_full_paper(section_ids=[...])` emits only those sections.
- **agent-browser (UI):** outline add/rename/reorder/remove/save; source checkboxes scope a chat answer; markdown renders in chat/wiki/preview; wiki Compile disabled during job; settings dropdowns + masked secrets; chat history survives reload; theme toggle persists; export with a section subset downloads.
- Existing 158 pytest stay green.

## 6. Out of scope (deferred)
- Drag-and-drop outline reordering (using ↑/↓ instead).
- Tree/wiki retrieval multi-source scoping beyond what those functions already accept (vector is the scoped path).
- Full HTML sanitization library (marked's default escaping + our own markdown-only content is sufficient for a single-user local tool; noted as a residual risk).
- Streaming markdown incremental parse optimization.
- Multi-paper management (one active paper/outline as today).
