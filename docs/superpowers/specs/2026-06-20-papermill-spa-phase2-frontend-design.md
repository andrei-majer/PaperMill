# PaperMill SPA — Phase 2 (Frontend) Design

**Status:** Approved 2026-06-20
**Depends on:** Phase 1 backend API (merged to `main`, commit `cd70702`)
**Spec:** `docs/superpowers/specs/2026-06-19-papermill-spa-phase1-api-design.md`

## 1. Goal & Scope

Build a buildless [Alpine.js](https://alpinejs.dev) single-page app at `interfaces/spa/`, served by the existing FastAPI `StaticFiles` mount at `/`, giving **full parity** with the Streamlit UI over the Phase 1 API (40 endpoints across sources, retrieval, writing, chat, wiki, bibliography, scanner, export, settings).

- **Single-user.** Token entered once, stored in `localStorage`.
- **No build step.** One vendored Alpine runtime + the already-vendored Chart.js, Cytoscape, Lucide. No npm/bundler.
- **Coexistence.** Streamlit (`run_streamlit.py`, port 8501) stays in place, untouched. Both UIs share `data/` and `config`.

### Decisions (locked during brainstorming)
- **Scope:** full parity, one spec (this document) → one implementation plan.
- **Rendering:** Alpine.js (vendored), not pure vanilla or petite-vue.
- **Shell/nav:** left sidebar + hash routing — already encoded by the provided `style.css` (`.sidebar`, `.nav-menu`, `.nav-item.active`, `.main-header`, per-view layouts).
- **Token storage:** `localStorage` + an `.api-security-notice` surfacing the tradeoff.
- **Testing:** agent-browser E2E per view against the live backend; backend stays covered by the 158 pytest tests. No new test tooling.

## 2. File Structure

```
interfaces/spa/
  index.html          # shell markup + inline view sections
  style.css           # provided, unchanged
  vendor/
    alpine.min.js     # NEW — to be vendored (PowerShell Invoke-WebRequest, NOT certutil)
    chart.umd.min.js  # provided
    cytoscape.min.js  # provided
    lucide.min.js     # provided
    fonts/            # provided
  js/
    app.js            # Alpine start, global store ($store.app), hash router, nav registry
    api.js            # fetch wrapper (injects X-API-Token), JSON helpers, SSE helpers
    auth.js           # token gate, localStorage, POST /api/auth/check, 401 handling
    views/
      dashboard.js  sources.js   writing.js
      chat.js       wiki.js      bibliography.js
      scanner.js    export.js    settings.js
```

Each `views/*.js` registers one Alpine component via `Alpine.data('<name>View', () => ({...}))`. Views render as inline `<section x-show="route==='<route>'">` blocks in `index.html` (standard buildless-Alpine pattern). If `index.html` grows unwieldy, fragments can later be split and injected; not needed for the first build.

## 3. App Shell & Routing

`index.html` holds the static shell: `.sidebar` (brand block + `.nav-menu` of `.nav-item`s) and `.app-container` with `.main-header` (`.header-title` + `.header-actions`) and the view sections.

`app.js` runs a tiny **hash router**: it reads `location.hash` (`#/sources`, `#/chat`, …), writes `route` into the global store, and toggles `.nav-item.active`. View sections show/hide via `x-show="route===…"`. Default route is `#/` (Dashboard).

Global store `$store.app` holds:
- `route` — current hash route.
- `token` — the API token (mirrored to `localStorage`).
- `notify(level, message)` / `notifications` — toast queue (see §9).

## 4. Authentication

On load, `auth.js` reads the token from `localStorage`.
- **No token →** render the auth gate (`.auth-input-row`, `.auth-hint`, `.api-security-notice` explaining the token is stored in the browser).
- **Submit →** `POST /api/auth/check` with body `{"token": "<value>"}`. Response `{"ok": true}` → store token in `localStorage`, set `$store.app.token`, enter the app. `{"ok": false}` → show `.auth-error`.
- The stored token is sent as the **`X-API-Token` header** on every subsequent API call (that is what the routers validate; `auth/check` is the only endpoint that takes the token in the body).
- Any **`401`** from a later API call clears the token and returns to the gate.

`/api/health` and `/api/auth/check` are the only open endpoints; everything else requires the header.

## 5. Shared API Client (`api.js`)

- `api(method, path, body?)` — `fetch` wrapper. Injects `X-API-Token`; sends/parses JSON. On non-2xx, throws a typed error carrying `{status, detail, report?}`:
  - `422` ContentBlocked → `{detail, report}` (report = path to the scanner report).
  - `400` ValueError, `502` RuntimeError, others → `{detail}`.
  - `401` → caller/global handler clears token → auth gate.
- `streamTokens(path, body, {onToken, onDone, onError, signal})` — POSTs, reads the `ReadableStream`, parses SSE frames. Frame grammar (from `interfaces/api/streaming.py`):
  - `event: token` / `data: {"t": "<delta>"}` → `onToken(delta)`
  - `event: done` / `data: <payload>` → `onDone(payload)`
  - `event: error` / `data: {"message": "<msg>"}` → `onError(msg)`
  - `signal` (AbortController) cancels the stream.
- `streamJob(jobId, {onProgress, onDone, onError})` — GETs `/api/jobs/{id}/events`, same SSE parsing. Frames (from `interfaces/api/jobs.py`):
  - `event: progress` / `data: {current, total, message}` → `onProgress(...)`
  - `event: done` / `data: {"result": <payload>}` → `onDone(result)`
  - `event: error` / `data: <msg>` → `onError(...)`

**Why not `EventSource`:** token streams are POST, and the GET job-events stream still needs the `X-API-Token` header — `EventSource` cannot set headers or POST. All SSE uses `fetch` + `ReadableStream`.

## 6. The Nine Views

Nav order = sidebar order. Views are inline `<section>` blocks; behavior in `js/views/*.js`.

| View (`#route`) | Endpoints | Key UI / CSS |
|---|---|---|
| **Dashboard** (`#/`) | `GET /api/sources`, `GET /api/sections`, `GET /api/wiki/pages` | *Net-new* (not in Streamlit) — counts + a sections-by-status doughnut. `dashboard-layout`, `chart-row`, `chart-box` |
| **Sources** (`#/sources`) | `GET /api/sources`, `DELETE /api/sources?name=`, `POST /api/sources/ingest`, `/ingest-images`, `/reingest`, `/tree?name=`, `DELETE /api/sources/tree?name=` | `dropzone`, `staged-items-table`, `data-table`, tree-index `badge`; uploads/reingest/tree → jobs (§7) |
| **Writing** (`#/write`) | `GET /api/outline`, `/sections`, `/sections/{id}`, `PUT /api/sections/{id}`, `POST /api/draft`, `/rewrite` | `po-generator-layout`, `content-body`; live token stream into the editor; folds in Section Viewer (read a section) |
| **Chat** (`#/chat`) | `POST /api/chat`, `POST /api/retrieve` (inspect-chunks panel) | `chat-layout`, `chat-messages-log`, `chat-input-bar`, `chat-sidebar-panel`; mode toggle vector/tree/wiki |
| **Wiki** (`#/wiki`) | `POST /api/wiki/compile`, `GET /api/wiki/pages`, `/estimate`, `/pages/{kind}/{slug}`, `/graph` | Cytoscape graph; compile → job; markdown page panel; estimate before compile |
| **Bibliography** (`#/biblio`) | `GET /api/bibliography`, `POST /api/bibliography`, `DELETE /api/bibliography` | `data-table` + add form |
| **Scanner** (`#/scanner`) | `GET /api/scanner/rules`, `GET/POST/DELETE /api/scanner/allowlist`, `GET /api/scanner/quarantine`, `POST /api/scanner/quarantine/release` | `scanner-layout`, `cs-hit*` |
| **Export** (`#/export`) | `POST /api/export/docx`, `GET /api/versions`, `POST /api/versions`, `GET /api/versions/diff?a=&b=` | `table-card`; docx file download; version list + diff |
| **Settings** (`#/settings`) | `GET /api/settings`, `PUT /api/settings` | replaces the Streamlit sidebar config; secret keys display as `set`/`unset` and are write-only via PUT |

## 7. Streaming & Jobs UX

- **Token streams** (draft / rewrite / chat): call `streamTokens`; append each `t` delta live to the target element; on `done` swap in the final saved text and raise a success toast; on `error` raise an error toast. Cancel = `AbortController.abort()`.
- **Background jobs** (ingest / ingest-images / reingest / tree / wiki-compile): POST returns `{job_id}`; open `streamJob(jobId)` to drive a progress bar from `progress` frames (`current/total/message`); on `done` refresh the relevant list; on `error` toast. Cancel via `DELETE /api/jobs/{id}` — a `409` means the job is already running and is surfaced as an "already running" toast.

## 8. Charts & Graph

Chart.js and Cytoscape are imperative libraries owned by their views:
- **Dashboard doughnut** (Chart.js): mount in Alpine `x-init`, update via `$watch` on the stats data, `chart.destroy()` on view-leave.
- **Wiki graph** (Cytoscape): build from `GET /api/wiki/graph` → `{nodes:[{id,label,kind}], edges:[{source,target}]}`; mount into the container in `x-init`; node-click loads that page's markdown via `GET /api/wiki/pages/{kind}/{slug}`.

Alpine owns forms/state; these two libs own their canvases. Clean boundary.

## 9. Error Handling

`api.js` throws a typed error (`status` + `detail`). A global toast store (`$store.app.notify`) renders `badge-danger` notifications. Status routing:
- `401` → clear token, return to auth gate.
- `422` ContentBlocked → show `detail` plus the `report` path.
- `502` → "provider/model error" toast.
- network failure / other → generic error toast.

Forms keep inline errors where natural (`auth-error`, field validation). SSE `error` frames surface as toasts via the stream callbacks.

## 10. Testing

Each view's implementation task is gated by an **agent-browser** run against the live backend:
- Open `http://localhost:8000/#/<view>`, take an a11y snapshot, drive the primary flow. Examples:
  - **Auth:** wrong token → `.auth-error`; correct token → app loads.
  - **Sources:** upload a small PDF → job progress advances → row appears with tree-index badge state.
  - **Writing:** pick a section → draft → tokens stream in → saved text persists on reload.
  - **Chat:** ask a question in vector mode → tokens stream.
  - **Wiki:** open Wiki → graph renders → node-click loads markdown.
- Backend behavior stays covered by the existing 158 pytest tests; no new Python tests are required by this phase except where a new endpoint contract is discovered missing.

Helper: dot-source `ai-agent/ab.ps1`, then `ab open <url>` / `ab snapshot` / `ab eval`. Quote `@refs`.

## 11. Serving / Coexistence

`python run_api.py` serves the API + SPA at `http://127.0.0.1:8000/` (SPA at `/`, already wired via `StaticFiles(html=True)` mounted after the routers, so `/api/*` keeps precedence). Streamlit remains separately runnable at `:8501`, untouched. `index.html` references `style.css` and `vendor/` with relative paths.

## 12. Out of Scope (deferred)

- Multi-user / per-user auth (Phase 1 decision: deferred).
- Removing or deprecating the Streamlit UI — both coexist for now.
- Offline/PWA, mobile-specific layouts.
- Any change to core/ logic or the Phase 1 API surface beyond fixing a contract gap found during the build.
