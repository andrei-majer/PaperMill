# PaperMill SPA — Phase 1: Backend API — Design Spec

**Date:** 2026-06-19
**Status:** Approved (brainstorming) — ready for implementation plan
**Project:** Replace the Streamlit UI with a buildless single-page app. This spec covers **Phase 1 (the backend API)** only.

## Context & motivation

PaperMill's UI is Streamlit (`interfaces/streamlit_app.py`). Drivers to move off it: UX/polish limits, full-page-rerun performance, and (eventually) deployment. All application logic already lives in `core/` as plain functions, with two existing UI-agnostic consumers (Streamlit + `interfaces/cli.py`) — so a new HTTP API is a *third consumer*, not a rewrite.

The user has provided a buildless design system at `interfaces/spa/` (`style.css` with light/dark tokens + components; vendored Chart.js, Cytoscape, Lucide, Inter/Outfit/JetBrains-Mono fonts — no CDN, no npm). The SPA will be plain HTML/CSS/JS served as static files.

## Scope

- **In scope (Phase 1):** a FastAPI backend exposing **full Streamlit parity** over `core/`, with SSE token streaming, SSE/jobs for long ops, single shared-token auth, and serving the buildless SPA's static files. Single-user (current global data model untouched).
- **Phase 2 (separate spec):** build the SPA frontend (HTML/JS views) against this API.
- **Deferred:** multi-user / per-user data isolation / accounts. The API must not *block* adding it later, but does not build for it (YAGNI).

## Non-goals

- No Redis/Celery/external task queue — in-process jobs only.
- No build pipeline (Vite/webpack/npm) — buildless vanilla SPA.
- No changes to `core/` data model or the fail-closed scanner behavior.
- No CORS (same-origin static + API); a config hook is left to enable it later.

## Architecture & layout

FastAPI app that (a) mounts a JSON API under `/api/*` and (b) serves `interfaces/spa/` as static files at `/`. Same-origin ⇒ no CORS; the token is entered on the SPA auth screen and sent as a header on `/api` calls.

```
interfaces/
├── spa/                      # provided design system (buildless frontend)
│   ├── style.css             # design tokens + components (light/dark; body.dark-mode)
│   ├── vendor/               # Chart.js, Cytoscape, Lucide, fonts (no CDN)
│   ├── index.html            # Phase 2: app shell + auth screen
│   └── js/                   # Phase 2: vanilla modules (api client, views)
└── api/                      # Phase 1 — FastAPI over core/
    ├── app.py                # app factory: middleware, auth, exception handlers, router mount, StaticFiles("spa") at /
    ├── deps.py               # token-auth dependency, shared accessors
    ├── jobs.py               # ThreadPoolExecutor + in-memory job registry + per-job progress queues
    ├── streaming.py          # SSE frame helpers; bridges blocking generators to async
    ├── models.py             # Pydantic request/response models
    └── routers/
        ├── sources.py        # ingest (PDF/image), list, delete, reingest, tree build/delete
        ├── retrieval.py      # vector/tree/wiki search
        ├── writing.py        # draft/rewrite (SSE), sections, versions
        ├── chat.py           # chat Q&A (SSE)
        ├── wiki.py           # compile (job), pages, page, graph, estimate
        ├── bibliography.py   # DOI add/list/remove
        ├── scanner.py        # rules, allowlist, quarantine
        ├── export.py         # .docx download
        └── settings.py       # get/update (→ config.save_settings)
run_api.py                    # uvicorn launcher (mirrors run_streamlit.py)
```

**Runtime model:** async FastAPI endpoints; blocking core calls (LLM, embeddings, LanceDB, sentence-transformers) run via `run_in_threadpool`. Long ops dispatched to `jobs.py`'s executor; return `{job_id}` immediately; progress over SSE. Single-process, single-user.

**Framework:** FastAPI (async, native StreamingResponse/SSE, Pydantic models, OpenAPI docs, TestClient). Rejected: Flask (manual SSE/jobs/schemas), Litestar (less ubiquitous).

## Endpoint surface

All under `/api`, token-auth'd except `GET /api/health` and `POST /api/auth/check`. JSON in/out via Pydantic. **Sync** = request/response; **Job** = executor + SSE progress; **Stream** = SSE tokens.

**Resource names are NOT path segments.** Source names contain spaces/dots (e.g. `NIS2 vs DORA.pdf`), so they are passed as query/body params, never path segments. Wiki page keys are safe kebab slugs and may be path segments.

### Health/auth
- `GET /api/health` (no auth)
- `POST /api/auth/check` (no auth) — validate token for the login screen

### Sources — `ingestion`, `image_ingestion`, `db`, `tree_index`
- `GET /api/sources` → `db.list_sources` plus per-source flags: `tree_indexed` (`tree_index.has_tree_index`), `extracted` (wiki extraction present + current `rules_version`)
- `POST /api/sources/ingest` *(Job)* — multipart PDFs → `ingestion.ingest_pdf` per file; progress events
- `POST /api/sources/ingest-images` *(Job)* — multipart images → image ingest
- `DELETE /api/sources?name=…` — delete source; also purge its tree index and `wiki_compile.purge_doc`
- `POST /api/sources/reingest` *(Job)* → `ingestion.reingest_all(progress_callback=…)`
- `POST /api/sources/tree` *(Job)* `{name}` → tree build · `DELETE /api/sources/tree?name=…` → `tree_index.delete_tree_index`

### Retrieval — `retrieval`, `tree_retrieval`, `wiki_retrieval`
- `POST /api/retrieve` `{query, mode: vector|tree|wiki, source_filter?}` → unified chunk list `[{text, source_pdf, page_start, page_end, section_hint, chunk_index}]`. Unknown mode → `422`.

### Writing — `generation`, `paper_structure`, `versioning`
- `GET /api/sections`, `GET /api/sections/{id}`, `PUT /api/sections/{id}` `{text}`, `GET /api/outline`
- `POST /api/draft` *(Stream)* `{section_id, instructions}` → SSE `token` frames → `done` frame with saved section text + resolved citations (section saved server-side after stream completes)
- `POST /api/rewrite` *(Stream)* `{section_id, instructions}` → SSE tokens → `done`
- `GET /api/versions`, `POST /api/versions` `{label}`, `GET /api/versions/diff?a=&b=`

### Chat — `generation`
- `POST /api/chat` *(Stream)* `{question, mode}` → SSE answer tokens

### Wiki — `wiki_compile`, `wiki_manifest`, `wiki_retrieval`
- `POST /api/wiki/compile` *(Job)* `{scope: "full"}` → `wiki_compile.compile_all`; `{scope: "doc", name}` → `incremental_update`; progress events
- `GET /api/wiki/pages` → manifest `pages`
- `GET /api/wiki/pages/{kind}/{slug}` → page markdown (or `404`)
- `GET /api/wiki/graph` → `{nodes: [{id, label, kind}], edges: [{source, target}]}` derived from the manifest canonical registry + `[[wikilinks]]` parsed from pages — feeds Cytoscape. Wiki bodies may link to slugs with no page (the wiki design permits dangling links); such edges are **dropped** (only edges between existing nodes are returned) to keep the graph consistent.
- `GET /api/wiki/estimate` → `wiki_compile.estimate_wiki_calls(None)`

### Bibliography — `bibliography`
- `GET /api/refs`, `POST /api/refs` `{doi}`, `DELETE /api/refs?key=…`

### Scanner — `scanner`
- `GET /api/scanner/rules`, `GET/POST /api/scanner/allowlist` (+ `DELETE /api/scanner/allowlist?pattern=…`), `GET /api/scanner/quarantine`, `POST /api/scanner/quarantine/release` `{name}`

### Export — `docexport`
- `POST /api/export/docx` → `.docx` file download (`FileResponse`/streamed bytes)

### Settings — `config`
- `GET /api/settings` → current settings with secrets masked (`"set"`/`"unset"`)
- `PUT /api/settings` → `config.save_settings(...)` (triggers `_reload_settings()`); accepts provider/model/embedding config + `API_TOKEN`; secrets are write-only

### Jobs (shared)
- `GET /api/jobs/{id}` — one-shot status snapshot (reconnect/poll fallback)
- `GET /api/jobs/{id}/events` *(SSE, via fetch)* — `progress` frames then `done`/`error`
- `DELETE /api/jobs/{id}` — cancels a job **only while `queued`** (→ `cancelled`); on a `running` job → `409` (cannot interrupt mid-op in Phase 1)

## Streaming & jobs mechanics

**SSE token streaming** (`/api/draft`, `/api/rewrite`, `/api/chat`):
- Add `generation._generate_stream(model, system, messages, max_tokens)` yielding text deltas. **This is NOT a one-liner — it is four provider-specific streaming implementations** behind one delta-yielding interface, and the entire streaming UX depends on it. Each must be built + tested separately:
  - **Ollama** — NDJSON lines over the streaming `/api/chat` (or `/api/generate`) endpoint via urllib; parse `message.content` deltas until `done`.
  - **OpenAI** (and **OpenRouter**, OpenAI-compatible) — SDK `stream=True`; yield `choices[0].delta.content`.
  - **Claude** — Anthropic SDK streaming events; yield `content_block_delta` text.
  - A small adapter normalizes all four to a plain `Iterator[str]` of text deltas. The existing `_generate` (full-response) path is untouched; `_generate_stream` is additive.
- Endpoint returns `StreamingResponse(media_type="text/event-stream")`: `event: token` data frames, terminal `event: done` (final saved payload + citations), or `event: error` then close.
- Blocking provider I/O runs in a thread; deltas cross to the async generator via a thread-safe queue.
- **Consumed via `fetch()` + ReadableStream on the client, NOT `EventSource`** — see Auth below. On **client disconnect**, the endpoint cancels the generator (and the underlying provider call where the client supports it) so a closed tab does not keep burning LLM tokens.

**Background jobs** (`/api/sources/ingest`, `reingest`, `tree`, `/api/wiki/compile`):
- `jobs.py`: a `ThreadPoolExecutor` + `dict[job_id → Job]` where `Job = {status: queued|running|done|error|cancelled, progress: {current,total,message}, result, error, created_at}`, plus a thread-safe progress event queue per job.
- `POST` wraps the core call so its existing `progress_callback` pushes events into the queue, returns `{job_id}` immediately.
- `GET /api/jobs/{id}/events` (SSE) streams `progress` then `done`/`error`. `GET /api/jobs/{id}` is the snapshot fallback.
- Jobs are ephemeral (lost on restart) — acceptable single-user; SPA reconnects via snapshot. **The registry evicts finished jobs by TTL + max-count cap** so it doesn't grow unbounded over a long-lived server.
- Wiki compile already serializes via `wiki_compile._COMPILE_LOCK`; the runner respects it (no parallel compiles). Heavy ops are not artificially parallelized.

**Cancellation (Phase 1 scope, no core rewrites):** `DELETE /api/jobs/{id}` cancels a job **only while it is still `queued`** (not yet picked up by the executor) → status `cancelled`, never started. A job that is already `running` cannot be interrupted mid-op in Phase 1, because the core functions (`ingest_pdf`, `reingest_all`, `compile_all`, `build_wiki`) expose no cancel hook; `DELETE` on a running job returns `409` (or is a no-op with `status: running`). Interruptible mid-op cancellation is deferred (it would require adding a cancel-callback to those core loops). SSE streaming endpoints are separately cancelled by client disconnect (above).

The integration seam is the core's existing `progress_callback` contract — an adapter. The **only** additive core change is `generation._generate_stream` (the four provider streamers). No other `core/` rewrites.

## Cross-cutting concerns

**Auth:** a dependency on the `/api` router (except health/auth-check) compares an `X-API-Token` header to `config.API_TOKEN` with a constant-time compare; missing/wrong → `401`. Token from env/`settings.json`; **if unset at startup, the server generates one, persists it to `settings.json`, and logs it once** — so it is stable across restarts (a regenerated-each-restart token would invalidate the SPA's stored token on every restart). SPA stores it in `localStorage`, attaches to every call; `401` returns the SPA to the auth screen.

**SSE is consumed via `fetch()` + ReadableStream, never `EventSource`.** Browser `EventSource` is GET-only and cannot set an `X-API-Token` header, so it cannot carry auth and cannot be used for the POST stream endpoints (`/draft`, `/rewrite`, `/chat`) at all. All SSE (stream endpoints AND `/api/jobs/{id}/events`) is therefore read with `fetch` + a streaming reader, where the auth header applies uniformly. The token is **never** placed in a query string (avoids leaking it into server/proxy logs and browser history).

**OpenAPI docs** (`/docs`, `/openapi.json`) are served unauthenticated by FastAPI default — acceptable on localhost; gate or disable them when `API_TOKEN` is set for a non-local deployment.

**Upload limits:** multipart ingest enforces a per-file size cap (default 200 MB, matching the prior Streamlit limit), configurable; oversized → `413`.

**Error mapping** (one exception handler → HTTP/SSE):
- `ContentBlockedError` → `422` + report path/reason (SSE: `event: error`)
- missing source/section/page → `404`; bad params → `400`/`422`
- provider/LLM failure (Ollama down, model-not-found) → `502`, provider message surfaced verbatim
- unexpected → `500` (logged trace, generic client message)

**Safety unchanged & fail-closed:** ingestion/retrieval always run the existing scanner; the API never bypasses it. Retrieval returns only scanned chunks. Wiki page *bodies* stay display-only/unscanned (documented trust boundary) — served for rendering, never re-entering generation; only scanned snippets feed `/api/retrieve` and drafting.

**Settings live reload:** `PUT /api/settings` → `config.save_settings()` → `_reload_settings()`; provider/model/embedding/token changes apply without restart. Secrets write-only; `GET` masks them.

**Concurrency/state:** single-user, single-process; blocking core in the threadpool. The SPA fires concurrent requests on mount (sources + wiki + settings), so the shared, non-thread-safe module singletons are guarded: a **lock around lazy initialization** of the embedder `_local_model` and the LanceDB handle (so two concurrent first-touches don't double-init/race), and `_reload_settings()` (triggered by `PUT /api/settings`) is documented as best-effort-consistent — an in-flight request may observe pre- or post-reload globals, acceptable single-user. No per-request data isolation (multi-user deferred).

**No CORS** (same-origin). A config hook (`API_CORS_ORIGINS`) is left to enable it later.

## Config additions (`config.py`, via existing settings mechanism)
- `API_TOKEN` (env/settings; generated+logged if unset)
- `API_HOST` (default `127.0.0.1`), `API_PORT` (default e.g. `8000`)
- `API_CORS_ORIGINS` (default empty/off)

## Error handling summary
Fail-closed throughout; provider errors surfaced verbatim so the SPA can explain failures (e.g. the `gemma4:e4b`-not-installed case → `502` with the model-not-found message). Jobs capture exceptions into `Job.error` and emit `event: error`; partial job progress is preserved in the snapshot.

## Testing (pytest + FastAPI TestClient; core mocked)

The API layer is under test; `core/` has its own suite, so no real LLM/LanceDB/embedder calls. Lazy/mocked imports so collection never pulls heavy modules (the `test_reingest` pollution lesson).

- `test_api_auth.py` — no/wrong token → `401`; correct `X-API-Token` → `200`; health + auth-check open; constant-time path; **unset token at startup is generated, persisted to `settings.json`, and stable across a simulated restart**.
- `test_generation_stream.py` — `_generate_stream` yields incremental deltas for each provider against a mocked client/transport (Ollama NDJSON, OpenAI/OpenRouter SSE chunks, Claude events) and the adapter normalizes all to an `Iterator[str]`.
- `test_api_sources.py` — list returns flags; multipart ingest → `{job_id}` (mock `ingest_pdf`); delete/tree via query/body params; bad upload type → `400`.
- `test_api_retrieval.py` — `mode` routes to vector/tree/wiki; unified chunk shape; unknown mode → `422`.
- `test_api_writing.py` — draft SSE emits `token` then `done` (mock `_generate_stream`); section saved after stream completes; generator raise → `event: error`; **client disconnect mid-stream stops the generator (no further deltas pulled, no save)**; sections/versions CRUD.
- `test_api_jobs.py` — lifecycle queued→running→done; `progress_callback` events on the SSE stream; snapshot reflects status; `DELETE` on a `queued` job → `cancelled` (never starts); `DELETE` on a `running` job → `409`; finished jobs evicted by TTL/cap; wiki compile respects `_COMPILE_LOCK`.
- `test_api_wiki.py` — compile dispatches `compile_all` as a job; pages from manifest; page fetch / `404`; graph returns nodes+edges from manifest+wikilinks.
- `test_api_errors.py` — `ContentBlockedError` → `422`; missing → `404`; provider failure → `502` verbatim; SSE `event: error`.
- `test_api_settings.py` — `PUT` → `save_settings`+reload; `GET` masks secrets; provider/model change reflected.

SSE assertions parse `event:`/`data:` frames from the streamed body; job tests use a deterministic fake core fn emitting known progress.

## Module boundaries (summary)

| Unit | Does | Depends on |
|---|---|---|
| `api/app.py` | App factory; mounts router + static SPA; middleware/handlers | FastAPI, routers, deps |
| `api/deps.py` | Token-auth dependency; shared accessors | config |
| `api/jobs.py` | Executor + job registry (TTL/cap eviction) + progress queues + queued-only cancel | threadpool, core fns w/ `progress_callback` |
| `api/streaming.py` | SSE frame helpers; blocking→async bridge; client-disconnect cancel | asyncio/threads |
| `api/routers/*` | Thin HTTP wrappers over `core/` functions | the matching `core/` module |
| `run_api.py` | uvicorn launcher | api/app |
| `generation._generate_stream` (new) | Streaming token generator — **four provider impls** (Ollama NDJSON, OpenAI/OpenRouter SSE, Claude events) behind one delta iterator (additive; only core change) | existing provider clients/SDKs |

## Phase boundary
Phase 1 delivers the API + serves the static SPA dir. Phase 2 builds `interfaces/spa/index.html` + `js/` views against this API (auth screen, dashboard, sources/dropzone, writing+streaming, chat, wiki pages + Cytoscape graph, scanner, settings) using the provided `style.css` + vendored libs.
