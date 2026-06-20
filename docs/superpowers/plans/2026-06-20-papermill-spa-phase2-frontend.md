# PaperMill SPA Phase 2 (Frontend) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a buildless Alpine.js SPA at `interfaces/spa/` that reaches full parity with the Streamlit UI over the Phase 1 API, served by FastAPI at `/`.

**Architecture:** Static `index.html` shell (left sidebar nav + main area) with inline `<section x-show="route===…">` view blocks; per-view Alpine components in `js/views/*.js`; shared `js/app.js` (store + hash router), `js/api.js` (fetch client + SSE helpers), `js/auth.js` (token gate). All SSE via `fetch`+`ReadableStream` (never `EventSource`). Chart.js + Cytoscape mounted imperatively in Alpine lifecycle hooks.

**Tech Stack:** Alpine.js (vendored), Chart.js, Cytoscape, Lucide (all vendored, no build step). Backend: existing FastAPI (`python run_api.py`).

**Spec:** `docs/superpowers/specs/2026-06-20-papermill-spa-phase2-frontend-design.md`

## Global Constraints

- **Buildless.** No npm/bundler/transpile. Only vendored `<script>`/`<link>` tags. New deps go in `interfaces/spa/vendor/`.
- **Windows-only workspace, no WSL.** All paths under `C:\Users\xndre\OneDrive\Claude\paper-assistant`. Use PowerShell for shell/git. Vendor downloads via `Invoke-WebRequest` — never `certutil`.
- **Auth:** token entered once → stored in `localStorage`; sent as `X-API-Token` header on all calls except the open `GET /api/health` and `POST /api/auth/check` (token validated in the **body**, returns `{ok}`).
- **All SSE uses `fetch` + `ReadableStream`** — `EventSource` cannot set headers or POST.
- **Serving:** SPA served by existing `StaticFiles(directory=spa, html=True)` mount at `/`. Do not modify `interfaces/api/app.py` mount logic.
- **Streamlit untouched.** `interfaces/streamlit_app.py` and `run_streamlit.py` must keep working; both UIs coexist.
- **Testing:** each view is verified with the installed **agent-browser** CLI against the live backend (no new Python/JS test framework). Dot-source `C:\Users\xndre\OneDrive\Claude\ai-agent\ab.ps1`, then `ab open/snapshot/click/fill/eval`. Quote refs: `ab click "@e45"`.
- **Git:** no `git add -A` (stage only task files); no Co-Authored-By / "Generated with" footers; `docs/` is gitignored → use `git add -f` for plan/spec; never chain `Set-Location` with git in one PowerShell line.
- **Backend run command (all test steps assume it is running):** `python run_api.py` → `http://127.0.0.1:8000`. The token is in `data/settings.json` key `api_token`.

## Endpoint Reference (verified against routers)

| Area | Method + Path | Body / Query | Returns |
|---|---|---|---|
| Auth | `POST /api/auth/check` | `{token}` | `{ok: bool}` |
| Health | `GET /api/health` | — | `{status:"ok"}` |
| Sources | `GET /api/sources` | — | `[{name, tree_indexed}]` |
| Sources | `POST /api/sources/ingest` | multipart `files[]` | `{job_id}` |
| Sources | `POST /api/sources/ingest-images` | multipart `files[]` | `{job_id}` |
| Sources | `DELETE /api/sources` | `?name=` | `{deleted}` |
| Sources | `POST /api/sources/reingest` | — | `{job_id}` |
| Sources | `POST /api/sources/tree` | `?name=` | `{job_id}` |
| Sources | `DELETE /api/sources/tree` | `?name=` | `{deleted_tree}` |
| Jobs | `GET /api/jobs/{id}` | — | job snapshot |
| Jobs | `GET /api/jobs/{id}/events` | — | SSE `progress`/`done`/`error` |
| Jobs | `DELETE /api/jobs/{id}` | — | `{status}` (409 if running) |
| Writing | `GET /api/outline` | — | `[{id,title,words}]` |
| Writing | `GET /api/sections` | — | `[{id,title,target_words,status}]` |
| Writing | `GET /api/sections/{id}` | — | `{id,title,text,status,updated_at}` (404 if none) |
| Writing | `PUT /api/sections/{id}` | `{text}` | `{saved}` |
| Writing | `POST /api/draft` | `{section_id,instructions}` | SSE `token`/`done{text,section_id}`/`error` |
| Writing | `POST /api/rewrite` | `{section_id,instructions}` | SSE (404 if no draft) |
| Versions | `GET /api/versions` | — | `[{version,filename,label,...}]` |
| Versions | `POST /api/versions` | `{label}` | version entry |
| Versions | `GET /api/versions/diff` | `?a=&b=` | `{diff}` |
| Chat | `POST /api/chat` | `{question,mode}` mode∈vector/tree/wiki | SSE `token`/`done{text}`/`error` |
| Retrieval | `POST /api/retrieve` | `{query,mode,source_filter?}` | `[chunk]` |
| Wiki | `POST /api/wiki/compile` | `{scope:"full"\|"doc",name?}` | `{job_id}` |
| Wiki | `GET /api/wiki/pages` | — | `{ "kind/slug": {title,kind,sources,...} }` |
| Wiki | `GET /api/wiki/estimate` | — | `{estimate}` |
| Wiki | `GET /api/wiki/pages/{kind}/{slug}` | — | `{markdown}` (404 if none) |
| Wiki | `GET /api/wiki/graph` | — | `{nodes:[{id,label,kind}], edges:[{source,target}]}` |
| Bibliography | `GET /api/refs` | — | `[{key,authors[],year,title,journal,...}]` |
| Bibliography | `POST /api/refs` | `{doi}` | ref entry |
| Bibliography | `DELETE /api/refs` | `?key=` | `{removed}` |
| Scanner | `GET /api/scanner/rules` | — | rules object |
| Scanner | `GET /api/scanner/allowlist` | — | `[hash,...]` (sorted) |
| Scanner | `POST /api/scanner/allowlist` | `{file_hash,filename,reason}` | `{added}` |
| Scanner | `DELETE /api/scanner/allowlist` | `?file_hash=` | `{removed}` |
| Scanner | `GET /api/scanner/quarantine` | — | `[filename,...]` |
| Scanner | `POST /api/scanner/quarantine/release` | `{file_hash}` | `{released_to}` |
| Export | `POST /api/export/docx` | — | docx file download |
| Settings | `GET /api/settings` | — | settings dict (secret keys = `"set"`/`"unset"`) |
| Settings | `PUT /api/settings` | partial dict | `{saved:true}` |

---

## Task 1: App shell, Alpine vendoring, router & store

**Files:**
- Create: `interfaces/spa/index.html`
- Create: `interfaces/spa/js/app.js`
- Create (download): `interfaces/spa/vendor/alpine.min.js`

**Interfaces:**
- Produces: global Alpine store `$store.app` with `{ route, token, ready, notifications, notify(level,msg), dismiss(id) }`; `route` is the current hash (e.g. `"/sources"`, default `"/"`). Nav items registered in `app.js` as `NAV = [{route, label, icon}]`. `index.html` exposes `<main>` with one `<section x-show="$store.app.route==='/<route>'">` per view.

- [ ] **Step 1: Vendor Alpine.js**

Run (PowerShell):
```powershell
Invoke-WebRequest -Uri "https://cdn.jsdelivr.net/npm/alpinejs@3.14.1/dist/cdn.min.js" -OutFile "C:\Users\xndre\OneDrive\Claude\paper-assistant\interfaces\spa\vendor\alpine.min.js"
```
Expected: file ~45KB created. Verify: `(Get-Item interfaces\spa\vendor\alpine.min.js).Length -gt 30000` → True.

- [ ] **Step 2: Write `index.html` shell**

```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>PaperMill</title>
  <link rel="stylesheet" href="style.css" />
</head>
<body x-data x-cloak>
  <!-- Auth gate (Task 2 fills logic) -->
  <template x-if="!$store.app.token">
    <div id="auth-gate"></div>
  </template>

  <!-- App -->
  <template x-if="$store.app.token">
    <div class="app-container">
      <aside class="sidebar">
        <div class="sidebar-header">
          <div class="brand-name">PaperMill</div>
          <div class="brand-sub">RAG authoring</div>
        </div>
        <nav class="nav-menu">
          <template x-for="item in $store.app.nav" :key="item.route">
            <a class="nav-item" :class="{active: $store.app.route===item.route}"
               :href="'#'+item.route">
              <i :data-lucide="item.icon"></i><span x-text="item.label"></span>
            </a>
          </template>
        </nav>
        <div class="sidebar-footer"><span class="copyright">PaperMill</span></div>
      </aside>

      <div class="main-content">
        <!-- toasts -->
        <div class="toast-stack">
          <template x-for="n in $store.app.notifications" :key="n.id">
            <div class="badge" :class="'badge-'+(n.level==='error'?'danger':n.level)"
                 x-text="n.message" @click="$store.app.dismiss(n.id)"></div>
          </template>
        </div>
        <main>
          <!-- VIEW SECTIONS: each later task inserts its own
               <section x-show="$store.app.route==='/x'" x-data="xView">…</section> here. -->
        </main>
      </div>
    </div>
  </template>

  <!-- VIEW SCRIPTS: each later task inserts its own <script src="js/views/x.js"></script>
       in this block, BEFORE js/app.js. api.js/auth.js are added in Task 2;
       chart.umd.min.js in Task 4; cytoscape.min.js in Task 8. -->
  <script src="js/app.js"></script>
  <script defer src="vendor/alpine.min.js"></script>
  <script src="vendor/lucide.min.js"></script>
</body>
</html>
```

**View integration convention (applies to every view task below):** each view task both (a) inserts its `<section …>` into `<main>` and (b) adds its `<script src="js/views/<name>.js"></script>` into the VIEW SCRIPTS block *before* `js/app.js`. This keeps `index.html` free of references to not-yet-created components, so each task's "no console errors" gate holds.

Add to `style.css` is NOT needed; but add a minimal `[x-cloak]{display:none}` and `.toast-stack` rule inline in `<head>`:
```html
<style>[x-cloak]{display:none!important}.toast-stack{position:fixed;top:1rem;right:1rem;z-index:9999;display:flex;flex-direction:column;gap:.5rem}</style>
```

- [ ] **Step 3: Write `js/app.js` (store + router + nav)**

```javascript
document.addEventListener('alpine:init', () => {
  Alpine.store('app', {
    token: localStorage.getItem('papermill_token') || '',
    ready: false,
    route: location.hash.slice(1) || '/',
    nav: [
      {route:'/',        label:'Dashboard',    icon:'layout-dashboard'},
      {route:'/sources', label:'Sources',      icon:'files'},
      {route:'/write',   label:'Writing',      icon:'pen-line'},
      {route:'/chat',    label:'Chat',         icon:'message-square'},
      {route:'/wiki',    label:'Wiki',         icon:'network'},
      {route:'/biblio',  label:'Bibliography', icon:'book-marked'},
      {route:'/scanner', label:'Scanner',      icon:'shield-check'},
      {route:'/export',  label:'Export',       icon:'download'},
      {route:'/settings',label:'Settings',     icon:'settings'},
    ],
    notifications: [],
    _nid: 0,
    notify(level, message) {
      const id = ++this._nid;
      this.notifications.push({id, level, message});
      setTimeout(() => this.dismiss(id), 6000);
    },
    dismiss(id) { this.notifications = this.notifications.filter(n => n.id !== id); },
    setToken(t) { this.token = t; if (t) localStorage.setItem('papermill_token', t); else localStorage.removeItem('papermill_token'); },
  });

  const apply = () => { Alpine.store('app').route = location.hash.slice(1) || '/'; if (window.lucide) lucide.createIcons(); };
  window.addEventListener('hashchange', apply);
  apply();
});
```

- [ ] **Step 4: Verify shell loads and routes (agent-browser)**

First set a token so the app shell renders (Task 2 builds the gate; for this task inject directly):
```powershell
. C:\Users\xndre\OneDrive\Claude\ai-agent\ab.ps1
$tok = (Get-Content C:\Users\xndre\OneDrive\Claude\paper-assistant\data\settings.json | ConvertFrom-Json).api_token
ab open "http://127.0.0.1:8000/"
ab eval "localStorage.setItem('papermill_token','$tok'); location.reload()"
ab snapshot
```
Expected: snapshot shows the sidebar with 9 nav items (Dashboard…Settings). Then:
```powershell
ab eval "location.hash='#/sources'"
ab snapshot
```
Expected: the `Sources` nav item has class `active` (route switched). No JS console errors.

- [ ] **Step 5: Commit**

```powershell
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" add interfaces/spa/index.html interfaces/spa/js/app.js interfaces/spa/vendor/alpine.min.js
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" commit -m "spa: app shell, Alpine vendoring, router and store"
```

---

## Task 2: API client + auth gate

**Files:**
- Create: `interfaces/spa/js/api.js`
- Create: `interfaces/spa/js/auth.js`

**Interfaces:**
- Consumes: `$store.app` (`token`, `setToken`, `notify`).
- Produces:
  - `window.API.req(method, path, body?)` → Promise<parsed JSON>. Injects `X-API-Token`. On non-2xx throws `ApiError` with `{status, detail, report}`. On 401 calls `Alpine.store('app').setToken('')`.
  - `window.API.upload(path, files)` → Promise<JSON> (multipart for `File[]`).
  - `window.ApiError` class.
  - `Alpine.data('authGate', …)` mounted into `#auth-gate`.

- [ ] **Step 1: Write `js/api.js`**

```javascript
class ApiError extends Error {
  constructor(status, detail, report) { super(detail || ('HTTP '+status)); this.status=status; this.detail=detail; this.report=report; }
}
window.ApiError = ApiError;

function _headers(json=true) {
  const h = {'X-API-Token': (window.Alpine ? Alpine.store('app').token : '')};
  if (json) h['Content-Type'] = 'application/json';
  return h;
}

async function _handle(res) {
  if (res.status === 401) { if (window.Alpine) Alpine.store('app').setToken(''); throw new ApiError(401, 'Unauthorized'); }
  const ct = res.headers.get('content-type') || '';
  const data = ct.includes('application/json') ? await res.json() : await res.text();
  if (!res.ok) throw new ApiError(res.status, (data && data.detail) || String(data), data && data.report);
  return data;
}

window.API = {
  ApiError,
  async req(method, path, body) {
    const res = await fetch(path, {method, headers: _headers(!!body), body: body ? JSON.stringify(body) : undefined});
    return _handle(res);
  },
  async upload(path, files) {
    const fd = new FormData();
    for (const f of files) fd.append('files', f);
    const res = await fetch(path, {method:'POST', headers:{'X-API-Token': Alpine.store('app').token}, body: fd});
    return _handle(res);
  },
};
```

- [ ] **Step 2: Write `js/auth.js`**

```javascript
document.addEventListener('alpine:init', () => {
  Alpine.data('authGate', () => ({
    value: '', error: '', busy: false,
    async submit() {
      this.error=''; this.busy=true;
      try {
        const r = await fetch('/api/auth/check', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({token: this.value})});
        const d = await r.json();
        if (d.ok) { Alpine.store('app').setToken(this.value); }
        else { this.error = 'Invalid token.'; }
      } catch(e) { this.error = 'Could not reach the server.'; }
      finally { this.busy=false; }
    },
  }));
});
```

- [ ] **Step 3: Wire the gate markup + script tags in `index.html`**

Add these two tags to the VIEW SCRIPTS block, before `js/app.js`:
```html
<script src="js/api.js"></script>
<script src="js/auth.js"></script>
```
Then replace the `<div id="auth-gate"></div>` placeholder with:
```html
<div class="auth-screen" x-data="authGate">
  <div class="card">
    <div class="card-header"><div class="card-title-group"><h3>PaperMill</h3></div></div>
    <div class="card-body">
      <p class="auth-hint">Enter your API token to continue.</p>
      <div class="auth-input-row">
        <input type="password" x-model="value" @keydown.enter="submit()" placeholder="API token" />
        <button class="btn btn-primary" @click="submit()" :disabled="busy">Unlock</button>
      </div>
      <p class="auth-error" x-show="error" x-text="error"></p>
      <p class="api-security-notice">The token is stored in this browser's localStorage so you stay signed in. Clear it by signing out or clearing site data.</p>
    </div>
  </div>
</div>
```

- [ ] **Step 4: Verify auth flow (agent-browser)**

```powershell
. C:\Users\xndre\OneDrive\Claude\ai-agent\ab.ps1
ab open "http://127.0.0.1:8000/"
ab eval "localStorage.removeItem('papermill_token'); location.reload()"
ab snapshot
```
Expected: auth screen with token input + unlock button (no sidebar). Then test wrong token:
```powershell
ab fill "<input ref from snapshot>" "wrong-token"
ab click "<unlock button ref>"
ab snapshot
```
Expected: `.auth-error` text "Invalid token." visible. Then correct token:
```powershell
$tok = (Get-Content C:\Users\xndre\OneDrive\Claude\paper-assistant\data\settings.json | ConvertFrom-Json).api_token
ab fill "<input ref>" "$tok"
ab click "<unlock button ref>"
ab snapshot
```
Expected: sidebar with 9 nav items now visible (token accepted, app rendered).

- [ ] **Step 5: Commit**

```powershell
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" add interfaces/spa/js/api.js interfaces/spa/js/auth.js interfaces/spa/index.html
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" commit -m "spa: API client and token auth gate"
```

---

## Task 3: SSE helpers (token streams + job events)

**Files:**
- Modify: `interfaces/spa/js/api.js` (append SSE helpers)

**Interfaces:**
- Produces on `window.API`:
  - `parseSSEBuffer(buffer) -> {events:[{event,data}], rest:string}` — pure parser splitting on `\n\n`, parsing `event:`/`data:` lines, JSON-parsing data. Exported for testing.
  - `streamTokens(path, body, {onToken, onDone, onError, signal})` — POST + ReadableStream; calls `onToken(deltaString)` per `token` frame (`data.t`), `onDone(payload)` on `done`, `onError(msg)` on `error` frame or thrown error.
  - `streamJob(jobId, {onProgress, onDone, onError})` — GET `/api/jobs/{id}/events`; `onProgress({current,total,message})`, `onDone(result)` (from `data.result`), `onError(msg)`.

- [ ] **Step 1: Append SSE helpers to `js/api.js`**

```javascript
(function() {
  function parseSSEBuffer(buffer) {
    const events = [];
    let idx;
    while ((idx = buffer.indexOf('\n\n')) !== -1) {
      const raw = buffer.slice(0, idx); buffer = buffer.slice(idx + 2);
      let ev = 'message', data = '';
      for (const line of raw.split('\n')) {
        if (line.startsWith('event:')) ev = line.slice(6).trim();
        else if (line.startsWith('data:')) data += line.slice(5).trim();
      }
      let parsed = data;
      try { parsed = JSON.parse(data); } catch (_) {}
      events.push({event: ev, data: parsed});
    }
    return {events, rest: buffer};
  }
  window.API.parseSSEBuffer = parseSSEBuffer;

  async function _consume(res, handlers) {
    if (res.status === 401) { Alpine.store('app').setToken(''); throw new ApiError(401, 'Unauthorized'); }
    if (!res.ok) { let d; try { d = await res.json(); } catch(_) {} throw new ApiError(res.status, (d&&d.detail)||('HTTP '+res.status), d&&d.report); }
    const reader = res.body.getReader(); const dec = new TextDecoder(); let buf = '';
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream:true});
      const {events, rest} = parseSSEBuffer(buf); buf = rest;
      for (const e of events) handlers(e);
    }
  }

  window.API.streamTokens = async function(path, body, {onToken, onDone, onError, signal} = {}) {
    try {
      const res = await fetch(path, {method:'POST', headers:_sseHeaders(), body: JSON.stringify(body), signal});
      await _consume(res, (e) => {
        if (e.event === 'token' && onToken) onToken(e.data.t || '');
        else if (e.event === 'done' && onDone) onDone(e.data);
        else if (e.event === 'error' && onError) onError(e.data && e.data.message);
      });
    } catch (err) { if (err.name !== 'AbortError' && onError) onError(err.detail || err.message); }
  };

  window.API.streamJob = async function(jobId, {onProgress, onDone, onError} = {}) {
    try {
      const res = await fetch(`/api/jobs/${jobId}/events`, {headers:_sseHeaders()});
      await _consume(res, (e) => {
        if (e.event === 'progress' && onProgress) onProgress(e.data);
        else if (e.event === 'done' && onDone) onDone(e.data && e.data.result);
        else if (e.event === 'error' && onError) onError(typeof e.data==='string'?e.data:(e.data&&e.data.message));
      });
    } catch (err) { if (onError) onError(err.detail || err.message); }
  };

  function _sseHeaders() { return {'X-API-Token': Alpine.store('app').token, 'Content-Type':'application/json'}; }
})();
```

- [ ] **Step 2: Verify the pure parser (agent-browser eval)**

```powershell
. C:\Users\xndre\OneDrive\Claude\ai-agent\ab.ps1
ab open "http://127.0.0.1:8000/"
ab eval "JSON.stringify(API.parseSSEBuffer('event: token\ndata: {\"t\":\"He\"}\n\nevent: token\ndata: {\"t\":\"llo\"}\n\nevent: don').events)"
```
Expected output: `[{"event":"token","data":{"t":"He"}},{"event":"token","data":{"t":"llo"}}]` (the partial `don` frame stays in `rest`, not emitted).

- [ ] **Step 3: Verify job streaming end-to-end via reingest (agent-browser eval)**

```powershell
ab eval "(async()=>{const r=await API.req('POST','/api/sources/reingest');let last=null;await API.streamJob(r.job_id,{onProgress:p=>last=p,onDone:()=>window.__done=true,onError:e=>window.__err=e});return JSON.stringify({last, done:window.__done, err:window.__err});})()"
```
Expected: resolves with a `last` progress object and `done:true` (or `err` null). Confirms `streamJob` consumes a real job SSE stream. (Reingest is safe — it re-processes already-ingested PDFs.)

- [ ] **Step 4: Commit**

```powershell
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" add interfaces/spa/js/api.js
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" commit -m "spa: SSE helpers for token streams and job events"
```

---

## Task 4: Dashboard view

**Files:**
- Create: `interfaces/spa/js/views/dashboard.js`
- Modify: `interfaces/spa/index.html` (fill the `#/` section markup)

**Interfaces:**
- Consumes: `API.req`, Chart.js (`window.Chart`).
- Produces: `Alpine.data('dashboardView', …)` with `{ stats:{sources,sections,wikiPages}, statusCounts, load(), mountChart(), destroyChart() }`.

- [ ] **Step 1: Add Chart.js script tag to `index.html`**

In the `<script>` block (before `app.js`), add: `<script src="vendor/chart.umd.min.js"></script>`

- [ ] **Step 2: Write `js/views/dashboard.js`**

```javascript
document.addEventListener('alpine:init', () => {
  Alpine.data('dashboardView', () => ({
    stats: {sources:0, sections:0, wikiPages:0},
    statusCounts: {},
    _chart: null,
    init() {
      this.$watch('$store.app.route', (r) => { if (r === '/') this.load(); else this.destroyChart(); });
      if (this.$store.app.route === '/') this.load();
    },
    async load() {
      try {
        const [sources, sections, pages] = await Promise.all([
          API.req('GET','/api/sources'), API.req('GET','/api/sections'), API.req('GET','/api/wiki/pages'),
        ]);
        this.stats = {sources: sources.length, sections: sections.length, wikiPages: Object.keys(pages).length};
        const counts = {}; for (const s of sections) counts[s.status] = (counts[s.status]||0)+1;
        this.statusCounts = counts;
        this.$nextTick(() => this.mountChart());
      } catch(e) { this.$store.app.notify('error', 'Dashboard load failed: '+e.message); }
    },
    mountChart() {
      const el = this.$refs.statusChart; if (!el || !window.Chart) return;
      this.destroyChart();
      this._chart = new Chart(el, {type:'doughnut', data:{labels:Object.keys(this.statusCounts), datasets:[{data:Object.values(this.statusCounts)}]}, options:{plugins:{legend:{position:'bottom'}}}});
    },
    destroyChart() { if (this._chart) { this._chart.destroy(); this._chart = null; } },
  }));
});
```

- [ ] **Step 3: Fill the `#/` section in `index.html`**

Add `<script src="js/views/dashboard.js"></script>` to the VIEW SCRIPTS block (before `js/app.js`), then insert this `<section>` into `<main>`:

```html
<section x-show="$store.app.route==='/'" x-data="dashboardView">
  <div class="main-header"><div class="header-title"><h1>Dashboard</h1><p>Overview of your paper</p></div></div>
  <div class="dashboard-layout">
    <div class="card"><div class="card-body"><div class="brand-name" x-text="stats.sources"></div><div>Sources</div></div></div>
    <div class="card"><div class="card-body"><div class="brand-name" x-text="stats.sections"></div><div>Sections</div></div></div>
    <div class="card"><div class="card-body"><div class="brand-name" x-text="stats.wikiPages"></div><div>Wiki pages</div></div></div>
    <div class="card chart-box"><div class="card-header"><div class="card-title">Sections by status</div></div>
      <div class="card-body"><canvas x-ref="statusChart"></canvas></div></div>
  </div>
</section>
```

- [ ] **Step 4: Verify (agent-browser)**

```powershell
. C:\Users\xndre\OneDrive\Claude\ai-agent\ab.ps1
ab open "http://127.0.0.1:8000/#/"
ab snapshot
```
Expected: three stat cards showing numbers (sources/sections/wiki counts matching the backend) and a doughnut canvas. Verify counts via:
```powershell
ab eval "(async()=>{const s=await API.req('GET','/api/sources');return s.length;})()"
```
Expected: matches the "Sources" card number.

- [ ] **Step 5: Commit**

```powershell
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" add interfaces/spa/js/views/dashboard.js interfaces/spa/index.html
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" commit -m "spa: dashboard view with stats and status chart"
```

---

## Task 5: Sources view (upload, list, jobs, tree)

**Files:**
- Create: `interfaces/spa/js/views/sources.js`
- Modify: `interfaces/spa/index.html` (fill the `#/sources` section)

**Interfaces:**
- Consumes: `API.req`, `API.upload`, `API.streamJob`, `$store.app.notify`.
- Produces: `Alpine.data('sourcesView', …)` with `{ sources, staged, progress, load(), stage(files), ingest(), reingest(), del(name), buildTree(name), delTree(name) }`.

- [ ] **Step 1: Write `js/views/sources.js`**

```javascript
document.addEventListener('alpine:init', () => {
  Alpine.data('sourcesView', () => ({
    sources: [], staged: [], progress: null,
    init() { this.$watch('$store.app.route', r => { if (r==='/sources') this.load(); }); if (this.$store.app.route==='/sources') this.load(); },
    async load() { try { this.sources = await API.req('GET','/api/sources'); } catch(e){ this.$store.app.notify('error', e.message); } },
    stage(fileList) { this.staged = Array.from(fileList); },
    async ingest() {
      if (!this.staged.length) return;
      try {
        const {job_id} = await API.upload('/api/sources/ingest', this.staged);
        this.staged = []; this._track(job_id, 'Ingest');
      } catch(e){ this.$store.app.notify('error', e.message); }
    },
    async reingest() { try { const {job_id} = await API.req('POST','/api/sources/reingest'); this._track(job_id,'Reingest'); } catch(e){ this.$store.app.notify('error', e.message); } },
    async buildTree(name) { try { const {job_id} = await API.req('POST','/api/sources/tree?name='+encodeURIComponent(name)); this._track(job_id,'Tree '+name); } catch(e){ this.$store.app.notify('error', e.message); } },
    async delTree(name) { try { await API.req('DELETE','/api/sources/tree?name='+encodeURIComponent(name)); this.load(); } catch(e){ this.$store.app.notify('error', e.message); } },
    async del(name) { try { await API.req('DELETE','/api/sources?name='+encodeURIComponent(name)); this.load(); } catch(e){ this.$store.app.notify('error', e.message); } },
    _track(jobId, label) {
      this.progress = {label, current:0, total:0, message:'starting'};
      API.streamJob(jobId, {
        onProgress: p => this.progress = {label, ...p},
        onDone: () => { this.progress = null; this.$store.app.notify('success', label+' complete'); this.load(); },
        onError: m => { this.progress = null; this.$store.app.notify('error', label+' failed: '+m); },
      });
    },
  }));
});
```

- [ ] **Step 2: Fill the `#/sources` section in `index.html`**

Add `<script src="js/views/sources.js"></script>` to the VIEW SCRIPTS block (before `js/app.js`), then insert this `<section>` into `<main>`:

```html
<section x-show="$store.app.route==='/sources'" x-data="sourcesView">
  <div class="main-header"><div class="header-title"><h1>Sources</h1><p>Ingested documents</p></div>
    <div class="header-actions"><button class="btn btn-secondary" @click="reingest()">Reingest all</button></div></div>

  <div class="card">
    <div class="card-body">
      <div class="dropzone" @dragover.prevent @drop.prevent="stage($event.dataTransfer.files)" @click="$refs.fileInput.click()">
        <input type="file" multiple accept="application/pdf" x-ref="fileInput" style="display:none" @change="stage($event.target.files)" />
        <div class="dropzone-content">Drop PDFs here or click to choose</div>
      </div>
      <template x-if="staged.length">
        <div class="staged-items-table-wrapper">
          <template x-for="f in staged" :key="f.name"><div x-text="f.name"></div></template>
          <button class="btn btn-primary" @click="ingest()">Ingest <span x-text="staged.length"></span> file(s)</button>
        </div>
      </template>
    </div>
  </div>

  <template x-if="progress">
    <div class="card"><div class="card-body">
      <div x-text="progress.label + ': ' + progress.message"></div>
      <progress :value="progress.current" :max="progress.total||1"></progress>
    </div></div>
  </template>

  <div class="table-card">
    <table class="data-table">
      <thead><tr><th>Name</th><th>Tree index</th><th></th></tr></thead>
      <tbody>
        <template x-for="s in sources" :key="s.name">
          <tr>
            <td class="cell-path" x-text="s.name"></td>
            <td><span class="badge" :class="s.tree_indexed?'badge-success':'badge-warning'" x-text="s.tree_indexed?'indexed':'none'"></span></td>
            <td>
              <button class="btn btn-sm" x-show="!s.tree_indexed" @click="buildTree(s.name)">Build tree</button>
              <button class="btn btn-sm" x-show="s.tree_indexed" @click="delTree(s.name)">Drop tree</button>
              <button class="btn btn-sm btn-remove-staged" @click="del(s.name)">Delete</button>
            </td>
          </tr>
        </template>
      </tbody>
    </table>
  </div>
</section>
```

- [ ] **Step 3: Verify (agent-browser)**

```powershell
. C:\Users\xndre\OneDrive\Claude\ai-agent\ab.ps1
ab open "http://127.0.0.1:8000/#/sources"
ab snapshot
```
Expected: dropzone + a data-table listing existing sources with tree-index badges. Confirm the row count matches:
```powershell
ab eval "document.querySelectorAll('#/sources, section [class*=data-table] tbody tr').length"
```
Expected: equals `(await API.req('GET','/api/sources')).length`. (Upload is exercised in the final review; a live small-PDF upload can be done here if a sample PDF is available under `data/pdfs`.)

- [ ] **Step 4: Commit**

```powershell
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" add interfaces/spa/js/views/sources.js interfaces/spa/index.html
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" commit -m "spa: sources view with upload, jobs and tree index"
```

---

## Task 6: Writing view (sections, draft/rewrite streaming, save)

**Files:**
- Create: `interfaces/spa/js/views/writing.js`
- Modify: `interfaces/spa/index.html` (fill the `#/write` section)

**Interfaces:**
- Consumes: `API.req`, `API.streamTokens`, `$store.app.notify`.
- Produces: `Alpine.data('writingView', …)` with `{ sections, current, text, instructions, streaming, abort, load(), select(id), draft(), rewrite(), save() }`.

- [ ] **Step 1: Write `js/views/writing.js`**

```javascript
document.addEventListener('alpine:init', () => {
  Alpine.data('writingView', () => ({
    sections: [], current: null, text: '', instructions: '', streaming: false, _abort: null,
    init() { this.$watch('$store.app.route', r => { if (r==='/write') this.load(); }); if (this.$store.app.route==='/write') this.load(); },
    async load() { try { this.sections = await API.req('GET','/api/sections'); } catch(e){ this.$store.app.notify('error', e.message); } },
    async select(id) {
      this.current = id;
      try { const sec = await API.req('GET','/api/sections/'+id); this.text = sec.text || ''; }
      catch(e) { if (e.status===404) this.text=''; else this.$store.app.notify('error', e.message); }
    },
    _stream(path) {
      if (!this.current) { this.$store.app.notify('error','Select a section first'); return; }
      this.streaming = true; this.text = ''; this._abort = new AbortController();
      API.streamTokens(path, {section_id: this.current, instructions: this.instructions}, {
        signal: this._abort.signal,
        onToken: t => this.text += t,
        onDone: payload => { this.streaming=false; if (payload && payload.text) this.text = payload.text; this.$store.app.notify('success','Done'); this.load(); },
        onError: m => { this.streaming=false; this.$store.app.notify('error', m); },
      });
    },
    draft() { this._stream('/api/draft'); },
    rewrite() { this._stream('/api/rewrite'); },
    abort() { if (this._abort) this._abort.abort(); this.streaming=false; },
    async save() { try { await API.req('PUT','/api/sections/'+this.current, {text: this.text}); this.$store.app.notify('success','Saved'); this.load(); } catch(e){ this.$store.app.notify('error', e.message); } },
  }));
});
```

- [ ] **Step 2: Fill the `#/write` section in `index.html`**

Add `<script src="js/views/writing.js"></script>` to the VIEW SCRIPTS block (before `js/app.js`), then insert this `<section>` into `<main>`:

```html
<section x-show="$store.app.route==='/write'" x-data="writingView">
  <div class="main-header"><div class="header-title"><h1>Writing</h1><p>Draft and refine sections</p></div></div>
  <div class="po-generator-layout">
    <div class="card">
      <div class="card-header"><div class="card-title">Sections</div></div>
      <div class="card-body">
        <template x-for="s in sections" :key="s.id">
          <button class="chat-topic-btn" :class="{active: current===s.id}" @click="select(s.id)">
            <span x-text="s.title"></span>
            <span class="badge" :class="s.status==='empty'?'badge-warning':'badge-success'" x-text="s.status"></span>
          </button>
        </template>
      </div>
    </div>
    <div class="card">
      <div class="card-header"><div class="card-title" x-text="current||'No section selected'"></div>
        <div class="header-actions">
          <input x-model="instructions" placeholder="Instructions (optional)" />
          <button class="btn btn-secondary" @click="draft()" :disabled="streaming">Draft</button>
          <button class="btn btn-secondary" @click="rewrite()" :disabled="streaming">Rewrite</button>
          <button class="btn btn-danger" x-show="streaming" @click="abort()">Stop</button>
          <button class="btn btn-primary" @click="save()" :disabled="streaming">Save</button>
        </div>
      </div>
      <div class="card-body"><textarea class="content-body" x-model="text" rows="24" style="width:100%"></textarea></div>
    </div>
  </div>
</section>
```

- [ ] **Step 3: Verify streaming (agent-browser)**

```powershell
. C:\Users\xndre\OneDrive\Claude\ai-agent\ab.ps1
ab open "http://127.0.0.1:8000/#/write"
ab snapshot
```
Expected: section list (Introduction, etc.) + editor. Click a section, then Draft:
```powershell
ab click "<a section button ref>"
ab click "<Draft button ref>"
ab snapshot
```
Expected: the textarea fills with streamed text within a few seconds (tokens appended live). Then verify persistence:
```powershell
ab eval "(async()=>{const s=await API.req('GET','/api/sections');return s.find(x=>x.status!=='empty')?.status;})()"
```
Expected: at least one section now has status `draft`. (Requires a working LLM provider/model per `data/settings.json`.)

- [ ] **Step 4: Commit**

```powershell
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" add interfaces/spa/js/views/writing.js interfaces/spa/index.html
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" commit -m "spa: writing view with draft/rewrite streaming and save"
```

---

## Task 7: Chat view (streaming + mode + retrieval inspect)

**Files:**
- Create: `interfaces/spa/js/views/chat.js`
- Modify: `interfaces/spa/index.html` (fill the `#/chat` section)

**Interfaces:**
- Consumes: `API.req`, `API.streamTokens`.
- Produces: `Alpine.data('chatView', …)` with `{ messages, input, mode, streaming, send(), inspect() }`.

- [ ] **Step 1: Write `js/views/chat.js`**

```javascript
document.addEventListener('alpine:init', () => {
  Alpine.data('chatView', () => ({
    messages: [], input: '', mode: 'vector', streaming: false, chunks: [],
    send() {
      const q = this.input.trim(); if (!q || this.streaming) return;
      this.messages.push({role:'user', text:q});
      const a = {role:'assistant', text:''}; this.messages.push(a);
      this.input=''; this.streaming=true;
      API.streamTokens('/api/chat', {question:q, mode:this.mode}, {
        onToken: t => a.text += t,
        onDone: () => this.streaming=false,
        onError: m => { this.streaming=false; this.$store.app.notify('error', m); },
      });
    },
    async inspect() {
      const q = this.input.trim(); if (!q) return;
      try { this.chunks = await API.req('POST','/api/retrieve', {query:q, mode:this.mode}); }
      catch(e){ this.$store.app.notify('error', e.message); }
    },
  }));
});
```

- [ ] **Step 2: Fill the `#/chat` section in `index.html`**

Add `<script src="js/views/chat.js"></script>` to the VIEW SCRIPTS block (before `js/app.js`), then insert this `<section>` into `<main>`:

```html
<section x-show="$store.app.route==='/chat'" x-data="chatView">
  <div class="main-header"><div class="header-title"><h1>Chat</h1><p>Ask across your sources</p></div></div>
  <div class="chat-layout">
    <div class="chat-main-card">
      <div class="chat-messages-log">
        <template x-for="(m,i) in messages" :key="i">
          <div :class="m.role==='user'?'chat-rail-label':'chat-pending'"><span x-text="m.text"></span></div>
        </template>
      </div>
      <div class="chat-input-bar">
        <select x-model="mode"><option value="vector">Vector</option><option value="tree">Tree</option><option value="wiki">Wiki</option></select>
        <input x-model="input" @keydown.enter="send()" placeholder="Ask a question…" />
        <button class="btn btn-secondary" @click="inspect()">Inspect</button>
        <button class="btn btn-primary" @click="send()" :disabled="streaming">Send</button>
      </div>
    </div>
    <div class="chat-sidebar-panel">
      <div class="chat-rail-label">Retrieved chunks</div>
      <template x-for="(c,i) in chunks" :key="i">
        <div class="cs-hit"><div class="cs-hit-file" x-text="c.source_pdf"></div><div class="cs-hit-code" x-text="c.text"></div></div>
      </template>
    </div>
  </div>
</section>
```

- [ ] **Step 3: Verify (agent-browser)**

```powershell
. C:\Users\xndre\OneDrive\Claude\ai-agent\ab.ps1
ab open "http://127.0.0.1:8000/#/chat"
ab fill "<input ref>" "What is this corpus about?"
ab click "<Send button ref>"
ab snapshot
```
Expected: a user bubble + an assistant bubble that fills with streamed tokens. Then test Inspect:
```powershell
ab click "<Inspect button ref>"
ab snapshot
```
Expected: the right panel lists retrieved chunks (`cs-hit` cards with source filenames).

- [ ] **Step 4: Commit**

```powershell
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" add interfaces/spa/js/views/chat.js interfaces/spa/index.html
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" commit -m "spa: chat view with streaming, mode toggle and retrieval inspect"
```

---

## Task 8: Wiki view (pages, compile job, markdown, Cytoscape graph)

**Files:**
- Create: `interfaces/spa/js/views/wiki.js`
- Modify: `interfaces/spa/index.html` (fill the `#/wiki` section)

**Interfaces:**
- Consumes: `API.req`, `API.streamJob`, Cytoscape (`window.cytoscape`).
- Produces: `Alpine.data('wikiView', …)` with `{ pages, estimate, pageMarkdown, progress, load(), compile(), openPage(kind,slug), mountGraph(), destroyGraph() }`.

- [ ] **Step 1: Add Cytoscape script tag to `index.html`**

In the `<script>` block, add: `<script src="vendor/cytoscape.min.js"></script>`

- [ ] **Step 2: Write `js/views/wiki.js`**

```javascript
document.addEventListener('alpine:init', () => {
  Alpine.data('wikiView', () => ({
    pages: {}, estimate: null, pageMarkdown: '', progress: null, _cy: null,
    init() { this.$watch('$store.app.route', r => { if (r==='/wiki') this.load(); else this.destroyGraph(); }); if (this.$store.app.route==='/wiki') this.load(); },
    async load() {
      try {
        this.pages = await API.req('GET','/api/wiki/pages');
        const g = await API.req('GET','/api/wiki/graph');
        this.$nextTick(() => this.mountGraph(g));
      } catch(e){ this.$store.app.notify('error', e.message); }
    },
    async getEstimate() { try { const r = await API.req('GET','/api/wiki/estimate'); this.estimate = r.estimate; } catch(e){ this.$store.app.notify('error', e.message); } },
    async compile() {
      try {
        const {job_id} = await API.req('POST','/api/wiki/compile', {scope:'full'});
        this.progress = {current:0,total:0,message:'starting'};
        API.streamJob(job_id, {
          onProgress: p => this.progress = p,
          onDone: () => { this.progress=null; this.$store.app.notify('success','Wiki compiled'); this.load(); },
          onError: m => { this.progress=null; this.$store.app.notify('error', m); },
        });
      } catch(e){ this.$store.app.notify('error', e.message); }
    },
    async openPage(kind, slug) { try { const r = await API.req('GET',`/api/wiki/pages/${kind}/${slug}`); this.pageMarkdown = r.markdown; } catch(e){ this.$store.app.notify('error', e.message); } },
    mountGraph(g) {
      const el = this.$refs.graph; if (!el || !window.cytoscape) return;
      this.destroyGraph();
      this._cy = cytoscape({
        container: el,
        elements: [
          ...g.nodes.map(n => ({data:{id:n.id, label:n.label, kind:n.kind}})),
          ...g.edges.map(e => ({data:{source:e.source, target:e.target}})),
        ],
        style: [{selector:'node', style:{'label':'data(label)'}}, {selector:'edge', style:{'curve-style':'bezier','target-arrow-shape':'triangle'}}],
        layout: {name:'cose'},
      });
      this._cy.on('tap','node', evt => { const id = evt.target.id(); const meta = this.pages['concepts/'+id] ? 'concepts' : 'entities'; this.openPage(meta, id); });
    },
    destroyGraph() { if (this._cy) { this._cy.destroy(); this._cy = null; } },
  }));
});
```

- [ ] **Step 3: Fill the `#/wiki` section in `index.html`**

Add `<script src="js/views/wiki.js"></script>` to the VIEW SCRIPTS block (before `js/app.js`), then insert this `<section>` into `<main>`:

```html
<section x-show="$store.app.route==='/wiki'" x-data="wikiView">
  <div class="main-header"><div class="header-title"><h1>Knowledge Wiki</h1><p>Compiled concept &amp; entity graph</p></div>
    <div class="header-actions">
      <button class="btn btn-secondary" @click="getEstimate()">Estimate</button>
      <span x-show="estimate!==null" x-text="'~'+estimate+' calls'"></span>
      <button class="btn btn-primary" @click="compile()">Compile / Refresh</button>
    </div></div>
  <template x-if="progress"><div class="card"><div class="card-body"><div x-text="progress.message"></div><progress :value="progress.current" :max="progress.total||1"></progress></div></div></template>
  <div class="dashboard-layout">
    <div class="card"><div class="card-header"><div class="card-title">Graph</div></div>
      <div class="card-body"><div x-ref="graph" style="height:480px"></div></div></div>
    <div class="card"><div class="card-header"><div class="card-title">Page</div></div>
      <div class="card-body"><pre class="docs-pre" x-text="pageMarkdown || 'Click a node to view its page.'"></pre></div></div>
  </div>
</section>
```

- [ ] **Step 4: Verify (agent-browser)**

```powershell
. C:\Users\xndre\OneDrive\Claude\ai-agent\ab.ps1
ab open "http://127.0.0.1:8000/#/wiki"
ab snapshot
```
Expected: a Cytoscape graph canvas renders with nodes (if a wiki has been compiled; if empty, an empty graph + working Compile button). Verify the graph object exists:
```powershell
ab eval "(async()=>{const g=await API.req('GET','/api/wiki/graph');return JSON.stringify({nodes:g.nodes.length, edges:g.edges.length});})()"
```
Expected: node/edge counts (≥0). If nodes exist, clicking one populates the page markdown panel.

- [ ] **Step 5: Commit**

```powershell
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" add interfaces/spa/js/views/wiki.js interfaces/spa/index.html
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" commit -m "spa: wiki view with compile job, markdown and Cytoscape graph"
```

---

## Task 9: Bibliography view

**Files:**
- Create: `interfaces/spa/js/views/bibliography.js`
- Modify: `interfaces/spa/index.html` (fill the `#/biblio` section)

**Interfaces:**
- Consumes: `API.req`.
- Produces: `Alpine.data('biblioView', …)` with `{ refs, doi, busy, load(), add(), del(key) }`. **Endpoints are `/api/refs`** (not `/api/bibliography`).

- [ ] **Step 1: Write `js/views/bibliography.js`**

```javascript
document.addEventListener('alpine:init', () => {
  Alpine.data('biblioView', () => ({
    refs: [], doi: '', busy: false,
    init() { this.$watch('$store.app.route', r => { if (r==='/biblio') this.load(); }); if (this.$store.app.route==='/biblio') this.load(); },
    async load() { try { this.refs = await API.req('GET','/api/refs'); } catch(e){ this.$store.app.notify('error', e.message); } },
    async add() {
      const doi = this.doi.trim(); if (!doi) return;
      this.busy=true;
      try { await API.req('POST','/api/refs', {doi}); this.doi=''; this.$store.app.notify('success','Added'); this.load(); }
      catch(e){ this.$store.app.notify('error', e.message); }
      finally { this.busy=false; }
    },
    async del(key) { try { await API.req('DELETE','/api/refs?key='+encodeURIComponent(key)); this.load(); } catch(e){ this.$store.app.notify('error', e.message); } },
  }));
});
```

- [ ] **Step 2: Fill the `#/biblio` section in `index.html`**

Add `<script src="js/views/bibliography.js"></script>` to the VIEW SCRIPTS block (before `js/app.js`), then insert this `<section>` into `<main>`:

```html
<section x-show="$store.app.route==='/biblio'" x-data="biblioView">
  <div class="main-header"><div class="header-title"><h1>Bibliography</h1><p>References by DOI</p></div>
    <div class="header-actions"><input x-model="doi" placeholder="10.xxxx/yyyy" @keydown.enter="add()" />
      <button class="btn btn-primary" @click="add()" :disabled="busy">Add</button></div></div>
  <div class="table-card"><table class="data-table">
    <thead><tr><th>Key</th><th>Title</th><th>Year</th><th></th></tr></thead>
    <tbody>
      <template x-for="r in refs" :key="r.key">
        <tr><td x-text="r.key"></td><td class="cell-text" x-text="r.title"></td><td x-text="r.year"></td>
          <td><button class="btn btn-sm btn-remove-staged" @click="del(r.key)">Remove</button></td></tr>
      </template>
    </tbody>
  </table></div>
</section>
```

- [ ] **Step 3: Verify (agent-browser)**

```powershell
. C:\Users\xndre\OneDrive\Claude\ai-agent\ab.ps1
ab open "http://127.0.0.1:8000/#/biblio"
ab snapshot
```
Expected: references table (may be empty) + DOI input. Optionally add a known DOI:
```powershell
ab fill "<doi input ref>" "10.1038/nphys1170"
ab click "<Add button ref>"
ab snapshot
```
Expected: a new row appears (or an error toast if offline/DOI unresolvable — the network path to crossref must be reachable). Remove it to leave state clean.

- [ ] **Step 4: Commit**

```powershell
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" add interfaces/spa/js/views/bibliography.js interfaces/spa/index.html
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" commit -m "spa: bibliography view (refs add/list/remove)"
```

---

## Task 10: Scanner view

**Files:**
- Create: `interfaces/spa/js/views/scanner.js`
- Modify: `interfaces/spa/index.html` (fill the `#/scanner` section)

**Interfaces:**
- Consumes: `API.req`.
- Produces: `Alpine.data('scannerView', …)` with `{ rules, allowlist, quarantine, allow:{file_hash,filename,reason}, load(), addAllow(), removeAllow(hash), release(hash) }`.

- [ ] **Step 1: Write `js/views/scanner.js`**

```javascript
document.addEventListener('alpine:init', () => {
  Alpine.data('scannerView', () => ({
    rules: {}, allowlist: [], quarantine: [], allow: {file_hash:'', filename:'', reason:''},
    init() { this.$watch('$store.app.route', r => { if (r==='/scanner') this.load(); }); if (this.$store.app.route==='/scanner') this.load(); },
    async load() {
      try {
        [this.rules, this.allowlist, this.quarantine] = await Promise.all([
          API.req('GET','/api/scanner/rules'), API.req('GET','/api/scanner/allowlist'), API.req('GET','/api/scanner/quarantine'),
        ]);
      } catch(e){ this.$store.app.notify('error', e.message); }
    },
    async addAllow() {
      if (!this.allow.file_hash) return;
      try { await API.req('POST','/api/scanner/allowlist', this.allow); this.allow={file_hash:'',filename:'',reason:''}; this.load(); }
      catch(e){ this.$store.app.notify('error', e.message); }
    },
    async removeAllow(hash) { try { await API.req('DELETE','/api/scanner/allowlist?file_hash='+encodeURIComponent(hash)); this.load(); } catch(e){ this.$store.app.notify('error', e.message); } },
    async release(hash) { try { await API.req('POST','/api/scanner/quarantine/release', {file_hash:hash}); this.load(); } catch(e){ this.$store.app.notify('error', e.message); } },
  }));
});
```

- [ ] **Step 2: Fill the `#/scanner` section in `index.html`**

Add `<script src="js/views/scanner.js"></script>` to the VIEW SCRIPTS block (before `js/app.js`), then insert this `<section>` into `<main>`:

```html
<section x-show="$store.app.route==='/scanner'" x-data="scannerView">
  <div class="main-header"><div class="header-title"><h1>Content Scanner</h1><p>Allowlist &amp; quarantine</p></div></div>
  <div class="scanner-layout">
    <div class="card"><div class="card-header"><div class="card-title">Allowlist</div></div>
      <div class="card-body">
        <div class="auth-input-row">
          <input x-model="allow.file_hash" placeholder="file hash" />
          <input x-model="allow.filename" placeholder="filename" />
          <input x-model="allow.reason" placeholder="reason" />
          <button class="btn btn-primary" @click="addAllow()">Add</button>
        </div>
        <template x-for="h in allowlist" :key="h">
          <div class="cs-hit"><span class="cs-hit-kw" x-text="h"></span>
            <button class="btn btn-sm btn-remove-staged" @click="removeAllow(h)">Remove</button></div>
        </template>
      </div>
    </div>
    <div class="card"><div class="card-header"><div class="card-title">Quarantine</div></div>
      <div class="card-body">
        <template x-for="q in quarantine" :key="q"><div class="cs-hit"><span class="cs-hit-file" x-text="q"></span></div></template>
        <p x-show="!quarantine.length">Nothing quarantined.</p>
      </div>
    </div>
  </div>
</section>
```

- [ ] **Step 3: Verify (agent-browser)**

```powershell
. C:\Users\xndre\OneDrive\Claude\ai-agent\ab.ps1
ab open "http://127.0.0.1:8000/#/scanner"
ab snapshot
```
Expected: allowlist panel + quarantine panel. Add then remove a dummy allowlist hash:
```powershell
ab fill "<file hash input ref>" "deadbeef"
ab click "<Add button ref>"
ab snapshot
```
Expected: `deadbeef` appears in the allowlist; clicking Remove drops it.

- [ ] **Step 4: Commit**

```powershell
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" add interfaces/spa/js/views/scanner.js interfaces/spa/index.html
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" commit -m "spa: scanner view (rules, allowlist, quarantine)"
```

---

## Task 11: Export & versioning view

**Files:**
- Create: `interfaces/spa/js/views/export.js`
- Modify: `interfaces/spa/index.html` (fill the `#/export` section)

**Interfaces:**
- Consumes: `API.req`, raw `fetch` for the docx download.
- Produces: `Alpine.data('exportView', …)` with `{ versions, label, diffA, diffB, diff, load(), makeVersion(), downloadDocx(), showDiff() }`.

- [ ] **Step 1: Write `js/views/export.js`**

```javascript
document.addEventListener('alpine:init', () => {
  Alpine.data('exportView', () => ({
    versions: [], label: '', diffA: null, diffB: null, diff: '',
    init() { this.$watch('$store.app.route', r => { if (r==='/export') this.load(); }); if (this.$store.app.route==='/export') this.load(); },
    async load() { try { this.versions = await API.req('GET','/api/versions'); } catch(e){ this.$store.app.notify('error', e.message); } },
    async makeVersion() { try { await API.req('POST','/api/versions', {label:this.label}); this.label=''; this.$store.app.notify('success','Version saved'); this.load(); } catch(e){ this.$store.app.notify('error', e.message); } },
    async downloadDocx() {
      try {
        const res = await fetch('/api/export/docx', {method:'POST', headers:{'X-API-Token': this.$store.app.token}});
        if (!res.ok) throw new Error('Export failed ('+res.status+')');
        const blob = await res.blob(); const url = URL.createObjectURL(blob);
        const a = document.createElement('a'); a.href=url; a.download='paper.docx'; a.click(); URL.revokeObjectURL(url);
      } catch(e){ this.$store.app.notify('error', e.message); }
    },
    async showDiff() {
      if (this.diffA==null || this.diffB==null) return;
      try { const r = await API.req('GET',`/api/versions/diff?a=${this.diffA}&b=${this.diffB}`); this.diff = r.diff; } catch(e){ this.$store.app.notify('error', e.message); }
    },
  }));
});
```

- [ ] **Step 2: Fill the `#/export` section in `index.html`**

Add `<script src="js/views/export.js"></script>` to the VIEW SCRIPTS block (before `js/app.js`), then insert this `<section>` into `<main>`:

```html
<section x-show="$store.app.route==='/export'" x-data="exportView">
  <div class="main-header"><div class="header-title"><h1>Export &amp; Versioning</h1><p>Snapshots and DOCX</p></div>
    <div class="header-actions"><input x-model="label" placeholder="version label" />
      <button class="btn btn-secondary" @click="makeVersion()">Save version</button>
      <button class="btn btn-primary" @click="downloadDocx()">Download DOCX</button></div></div>
  <div class="table-card"><table class="data-table">
    <thead><tr><th>#</th><th>Label</th><th>File</th></tr></thead>
    <tbody><template x-for="v in versions" :key="v.version">
      <tr><td class="cell-num" x-text="v.version"></td><td x-text="v.label"></td><td class="cell-path" x-text="v.filename"></td></tr>
    </template></tbody>
  </table></div>
  <div class="card"><div class="card-header"><div class="card-title">Diff</div>
    <div class="header-actions"><input type="number" x-model.number="diffA" placeholder="a" style="width:5rem" />
      <input type="number" x-model.number="diffB" placeholder="b" style="width:5rem" />
      <button class="btn btn-sm" @click="showDiff()">Compare</button></div></div>
    <div class="card-body"><pre class="docs-pre" x-text="diff"></pre></div></div>
</section>
```

- [ ] **Step 3: Verify (agent-browser)**

```powershell
. C:\Users\xndre\OneDrive\Claude\ai-agent\ab.ps1
ab open "http://127.0.0.1:8000/#/export"
ab click "<Save version button ref>"
ab snapshot
```
Expected: a new version row appears in the table. Then verify DOCX export returns a file:
```powershell
ab eval "(async()=>{const r=await fetch('/api/export/docx',{method:'POST',headers:{'X-API-Token':Alpine.store('app').token}});return r.ok+' '+r.headers.get('content-type');})()"
```
Expected: `true application/vnd.openxmlformats-officedocument.wordprocessingml.document`.

- [ ] **Step 4: Commit**

```powershell
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" add interfaces/spa/js/views/export.js interfaces/spa/index.html
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" commit -m "spa: export and versioning view"
```

---

## Task 12: Settings view

**Files:**
- Create: `interfaces/spa/js/views/settings.js`
- Modify: `interfaces/spa/index.html` (fill the `#/settings` section)

**Interfaces:**
- Consumes: `API.req`.
- Produces: `Alpine.data('settingsView', …)` with `{ settings, secretKeys, load(), save() }`. Secret keys (`anthropic_api_key`, `openai_api_key`, `openrouter_api_key`, `embedding_api_key`, `api_token`) come back as `"set"`/`"unset"`; only send them in PUT if the user typed a new value.

- [ ] **Step 1: Write `js/views/settings.js`**

```javascript
document.addEventListener('alpine:init', () => {
  Alpine.data('settingsView', () => ({
    settings: {}, secretKeys: ['anthropic_api_key','openai_api_key','openrouter_api_key','embedding_api_key','api_token'],
    secretEdits: {},
    init() { this.$watch('$store.app.route', r => { if (r==='/settings') this.load(); }); if (this.$store.app.route==='/settings') this.load(); },
    isSecret(k) { return this.secretKeys.includes(k); },
    async load() { try { this.settings = await API.req('GET','/api/settings'); this.secretEdits={}; } catch(e){ this.$store.app.notify('error', e.message); } },
    async save() {
      const payload = {};
      for (const [k,v] of Object.entries(this.settings)) { if (!this.isSecret(k)) payload[k] = v; }
      for (const [k,v] of Object.entries(this.secretEdits)) { if (v) payload[k] = v; }
      try { await API.req('PUT','/api/settings', payload); this.$store.app.notify('success','Saved'); this.load(); } catch(e){ this.$store.app.notify('error', e.message); }
    },
  }));
});
```

- [ ] **Step 2: Fill the `#/settings` section in `index.html`**

Add `<script src="js/views/settings.js"></script>` to the VIEW SCRIPTS block (before `js/app.js`), then insert this `<section>` into `<main>`:

```html
<section x-show="$store.app.route==='/settings'" x-data="settingsView">
  <div class="main-header"><div class="header-title"><h1>Settings</h1><p>Configuration</p></div>
    <div class="header-actions"><button class="btn btn-primary" @click="save()">Save</button></div></div>
  <div class="card"><div class="card-body">
    <template x-for="key in Object.keys(settings)" :key="key">
      <div class="coefficient-row">
        <label class="coefficient-label" x-text="key"></label>
        <template x-if="isSecret(key)">
          <input type="password" :placeholder="settings[key]==='set'?'•••• (set)':'unset'" x-model="secretEdits[key]" />
        </template>
        <template x-if="!isSecret(key)">
          <input x-model="settings[key]" />
        </template>
      </div>
    </template>
  </div></div>
</section>
```

- [ ] **Step 3: Verify (agent-browser)**

```powershell
. C:\Users\xndre\OneDrive\Claude\ai-agent\ab.ps1
ab open "http://127.0.0.1:8000/#/settings"
ab snapshot
```
Expected: a list of settings keys; secret keys show as password inputs with `set`/`unset` placeholders (never the raw value). Verify a non-secret round-trip:
```powershell
ab eval "(async()=>{const s=await API.req('GET','/api/settings');return s.api_token;})()"
```
Expected: `"set"` (the token value is masked, confirming secrets are never exposed).

- [ ] **Step 4: Commit**

```powershell
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" add interfaces/spa/js/views/settings.js interfaces/spa/index.html
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" commit -m "spa: settings view with masked secrets"
```

---

## Task 13: Cohesion pass — icons, empty states, error consistency

**Files:**
- Modify: `interfaces/spa/js/app.js` (re-run `lucide.createIcons()` after route change — already wired; confirm it also runs after each view's `load()` renders new nodes)
- Modify: `interfaces/spa/index.html` (add `x-effect="$nextTick(()=>window.lucide&&lucide.createIcons())"` on `<main>` so dynamically added icons render)

**Interfaces:**
- Consumes: all prior views.
- Produces: no new API; a consistency/QA pass.

- [ ] **Step 1: Ensure Lucide icons render after dynamic updates**

Add to the `<main>` element in `index.html`: `x-effect="$store.app.route; $nextTick(()=>window.lucide&&lucide.createIcons())"`.

- [ ] **Step 2: Verify no console errors across all routes (agent-browser)**

```powershell
. C:\Users\xndre\OneDrive\Claude\ai-agent\ab.ps1
ab open "http://127.0.0.1:8000/#/"
ab eval "window.__errs=[]; window.addEventListener('error',e=>window.__errs.push(String(e.message)));"
```
Then visit each route and snapshot:
```powershell
foreach ($r in '/','/sources','/write','/chat','/wiki','/biblio','/scanner','/export','/settings') { ab eval "location.hash='#$r'"; ab snapshot }
ab eval "JSON.stringify(window.__errs)"
```
Expected: `[]` (no uncaught errors); each route shows its header and primary content.

- [ ] **Step 3: Verify 401 handling bounces to auth gate**

```powershell
ab eval "Alpine.store('app').token='bogus'; "
ab eval "(async()=>{try{await API.req('GET','/api/sources');}catch(e){return e.status;}})()"
ab snapshot
```
Expected: the call returns `401`, the token is cleared, and the auth gate is shown again. Restore by re-entering the real token.

- [ ] **Step 4: Commit**

```powershell
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" add interfaces/spa/index.html interfaces/spa/js/app.js
git -C "C:\Users\xndre\OneDrive\Claude\paper-assistant" commit -m "spa: cohesion pass — icons, error/401 consistency"
```

---

## Final Whole-Branch Review

After Task 13, dispatch the final code review (superpowers:requesting-code-review) over the full branch diff, then use superpowers:finishing-a-development-branch. Confirm before merge:
- All 9 routes load and drive their primary flow against the live backend (agent-browser).
- No `EventSource` usage anywhere (all SSE via `fetch`+`ReadableStream`).
- Secrets never rendered (settings shows `set`/`unset` only).
- Streamlit still runs (`python run_streamlit.py` → :8501 unaffected).
- The existing 158 pytest tests still pass (`pytest tests/ -q`) — the frontend adds no Python changes, so this should be unchanged.
