# Wiki Graph — OpenKB-Inspired Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Surface document-summary nodes in the wiki graph and add Obsidian-style visualization (color/size by type, hover-highlight, search, filters, fcose layout), view-only.

**Architecture:** Three node kinds — `docs` (per-PDF summary pages), `concepts`, `entities` — with `contrib` edges (doc→concept/entity, from `manifest["docs"]`) and `link` edges (existing `[[wikilinks]]`). All data already exists on disk; the backend just exposes docs + per-node `degree`, and the frontend (Cytoscape + fcose) renders it. No wiki-compilation changes.

**Tech Stack:** FastAPI (Python 3.13), pytest; buildless Alpine.js SPA; Cytoscape.js + vendored `cytoscape-fcose`.

## Global Constraints

- Windows-only workspace. NO WSL, no `/mnt/*`, no Linux paths. Stay within `C:\Users\xndre`. Use the **PowerShell tool** for shell/git commands.
- Buildless frontend: no npm, no bundler. New JS deps are **vendored** `<script>` files under `interfaces/spa/vendor/`, downloaded with **`Invoke-WebRequest`** (NEVER `certutil`).
- Access config values as attributes (`config.WIKI_DOCS_DIR`), never `from config import X` (stale binding).
- No `EventSource` (irrelevant here — no new streaming).
- `docs/` is gitignored: commit plan/spec with `git add -f`. Source/test/vendor files commit normally.
- No `Co-Authored-By` / "Generated with Claude" footers on commits.
- Do NOT run `git add -A`. Stage explicit paths.
- **agent-browser caching:** before re-testing edited `js/*`, kill cached Chrome:
  `Get-Process chrome -ErrorAction SilentlyContinue | Where-Object { $_.Path -like '*\.agent-browser\*' } | Stop-Process -Force`. `index.html` reloads but `js/*` and `vendor/*` do not revalidate otherwise.
- Backend must be running for agent-browser steps: `python run_api.py` with env `OLLAMA_URL=http://127.0.0.1:11434`. Token is in `data/settings.json` key `api_token`.

---

### Task 1: Backend — allow `docs` kind in `safe_page_path`

**Files:**
- Modify: `interfaces/api/safety.py:31-45` (`safe_page_path`)
- Test: `tests/test_api_path_safety.py` (add cases)

**Interfaces:**
- Consumes: existing `safe_name(name, base)` from the same module.
- Produces: `safe_page_path(kind, slug, *, concepts_dir, entities_dir, docs_dir=None) -> Path`. New `docs` kind resolves `docs_dir / f"{slug}.md"`, validating `slug` (a raw PDF filename like `foo.pdf`) via `safe_name`. `docs_dir` defaults to `None` so existing callers/tests that pass only `concepts_dir`/`entities_dir` keep working; `kind="docs"` with `docs_dir=None` raises 400.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_api_path_safety.py`:

```python
def test_safe_page_path_docs_ok(tmp_path):
    p = safe_page_path("docs", "NIS2 vs DORA.pdf",
                       concepts_dir=tmp_path / "c", entities_dir=tmp_path / "e",
                       docs_dir=tmp_path / "docs")
    assert p.name == "NIS2 vs DORA.pdf.md"
    assert p.parent == (tmp_path / "docs").resolve()


@pytest.mark.parametrize("bad", ["../x.pdf", "a/b.pdf", "x\x00.pdf", "..", ".hidden", ""])
def test_safe_page_path_docs_rejects(tmp_path, bad):
    with pytest.raises(Exception):
        safe_page_path("docs", bad,
                       concepts_dir=tmp_path / "c", entities_dir=tmp_path / "e",
                       docs_dir=tmp_path / "docs")


def test_safe_page_path_docs_requires_dir(tmp_path):
    with pytest.raises(Exception):
        safe_page_path("docs", "a.pdf",
                       concepts_dir=tmp_path / "c", entities_dir=tmp_path / "e")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_api_path_safety.py -q`
Expected: the three new tests FAIL (`safe_page_path` rejects `kind="docs"` / `TypeError` on unknown `docs_dir` kw).

- [ ] **Step 3: Implement the `docs` branch**

Replace `safe_page_path` (`interfaces/api/safety.py:31-45`) with:

```python
def safe_page_path(kind: str, slug: str, *, concepts_dir: Path, entities_dir: Path,
                   docs_dir: Path | None = None) -> Path:
    """Validate a wiki ``kind``/``slug`` pair and return the resolved page path.

    ``concepts``/``entities`` slugs use a strict charset; ``docs`` slugs are
    raw PDF filenames validated via ``safe_name``. The resolved path must stay
    under its base. Raises HTTP 400.
    """
    if kind == "docs":
        if docs_dir is None:
            raise HTTPException(status_code=400, detail=f"invalid kind: {kind!r}")
        name = safe_name(slug, docs_dir)
        path = (docs_dir / f"{name}.md").resolve()
        if not path.is_relative_to(docs_dir.resolve()):
            raise HTTPException(status_code=400, detail=f"invalid slug: {slug!r}")
        return path
    if kind not in ("concepts", "entities"):
        raise HTTPException(status_code=400, detail=f"invalid kind: {kind!r}")
    if not _SLUG_RE.match(slug or ""):
        raise HTTPException(status_code=400, detail=f"invalid slug: {slug!r}")
    base = concepts_dir if kind == "concepts" else entities_dir
    path = (base / f"{slug}.md").resolve()
    if not path.is_relative_to(base.resolve()):
        raise HTTPException(status_code=400, detail=f"invalid slug: {slug!r}")
    return path
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_api_path_safety.py -q`
Expected: PASS (all, including the pre-existing concepts/entities cases — they pass no `docs_dir` and are unaffected).

- [ ] **Step 5: Commit**

```
git add interfaces/api/safety.py tests/test_api_path_safety.py
git commit -m "api: allow docs kind in safe_page_path (raw PDF-name slugs)"
```

---

### Task 2: Backend — document nodes, contribution edges, and per-node degree in the graph

**Files:**
- Modify: `interfaces/api/routers/wiki.py:64-82` (`_build_graph`) and the `page` route call (`wiki.py:44-53`)
- Test: `tests/test_api_wiki.py` (update one existing assertion, add three tests)

**Interfaces:**
- Consumes: `manifest["docs"]` shape `{pdf_name: {"concepts": [...], "entities": [...]}}` (from `core/wiki_manifest.set_doc_contributions`); `safe_page_path(..., docs_dir=...)` from Task 1.
- Produces: `GET /api/wiki/graph` returns `{nodes: [{id,label,kind,degree}], edges: [{source,target,etype}]}` where `kind ∈ {docs,concepts,entities}`, `etype ∈ {contrib,link}`. `GET /api/wiki/pages/docs/{pdf}` returns `{markdown}`.

- [ ] **Step 1: Update the existing edge assertion + write new failing tests**

In `tests/test_api_wiki.py`, the existing `test_pages_and_graph` asserts an edge without `etype`. Change that line:

```python
    assert {"source": "dora", "target": "eba"} in g["edges"]
```
to:
```python
    assert {"source": "dora", "target": "eba", "etype": "link"} in g["edges"]
```

Then append:

```python
def test_graph_includes_doc_nodes_and_contrib_edges(monkeypatch):
    from core import wiki_manifest
    manifest = {
        "concepts": {"dora": {"canonical_name": "DORA", "aliases": []}},
        "entities": {"eba": {"canonical_name": "EBA", "aliases": []}},
        "pages": {"concepts/dora": {"title": "DORA", "kind": "concepts", "sources": ["a.pdf"]}},
        "docs": {"a.pdf": {"concepts": ["dora"], "entities": ["eba"]}},
    }
    monkeypatch.setattr(wiki_manifest, "load_manifest", lambda: manifest)
    from interfaces.api.routers import wiki as wikimod
    monkeypatch.setattr(wikimod, "_page_wikilinks", lambda key: [])
    c = _c(monkeypatch)
    g = c.get("/api/wiki/graph", headers=H).json()
    by_id = {n["id"]: n for n in g["nodes"]}
    assert by_id["a.pdf"]["kind"] == "docs"
    assert by_id["a.pdf"]["label"] == "a.pdf"
    assert {"source": "a.pdf", "target": "dora", "etype": "contrib"} in g["edges"]
    assert {"source": "a.pdf", "target": "eba", "etype": "contrib"} in g["edges"]
    assert by_id["a.pdf"]["degree"] == 2
    assert by_id["dora"]["degree"] == 1


def test_graph_drops_dangling_contrib_edges(monkeypatch):
    from core import wiki_manifest
    manifest = {"concepts": {}, "entities": {}, "pages": {},
                "docs": {"a.pdf": {"concepts": ["ghost"], "entities": []}}}
    monkeypatch.setattr(wiki_manifest, "load_manifest", lambda: manifest)
    from interfaces.api.routers import wiki as wikimod
    monkeypatch.setattr(wikimod, "_page_wikilinks", lambda key: [])
    c = _c(monkeypatch)
    g = c.get("/api/wiki/graph", headers=H).json()
    assert [n["id"] for n in g["nodes"]] == ["a.pdf"]
    assert g["edges"] == []  # ghost target is not a node → edge dropped


def test_open_doc_page(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "WIKI_DOCS_DIR", tmp_path)
    (tmp_path / "a.pdf.md").write_text("# a.pdf\n\nsummary body\n", encoding="utf-8")
    c = _c(monkeypatch)
    r = c.get("/api/wiki/pages/docs/a.pdf", headers=H)
    assert r.status_code == 200
    assert "summary body" in r.json()["markdown"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_api_wiki.py -q`
Expected: the updated `test_pages_and_graph` and the three new tests FAIL (no doc nodes, edges lack `etype`, nodes lack `degree`, doc page 400/404).

- [ ] **Step 3: Rewrite `_build_graph`**

Replace `_build_graph` (`interfaces/api/routers/wiki.py:64-75`) with:

```python
def _build_graph(manifest: dict) -> dict:
    nodes, ids = [], set()
    for name in manifest.get("docs", {}):
        nodes.append({"id": name, "label": name, "kind": "docs"}); ids.add(name)
    for kind in ("concepts", "entities"):
        for slug, e in manifest.get(kind, {}).items():
            nodes.append({"id": slug, "label": e["canonical_name"], "kind": kind}); ids.add(slug)
    edges = []
    for name, contrib in manifest.get("docs", {}).items():
        if name not in ids:
            continue
        for tgt in list(contrib.get("concepts", [])) + list(contrib.get("entities", [])):
            if tgt in ids:                          # drop dangling contribution edges
                edges.append({"source": name, "target": tgt, "etype": "contrib"})
    for key in manifest.get("pages", {}):
        src = key.split("/", 1)[1]
        for tgt in _page_wikilinks(key):
            if src in ids and tgt in ids:           # drop dangling wikilink edges
                edges.append({"source": src, "target": tgt, "etype": "link"})
    deg = {}
    for e in edges:
        deg[e["source"]] = deg.get(e["source"], 0) + 1
        deg[e["target"]] = deg.get(e["target"], 0) + 1
    for n in nodes:
        n["degree"] = deg.get(n["id"], 0)
    return {"nodes": nodes, "edges": edges}
```

- [ ] **Step 4: Wire `docs_dir` into the page route**

In the `page` route (`interfaces/api/routers/wiki.py:44-53`), update the `safe_page_path` call to pass `docs_dir`:

```python
    p = safe_page_path(kind, slug,
                       concepts_dir=config.WIKI_CONCEPTS_DIR,
                       entities_dir=config.WIKI_ENTITIES_DIR,
                       docs_dir=config.WIKI_DOCS_DIR)
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `python -m pytest tests/test_api_wiki.py tests/test_api_path_safety.py -q`
Expected: PASS.

- [ ] **Step 6: Run the broader suite for regressions**

Run: `python -m pytest tests/ -q`
Expected: PASS (no other test asserts graph edge/node shape).

- [ ] **Step 7: Commit**

```
git add interfaces/api/routers/wiki.py tests/test_api_wiki.py
git commit -m "api: add doc nodes, contribution edges, and node degree to wiki graph"
```

---

### Task 3: Frontend — vendor fcose layout library

**Files:**
- Create: `interfaces/spa/vendor/layout-base.min.js`, `interfaces/spa/vendor/cose-base.min.js`, `interfaces/spa/vendor/cytoscape-fcose.min.js`
- Modify: `interfaces/spa/index.html` (add three `<script>` tags after `cytoscape.min.js`, line 348)

**Interfaces:**
- Produces: globals `window.layoutBase`, `window.coseBase`, `window.cytoscapeFcose` available before `js/views/wiki.js` runs. `cytoscape.use(window.cytoscapeFcose)` enables `layout: {name:'fcose'}`.

- [ ] **Step 1: Vendor the three scripts (PowerShell, pinned versions)**

```powershell
$v = "C:\Users\xndre\OneDrive\Claude\paper-assistant\interfaces\spa\vendor"
Invoke-WebRequest -Uri "https://unpkg.com/layout-base@2.0.1/layout-base.js"        -OutFile "$v\layout-base.min.js"
Invoke-WebRequest -Uri "https://unpkg.com/cose-base@2.2.0/cose-base.js"            -OutFile "$v\cose-base.min.js"
Invoke-WebRequest -Uri "https://unpkg.com/cytoscape-fcose@2.2.0/cytoscape-fcose.js" -OutFile "$v\cytoscape-fcose.min.js"
```

- [ ] **Step 2: Verify the files downloaded and define UMD globals**

Run:
```powershell
Get-Item "$v\layout-base.min.js","$v\cose-base.min.js","$v\cytoscape-fcose.min.js" | Select-Object Name,Length
Select-String -Path "$v\cytoscape-fcose.min.js" -Pattern "cytoscapeFcose" -SimpleMatch -List
```
Expected: three non-empty files; `cytoscape-fcose.min.js` references the UMD global name. If any file is an HTML error page (tiny / contains `<!DOCTYPE`), the version path is wrong — stop and report.

- [ ] **Step 3: Add the script tags in dependency order**

In `interfaces/spa/index.html`, the line is (`index.html:348`):
```html
  <script src="vendor/cytoscape.min.js"></script>
```
Replace it with (fcose stack depends on cytoscape being present at registration time, which happens in `wiki.js`; load order here only needs layout-base → cose-base → cytoscape-fcose):
```html
  <script src="vendor/cytoscape.min.js"></script>
  <script src="vendor/layout-base.min.js"></script>
  <script src="vendor/cose-base.min.js"></script>
  <script src="vendor/cytoscape-fcose.min.js"></script>
```

- [ ] **Step 4: Verify globals load in the browser (agent-browser)**

```powershell
. C:\Users\xndre\OneDrive\Claude\ai-agent\ab.ps1
Get-Process chrome -ErrorAction SilentlyContinue | Where-Object { $_.Path -like '*\.agent-browser\*' } | Stop-Process -Force
ab open "http://127.0.0.1:8000/" | Out-Null
Start-Sleep -Seconds 2
ab eval "typeof window.cytoscapeFcose"
```
Expected: `"function"` (or `"object"`). If `"undefined"`, the script tag/path is wrong.

- [ ] **Step 5: Commit**

```
git add interfaces/spa/vendor/layout-base.min.js interfaces/spa/vendor/cose-base.min.js interfaces/spa/vendor/cytoscape-fcose.min.js interfaces/spa/index.html
git commit -m "spa: vendor cytoscape-fcose layout stack"
```

---

### Task 4: Frontend — graph styling, fcose layout, hover-highlight, doc-page open

**Files:**
- Modify (full rewrite): `interfaces/spa/js/views/wiki.js`

**Interfaces:**
- Consumes: graph payload from Task 2 (`nodes:{id,label,kind,degree}`, `edges:{source,target,etype}`); `window.cytoscapeFcose` from Task 3; existing `API.req`, `API.streamJob`, `$store.app.notify`, `renderMd` (already used in markup).
- Produces: `wikiView` component exposing state `searchQuery`, `show:{docs,concepts,entities}`, `hideOrphans`, `counts:{nodes,edges,docs}` and methods `search()`, `applyFilters()`, `fit()`, `relayout()` — these are wired to DOM controls in Task 5. `openPage(kind, slug)` now URL-encodes `slug` (PDF names contain spaces/dots) and is used for `docs` nodes too.

- [ ] **Step 1: Rewrite `wiki.js`**

Replace the entire contents of `interfaces/spa/js/views/wiki.js` with:

```javascript
document.addEventListener('alpine:init', () => {
  if (window.cytoscape && window.cytoscapeFcose && !cytoscape.__fcoseRegistered) {
    cytoscape.use(window.cytoscapeFcose);
    cytoscape.__fcoseRegistered = true;
  }
  Alpine.data('wikiView', () => ({
    pages: {}, estimate: null, pageMarkdown: '', progress: null,
    counts: {nodes:0, edges:0, docs:0}, _cy: null,
    searchQuery: '', show: {docs:true, concepts:true, entities:true}, hideOrphans: false,
    init() {
      this.$watch('$store.app.route', r => { if (r==='/wiki') this.load(); else this.destroyGraph(); });
      if (this.$store.app.route==='/wiki') this.load();
    },
    async load() {
      try {
        this.pages = await API.req('GET','/api/wiki/pages');
        const g = await API.req('GET','/api/wiki/graph');
        this.counts = {nodes: g.nodes.length, edges: g.edges.length,
                       docs: g.nodes.filter(n => n.kind==='docs').length};
        this.$nextTick(() => this.mountGraph(g));
        this.getEstimate();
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
    async openPage(kind, slug) {
      try {
        const r = await API.req('GET',`/api/wiki/pages/${kind}/${encodeURIComponent(slug)}`);
        this.pageMarkdown = r.markdown;
      } catch(e){ this.$store.app.notify('error', e.message); }
    },
    _nodeSize(deg) { return Math.max(16, Math.min(64, 16 + (deg||0)*6)); },
    _layoutOpts() {
      return window.cytoscapeFcose
        ? {name:'fcose', animate:false, quality:'default', nodeRepulsion:6000, idealEdgeLength:80, gravity:0.25}
        : {name:'cose', animate:false};
    },
    mountGraph(g) {
      const el = this.$refs.graph; if (!el || !window.cytoscape) return;
      this.destroyGraph();
      this._cy = cytoscape({
        container: el,
        elements: [
          ...g.nodes.map(n => ({data:{id:n.id, label:n.label, kind:n.kind, deg:n.degree||0, size:this._nodeSize(n.degree)}})),
          ...g.edges.map(e => ({data:{source:e.source, target:e.target, etype:e.etype}})),
        ],
        style: [
          {selector:'node', style:{
            'label':'data(label)', 'width':'data(size)', 'height':'data(size)',
            'font-size':9, 'min-zoomed-font-size':7, 'text-valign':'bottom', 'text-margin-y':2,
            'color':'#475569', 'border-width':1, 'border-color':'#ffffff'}},
          {selector:'node[kind = "docs"]',     style:{'background-color':'#6366f1', 'shape':'round-rectangle'}},
          {selector:'node[kind = "concepts"]', style:{'background-color':'#0ea5e9', 'shape':'ellipse'}},
          {selector:'node[kind = "entities"]', style:{'background-color':'#10b981', 'shape':'ellipse'}},
          {selector:'edge', style:{'curve-style':'bezier', 'width':1.5,
            'line-color':'#94a3b8', 'target-arrow-color':'#94a3b8', 'target-arrow-shape':'triangle', 'arrow-scale':0.7}},
          {selector:'edge[etype = "contrib"]', style:{'line-style':'dashed', 'width':1,
            'line-color':'#cbd5e1', 'target-arrow-shape':'none'}},
          {selector:'.faded', style:{'opacity':0.12, 'text-opacity':0.12}},
          {selector:'node:selected', style:{'border-width':3, 'border-color':'#f59e0b'}},
        ],
        layout: this._layoutOpts(),
      });
      this._cy.on('mouseover','node', e => {
        const keep = e.target.closedNeighborhood();
        this._cy.elements().addClass('faded'); keep.removeClass('faded');
      });
      this._cy.on('mouseout','node', () => this._cy.elements().removeClass('faded'));
      this._cy.on('tap','node', evt => {
        const d = evt.target.data();
        this.openPage(d.kind, d.id);
        this._cy.animate({fit:{eles: evt.target.closedNeighborhood(), padding:60}}, {duration:300});
      });
      this.applyFilters();
    },
    search() {
      const q = (this.searchQuery||'').trim().toLowerCase();
      if (!q || !this._cy) return;
      const hit = this._cy.nodes().filter(n => (n.data('label')||'').toLowerCase().includes(q));
      if (!hit.length) { this.$store.app.notify('error', 'No matching node'); return; }
      this._cy.elements().unselect();
      hit[0].select();
      this._cy.animate({fit:{eles: hit[0].closedNeighborhood(), padding:80}}, {duration:300});
    },
    applyFilters() {
      if (!this._cy) return;
      this._cy.batch(() => {
        this._cy.nodes().forEach(n => n.style('display', this.show[n.data('kind')] ? 'element' : 'none'));
        if (this.hideOrphans) {
          this._cy.nodes().forEach(n => {
            if (n.style('display') === 'none') return;
            const linked = n.connectedEdges().some(e => {
              const o = e.source().id() === n.id() ? e.target() : e.source();
              return o.style('display') !== 'none';
            });
            if (!linked) n.style('display', 'none');
          });
        }
      });
    },
    fit() { if (this._cy) this._cy.fit(undefined, 40); },
    relayout() { if (this._cy) this._cy.layout(this._layoutOpts()).run(); },
    destroyGraph() { if (this._cy) { this._cy.destroy(); this._cy = null; } },
  }));
});
```

- [ ] **Step 2: Verify in the browser (agent-browser)**

Requires a compiled wiki with at least one document, concept, and entity. Kill cached Chrome first.

```powershell
. C:\Users\xndre\OneDrive\Claude\ai-agent\ab.ps1
Get-Process chrome -ErrorAction SilentlyContinue | Where-Object { $_.Path -like '*\.agent-browser\*' } | Stop-Process -Force
$tok = (Get-Content C:\Users\xndre\OneDrive\Claude\paper-assistant\data\settings.json | ConvertFrom-Json).api_token
ab open "http://127.0.0.1:8000/" | Out-Null
ab eval "localStorage.setItem('papermill_token','$tok')" | Out-Null
ab open "http://127.0.0.1:8000/#/wiki" | Out-Null
Start-Sleep -Seconds 4
ab eval "(function(){var c=document.querySelector('[x-data]')&&Alpine.$data(document.querySelector('section[x-data=\"wikiView\"]'));return c?JSON.stringify(c.counts):'no-comp';})()"
ab snapshot
```
Expected: `counts` shows `docs > 0`; the graph renders with three node colors (indigo rounded-rect docs, sky concepts, emerald entities), dashed contribution edges, node sizes varying by degree. Hovering a node fades the rest. Clicking a **doc** node loads its summary markdown in the Page panel.

> If `ab eval` chokes on the inline JS, fall back to `ab snapshot` and visually confirm the three colors + that a doc node click populates the Page panel.

- [ ] **Step 3: Commit**

```
git add interfaces/spa/js/views/wiki.js
git commit -m "spa: style wiki graph by kind/degree, fcose layout, hover-highlight, open doc pages"
```

---

### Task 5: Frontend — graph toolbar (search, filters, fit, re-layout) + legend

**Files:**
- Modify: `interfaces/spa/index.html:219-224` (the wiki `dashboard-layout` Graph card)
- Modify: `interfaces/spa/style.css` (append legend rules)

**Interfaces:**
- Consumes: `wikiView` state + methods from Task 4 (`searchQuery`, `show`, `hideOrphans`, `search()`, `applyFilters()`, `fit()`, `relayout()`).
- Produces: visible controls bound to those; no new JS.

- [ ] **Step 1: Add the toolbar + legend markup**

In `interfaces/spa/index.html`, replace the Graph card block (`index.html:220-221`):

```html
    <div class="card"><div class="card-header"><div class="card-title">Graph</div></div>
      <div class="card-body"><div x-ref="graph" style="height:480px"></div></div></div>
```
with:
```html
    <div class="card"><div class="card-header"><div class="card-title">Graph</div>
      <div class="header-actions wiki-toolbar">
        <input x-model="searchQuery" @keydown.enter="search()" placeholder="Find node…" style="max-width:150px" />
        <label class="wiki-filter"><input type="checkbox" x-model="show.docs" @change="applyFilters()"> Docs</label>
        <label class="wiki-filter"><input type="checkbox" x-model="show.concepts" @change="applyFilters()"> Concepts</label>
        <label class="wiki-filter"><input type="checkbox" x-model="show.entities" @change="applyFilters()"> Entities</label>
        <label class="wiki-filter"><input type="checkbox" x-model="hideOrphans" @change="applyFilters()"> Hide orphans</label>
        <button class="btn btn-sm btn-secondary" @click="fit()">Fit</button>
        <button class="btn btn-sm btn-secondary" @click="relayout()">Re-layout</button>
      </div></div>
      <div class="card-body">
        <div class="wiki-legend">
          <span><i class="lg-dot lg-doc"></i>Document</span>
          <span><i class="lg-dot lg-concept"></i>Concept</span>
          <span><i class="lg-dot lg-entity"></i>Entity</span>
        </div>
        <div x-ref="graph" style="height:480px"></div></div></div>
```

- [ ] **Step 2: Append legend + toolbar CSS**

Append to the end of `interfaces/spa/style.css`:

```css
/* Wiki graph toolbar + legend */
.wiki-toolbar { flex-wrap: wrap; gap: .4rem; align-items: center; }
.wiki-filter { display: inline-flex; align-items: center; gap: .25rem; font-size: .8rem; white-space: nowrap; }
.wiki-legend { display: flex; gap: 1rem; margin-bottom: .5rem; font-size: .8rem; color: var(--text-muted, #64748b); }
.wiki-legend span { display: inline-flex; align-items: center; gap: .35rem; }
.lg-dot { width: 11px; height: 11px; border-radius: 50%; display: inline-block; }
.lg-dot.lg-doc { background: #6366f1; border-radius: 3px; }
.lg-dot.lg-concept { background: #0ea5e9; }
.lg-dot.lg-entity { background: #10b981; }
```

- [ ] **Step 3: Verify in the browser (agent-browser)**

```powershell
. C:\Users\xndre\OneDrive\Claude\ai-agent\ab.ps1
Get-Process chrome -ErrorAction SilentlyContinue | Where-Object { $_.Path -like '*\.agent-browser\*' } | Stop-Process -Force
ab open "http://127.0.0.1:8000/#/wiki" | Out-Null
Start-Sleep -Seconds 4
ab snapshot
```
Manually confirm via `ab` interactions:
- Legend row shows three colored swatches.
- Typing a known node label + Enter centers/selects that node.
- Unchecking **Docs** hides doc nodes; re-checking restores them.
- **Hide orphans** hides nodes left with no visible neighbor.
- **Fit** reframes the whole graph; **Re-layout** re-runs fcose.

- [ ] **Step 4: Commit**

```
git add interfaces/spa/index.html interfaces/spa/style.css
git commit -m "spa: add wiki graph toolbar (search, kind filters, fit, re-layout) and legend"
```

---

## Notes for the executor

- **Run the full suite once at the end:** `python -m pytest tests/ -q` — expected all pass.
- If no compiled wiki exists for the agent-browser steps (Tasks 4–5), compile one via the UI (Wiki → Compile/Refresh) or skip the live check and rely on the structural snapshot; the backend tests (Tasks 1–2) are the authoritative gate for graph correctness.
- Doc node ids are full PDF names (`foo.pdf`); concept/entity ids are slugs (no dots). They cannot collide, so a shared id set is safe.
