# Wiki Graph — OpenKB-Inspired Redesign

**Date:** 2026-06-21
**Status:** Approved (design) — pending spec review

## Goal

Turn PaperMill's bare Cytoscape wiki graph into an Obsidian-style knowledge
graph: documents, concepts, and entities as distinct node types with
document-hub structure, plus the interaction set (color/size/hover/search/
filter/fit) that makes such a graph navigable.

## Inspiration & reality check

OpenKB (VectifyAI) has **no graph UI of its own** — it emits Markdown with
`[[wikilinks]]` and relies on **Obsidian's** graph view. So the inspiration is
two-fold and both parts are already supported by our compiled data:

1. **Knowledge model** — OpenKB models *documents (summaries)*, *concepts*,
   and *entities*. We already compile all three; we only surface two in the
   graph today.
2. **Graph behavior** — the visual conventions come from Obsidian's graph:
   color by type, size by connectivity, hover-highlight neighbors, search,
   filter, local-graph focus.

## Current state

- `core/wiki_compile.py:270` already writes a per-PDF **summary page** to
  `data/wiki/docs/<pdf>.md` for every document (always, no min-source rule).
- `core/wiki_manifest.py:81` (`set_doc_contributions`) already records
  `manifest["docs"][pdf] = {"concepts": [...], "entities": [...]}`.
- `interfaces/api/routers/wiki.py:_build_graph` emits only `concepts` +
  `entities` nodes and wikilink edges; **docs are ignored**.
- `interfaces/api/safety.py:safe_page_path` only accepts kind ∈
  {concepts, entities}; doc pages cannot be opened.
- `interfaces/spa/js/views/wiki.js:mountGraph` — every node identical
  (label only, no color/size), plain bezier arrows, `cose` layout,
  tap→open page. No hover/search/filter/legend/controls.
- Vendored: `cytoscape.min.js` only (built-in `cose` layout). No fcose.

**No new LLM or compile work is required** — both doc data sources already
exist on disk. This feature is exposure + visualization.

## Architecture

### Node model

Three kinds in the graph payload, each `{id, label, kind, degree}`:

| kind | source | id | label |
|------|--------|----|----|
| `docs` | `manifest["docs"]` keys | raw PDF name (e.g. `foo.pdf`) | PDF name |
| `concepts` | `manifest["concepts"]` | slug | `canonical_name` |
| `entities` | `manifest["entities"]` | slug | `canonical_name` |

`degree` = number of incident edges, computed server-side after edges are
built, so the frontend can size nodes without recomputing.

### Edge model

Each edge `{source, target, etype}`:

- **`contrib`** — `doc → concept` and `doc → entity`, one per slug in
  `manifest["docs"][pdf]["concepts"|"entities"]`. Only emitted when the
  target slug exists as a node (drop dangling).
- **`link`** — existing `concept/entity → concept/entity` wikilink edges
  (unchanged logic from current `_build_graph`).

Documents become natural hubs (every contribution edge originates from a
doc); concepts/entities cross-link via wikilinks.

### Page opening

Doc nodes resolve through the existing `GET /api/wiki/pages/{kind}/{slug}`
route. `kind="docs"`, `slug=<pdf name>`. The file on disk is
`WIKI_DOCS_DIR / f"{pdf}.md"` (note: `wiki_compile` writes `<pdf>.md`, so a
PDF named `foo.pdf` → `foo.pdf.md`).

## Backend changes

### 1. `interfaces/api/safety.py` — allow `docs` kind

`safe_page_path` gains a `docs_dir` parameter and a `docs` branch. Because
doc ids are **raw PDF filenames** (dots, spaces — not slugs), the `docs`
branch validates with the existing `safe_name` filename-guard logic rather
than `_SLUG_RE`, then resolves `docs_dir / f"{name}.md"` and confirms it
stays under `docs_dir`.

Signature becomes:
```python
def safe_page_path(kind, slug, *, concepts_dir, entities_dir, docs_dir) -> Path
```
- `concepts`/`entities`: unchanged (`_SLUG_RE` + relative-to check).
- `docs`: `name = safe_name(slug, docs_dir)`; path = `docs_dir / f"{name}.md"`;
  confirm `path.resolve().is_relative_to(docs_dir.resolve())`.

`safe_name` already rejects separators, traversal, leading dots, null bytes.
PDF names like `foo bar.pdf` are a single path component, so they pass.

### 2. `interfaces/api/routers/wiki.py:_build_graph` — add docs

- Build doc nodes from `manifest.get("docs", {})`.
- For each doc, emit `contrib` edges to each contributed concept/entity slug
  that exists in the node id set (drop dangling).
- Keep wikilink edges, tagged `etype="link"`.
- After all edges built, compute `degree` per node and attach.

### 3. `interfaces/api/routers/wiki.py:page` — pass `docs_dir`

Update the `safe_page_path(...)` call to pass
`docs_dir=config.WIKI_DOCS_DIR`.

## Frontend changes

### `interfaces/spa/index.html`

- Add three vendored scripts **before** `wiki.js` loads, in dependency order:
  `vendor/layout-base.min.js`, `vendor/cose-base.min.js`,
  `vendor/cytoscape-fcose.min.js`. (fcose depends on cose-base, which
  depends on layout-base.)
- Wiki view gains a **toolbar** above the graph: a search `<input>`, three
  kind filter checkboxes (Docs / Concepts / Entities), a "Hide orphans"
  checkbox, and **Fit** + **Re-layout** buttons — all bound to `wikiView`
  state.
- A **legend** chip row (doc / concept / entity swatches).

### `interfaces/spa/js/views/wiki.js`

- Register fcose: `cytoscape.use(window.cytoscapeFcose)` once at init (guard
  for absence → fall back to `cose`).
- `mountGraph`: build elements with `kind` + `degree` data; apply a
  stylesheet:
  - node color + shape by `kind` (docs = `hexagon`/accent; concepts =
    circle hue A; entities = circle hue B),
  - node `width`/`height` mapped from `degree` (`mapData`),
  - `contrib` edges dashed/subtle, `link` edges solid with arrow,
  - a `.faded` class (low opacity) and a `.highlight` class.
- **Hover**: `mouseover`/`mouseout` on nodes → add `.faded` to all, remove
  from the hovered node + its `closedNeighborhood()`.
- **Click**: existing open-page behavior (now also for `kind==='docs'`) +
  focus local neighborhood (fit to `closedNeighborhood`).
- **Search**: `searchQuery` state; on input, center/select the first node
  whose label matches (case-insensitive).
- **Filters**: `show = {docs, concepts, entities}` + `hideOrphans`;
  recompute element display (`.style('display', ...)`) on toggle. Orphan =
  degree 0 after kind filters applied.
- **Fit** button → `cy.fit()`; **Re-layout** → re-run fcose.
- Keep `counts` (extend with doc count).

### Layout (fcose) params

`{ name: 'fcose', quality: 'default', animate: false, nodeRepulsion: 6000,
idealEdgeLength: 80, gravity: 0.25 }` (tuned during implementation;
animate off to avoid jitter on large graphs).

## Vendoring

Download to `interfaces/spa/vendor/` via `Invoke-WebRequest` (never
certutil), pinned versions:
- `layout-base` (latest 2.x)
- `cose-base` (latest 2.x)
- `cytoscape-fcose` (latest 2.x)

All committed (buildless, no npm).

## Testing

### Backend (pytest, TDD)

- `_build_graph` with a manifest containing `docs`: assert doc nodes present,
  `contrib` edges from doc→its concepts/entities, dangling contrib edges
  dropped, wikilink edges still `etype="link"`, `degree` correct on a known
  node.
- `safe_page_path` docs branch: valid PDF name resolves under `WIKI_DOCS_DIR`;
  `../` / separators / null bytes → HTTP 400; concepts/entities branches
  unchanged.
- `GET /api/wiki/pages/docs/<pdf>` returns the summary markdown (existing
  page-route test extended).

### Frontend (agent-browser smoke)

Kill cached agent-browser Chrome first. Load `#/wiki` with a compiled wiki:
- 3 node kinds render with distinct colors + legend visible.
- Hover a node → others fade.
- Search a known label → that node centers/selects.
- Toggle "Docs" off → doc nodes hidden; "Hide orphans" hides degree-0 nodes.
- Click a doc node → its summary page renders in the panel.
- Fit + Re-layout buttons work.

## Out of scope (YAGNI)

- Index/hub node and OKF schema alignment (deferred; not needed for the
  graph win).
- Editing the graph or pages from the UI.
- Changing wiki **compilation** — only graph exposure + visualization.

## Files touched

- `interfaces/api/safety.py` (modify)
- `interfaces/api/routers/wiki.py` (modify `_build_graph` + `page`)
- `interfaces/spa/index.html` (toolbar, legend, vendor scripts)
- `interfaces/spa/js/views/wiki.js` (rewrite `mountGraph` + interactions)
- `interfaces/spa/vendor/{layout-base,cose-base,cytoscape-fcose}.min.js` (new)
- `tests/test_api_wiki*.py` / `tests/test_safety*.py` (extend/add)
