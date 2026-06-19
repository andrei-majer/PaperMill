# PaperMill Compiled Wiki — Design Spec

**Date:** 2026-06-19
**Status:** Approved (brainstorming) — ready for implementation plan
**Source inspiration:** [VectifyAI/OpenKB](https://github.com/VectifyAI/OpenKB) (same lineage as PageIndex, already adapted in PaperMill)

## Goal

Add a persistent **Compiled Wiki** layer to PaperMill: a synthesized, cross-linked
knowledge base built from the ingested corpus. It serves two equal purposes:

1. **Browsable literature map** — Obsidian-compatible `.md` pages with `[[wikilinks]]`.
2. **Retrieval source for drafting** — a third "Wiki Search" mode feeding the existing
   generation pipeline unchanged.

This complements (does not replace) the existing Vector and Tree retrieval modes.

## Non-goals

- No LiteLLM / OpenAI Agents SDK adoption — reuse PaperMill's `generation._generate` /
  `_get_model(role)` dispatch (consistent with how PageIndex was adapted).
- No Skill Factory, no `watch` mode (OpenKB features out of scope for academic authoring).
- No vector embedding of wiki pages — selection is title/slug ranking via the draft model.
- No broad-format (markitdown) ingestion in this spec — PDF/image corpus only, as today.

## Page types

All four OpenKB page types are in scope:

- **Concept pages** — one per recurring concept/theme, synthesizing what multiple sources
  say, with citations + cross-links.
- **Entity pages** — one per named entity (author / dataset / method / model / tool),
  aggregating mentions across the corpus.
- **Per-doc summary pages** — one structured summary page per ingested document.
- **Contradiction tracking** — a maintained page flagging where sources disagree.

## Architecture & storage

Two new core modules + one storage tree, mirroring `data/tree_indexes/` idioms.

```
core/wiki_compile.py    # Pass 1 (per-doc extraction) + Pass 2 (aggregation)
core/wiki_retrieval.py  # "Wiki Search" mode -> chunks in standard retrieval format
data/wiki/
├── _extractions/       # Pass 1 cache: {pdf_name}_extract.json
├── concepts/           # Pass 2: <concept-slug>.md  ([[wikilinks]], Obsidian-compatible)
├── entities/           # <entity-slug>.md
├── docs/               # <pdf_name>.md  (per-doc summary page)
├── contradictions.md   # single maintained page
└── manifest.json       # page -> source-docs provenance, slugs, timestamps, rules_version
```

- `_extractions/` is the cache that makes incremental compilation cheap — Pass 2 reads JSON,
  never re-opens PDFs.
- `manifest.json` is the source of truth for *what is compiled from what*; drives incremental
  recompile decisions and citation attribution in retrieval.
- Prompts live in `core/prompts.py` alongside `TREE_RETRIEVAL_PROMPT`: one extraction prompt
  (Pass 1) and one aggregation prompt per page type (Pass 2).

## Compilation strategy: two-pass (cached extraction + aggregation)

### Pass 1 — per-doc extraction: `extract_doc(pdf_name)`

Input: the doc's cached tree-index summaries + page text via the existing
`_extract_pages_text` helper. One or more quality-model calls (subdivide long docs using the
same pattern as `tree_index.estimate_llm_calls`) produce structured JSON:

```json
{
  "pdf_name": "...", "rules_version": 7,
  "concepts":  [{"name": "...", "slug": "...", "claim": "...", "pages": [3, 5]}],
  "entities":  [{"name": "...", "type": "method|dataset|author|tool",
                 "slug": "...", "mention": "...", "pages": [4]}],
  "summary":   "structured per-doc summary markdown",
  "contradiction_candidates": [{"concept": "...", "stance": "...", "pages": [6]}]
}
```

Every item carries `pages` so citations survive into the wiki. Cached to
`_extractions/{pdf_name}_extract.json`. Driven by the **quality** model.

### Pass 2 — aggregation: `build_wiki()`

Reads all `_extractions/*.json` (cheap, no PDFs). Groups by concept-slug / entity-slug across
docs. For each group, one quality-model call synthesizes the page: merged prose + a **Sources**
section listing `[[doc:pdf_name]]` with page ranges, plus `[[wikilinks]]` to related pages.

Contradictions page: collect `contradiction_candidates` sharing a concept-slug but with
conflicting stances across *different* docs, then one quality call to phrase each disagreement.

### Incremental path: `incremental_update(pdf_name)`

For opt-in auto-on-ingest, or manual "refresh":

1. Run Pass 1 for the new/changed doc only.
2. Compute affected slugs = slugs in that doc's extraction.
3. Pass 2 rebuilds only the pages whose slug is in the affected set (+ contradictions page).
4. Manifest tracks which slugs each doc contributes, so removing a re-ingested doc's old slugs
   is a manifest diff, not a guess.

### Re-ingest hook

On PDF re-ingest: delete its `_extract.json` and mark its slugs stale in the manifest
(parallels tree-index auto-deletion on re-ingest). Pages are rebuilt on next compile; no
dangling pages left silently.

## Wiki Search retrieval mode

`wiki_retrieval.wiki_search(query, source_filter=None) -> list[dict]` returns the exact chunk
dict the generator already consumes:

```python
{"text": <page markdown>, "source_pdf": <attributed doc(s) from manifest>,
 "page_start": ..., "page_end": ..., "section_hint": "wiki:concept/<slug>",
 "chunk_index": ...}
```

- **Selection** (mirrors `tree_search`): one **draft**-model call ranks wiki page titles+slugs
  from `manifest.json` against the query -> relevant slugs -> load those `.md` as chunks.
  Ranking titles is the same cheap task `tree_search` already trusts to the draft model.
- `source_pdf` is set from manifest provenance, so citations point back to real docs.
- `source_filter` restricts to pages whose provenance includes that PDF.
- No changes to `generation.py` — Wiki Search is a drop-in third toggle.

## Safety — fail-closed

Wiki pages are LLM-synthesized from already-scanned sources, but the invariant "all retrieved
context is scanned before generation" is preserved:

- `wiki_retrieval` runs the **same regex `_safety_scan`** that `tree_retrieval` runs on every
  returned chunk. Flagged page -> dropped from results (same as tree/vector).
- Manifest stores the `rules_version` each page was compiled under; a page predating the current
  rules version is re-scanned regardless of cache.
- Auto-compile is gated *after* the existing ingest scan/store, so a blocked/quarantined doc
  never reaches the wiki.

## UI, triggers & config

### Streamlit (`interfaces/streamlit_app.py`)

- Retrieval-mode toggle gains a third option: **Wiki Search** (alongside Vector / Tree).
- New **Knowledge Wiki** panel:
  - "Compile / Refresh Wiki" button (full or incremental), showing the LLM-call estimate +
    confirmation before spending quality-model tokens (reuse `estimate_llm_calls` pattern).
  - Page browser: list concepts / entities / docs / contradictions; render selected `.md`,
    linkifying in-wiki `[[wikilinks]]`.
  - Per-doc "Extracted?" status (does `_extractions/{pdf}.json` exist and match current
    `rules_version`).

### CLI (`interfaces/cli.py`)

`wiki compile [--full] [--doc NAME]`, `wiki list`, `wiki show <slug>` — parity with Streamlit.

### Config (`config.py` + `data/settings.json`)

- `WIKI_DIR` — path under `data/wiki/`.
- `WIKI_AUTO_COMPILE` (default **False**) — opt-in auto-on-ingest. When True, ingestion calls
  `incremental_update(pdf_name)` after successful ingest+scan.
- `WIKI_COMPILE_MODEL_ROLE` (default `"quality"`) — surfaced so the role can change without code.
- All mutations via `save_settings()` -> `_reload_settings()` (per CLAUDE.md gotcha).

### Ingestion hook

One guarded call after existing scan/store:
`if config.WIKI_AUTO_COMPILE: wiki_compile.incremental_update(pdf_name)`.

## Error handling

- **Malformed LLM JSON (Pass 1)** — reuse `tree_index` parse-and-warn (strip code fences,
  `json.loads`, log + return empty). Un-extractable doc is skipped, never crashes.
- **Partial compile failure (Pass 2)** — pages built independently; one failed page logs +
  skips, manifest not updated for it, others proceed. Re-run retries only missing/stale slugs.
- **Atomic writes** — each `.md` and the manifest written to temp file then renamed, so an
  interrupted compile or OneDrive grabbing a file mid-write never leaves a corrupt artifact.
- **Missing source PDF at extract time** — same guard as `_extract_pages_text` (warn, empty).
- **Scanner-blocked source** — never reaches the wiki.

## Testing (pytest, matching `tests/` conventions; all LLM calls stubbed)

- `test_wiki_extract.py` — Pass 1: valid JSON -> cached extraction; malformed -> empty +
  warning; citations carry `pages`.
- `test_wiki_aggregate.py` — Pass 2: cross-doc concept merge, slug grouping, contradiction
  detection (same concept, conflicting stance, different docs), Sources/wikilinks present.
- `test_wiki_incremental.py` — adding one doc touches only affected slugs; re-ingest stales old
  slugs via manifest diff; manifest provenance correct.
- `test_wiki_retrieval.py` — standard chunk dict; `source_filter` honored; flagged page dropped
  by `_safety_scan`; `rules_version` mismatch forces re-scan.
- `test_wiki_safety.py` — fail-closed: malicious wiki content dropped; auto-compile skipped for
  quarantined doc.

## Module boundaries (summary)

| Unit | Does | Depends on |
|---|---|---|
| `wiki_compile.extract_doc` | One doc -> structured extraction JSON | `generation`, `tree_index`, `_extract_pages_text` |
| `wiki_compile.build_wiki` | All extractions -> `.md` pages + manifest | extraction cache, `generation`, `prompts` |
| `wiki_compile.incremental_update` | One doc -> only affected pages rebuilt | `extract_doc`, `build_wiki`, manifest |
| `wiki_retrieval.wiki_search` | Query -> standard chunk dicts | manifest, `.md` pages, `generation` (draft), `_safety_scan` |
| Streamlit/CLI wiki UI | Trigger compile, browse pages | `wiki_compile`, manifest |
