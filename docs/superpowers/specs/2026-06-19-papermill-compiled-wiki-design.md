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

## Critical requirements (load-bearing — not enhancements)

These four are prerequisites. Without them the wiki fragments or becomes unsafe for academic
authoring, which is the use case that motivates the feature.

### CR-1 — Slug canonicalization (entity resolution)

Pass 1 extracts concept/entity names per doc *independently*. Naive exact-slug grouping
massively under-merges ("Transformer architecture" vs "Transformers" vs "self-attention
models" → three pages). Before any new slug is minted, a **canonicalization step** reconciles
the candidate against existing canonical slugs:

- The manifest holds a **canonical registry**: `{canonical_slug -> {canonical_name, aliases[]}}`
  for both concepts and entities.
- For each Pass 1 candidate, first try alias/normalized-string match against the registry.
- On no confident match, a single quality-model call asks: "Is `<candidate>` the same
  concept/entity as any of these existing pages `[...]`? Return the matching canonical_slug or
  NEW." Matches add an alias; NEW mints a canonical slug.
- All downstream grouping (Pass 2, contradictions, retrieval) keys on **canonical_slug**, never
  the raw per-doc slug.

This step is itself LLM cost (see Cost section) and is the highest-risk unit — it gets dedicated
tests.

### CR-2 — Source-resolved citations (never cite the wiki)

A synthesized concept page draws from many docs/pages. The retrieval chunk dict has *single*
`source_pdf` / `page_start` / `page_end` fields, so a wiki page cannot honestly occupy one
chunk. Citing the synthesized page itself would mean citing a document PaperMill generated — an
academic-integrity failure.

Rule: **the wiki guides retrieval; the citation always resolves to a real source chunk.**

- Pass 1 stores, per claim, a **verbatim source snippet** plus exact `(source_pdf, pages)`.
- Wiki pages keep these as a structured **provenance block** (not just prose).
- `wiki_search` returns **one chunk per underlying provenance item** — real `source_pdf` and
  page range — so the generator cites the original paper, never `wiki:...`.
- The synthesized prose is delivered only as a non-citable framing/section_hint, never as the
  citation target.

### CR-3 — Hallucination-drift mitigation

extract → aggregate → draft is three paraphrase hops; the safety scanner catches injection, not
fabrication. Mitigations (tie to CR-2):

- Verbatim snippets are preserved end-to-end and are what feed generation; synthesized prose is
  marked non-citable context.
- Aggregation prompts instruct: synthesize only from provided extraction claims, no outside
  knowledge; attach every synthesized statement to a provenance item.
- A claim with no verbatim snippet is dropped, not paraphrased into the page.

### CR-4 — Doc deletion purge (symmetry with re-ingest)

Removing a doc from the corpus must purge its extraction and its contributions, then rebuild
affected canonical pages — symmetric to the re-ingest staleness hook. Without this, orphaned
contributions and dangling provenance linger.

## Architecture & storage

Two new core modules + one storage tree, mirroring `data/tree_indexes/` idioms.

```
core/wiki_compile.py    # Pass 1 (extraction), canonicalization, Pass 2 (aggregation)
core/wiki_retrieval.py  # "Wiki Search" mode -> chunks in standard retrieval format
data/wiki/
├── _extractions/       # Pass 1 cache: {pdf_name}_extract.json
├── concepts/           # Pass 2: <canonical-slug>.md  ([[wikilinks]], Obsidian-compatible)
├── entities/           # <canonical-slug>.md
├── docs/               # <pdf_name>.md  (per-doc summary page)
├── contradictions.md   # single maintained page
└── manifest.json       # canonical registry + page->source provenance + timestamps + rules_version
```

- `_extractions/` is the cache that makes incremental compilation cheaper — Pass 2 reads JSON,
  never re-opens PDFs.
- `manifest.json` is the source of truth for the canonical registry (CR-1), per-page provenance
  (CR-2), which slugs each doc contributes (incremental + deletion), and `rules_version`.
- Prompts live in `core/prompts.py` alongside `TREE_RETRIEVAL_PROMPT`: extraction prompt
  (Pass 1), canonicalization prompt (CR-1), aggregation prompt per page type (Pass 2), and the
  contradiction-comparison prompt.

## Compilation strategy: two-pass (cached extraction + aggregation)

### Pass 1 — per-doc extraction: `extract_doc(pdf_name)`

Input: the doc's cached tree-index summaries + page text via the existing
`_extract_pages_text` helper. One or more quality-model calls (subdivide long docs using the
same pattern as `tree_index.estimate_llm_calls`) produce structured JSON:

```json
{
  "pdf_name": "...", "rules_version": 7,
  "concepts": [{"name": "...", "raw_slug": "...", "claim": "...",
                "snippet": "verbatim source text", "pages": [3, 5]}],
  "entities": [{"name": "...", "type": "method|dataset|author|tool",
                "raw_slug": "...", "mention": "...",
                "snippet": "verbatim source text", "pages": [4]}],
  "summary": "structured per-doc summary markdown",
  "contradiction_candidates": [{"raw_slug": "...", "stance": "...",
                                "snippet": "verbatim source text", "pages": [6]}]
}
```

Every item carries a **verbatim `snippet` + `pages`** (CR-2/CR-3). Cached to
`_extractions/{pdf_name}_extract.json`. Driven by the **quality** model.

### Canonicalization — `canonicalize(extraction)` (CR-1)

Maps each `raw_slug` to a `canonical_slug` via the manifest registry (alias match first, then a
quality-model reconciliation call for unmatched candidates). Updates the registry with new
canonical slugs / aliases. Runs after Pass 1, before Pass 2 grouping.

### Pass 2 — aggregation: `build_wiki()`

Reads all `_extractions/*.json` (cheap, no PDFs), maps raw→canonical slugs via the registry, and
groups by **canonical_slug**. For each group, one quality-model call synthesizes the page from
the group's claims+snippets only (CR-3): merged prose + a structured **Sources/provenance block**
listing `[[doc:pdf_name]]` with page ranges and the verbatim snippets, plus `[[wikilinks]]` to
related canonical pages.

Quality knobs:
- **Min-source threshold**: a canonical concept appearing in `< MIN_SOURCES` docs (default 2)
  does not get its own page (avoids single-doc noise pages); still discoverable via its doc page.
- **Source cap**: pages with very many contributing docs cap snippets fed per aggregation call
  (and log the cap) to bound prompt size/cost.

Contradictions page: collect `contradiction_candidates` sharing a **canonical_slug**, then run an
explicit pairwise **quality-model comparison** ("do these stances actually conflict?") across
*different* docs — not a string compare. Confirmed conflicts are phrased on the page with both
sides' snippets + cites.

### Incremental path: `incremental_update(pdf_name)`

For opt-in auto-on-ingest, or manual "refresh":

1. Run Pass 1 for the new/changed doc only.
2. Canonicalize its candidates (may mint new canonical slugs / add aliases).
3. Affected canonical slugs = canonical slugs in that doc's extraction.
4. Pass 2 rebuilds only the pages whose canonical slug is in the affected set (+ contradictions
   page).
5. Manifest tracks which canonical slugs each doc contributes, so re-ingest/deletion diffs are
   exact, not guesses.

### Re-ingest hook

On PDF re-ingest: delete its `_extract.json`, remove its contributions from the registry/manifest,
mark affected canonical slugs stale (parallels tree-index auto-deletion). Pages rebuilt on next
compile; no dangling pages.

### Deletion hook (CR-4)

On doc removal: purge its `_extract.json` and all its manifest contributions; aliases it solely
introduced are retired; affected canonical pages are rebuilt (or deleted if they fall below
`MIN_SOURCES`).

## Wiki Search retrieval mode

`wiki_retrieval.wiki_search(query, source_filter=None) -> list[dict]` returns the exact chunk
dict the generator already consumes — **one chunk per underlying provenance item** (CR-2):

```python
{"text": <verbatim source snippet>, "source_pdf": <real source doc>,
 "page_start": ..., "page_end": ...,
 "section_hint": "wiki:<concept|entity>/<canonical-slug>",   # synthesized prose context, non-citable
 "chunk_index": ...}
```

- **Selection** (mirrors `tree_search`): one **draft**-model call ranks canonical page
  titles+slugs from the manifest registry against the query -> relevant canonical slugs -> expand
  to their provenance items as chunks. Ranking titles is the cheap task `tree_search` already
  trusts to draft.
- `source_pdf` is always a real source doc from manifest provenance — the citation never points at
  a wiki page.
- `source_filter` restricts to provenance items whose `source_pdf` matches.
- No changes to `generation.py` — Wiki Search is a drop-in third toggle.
- Selection feeds all canonical titles to the draft model; fine for a personal corpus, has a
  scale ceiling worth noting if the registry grows very large.

## Safety — fail-closed

The invariant "all retrieved context is scanned before generation" is preserved:

- `wiki_retrieval` runs the **same regex `_safety_scan`** that `tree_retrieval` runs on every
  returned chunk. Because chunks are verbatim source snippets, this scans the same class of text
  the rest of the pipeline scans. Flagged chunk -> dropped (same as tree/vector).
- Manifest stores the `rules_version` each extraction/page was compiled under; provenance
  predating the current rules version is re-scanned regardless of cache.
- Auto-compile is gated *after* the existing ingest scan/store, so a blocked/quarantined doc
  never reaches the wiki.

## UI, triggers & config

### Streamlit (`interfaces/streamlit_app.py`)

- Retrieval-mode toggle gains a third option: **Wiki Search** (alongside Vector / Tree).
- New **Knowledge Wiki** panel:
  - "Compile / Refresh Wiki" button (full or incremental), showing a **per-page** LLM-call
    estimate + confirmation before spending quality-model tokens (Pass 1 calls + canonicalization
    calls + one aggregation call per affected page; see Cost).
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
- `WIKI_MIN_SOURCES` (default `2`) — min contributing docs before a concept/entity page is minted.
- All mutations via `save_settings()` -> `_reload_settings()` (per CLAUDE.md gotcha).

### Ingestion hook

One guarded call after existing scan/store:
`if config.WIKI_AUTO_COMPILE: wiki_compile.incremental_update(pdf_name)`.

## Cost (honest accounting)

Incremental is cheaper than a full rebuild but is **not** free:

- Pass 1: ~1 quality call per doc (more for long docs, per `estimate_llm_calls`).
- Canonicalization: up to ~1 quality call per *unmatched* candidate (alias hits are free).
- Pass 2: **~1 quality call per affected page**. A doc touching 15 canonical concepts ⇒ ~15
  aggregation calls — comparable to OpenKB's "10-15 page updates per doc".
- Contradictions: pairwise quality comparisons among candidates sharing a canonical slug.

Therefore auto-on-ingest carries real per-ingest quality-model cost; the UI estimate is per-page,
not per-doc, and `WIKI_AUTO_COMPILE` defaults off.

## Error handling

- **Malformed LLM JSON (Pass 1 / canonicalization)** — reuse `tree_index` parse-and-warn (strip
  code fences, `json.loads`, log + return empty). Un-extractable doc is skipped, never crashes.
- **Partial compile failure (Pass 2)** — pages built independently; one failed page logs + skips,
  manifest not updated for it, others proceed. Re-run retries only missing/stale slugs.
- **Atomic writes** — each `.md` and the manifest written to temp file then renamed, so an
  interrupted compile or OneDrive grabbing a file mid-write never leaves a corrupt artifact.
- **Manifest single-writer** — a manual compile racing an auto-compile both touch the manifest; a
  simple file lock around manifest read-modify-write prevents last-writer-wins dropping work.
- **Missing source PDF at extract time** — same guard as `_extract_pages_text` (warn, empty).
- **Scanner-blocked source** — never reaches the wiki.

## Testing (pytest, matching `tests/` conventions; all LLM calls stubbed)

- `test_wiki_extract.py` — Pass 1: valid JSON -> cached extraction; malformed -> empty + warning;
  every item carries verbatim `snippet` + `pages`.
- `test_wiki_canonicalize.py` (CR-1) — alias/normalized match merges variants to one canonical
  slug; reconciliation call routes NEW vs existing; registry updated; downstream grouping keys on
  canonical slug.
- `test_wiki_aggregate.py` — Pass 2: cross-doc merge by canonical slug, `MIN_SOURCES` threshold,
  source cap honored, provenance block + snippets + wikilinks present; contradiction detection via
  pairwise comparison (same canonical slug, conflicting stance, different docs).
- `test_wiki_incremental.py` — adding one doc touches only affected canonical slugs; re-ingest
  stales old slugs via manifest diff; provenance correct.
- `test_wiki_deletion.py` (CR-4) — removing a doc purges its extraction + contributions; pages
  rebuilt or dropped below `MIN_SOURCES`; no orphaned provenance.
- `test_wiki_retrieval.py` (CR-2) — returns one chunk per provenance item with **real**
  `source_pdf` (never `wiki:`); `source_filter` honored; flagged chunk dropped by `_safety_scan`;
  `rules_version` mismatch forces re-scan.
- `test_wiki_safety.py` — fail-closed: malicious snippet dropped; auto-compile skipped for
  quarantined doc.

## Module boundaries (summary)

| Unit | Does | Depends on |
|---|---|---|
| `wiki_compile.extract_doc` | One doc -> extraction JSON w/ verbatim snippets | `generation`, `tree_index`, `_extract_pages_text` |
| `wiki_compile.canonicalize` | raw slug -> canonical slug; maintain registry (CR-1) | manifest registry, `generation`, `prompts` |
| `wiki_compile.build_wiki` | Extractions -> `.md` pages + manifest (CR-2/CR-3) | extraction cache, registry, `generation`, `prompts` |
| `wiki_compile.incremental_update` | One doc -> only affected pages rebuilt | `extract_doc`, `canonicalize`, `build_wiki`, manifest |
| `wiki_compile` deletion/re-ingest hooks | Purge contributions, rebuild affected (CR-4) | manifest, `build_wiki` |
| `wiki_retrieval.wiki_search` | Query -> source-resolved chunk dicts (CR-2) | manifest, `.md` pages, `generation` (draft), `_safety_scan` |
| Streamlit/CLI wiki UI | Trigger compile, browse pages | `wiki_compile`, manifest |
