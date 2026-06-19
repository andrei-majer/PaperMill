# PaperMill Compiled Wiki Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a persistent, cross-linked Compiled Wiki layer to PaperMill that synthesizes the ingested corpus into browsable Obsidian-style markdown pages and a third "Wiki Search" retrieval mode.

**Architecture:** Two-pass pipeline. Pass 1 extracts structured JSON (concepts/entities/claims with verbatim snippets + page cites) per document and caches it like tree indexes. A canonicalization step maps per-doc slugs to canonical slugs via a manifest registry. Pass 2 aggregates cached extractions into markdown pages keyed on canonical slugs. Retrieval expands selected pages back into source-resolved chunks so citations always point at the real source PDF, never the wiki.

**Tech Stack:** Python 3.13, existing PaperMill `core/` modules (`generation`, `scanner`, `tree_index`, `tree_retrieval`), `pdfplumber`, `pytest`. No new third-party dependencies.

## Global Constraints

- **No new dependencies** — reuse `core.generation._generate` / `_get_model`, not litellm/OpenAI Agents SDK.
- **Model roles are `"draft"` and `"polish"`** — the spec's "quality model" maps to `_get_model("polish")`. Compilation uses `"polish"`; Wiki Search *selection* uses `"draft"`.
- `_generate(model: str, system: str, messages: list[dict], max_tokens: int = 4096) -> tuple[str, GenerationStats]`.
- **Fail-closed safety** — every retrieved chunk passes the same regex `_safety_scan` pattern used in `core/tree_retrieval.py`.
- **Citations resolve to real sources** — wiki retrieval chunks carry a real `source_pdf` + page range, never `wiki:...`.
- **Settings** mutated only via `config.save_settings()` (which calls `_reload_settings()`); new config globals must be added to `_reload_settings()`.
- **Atomic writes** — `.md` and manifest written to a temp file then `os.replace`d (OneDrive can grab files mid-write).
- **Windows-only workspace**; run tests with `python -m pytest` from `paper-assistant/`.
- Retrieval chunk dict shape (must match `core/retrieval.py` / `tree_retrieval.py`): `{"text", "source_pdf", "page_start", "page_end", "section_hint", "chunk_index"}`.

---

## File Structure

- Create `core/wiki_manifest.py` — manifest load/save (atomic + in-process lock), canonical registry ops, per-page provenance, doc-contribution tracking.
- Create `core/wiki_compile.py` — `extract_doc`, `canonicalize`, `build_wiki`, `incremental_update`, `purge_doc`, `estimate_wiki_calls`.
- Create `core/wiki_retrieval.py` — `wiki_search`, reusing `tree_retrieval._safety_scan`.
- Modify `config.py` — wiki paths + settings (`WIKI_DIR`, `WIKI_AUTO_COMPILE`, `WIKI_COMPILE_MODEL_ROLE`, `WIKI_MIN_SOURCES`).
- Modify `core/prompts.py` — `WIKI_EXTRACTION_PROMPT`, `WIKI_CANONICALIZE_PROMPT`, `WIKI_CONCEPT_PAGE_PROMPT`, `WIKI_ENTITY_PAGE_PROMPT`, `WIKI_CONTRADICTION_PROMPT`.
- Modify `core/ingestion.py` — opt-in auto-compile hook at end of `ingest_pdf`; purge hook in re-ingest path.
- Modify `interfaces/cli.py` — `cmd_wiki_compile`, `cmd_wiki_list`, `cmd_wiki_show` + dispatch entries.
- Modify `interfaces/streamlit_app.py` — third retrieval toggle + Knowledge Wiki panel.
- Create tests: `tests/test_wiki_manifest.py`, `test_wiki_extract.py`, `test_wiki_canonicalize.py`, `test_wiki_aggregate.py`, `test_wiki_incremental.py`, `test_wiki_deletion.py`, `test_wiki_retrieval.py`, `test_wiki_safety.py`.

---

## Task 1: Config & storage scaffolding

**Files:**
- Modify: `config.py` (paths block ~line 15; `_reload_settings` ~line 45; dir-creation loop ~line 84)
- Test: `tests/test_wiki_config.py`

**Interfaces:**
- Produces: `config.WIKI_DIR: Path`, `config.WIKI_EXTRACTIONS_DIR: Path`, `config.WIKI_MANIFEST_PATH: Path`, `config.WIKI_AUTO_COMPILE: bool`, `config.WIKI_COMPILE_MODEL_ROLE: str`, `config.WIKI_MIN_SOURCES: int`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_wiki_config.py
import importlib


def test_wiki_paths_and_defaults_exist():
    import config
    importlib.reload(config)
    assert config.WIKI_DIR.name == "wiki"
    assert config.WIKI_EXTRACTIONS_DIR == config.WIKI_DIR / "_extractions"
    assert config.WIKI_MANIFEST_PATH == config.WIKI_DIR / "manifest.json"
    assert config.WIKI_DIR.exists()
    assert config.WIKI_EXTRACTIONS_DIR.exists()
    assert config.WIKI_AUTO_COMPILE is False
    assert config.WIKI_COMPILE_MODEL_ROLE == "polish"
    assert config.WIKI_MIN_SOURCES == 2


def test_wiki_settings_reload_round_trip():
    import config
    importlib.reload(config)
    original = config._load_settings()
    try:
        config.save_settings({"wiki_auto_compile": True, "wiki_min_sources": 3})
        assert config.WIKI_AUTO_COMPILE is True
        assert config.WIKI_MIN_SOURCES == 3
    finally:
        config.SETTINGS_PATH.write_text(__import__("json").dumps(original, indent=2), encoding="utf-8")
        config._reload_settings()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_wiki_config.py -v`
Expected: FAIL with `AttributeError: module 'config' has no attribute 'WIKI_DIR'`

- [ ] **Step 3: Add the paths** (in `config.py`, after `TREE_INDEX_DIR = DATA_DIR / "tree_indexes"` on line 15)

```python
WIKI_DIR = DATA_DIR / "wiki"
WIKI_EXTRACTIONS_DIR = WIKI_DIR / "_extractions"
WIKI_CONCEPTS_DIR = WIKI_DIR / "concepts"
WIKI_ENTITIES_DIR = WIKI_DIR / "entities"
WIKI_DOCS_DIR = WIKI_DIR / "docs"
WIKI_MANIFEST_PATH = WIKI_DIR / "manifest.json"
WIKI_CONTRADICTIONS_PATH = WIKI_DIR / "contradictions.md"
```

- [ ] **Step 4: Add settings globals + defaults** (module level, near line 102 in the Retrieval block)

```python
# ── Compiled Wiki ─────────────────────────────────────────────────────────
WIKI_AUTO_COMPILE = _user_settings.get("wiki_auto_compile", False)
WIKI_COMPILE_MODEL_ROLE = _user_settings.get("wiki_compile_model_role", "polish")
WIKI_MIN_SOURCES = _user_settings.get("wiki_min_sources", 2)
```

- [ ] **Step 5: Wire into `_reload_settings`** — add to the `global` declarations and assignments inside `_reload_settings()` (after the `LLM_PROVIDER...` global line ~50):

```python
    global WIKI_AUTO_COMPILE, WIKI_COMPILE_MODEL_ROLE, WIKI_MIN_SOURCES
```
and at the end of the function body:
```python
    WIKI_AUTO_COMPILE = _user_settings.get("wiki_auto_compile", False)
    WIKI_COMPILE_MODEL_ROLE = _user_settings.get("wiki_compile_model_role", "polish")
    WIKI_MIN_SOURCES = _user_settings.get("wiki_min_sources", 2)
```

- [ ] **Step 6: Create the directories** — extend the dir-creation loop (line 84):

```python
for d in (PDF_DIR, LANCEDB_DIR, VERSIONS_DIR, SECTIONS_DIR, TREE_INDEX_DIR,
          WIKI_DIR, WIKI_EXTRACTIONS_DIR, WIKI_CONCEPTS_DIR, WIKI_ENTITIES_DIR, WIKI_DOCS_DIR):
    d.mkdir(parents=True, exist_ok=True)
```

- [ ] **Step 7: Run tests to verify they pass**

Run: `python -m pytest tests/test_wiki_config.py -v`
Expected: PASS (2 passed)

- [ ] **Step 8: Commit**

```bash
git add config.py tests/test_wiki_config.py
git commit -m "feat(wiki): config paths and settings for compiled wiki"
```

---

## Task 2: Manifest module (registry, provenance, atomic writes)

**Files:**
- Create: `core/wiki_manifest.py`
- Test: `tests/test_wiki_manifest.py`

**Interfaces:**
- Produces:
  - `load_manifest() -> dict` — returns `{"concepts": {}, "entities": {}, "pages": {}, "docs": {}}` shape, creating defaults if missing.
  - `save_manifest(manifest: dict) -> None` — atomic write under in-process lock.
  - `resolve_canonical(manifest: dict, kind: str, name: str, raw_slug: str) -> str | None` — return canonical_slug if `name`/`raw_slug` matches an existing canonical name or alias (normalized), else `None`.
  - `register_canonical(manifest: dict, kind: str, canonical_slug: str, canonical_name: str) -> None`
  - `add_alias(manifest: dict, kind: str, canonical_slug: str, alias: str) -> None`
  - `set_doc_contributions(manifest: dict, pdf_name: str, concept_slugs: list[str], entity_slugs: list[str]) -> None`
  - `remove_doc(manifest: dict, pdf_name: str) -> set[str]` — drop the doc, return the set of canonical slugs it touched (for rebuild).
  - `slugify(name: str) -> str`
- `kind` is `"concepts"` or `"entities"`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_wiki_manifest.py
import importlib
import config
from core import wiki_manifest as wm


def _fresh_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WIKI_MANIFEST_PATH", tmp_path / "manifest.json")
    return wm.load_manifest()


def test_slugify():
    assert wm.slugify("Transformer Architecture!") == "transformer-architecture"


def test_register_and_resolve_by_name_and_alias(tmp_path, monkeypatch):
    m = _fresh_manifest(tmp_path, monkeypatch)
    wm.register_canonical(m, "concepts", "transformer-architecture", "Transformer Architecture")
    wm.add_alias(m, "concepts", "transformer-architecture", "Transformers")
    assert wm.resolve_canonical(m, "concepts", "Transformer Architecture", "x") == "transformer-architecture"
    assert wm.resolve_canonical(m, "concepts", "transformers", "x") == "transformer-architecture"
    assert wm.resolve_canonical(m, "concepts", "Diffusion Models", "diffusion") is None


def test_save_and_load_round_trip(tmp_path, monkeypatch):
    m = _fresh_manifest(tmp_path, monkeypatch)
    wm.register_canonical(m, "entities", "bert", "BERT")
    wm.save_manifest(m)
    reloaded = wm.load_manifest()
    assert "bert" in reloaded["entities"]


def test_remove_doc_returns_touched_slugs(tmp_path, monkeypatch):
    m = _fresh_manifest(tmp_path, monkeypatch)
    wm.set_doc_contributions(m, "a.pdf", ["transformer-architecture"], ["bert"])
    touched = wm.remove_doc(m, "a.pdf")
    assert touched == {"transformer-architecture", "bert"}
    assert "a.pdf" not in m["docs"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_wiki_manifest.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'core.wiki_manifest'`

- [ ] **Step 3: Write the implementation**

```python
# core/wiki_manifest.py
"""Compiled-wiki manifest: canonical registry, page provenance, doc contributions.

The manifest is the source of truth for entity resolution (canonical slugs +
aliases), which docs contribute to which canonical pages, and the rules_version
each page was compiled under.
"""

import json
import logging
import os
import re
import threading

import config

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()

_DEFAULT = {"concepts": {}, "entities": {}, "pages": {}, "docs": {}}
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def slugify(name: str) -> str:
    s = _NON_ALNUM.sub("-", name.strip().lower()).strip("-")
    return s or "untitled"


def _normalize(name: str) -> str:
    return _NON_ALNUM.sub(" ", name.strip().lower()).strip()


def load_manifest() -> dict:
    path = config.WIKI_MANIFEST_PATH
    if not path.exists():
        return json.loads(json.dumps(_DEFAULT))
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning("Wiki manifest unreadable (%s); starting fresh", e)
        return json.loads(json.dumps(_DEFAULT))
    for k, v in _DEFAULT.items():
        data.setdefault(k, json.loads(json.dumps(v)))
    return data


def save_manifest(manifest: dict) -> None:
    path = config.WIKI_MANIFEST_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)


def register_canonical(manifest: dict, kind: str, canonical_slug: str, canonical_name: str) -> None:
    reg = manifest.setdefault(kind, {})
    entry = reg.setdefault(canonical_slug, {"canonical_name": canonical_name, "aliases": []})
    entry["canonical_name"] = canonical_name


def add_alias(manifest: dict, kind: str, canonical_slug: str, alias: str) -> None:
    entry = manifest.setdefault(kind, {}).get(canonical_slug)
    if entry is None:
        return
    norm = _normalize(alias)
    if norm and norm not in entry["aliases"]:
        entry["aliases"].append(norm)


def resolve_canonical(manifest: dict, kind: str, name: str, raw_slug: str) -> str | None:
    norm = _normalize(name)
    for slug, entry in manifest.get(kind, {}).items():
        if _normalize(entry.get("canonical_name", "")) == norm:
            return slug
        if norm in entry.get("aliases", []):
            return slug
    return None


def set_doc_contributions(manifest: dict, pdf_name: str, concept_slugs: list[str], entity_slugs: list[str]) -> None:
    manifest.setdefault("docs", {})[pdf_name] = {
        "concepts": sorted(set(concept_slugs)),
        "entities": sorted(set(entity_slugs)),
    }


def remove_doc(manifest: dict, pdf_name: str) -> set[str]:
    entry = manifest.setdefault("docs", {}).pop(pdf_name, None)
    if not entry:
        return set()
    return set(entry.get("concepts", [])) | set(entry.get("entities", []))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_wiki_manifest.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add core/wiki_manifest.py tests/test_wiki_manifest.py
git commit -m "feat(wiki): manifest with canonical registry and provenance"
```

---

## Task 3: Prompts

**Files:**
- Modify: `core/prompts.py` (append after `TREE_RETRIEVAL_PROMPT`, before the `_PROMPT_DEFAULTS` block ~line 219)
- Test: `tests/test_wiki_prompts.py`

**Interfaces:**
- Produces (module constants): `WIKI_EXTRACTION_PROMPT`, `WIKI_CANONICALIZE_PROMPT`, `WIKI_CONCEPT_PAGE_PROMPT`, `WIKI_ENTITY_PAGE_PROMPT`, `WIKI_CONTRADICTION_PROMPT`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_wiki_prompts.py
from core import prompts


def test_extraction_prompt_has_placeholders():
    p = prompts.WIKI_EXTRACTION_PROMPT
    assert "{pdf_name}" in p and "{pages_text}" in p
    assert "snippet" in p and "pages" in p


def test_canonicalize_prompt_has_placeholders():
    p = prompts.WIKI_CANONICALIZE_PROMPT
    assert "{candidate}" in p and "{existing}" in p


def test_page_prompts_have_placeholders():
    assert "{name}" in prompts.WIKI_CONCEPT_PAGE_PROMPT
    assert "{claims}" in prompts.WIKI_CONCEPT_PAGE_PROMPT
    assert "{name}" in prompts.WIKI_ENTITY_PAGE_PROMPT
    assert "{pairs}" in prompts.WIKI_CONTRADICTION_PROMPT
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_wiki_prompts.py -v`
Expected: FAIL with `AttributeError: module 'core.prompts' has no attribute 'WIKI_EXTRACTION_PROMPT'`

- [ ] **Step 3: Add the prompts**

```python
# ── Compiled Wiki Prompts ──────────────────────────────────────────────────

WIKI_EXTRACTION_PROMPT = """\
You are building a knowledge base from an academic document named "{pdf_name}".

**Document content (with page markers):**
{pages_text}

**Instructions:**
Extract the key knowledge as JSON. Use ONLY information present in the text above; do not
add outside knowledge. For every item include a VERBATIM snippet copied exactly from the text
and the page number(s) it appears on.

Return ONLY this JSON object, no markdown fences:
{{
  "concepts": [
    {{"name": "concept name", "raw_slug": "concept-name",
      "claim": "what this document says about it",
      "snippet": "verbatim text from the document", "pages": [N]}}
  ],
  "entities": [
    {{"name": "entity name", "type": "method|dataset|author|tool|model",
      "raw_slug": "entity-name", "mention": "how it is used here",
      "snippet": "verbatim text", "pages": [N]}}
  ],
  "summary": "a 3-6 sentence structured summary of the document in markdown",
  "contradiction_candidates": [
    {{"raw_slug": "concept-name", "stance": "the claim/position taken",
      "snippet": "verbatim text", "pages": [N]}}
  ]
}}

Drop any item for which you cannot provide a verbatim snippet. Return ONLY valid JSON.
"""

WIKI_CANONICALIZE_PROMPT = """\
You are deduplicating knowledge-base page names.

**Candidate ({kind}):** {candidate}

**Existing canonical pages:**
{existing}

**Instructions:**
Decide whether the candidate refers to the SAME thing as one of the existing pages
(synonyms, abbreviations, or spelling variants count as the same).

Return ONLY this JSON object, no markdown fences:
{{"match": "<canonical_slug of the match, or the string NEW if none>"}}
"""

WIKI_CONCEPT_PAGE_PROMPT = """\
You are writing a wiki page for the concept "{name}" by synthesizing what multiple sources say.

**Claims from sources (each has a verbatim snippet, source, and pages):**
{claims}

**Related pages you may link to:** {related}

**Instructions:**
- Synthesize ONLY from the claims above. Do not add outside knowledge.
- Group by theme, not by source.
- Link related concepts/entities inline using [[wikilink]] syntax from the related list.
- Do NOT invent citations; the Sources section is supplied separately by the system.

Return the page body in Markdown (no top-level # heading; start at prose or ## subheadings).
"""

WIKI_ENTITY_PAGE_PROMPT = """\
You are writing a wiki page for the entity "{name}" (type: {etype}).

**Mentions from sources (each has a verbatim snippet, source, and pages):**
{claims}

**Related pages you may link to:** {related}

**Instructions:**
- Aggregate ONLY from the mentions above. Do not add outside knowledge.
- Describe what the entity is and how the corpus uses it.
- Link related pages inline using [[wikilink]] syntax from the related list.

Return the page body in Markdown (no top-level # heading).
"""

WIKI_CONTRADICTION_PROMPT = """\
You are identifying genuine disagreements between sources.

**Candidate stance pairs (same concept, different documents):**
{pairs}

**Instructions:**
For each pair, decide whether the two stances genuinely CONFLICT (not merely differ in focus).

Return ONLY this JSON object, no markdown fences:
{{"conflicts": [
  {{"concept": "concept name", "summary": "one sentence describing the disagreement",
    "a_doc": "...", "b_doc": "..."}}
]}}
"""
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_wiki_prompts.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add core/prompts.py tests/test_wiki_prompts.py
git commit -m "feat(wiki): extraction, canonicalize, page and contradiction prompts"
```

---

## Task 4: Pass 1 — per-doc extraction

**Files:**
- Create: `core/wiki_compile.py` (start the module here)
- Test: `tests/test_wiki_extract.py`

**Interfaces:**
- Consumes: `prompts.WIKI_EXTRACTION_PROMPT`, `generation._generate`, `generation._get_model`, `tree_retrieval._extract_pages_text`, `tree_index.load_tree_index`.
- Produces:
  - `_parse_json(text: str) -> dict | None` — strip fences, `json.loads`, warn+`None` on failure.
  - `extract_doc(pdf_name: str) -> dict | None` — returns the extraction dict (with `pdf_name`, `rules_version`, lists) and writes `config.WIKI_EXTRACTIONS_DIR / f"{pdf_name}_extract.json"`.
  - `load_extraction(pdf_name: str) -> dict | None`
  - `_extraction_path(pdf_name: str) -> Path`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_wiki_extract.py
import json
import config
from core import wiki_compile


_VALID = json.dumps({
    "concepts": [{"name": "Transformers", "raw_slug": "transformers",
                  "claim": "uses attention", "snippet": "self-attention", "pages": [3]}],
    "entities": [{"name": "BERT", "type": "model", "raw_slug": "bert",
                  "mention": "baseline", "snippet": "BERT baseline", "pages": [4]}],
    "summary": "A paper about attention.",
    "contradiction_candidates": [],
})


def test_extract_doc_caches_and_carries_snippets(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WIKI_EXTRACTIONS_DIR", tmp_path)
    monkeypatch.setattr(wiki_compile, "_load_doc_text", lambda n: "page text")
    monkeypatch.setattr(wiki_compile, "_generate", lambda *a, **k: (_VALID, None))
    monkeypatch.setattr(wiki_compile, "_get_model", lambda role: "stub")

    result = wiki_compile.extract_doc("a.pdf")

    assert result["pdf_name"] == "a.pdf"
    assert result["concepts"][0]["snippet"] == "self-attention"
    assert result["concepts"][0]["pages"] == [3]
    assert (tmp_path / "a.pdf_extract.json").exists()


def test_extract_doc_handles_malformed_json(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WIKI_EXTRACTIONS_DIR", tmp_path)
    monkeypatch.setattr(wiki_compile, "_load_doc_text", lambda n: "page text")
    monkeypatch.setattr(wiki_compile, "_generate", lambda *a, **k: ("not json", None))
    monkeypatch.setattr(wiki_compile, "_get_model", lambda role: "stub")

    assert wiki_compile.extract_doc("a.pdf") is None


def test_parse_json_strips_fences():
    assert wiki_compile._parse_json('```json\n{"a": 1}\n```') == {"a": 1}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_wiki_extract.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'core.wiki_compile'`

- [ ] **Step 3: Write the implementation**

```python
# core/wiki_compile.py
"""Compiled-wiki builder: Pass 1 (extraction), canonicalization, Pass 2 (aggregation)."""

import json
import logging
from pathlib import Path

import config
from core.generation import _generate, _get_model
from core import prompts
from core import wiki_manifest as wm
from core.scanner import load_rules_version
from core.tree_retrieval import _extract_pages_text
from core.tree_index import load_tree_index

logger = logging.getLogger(__name__)


def _extraction_path(pdf_name: str) -> Path:
    return config.WIKI_EXTRACTIONS_DIR / f"{pdf_name}_extract.json"


def load_extraction(pdf_name: str) -> dict | None:
    path = _extraction_path(pdf_name)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning("Unreadable extraction for %s: %s", pdf_name, e)
        return None


def _parse_json(text: str) -> dict | None:
    t = text.strip()
    if t.startswith("```"):
        t = "\n".join(l for l in t.split("\n") if not l.strip().startswith("```"))
    try:
        return json.loads(t)
    except json.JSONDecodeError as e:
        logger.warning("Wiki JSON parse failure: %s", e)
        return None


def _load_doc_text(pdf_name: str) -> str:
    """Build the extraction input from the tree index (summaries) + page text."""
    tree = load_tree_index(pdf_name)
    total = tree.get("total_pages", 1) if tree else 1
    # Cap to keep within context; long docs rely on their summaries inside page text.
    return _extract_pages_text(pdf_name, 1, total)


def extract_doc(pdf_name: str) -> dict | None:
    """Pass 1: extract structured knowledge for one document. Caches to disk."""
    doc_text = _load_doc_text(pdf_name)
    if not doc_text.strip():
        logger.warning("No text for %s; skipping extraction", pdf_name)
        return None

    prompt = prompts.WIKI_EXTRACTION_PROMPT.format(pdf_name=pdf_name, pages_text=doc_text)
    system = "You build structured knowledge bases. Return only valid JSON."
    text, _ = _generate(_get_model(config.WIKI_COMPILE_MODEL_ROLE), system,
                        [{"role": "user", "content": prompt}], max_tokens=4096)

    data = _parse_json(text)
    if not data:
        return None

    result = {
        "pdf_name": pdf_name,
        "rules_version": load_rules_version(),
        "concepts": [c for c in data.get("concepts", []) if c.get("snippet")],
        "entities": [e for e in data.get("entities", []) if e.get("snippet")],
        "summary": data.get("summary", ""),
        "contradiction_candidates": [c for c in data.get("contradiction_candidates", []) if c.get("snippet")],
    }

    path = _extraction_path(pdf_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    import os
    os.replace(tmp, path)
    return result
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_wiki_extract.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add core/wiki_compile.py tests/test_wiki_extract.py
git commit -m "feat(wiki): Pass 1 per-doc extraction with verbatim snippets"
```

---

## Task 5: Canonicalization (CR-1)

**Files:**
- Modify: `core/wiki_compile.py`
- Test: `tests/test_wiki_canonicalize.py`

**Interfaces:**
- Consumes: `wiki_manifest` ops, `prompts.WIKI_CANONICALIZE_PROMPT`, `_generate`, `_get_model`.
- Produces:
  - `canonicalize(manifest: dict, extraction: dict) -> dict` — returns `{"concepts": {canonical_slug: name}, "entities": {canonical_slug: name}}` for the doc, mutating `manifest` registry (mints new slugs / adds aliases). Tags each extraction item in place with a `canonical_slug` key.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_wiki_canonicalize.py
import config
from core import wiki_compile
from core import wiki_manifest as wm


def test_alias_match_merges_without_llm(monkeypatch):
    m = wm.load_manifest.__wrapped__() if hasattr(wm.load_manifest, "__wrapped__") else {"concepts": {}, "entities": {}, "pages": {}, "docs": {}}
    wm.register_canonical(m, "concepts", "transformer-architecture", "Transformer Architecture")
    wm.add_alias(m, "concepts", "transformer-architecture", "Transformers")

    def _boom(*a, **k):
        raise AssertionError("LLM should not be called on alias hit")
    monkeypatch.setattr(wiki_compile, "_generate", _boom)

    extraction = {"concepts": [{"name": "transformers", "raw_slug": "transformers"}], "entities": []}
    out = wiki_compile.canonicalize(m, extraction)
    assert "transformer-architecture" in out["concepts"]
    assert extraction["concepts"][0]["canonical_slug"] == "transformer-architecture"


def test_llm_routes_new_vs_existing(monkeypatch):
    m = {"concepts": {}, "entities": {}, "pages": {}, "docs": {}}
    monkeypatch.setattr(wiki_compile, "_get_model", lambda role: "stub")
    monkeypatch.setattr(wiki_compile, "_generate", lambda *a, **k: ('{"match": "NEW"}', None))
    extraction = {"concepts": [{"name": "Diffusion Models", "raw_slug": "diffusion-models"}], "entities": []}
    out = wiki_compile.canonicalize(m, extraction)
    assert "diffusion-models" in out["concepts"]
    assert m["concepts"]["diffusion-models"]["canonical_name"] == "Diffusion Models"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_wiki_canonicalize.py -v`
Expected: FAIL with `AttributeError: module 'core.wiki_compile' has no attribute 'canonicalize'`

- [ ] **Step 3: Write the implementation** (append to `core/wiki_compile.py`)

```python
def _canonicalize_one(manifest: dict, kind: str, name: str, raw_slug: str) -> str:
    existing = wm.resolve_canonical(manifest, kind, name, raw_slug)
    if existing:
        wm.add_alias(manifest, kind, existing, name)
        return existing

    registry = manifest.get(kind, {})
    if registry:
        listing = "\n".join(f"- {slug}: {e['canonical_name']}" for slug, e in registry.items())
        prompt = prompts.WIKI_CANONICALIZE_PROMPT.format(
            kind=kind.rstrip("s"), candidate=name, existing=listing)
        text, _ = _generate(_get_model(config.WIKI_COMPILE_MODEL_ROLE),
                            "You deduplicate names. Return only valid JSON.",
                            [{"role": "user", "content": prompt}], max_tokens=128)
        parsed = _parse_json(text) or {}
        match = parsed.get("match", "NEW")
        if match != "NEW" and match in registry:
            wm.add_alias(manifest, kind, match, name)
            return match

    slug = wm.slugify(raw_slug or name)
    wm.register_canonical(manifest, kind, slug, name)
    return slug


def canonicalize(manifest: dict, extraction: dict) -> dict:
    out = {"concepts": {}, "entities": {}}
    for kind in ("concepts", "entities"):
        for item in extraction.get(kind, []):
            slug = _canonicalize_one(manifest, kind, item.get("name", ""), item.get("raw_slug", ""))
            item["canonical_slug"] = slug
            out[kind][slug] = item.get("name", "")
    return out
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_wiki_canonicalize.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add core/wiki_compile.py tests/test_wiki_canonicalize.py
git commit -m "feat(wiki): canonicalization with alias-first, LLM-fallback entity resolution"
```

---

## Task 6: Pass 2 — aggregation, pages, contradictions

**Files:**
- Modify: `core/wiki_compile.py`
- Test: `tests/test_wiki_aggregate.py`

**Interfaces:**
- Consumes: `load_extraction`, `canonicalize`, page prompts, manifest ops, `_generate`, `_get_model`, `config.WIKI_MIN_SOURCES`, `config.WIKI_CONCEPTS_DIR` / `WIKI_ENTITIES_DIR` / `WIKI_DOCS_DIR` / `WIKI_CONTRADICTIONS_PATH`.
- Produces:
  - `build_wiki(only_slugs: set[str] | None = None) -> dict` — full build (`None`) or selective rebuild. Reads all cached extractions, canonicalizes, groups by canonical slug, writes `.md` pages + per-doc pages + contradictions page, updates manifest (`pages`, `docs`, registry, `rules_version`), saves manifest. Returns `{"pages_written": int, "skipped_min_sources": int}`.
  - `_write_page(path: Path, title: str, body: str, provenance: list[dict]) -> None` — atomic markdown write with a **Sources** provenance block.
  - `_SOURCE_CAP = 20`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_wiki_aggregate.py
import json
import config
from core import wiki_compile
from core import wiki_manifest as wm


def _seed(tmp_path, monkeypatch, extractions):
    monkeypatch.setattr(config, "WIKI_EXTRACTIONS_DIR", tmp_path / "_ex")
    monkeypatch.setattr(config, "WIKI_CONCEPTS_DIR", tmp_path / "concepts")
    monkeypatch.setattr(config, "WIKI_ENTITIES_DIR", tmp_path / "entities")
    monkeypatch.setattr(config, "WIKI_DOCS_DIR", tmp_path / "docs")
    monkeypatch.setattr(config, "WIKI_CONTRADICTIONS_PATH", tmp_path / "contradictions.md")
    monkeypatch.setattr(config, "WIKI_MANIFEST_PATH", tmp_path / "manifest.json")
    monkeypatch.setattr(config, "WIKI_MIN_SOURCES", 2)
    for d in (config.WIKI_EXTRACTIONS_DIR, config.WIKI_CONCEPTS_DIR,
              config.WIKI_ENTITIES_DIR, config.WIKI_DOCS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    for name, data in extractions.items():
        (config.WIKI_EXTRACTIONS_DIR / f"{name}_extract.json").write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(wiki_compile, "_get_model", lambda role: "stub")
    monkeypatch.setattr(wiki_compile, "_generate", lambda *a, **k: ("synthesized body [[bert]]", None))


def _concept(name, slug, snippet, pages, pdf):
    return {"name": name, "raw_slug": slug, "claim": "c", "snippet": snippet, "pages": pages, "_pdf": pdf}


def test_concept_merged_across_docs_meets_min_sources(tmp_path, monkeypatch):
    ex = {
        "a.pdf": {"pdf_name": "a.pdf", "rules_version": "1",
                  "concepts": [_concept("Transformers", "transformers", "s1", [1], "a.pdf")],
                  "entities": [], "summary": "sa", "contradiction_candidates": []},
        "b.pdf": {"pdf_name": "b.pdf", "rules_version": "1",
                  "concepts": [_concept("transformers", "transformers", "s2", [2], "b.pdf")],
                  "entities": [], "summary": "sb", "contradiction_candidates": []},
    }
    _seed(tmp_path, monkeypatch, ex)
    monkeypatch.setattr(wiki_compile, "_generate", lambda *a, **k: ("body", None))
    monkeypatch.setattr(wiki_compile, "_canonicalize_one", lambda m, k, n, r: "transformers")

    stats = wiki_compile.build_wiki()
    page = (config.WIKI_CONCEPTS_DIR / "transformers.md").read_text(encoding="utf-8")
    assert "Sources" in page and "a.pdf" in page and "b.pdf" in page
    assert stats["pages_written"] >= 1


def test_single_source_concept_skipped(tmp_path, monkeypatch):
    ex = {"a.pdf": {"pdf_name": "a.pdf", "rules_version": "1",
                    "concepts": [_concept("Solo", "solo", "s1", [1], "a.pdf")],
                    "entities": [], "summary": "sa", "contradiction_candidates": []}}
    _seed(tmp_path, monkeypatch, ex)
    monkeypatch.setattr(wiki_compile, "_canonicalize_one", lambda m, k, n, r: "solo")
    stats = wiki_compile.build_wiki()
    assert not (config.WIKI_CONCEPTS_DIR / "solo.md").exists()
    assert stats["skipped_min_sources"] >= 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_wiki_aggregate.py -v`
Expected: FAIL with `AttributeError: module 'core.wiki_compile' has no attribute 'build_wiki'`

- [ ] **Step 3: Write the implementation** (append to `core/wiki_compile.py`)

```python
import os

_SOURCE_CAP = 20


def _write_page(path: Path, title: str, body: str, provenance: list[dict]) -> None:
    lines = [f"# {title}", "", body.strip(), "", "## Sources", ""]
    for p in provenance:
        pages = p.get("pages", [])
        rng = f"pp. {min(pages)}-{max(pages)}" if pages else ""
        lines.append(f"- [[doc:{p['source_pdf']}]] {rng}")
        if p.get("snippet"):
            lines.append(f"  > {p['snippet']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _format_claims(items: list[dict]) -> str:
    return "\n".join(
        f"- ({it['_pdf']}, pp. {it.get('pages', [])}) {it.get('claim') or it.get('mention', '')} "
        f"— snippet: {it.get('snippet', '')}"
        for it in items[:_SOURCE_CAP]
    )


def _provenance(items: list[dict]) -> list[dict]:
    return [{"source_pdf": it["_pdf"], "pages": it.get("pages", []), "snippet": it.get("snippet", "")}
            for it in items]


def build_wiki(only_slugs: set[str] | None = None) -> dict:
    manifest = wm.load_manifest()
    extractions = []
    for f in sorted(config.WIKI_EXTRACTIONS_DIR.glob("*_extract.json")):
        try:
            extractions.append(json.loads(f.read_text(encoding="utf-8")))
        except Exception as e:
            logger.warning("Skipping unreadable extraction %s: %s", f.name, e)

    groups = {"concepts": {}, "entities": {}}
    contradiction_items = {}
    for ex in extractions:
        pdf = ex["pdf_name"]
        canonicalize(manifest, ex)
        wm.set_doc_contributions(
            manifest, pdf,
            [c["canonical_slug"] for c in ex.get("concepts", [])],
            [e["canonical_slug"] for e in ex.get("entities", [])],
        )
        for kind in ("concepts", "entities"):
            for it in ex.get(kind, []):
                it = {**it, "_pdf": pdf}
                groups[kind].setdefault(it["canonical_slug"], []).append(it)
        for c in ex.get("contradiction_candidates", []):
            contradiction_items.setdefault(wm.slugify(c.get("raw_slug", "")), []).append({**c, "_pdf": pdf})

    written = 0
    skipped = 0
    rules_version = load_rules_version()
    all_titles = {**{s: e["canonical_name"] for s, e in manifest["concepts"].items()},
                  **{s: e["canonical_name"] for s, e in manifest["entities"].items()}}
    related_list = ", ".join(f"[[{s}]]" for s in list(all_titles)[:30])

    page_dirs = {"concepts": config.WIKI_CONCEPTS_DIR, "entities": config.WIKI_ENTITIES_DIR}
    page_prompts = {"concepts": prompts.WIKI_CONCEPT_PAGE_PROMPT, "entities": prompts.WIKI_ENTITY_PAGE_PROMPT}

    for kind in ("concepts", "entities"):
        for slug, items in groups[kind].items():
            if only_slugs is not None and slug not in only_slugs:
                continue
            distinct_docs = {it["_pdf"] for it in items}
            if len(distinct_docs) < config.WIKI_MIN_SOURCES:
                skipped += 1
                continue
            name = manifest[kind][slug]["canonical_name"]
            fmt = {"name": name, "claims": _format_claims(items), "related": related_list}
            if kind == "entities":
                fmt["etype"] = items[0].get("type", "")
            body, _ = _generate(_get_model(config.WIKI_COMPILE_MODEL_ROLE),
                                "You write knowledge-base pages. Use only provided claims.",
                                [{"role": "user", "content": page_prompts[kind].format(**fmt)}],
                                max_tokens=2048)
            _write_page(page_dirs[kind] / f"{slug}.md", name, body, _provenance(items))
            manifest["pages"][f"{kind}/{slug}"] = {
                "title": name, "kind": kind,
                "sources": sorted(distinct_docs), "rules_version": rules_version,
            }
            written += 1

    # Per-doc summary pages (always written; no min-source rule)
    for ex in extractions:
        pdf = ex["pdf_name"]
        if only_slugs is not None and f"doc/{pdf}" not in only_slugs:
            continue
        _write_page(config.WIKI_DOCS_DIR / f"{pdf}.md", pdf, ex.get("summary", ""), [])

    _build_contradictions(contradiction_items, manifest)
    wm.save_manifest(manifest)
    return {"pages_written": written, "skipped_min_sources": skipped}


def _build_contradictions(items_by_slug: dict, manifest: dict) -> None:
    pairs = []
    for slug, items in items_by_slug.items():
        docs = {it["_pdf"] for it in items}
        if len(docs) < 2:
            continue
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if items[i]["_pdf"] != items[j]["_pdf"]:
                    pairs.append((slug, items[i], items[j]))
    if not pairs:
        return
    listing = "\n".join(
        f"- concept {s}: A=({a['_pdf']}) \"{a.get('stance','')}\" vs B=({b['_pdf']}) \"{b.get('stance','')}\""
        for s, a, b in pairs[:_SOURCE_CAP]
    )
    text, _ = _generate(_get_model(config.WIKI_COMPILE_MODEL_ROLE),
                        "You detect genuine contradictions. Return only valid JSON.",
                        [{"role": "user", "content": prompts.WIKI_CONTRADICTION_PROMPT.format(pairs=listing)}],
                        max_tokens=1024)
    parsed = _parse_json(text) or {}
    lines = ["# Contradictions", ""]
    for c in parsed.get("conflicts", []):
        lines.append(f"- **{c.get('concept','')}**: {c.get('summary','')} "
                     f"([[doc:{c.get('a_doc','')}]] vs [[doc:{c.get('b_doc','')}]])")
    tmp = config.WIKI_CONTRADICTIONS_PATH.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, config.WIKI_CONTRADICTIONS_PATH)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_wiki_aggregate.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add core/wiki_compile.py tests/test_wiki_aggregate.py
git commit -m "feat(wiki): Pass 2 aggregation, min-source threshold, contradictions"
```

---

## Task 7: Incremental update, re-ingest staleness & deletion (CR-4)

**Files:**
- Modify: `core/wiki_compile.py`
- Test: `tests/test_wiki_incremental.py`, `tests/test_wiki_deletion.py`

**Interfaces:**
- Consumes: `extract_doc`, `canonicalize`, `build_wiki`, `wiki_manifest.remove_doc`, `load_manifest`/`save_manifest`.
- Produces:
  - `incremental_update(pdf_name: str) -> dict` — extract one doc, canonicalize against manifest, compute affected slugs (its canonical slugs ∪ previously-contributed slugs), call `build_wiki(only_slugs=affected | {f"doc/{pdf_name}"})`.
  - `purge_doc(pdf_name: str) -> set[str]` — delete extraction file, `remove_doc` from manifest, delete its per-doc page, return touched slugs, then `build_wiki(only_slugs=touched)` to rebuild/clean affected pages.
  - `estimate_wiki_calls(pdf_name: str | None) -> int` — per-page estimate for the UI.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_wiki_incremental.py
import config
from core import wiki_compile


def test_incremental_only_rebuilds_affected(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WIKI_MANIFEST_PATH", tmp_path / "manifest.json")
    captured = {}
    ex = {"pdf_name": "a.pdf", "rules_version": "1",
          "concepts": [{"name": "X", "raw_slug": "x", "canonical_slug": "x", "snippet": "s", "pages": [1]}],
          "entities": [], "summary": "", "contradiction_candidates": []}
    monkeypatch.setattr(wiki_compile, "extract_doc", lambda n: ex)
    monkeypatch.setattr(wiki_compile, "canonicalize", lambda m, e: {"concepts": {"x": "X"}, "entities": {}})
    monkeypatch.setattr(wiki_compile, "build_wiki", lambda only_slugs=None: captured.update({"slugs": only_slugs}) or {"pages_written": 0, "skipped_min_sources": 0})

    wiki_compile.incremental_update("a.pdf")
    assert "x" in captured["slugs"]
    assert "doc/a.pdf" in captured["slugs"]
```

```python
# tests/test_wiki_deletion.py
import json
import config
from core import wiki_compile
from core import wiki_manifest as wm


def test_purge_doc_removes_extraction_and_rebuilds(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WIKI_EXTRACTIONS_DIR", tmp_path / "_ex")
    monkeypatch.setattr(config, "WIKI_DOCS_DIR", tmp_path / "docs")
    monkeypatch.setattr(config, "WIKI_MANIFEST_PATH", tmp_path / "manifest.json")
    config.WIKI_EXTRACTIONS_DIR.mkdir(parents=True, exist_ok=True)
    config.WIKI_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (config.WIKI_EXTRACTIONS_DIR / "a.pdf_extract.json").write_text("{}", encoding="utf-8")
    (config.WIKI_DOCS_DIR / "a.pdf.md").write_text("x", encoding="utf-8")

    m = wm.load_manifest()
    wm.set_doc_contributions(m, "a.pdf", ["x"], ["bert"])
    wm.save_manifest(m)

    rebuilt = {}
    monkeypatch.setattr(wiki_compile, "build_wiki", lambda only_slugs=None: rebuilt.update({"slugs": only_slugs}) or {})

    touched = wiki_compile.purge_doc("a.pdf")
    assert touched == {"x", "bert"}
    assert not (config.WIKI_EXTRACTIONS_DIR / "a.pdf_extract.json").exists()
    assert not (config.WIKI_DOCS_DIR / "a.pdf.md").exists()
    assert "a.pdf" not in wm.load_manifest()["docs"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_wiki_incremental.py tests/test_wiki_deletion.py -v`
Expected: FAIL with `AttributeError: ... has no attribute 'incremental_update'` / `'purge_doc'`

- [ ] **Step 3: Write the implementation** (append to `core/wiki_compile.py`)

```python
def incremental_update(pdf_name: str) -> dict:
    manifest = wm.load_manifest()
    prior = manifest.get("docs", {}).get(pdf_name, {})
    prior_slugs = set(prior.get("concepts", [])) | set(prior.get("entities", []))

    extraction = extract_doc(pdf_name)
    if not extraction:
        return {"pages_written": 0, "skipped_min_sources": 0}

    canon = canonicalize(manifest, extraction)
    wm.save_manifest(manifest)
    new_slugs = set(canon["concepts"]) | set(canon["entities"])

    affected = prior_slugs | new_slugs | {f"doc/{pdf_name}"}
    return build_wiki(only_slugs=affected)


def purge_doc(pdf_name: str) -> set[str]:
    path = _extraction_path(pdf_name)
    if path.exists():
        path.unlink()
    doc_page = config.WIKI_DOCS_DIR / f"{pdf_name}.md"
    if doc_page.exists():
        doc_page.unlink()
    manifest = wm.load_manifest()
    touched = wm.remove_doc(manifest, pdf_name)
    wm.save_manifest(manifest)
    if touched:
        build_wiki(only_slugs=touched)
    return touched


def estimate_wiki_calls(pdf_name: str | None) -> int:
    """Rough per-page estimate for the UI (Pass 1 + canonicalization + 1 per affected page)."""
    if pdf_name:
        ex = load_extraction(pdf_name)
        pages = len({c["canonical_slug"] for c in (ex or {}).get("concepts", []) if c.get("canonical_slug")}) if ex else 5
        return 1 + pages
    manifest = wm.load_manifest()
    return 1 + len(manifest.get("pages", {})) + len(list(config.WIKI_EXTRACTIONS_DIR.glob("*_extract.json")))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_wiki_incremental.py tests/test_wiki_deletion.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add core/wiki_compile.py tests/test_wiki_incremental.py tests/test_wiki_deletion.py
git commit -m "feat(wiki): incremental update, deletion purge, call estimate"
```

---

## Task 8: Wiki Search retrieval mode (CR-2) + safety

**Files:**
- Create: `core/wiki_retrieval.py`
- Test: `tests/test_wiki_retrieval.py`, `tests/test_wiki_safety.py`

**Interfaces:**
- Consumes: `wiki_manifest.load_manifest`, page `.md` files, `generation._generate`/`_get_model("draft")`, `tree_retrieval._safety_scan`.
- Produces:
  - `wiki_search(query: str, source_filter: str | None = None) -> list[dict]` — returns chunk dicts (one per provenance item) with **real** `source_pdf`, never `wiki:`; `section_hint` is `wiki:<kind>/<slug>`. Runs `_safety_scan`.
  - `_page_provenance(page_key: str) -> list[dict]` — read a page's `## Sources` block back into `[{source_pdf, page_start, page_end, snippet}]`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_wiki_retrieval.py
import config
from core import wiki_retrieval
from core import wiki_manifest as wm


def test_wiki_search_returns_source_resolved_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WIKI_MANIFEST_PATH", tmp_path / "manifest.json")
    monkeypatch.setattr(config, "WIKI_CONCEPTS_DIR", tmp_path / "concepts")
    config.WIKI_CONCEPTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.WIKI_CONCEPTS_DIR / "x.md").write_text(
        "# X\n\nbody\n\n## Sources\n\n- [[doc:a.pdf]] pp. 1-2\n  > snippet text\n", encoding="utf-8")
    m = wm.load_manifest()
    m["pages"]["concepts/x"] = {"title": "X", "kind": "concepts", "sources": ["a.pdf"], "rules_version": "1"}
    m["concepts"]["x"] = {"canonical_name": "X", "aliases": []}
    wm.save_manifest(m)

    monkeypatch.setattr(wiki_retrieval, "_get_model", lambda role: "stub")
    monkeypatch.setattr(wiki_retrieval, "_generate", lambda *a, **k: ('{"slugs": ["concepts/x"]}', None))
    monkeypatch.setattr(wiki_retrieval, "_safety_scan", lambda chunks, q: chunks)

    chunks = wiki_retrieval.wiki_search("what is X")
    assert chunks and chunks[0]["source_pdf"] == "a.pdf"
    assert not chunks[0]["section_hint"].startswith("wiki:") is False  # hint is wiki:concepts/x
    assert chunks[0]["section_hint"] == "wiki:concepts/x"
    assert chunks[0]["page_start"] == 1 and chunks[0]["page_end"] == 2


def test_source_filter(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WIKI_MANIFEST_PATH", tmp_path / "manifest.json")
    monkeypatch.setattr(config, "WIKI_CONCEPTS_DIR", tmp_path / "concepts")
    config.WIKI_CONCEPTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.WIKI_CONCEPTS_DIR / "x.md").write_text(
        "# X\n\nbody\n\n## Sources\n\n- [[doc:a.pdf]] pp. 1-2\n  > s\n", encoding="utf-8")
    m = wm.load_manifest()
    m["pages"]["concepts/x"] = {"title": "X", "kind": "concepts", "sources": ["a.pdf"], "rules_version": "1"}
    wm.save_manifest(m)
    monkeypatch.setattr(wiki_retrieval, "_get_model", lambda role: "stub")
    monkeypatch.setattr(wiki_retrieval, "_generate", lambda *a, **k: ('{"slugs": ["concepts/x"]}', None))
    monkeypatch.setattr(wiki_retrieval, "_safety_scan", lambda chunks, q: chunks)
    assert wiki_retrieval.wiki_search("q", source_filter="b.pdf") == []
```

```python
# tests/test_wiki_safety.py
import config
from core import wiki_retrieval
from core import wiki_manifest as wm


def test_flagged_chunk_dropped(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WIKI_MANIFEST_PATH", tmp_path / "manifest.json")
    monkeypatch.setattr(config, "WIKI_CONCEPTS_DIR", tmp_path / "concepts")
    config.WIKI_CONCEPTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.WIKI_CONCEPTS_DIR / "x.md").write_text(
        "# X\n\nbody\n\n## Sources\n\n- [[doc:a.pdf]] pp. 1-1\n  > bad\n", encoding="utf-8")
    m = wm.load_manifest()
    m["pages"]["concepts/x"] = {"title": "X", "kind": "concepts", "sources": ["a.pdf"], "rules_version": "1"}
    wm.save_manifest(m)
    monkeypatch.setattr(wiki_retrieval, "_get_model", lambda role: "stub")
    monkeypatch.setattr(wiki_retrieval, "_generate", lambda *a, **k: ('{"slugs": ["concepts/x"]}', None))
    monkeypatch.setattr(wiki_retrieval, "_safety_scan", lambda chunks, q: [])  # scanner drops everything
    assert wiki_retrieval.wiki_search("q") == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_wiki_retrieval.py tests/test_wiki_safety.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'core.wiki_retrieval'`

- [ ] **Step 3: Write the implementation**

```python
# core/wiki_retrieval.py
"""Wiki Search — selects compiled wiki pages and expands them into source-resolved chunks.

Citations always resolve to the underlying source PDF (never the wiki page itself).
Returns chunks in the same shape as core/retrieval.py and core/tree_retrieval.py.
"""

import json
import logging
import re

import config
from core.generation import _generate, _get_model
from core import wiki_manifest as wm
from core.tree_retrieval import _safety_scan

logger = logging.getLogger(__name__)

_SOURCE_RE = re.compile(r"-\s*\[\[doc:(?P<pdf>[^\]]+)\]\]\s*(?:pp\.\s*(?P<a>\d+)-(?P<b>\d+))?")
_SNIPPET_RE = re.compile(r"^\s*>\s?(.*)$")


def _page_path(page_key: str):
    kind, slug = page_key.split("/", 1)
    base = config.WIKI_CONCEPTS_DIR if kind == "concepts" else config.WIKI_ENTITIES_DIR
    return base / f"{slug}.md"


def _page_provenance(page_key: str) -> list[dict]:
    path = _page_path(page_key)
    if not path.exists():
        return []
    items = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        m = _SOURCE_RE.match(line.strip())
        if not m:
            continue
        snippet = ""
        if i + 1 < len(lines):
            sm = _SNIPPET_RE.match(lines[i + 1])
            if sm:
                snippet = sm.group(1)
        a = int(m.group("a")) if m.group("a") else 1
        b = int(m.group("b")) if m.group("b") else a
        items.append({"source_pdf": m.group("pdf"), "page_start": a, "page_end": b, "snippet": snippet})
    return items


def wiki_search(query: str, source_filter: str | None = None) -> list[dict]:
    manifest = wm.load_manifest()
    pages = manifest.get("pages", {})
    if not pages:
        return []

    listing = "\n".join(f"- {key}: {meta.get('title', '')}" for key, meta in pages.items())
    prompt = (f"Query: {query}\n\nWiki pages:\n{listing}\n\n"
              'Return ONLY JSON {"slugs": ["kind/slug", ...]} listing the most relevant pages (max 4).')
    text, _ = _generate(_get_model("draft"),
                        "You select relevant wiki pages. Return only valid JSON.",
                        [{"role": "user", "content": prompt}], max_tokens=256)
    try:
        t = text.strip()
        if t.startswith("```"):
            t = "\n".join(l for l in t.split("\n") if not l.strip().startswith("```"))
        selected = json.loads(t).get("slugs", [])
    except json.JSONDecodeError:
        logger.warning("Wiki selection parse failure")
        return []

    chunks = []
    idx = 0
    for key in selected:
        if key not in pages:
            continue
        for prov in _page_provenance(key):
            if source_filter and prov["source_pdf"] != source_filter:
                continue
            if not prov["snippet"].strip():
                continue
            chunks.append({
                "text": prov["snippet"],
                "source_pdf": prov["source_pdf"],
                "page_start": prov["page_start"],
                "page_end": prov["page_end"],
                "section_hint": f"wiki:{key}",
                "chunk_index": idx,
            })
            idx += 1

    return _safety_scan(chunks, query)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_wiki_retrieval.py tests/test_wiki_safety.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add core/wiki_retrieval.py tests/test_wiki_retrieval.py tests/test_wiki_safety.py
git commit -m "feat(wiki): source-resolved Wiki Search retrieval with fail-closed scan"
```

---

## Task 9: Ingestion auto-compile + re-ingest purge hook

**Files:**
- Modify: `core/ingestion.py` (end of `ingest_pdf`, ~line 396-406; re-ingest path)
- Test: `tests/test_wiki_ingest_hook.py`

**Interfaces:**
- Consumes: `config.WIKI_AUTO_COMPILE`, `wiki_compile.incremental_update`, `wiki_compile.purge_doc`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_wiki_ingest_hook.py
import config
from core import ingestion


def test_auto_compile_called_when_enabled(monkeypatch):
    called = {}
    monkeypatch.setattr(config, "WIKI_AUTO_COMPILE", True)
    from core import wiki_compile
    monkeypatch.setattr(wiki_compile, "incremental_update", lambda n: called.setdefault("n", n))
    ingestion._maybe_wiki_autocompile("a.pdf")
    assert called["n"] == "a.pdf"


def test_auto_compile_skipped_when_disabled(monkeypatch):
    called = {}
    monkeypatch.setattr(config, "WIKI_AUTO_COMPILE", False)
    from core import wiki_compile
    monkeypatch.setattr(wiki_compile, "incremental_update", lambda n: called.setdefault("n", n))
    ingestion._maybe_wiki_autocompile("a.pdf")
    assert "n" not in called
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_wiki_ingest_hook.py -v`
Expected: FAIL with `AttributeError: module 'core.ingestion' has no attribute '_maybe_wiki_autocompile'`

- [ ] **Step 3: Write the implementation** — add helper to `core/ingestion.py` and call it.

```python
def _maybe_wiki_autocompile(pdf_name: str) -> None:
    """Opt-in: update the compiled wiki after a successful, scanned ingest."""
    import config
    if not config.WIKI_AUTO_COMPILE:
        return
    try:
        from core import wiki_compile
        wiki_compile.incremental_update(pdf_name)
    except Exception as e:
        logger.warning("Wiki auto-compile failed for %s: %s", pdf_name, e)
```

In `ingest_pdf`, immediately before its successful `return` (after the table write ~line 406), add:

```python
    _maybe_wiki_autocompile(pdf_path.name)
```

In the re-ingest path (where a prior version is being replaced — `ingest_pdf` with `force=True`, near the duplicate-handling block ~line 330), add a purge before re-extracting so stale slugs are dropped:

```python
    try:
        from core import wiki_compile
        wiki_compile.purge_doc(pdf_path.name)
    except Exception as e:
        logger.warning("Wiki purge on re-ingest failed for %s: %s", pdf_path.name, e)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_wiki_ingest_hook.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add core/ingestion.py tests/test_wiki_ingest_hook.py
git commit -m "feat(wiki): opt-in auto-compile and re-ingest purge hooks"
```

---

## Task 10: CLI commands

**Files:**
- Modify: `interfaces/cli.py` (follow the existing `cmd_tree_build` / `cmd_tree_sources` REPL pattern ~line 403-455 and their dispatch registration)
- Test: `tests/test_wiki_cli.py`

**Interfaces:**
- Consumes: `wiki_compile.build_wiki`, `wiki_compile.incremental_update`, `wiki_compile.estimate_wiki_calls`, `wiki_manifest.load_manifest`.
- Produces: `cmd_wiki_compile(args: str)`, `cmd_wiki_list()`, `cmd_wiki_show(args: str)` registered in the command dispatch table.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_wiki_cli.py
from interfaces import cli
from core import wiki_compile


def test_cmd_wiki_compile_full(monkeypatch, capsys):
    monkeypatch.setattr(wiki_compile, "build_wiki", lambda only_slugs=None: {"pages_written": 3, "skipped_min_sources": 1})
    cli.cmd_wiki_compile("--full")
    out = capsys.readouterr().out
    assert "3" in out


def test_cmd_wiki_compile_single_doc(monkeypatch, capsys):
    captured = {}
    monkeypatch.setattr(wiki_compile, "incremental_update", lambda n: captured.setdefault("n", n) or {"pages_written": 1, "skipped_min_sources": 0})
    cli.cmd_wiki_compile("a.pdf")
    assert captured["n"] == "a.pdf"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_wiki_cli.py -v`
Expected: FAIL with `AttributeError: module 'interfaces.cli' has no attribute 'cmd_wiki_compile'`

- [ ] **Step 3: Write the implementation** (add to `interfaces/cli.py`)

```python
def cmd_wiki_compile(args: str):
    from core import wiki_compile
    arg = args.strip()
    if arg and arg != "--full":
        stats = wiki_compile.incremental_update(arg)
        print(f"Wiki updated for {arg}: {stats['pages_written']} page(s) written, "
              f"{stats['skipped_min_sources']} skipped (min-sources).")
        return
    stats = wiki_compile.build_wiki()
    print(f"Wiki compiled: {stats['pages_written']} page(s) written, "
          f"{stats['skipped_min_sources']} skipped (min-sources).")


def cmd_wiki_list():
    from core import wiki_manifest as wm
    manifest = wm.load_manifest()
    pages = manifest.get("pages", {})
    if not pages:
        print("No wiki pages compiled yet. Run: wiki compile")
        return
    for key, meta in sorted(pages.items()):
        print(f"  {key:40s} {meta.get('title', '')} ({len(meta.get('sources', []))} sources)")


def cmd_wiki_show(args: str):
    from core import wiki_retrieval
    key = args.strip()
    if not key:
        print("Usage: wiki show <kind/slug>")
        return
    path = wiki_retrieval._page_path(key)
    if not path.exists():
        print(f"No such page: {key}")
        return
    print(path.read_text(encoding="utf-8"))
```

Register in the dispatch table (mirror how `tree build` / `tree sources` are registered — match the existing dict/if-chain in `cli.py`; the keys are `"wiki compile"`, `"wiki list"`, `"wiki show"`). Add help text to the same place tree commands document themselves.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_wiki_cli.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add interfaces/cli.py tests/test_wiki_cli.py
git commit -m "feat(wiki): CLI wiki compile/list/show commands"
```

---

## Task 11: Streamlit integration (third toggle + Knowledge Wiki panel)

**Files:**
- Modify: `interfaces/streamlit_app.py` (import ~line 34; toggle ~line 1019-1029; chat retrieval branch ~line 1053-1054; section-draft retrieval branches ~line 458-495; new panel near the config/sources area)
- Test: manual (Streamlit UI is verified by running the app, not unit tests)

**Interfaces:**
- Consumes: `wiki_retrieval.wiki_search`, `wiki_compile.build_wiki` / `estimate_wiki_calls`, `wiki_manifest.load_manifest`.

- [ ] **Step 1: Add the import** (near line 34, beside `from core.tree_retrieval import tree_search`)

```python
from core.wiki_retrieval import wiki_search
from core import wiki_compile
from core import wiki_manifest
```

- [ ] **Step 2: Extend the retrieval-mode toggle** (replace lines ~1019-1029)

```python
    _mode_options = ["Vector Search", "Tree Search", "Wiki Search"]
    _mode_map = {"vector": 0, "tree": 1, "wiki": 2}
    _mode_idx = _mode_map.get(st.session_state.retrieval_mode, 0)
    _sel_mode = _ch_col2.selectbox(
        "Retrieval mode",
        _mode_options,
        index=_mode_idx,
        key="retrieval_mode_select",
        help="Wiki Search uses the compiled knowledge wiki; citations resolve to source PDFs",
    )
    st.session_state.retrieval_mode = {"Vector Search": "vector", "Tree Search": "tree",
                                       "Wiki Search": "wiki"}[_sel_mode]
```

- [ ] **Step 3: Route retrieval to `wiki_search`** — at each existing `if st.session_state.retrieval_mode == "tree":` branch (lines ~458, 472, 494, 1053), add a sibling branch:

```python
                elif st.session_state.retrieval_mode == "wiki":
                    chunks = wiki_search(selected["title"])
```
and for the chat branch (~line 1053):
```python
                elif st.session_state.retrieval_mode == "wiki":
                    chunks = wiki_search(prompt)
```

- [ ] **Step 4: Add the Knowledge Wiki panel** (place near the Sources/config expanders)

```python
    with st.expander("📚 Knowledge Wiki"):
        _manifest = wiki_manifest.load_manifest()
        _pages = _manifest.get("pages", {})
        st.caption(f"{len(_pages)} compiled page(s).")
        _est = wiki_compile.estimate_wiki_calls(None)
        if st.button(f"Compile / Refresh Wiki (~{_est} LLM calls)", key="wiki_compile_btn"):
            with st.spinner("Compiling wiki…"):
                _stats = wiki_compile.build_wiki()
            st.success(f"{_stats['pages_written']} page(s) written, "
                       f"{_stats['skipped_min_sources']} skipped (min-sources).")
            st.rerun()
        if _pages:
            _sel = st.selectbox("Browse page", sorted(_pages), key="wiki_browse")
            if _sel:
                from core.wiki_retrieval import _page_path
                _p = _page_path(_sel)
                if _p.exists():
                    st.markdown(_p.read_text(encoding="utf-8"))
```

- [ ] **Step 5: Manual verification**

Run: `python run_streamlit.py` → open http://localhost:8501
Verify:
1. Retrieval mode dropdown shows **Wiki Search**.
2. "Knowledge Wiki" expander lists page count; "Compile / Refresh Wiki" shows an estimate and, after clicking, writes pages (check `data/wiki/concepts/`).
3. Selecting **Wiki Search** then drafting/chatting returns answers whose citations name real source PDFs (not `wiki:`).

- [ ] **Step 6: Commit**

```bash
git add interfaces/streamlit_app.py
git commit -m "feat(wiki): Streamlit Wiki Search mode and Knowledge Wiki panel"
```

---

## Self-Review

**Spec coverage:**
- Page types (concepts/entities/docs/contradictions) → Tasks 6 (+ doc pages in 6, contradictions in 6). ✓
- CR-1 canonicalization → Tasks 2 (registry) + 5 (resolution). ✓
- CR-2 source-resolved citations → Task 8 (`wiki_search` returns real `source_pdf`; verbatim snippets stored in Task 4 + written in Task 6). ✓
- CR-3 hallucination mitigation → prompts (Task 3: "use only provided", drop snippet-less items) + Task 4 filter (`if c.get("snippet")`). ✓
- CR-4 deletion purge → Task 7 (`purge_doc`) + Task 9 (re-ingest hook). ✓
- Two-pass cached architecture → Tasks 4 (Pass 1 cache) + 6 (Pass 2). ✓
- Incremental path → Task 7. ✓
- Wiki Search third mode → Tasks 8 + 11. ✓
- Safety fail-closed → Task 8 (`_safety_scan`). ✓
- Min-source threshold + source cap → Task 6. ✓
- Manifest atomic write + in-process lock → Task 2. ✓
- Config + auto-compile default off → Tasks 1 + 9. ✓
- UI + CLI parity → Tasks 10 + 11. ✓
- Honest per-page cost estimate → Task 7 (`estimate_wiki_calls`) surfaced in 10/11. ✓

**Placeholder scan:** No "TBD"/"implement later"; all code steps contain complete code. Task 11 step-3 references existing branch lines by number and supplies the exact `elif` to add. ✓

**Type consistency:** `canonical_slug` key used consistently (Tasks 5→6→7); `_safety_scan(chunks, query)` signature matches `core/tree_retrieval.py`; chunk dict keys match the global constraint shape; `build_wiki(only_slugs=...)` signature consistent across Tasks 6/7. ✓

**Known integration caveat for the implementer:** Task 9 and Task 11 reference approximate line numbers in large existing files; confirm the exact insertion points against the current file before editing (the `tree`-mode branches are the reliable anchors). Task 10's dispatch registration must match whatever structure `cli.py` actually uses for `tree` commands.
