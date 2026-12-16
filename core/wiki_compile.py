"""Compiled-wiki builder: Pass 1 (extraction), canonicalization, Pass 2 (aggregation).

Trust boundary: page BODIES are LLM-generated from source PDFs and are rendered
unscanned in the SPA Wiki view and CLI /wiki show. Only the snippet chunks fed to
retrieval pass the fail-closed _safety_scan in wiki_retrieval. Do NOT add
render-time scanning here — document the boundary instead.
"""

import json
import logging
import os
import threading
from pathlib import Path

import config
from core.generation import _generate, _get_model, _context_limit_tokens, output_budget
from core import prompts
from core import wiki_manifest as wm
from core.scanner import load_rules_version
from core.tree_index import _extract_page_texts, page_block

logger = logging.getLogger(__name__)

# RLock because purge_doc/incremental_update call build_wiki reentrantly.
_COMPILE_LOCK = threading.RLock()


def _safe_doc_name(pdf_name: str) -> str:
    """Return ``pdf_name`` if it is a single safe path component.

    Wiki paths are built by joining a source name onto PDF_DIR / the wiki dirs,
    and that name arrives over the API (POST /api/wiki/compile). A name holding
    a separator or ``..`` would read PDFs and write pages outside those trees.
    The API layer validates too; this is the last line, so every filesystem
    helper below funnels through it. Raises ValueError (core has no HTTP layer).
    """
    raw = pdf_name or ""
    if not raw or raw != Path(raw).name or raw.startswith(".") or "\x00" in raw:
        raise ValueError(f"unsafe source name: {pdf_name!r}")
    return raw


def _extraction_path(pdf_name: str) -> Path:
    return config.WIKI_EXTRACTIONS_DIR / f"{_safe_doc_name(pdf_name)}_extract.json"


def _doc_page_path(pdf_name: str) -> Path:
    return config.WIKI_DOCS_DIR / f"{_safe_doc_name(pdf_name)}.md"


def load_extraction(pdf_name: str) -> dict | None:
    path = _extraction_path(pdf_name)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning("Unreadable extraction for %s: %s", pdf_name, e)
        return None


def _focus_block() -> str:
    """Render config.WIKI_FOCUS as a prompt block, or "" when unset.

    Anchors extraction and page-writing to what the user says this paper is
    about, so the model does not pull in every fact a source mentions —
    same idea as llm_wiki's purpose.md, reusing the {paper_title} injection
    pattern already used elsewhere (see prompts.get_prompt).
    """
    focus = (config.WIKI_FOCUS or "").strip()
    return f"\n**Wiki focus:** {focus}\n" if focus else ""


def _parse_json(text: str) -> dict | None:
    """Parse an LLM JSON reply; None unless it is a JSON *object* (every caller .get()s)."""
    t = text.strip()
    if t.startswith("```"):
        t = "\n".join(l for l in t.split("\n") if not l.strip().startswith("```"))
    try:
        data = json.loads(t)
    except json.JSONDecodeError as e:
        logger.warning("Wiki JSON parse failure: %s", e)
        return None
    if not isinstance(data, dict):
        logger.warning("Wiki JSON reply is a %s, expected an object", type(data).__name__)
        return None
    return data


# Output reserve for one extraction call (JSON of concepts/entities/snippets).
_WIKI_EXTRACT_MAX_TOKENS = 4096
# Output budget for one concept/entity page. Thinking stays ON for page writing
# (synthesis, like the tree reduce step), so this must also cover the model's
# reasoning trace: at 2048, deepseek-v4-pro returned empty page bodies
# (finish_reason=length). Clamped to the live context via generation.output_budget.
_WIKI_PAGE_MAX_TOKENS = 8192
# Rough allowance for WIKI_EXTRACTION_PROMPT's fixed text + system message.
_WIKI_EXTRACT_OVERHEAD_TOKENS = 500
# How many compiles may retry a chunk that keeps failing to parse before the
# document is cached without it (otherwise it would be re-sent forever).
_WIKI_EXTRACT_MAX_ATTEMPTS = 2


def _extraction_budget_chars() -> int:
    """Rough char budget for one extraction call's document text.

    Mirrors generation._generate's own ~4-chars/token heuristic, minus headroom
    for the output tokens and the prompt template/system message overhead, so a
    chunk built to this budget shouldn't need generation.py's own truncation
    guard to kick in (that guard is still the last-resort safety net if it does —
    e.g. one page alone exceeds it).
    """
    limit = _context_limit_tokens()
    usable_tokens = limit - _WIKI_EXTRACT_MAX_TOKENS - _WIKI_EXTRACT_OVERHEAD_TOKENS
    if usable_tokens < 500:
        # No floor that hides this: a chunk bigger than the real headroom would be
        # tail-truncated by _generate, and the JSON instructions sit at the tail.
        logger.warning(
            "Context limit %d tokens leaves only %d for document text after the %d-token "
            "extraction output reserve — wiki extraction will be very fragmented; raise "
            "lmstudio_context_tokens / ollama_context_tokens / the server's context size.",
            limit, usable_tokens, _WIKI_EXTRACT_MAX_TOKENS,
        )
        usable_tokens = max(usable_tokens, 250)
    return usable_tokens * 4


def _load_doc_text_chunks(pdf_name: str) -> list[tuple[int, int, str]]:
    """Split a document into page-range chunks, each sized to fit one extraction
    call's context budget. A document that fits in one chunk (the common case)
    returns a single-element list — one extraction call, as before this existed.

    Reads per-page text once and groups pages by running character count, so a
    document too large for MAX_CONTEXT_TOKENS (or a smaller local server's
    LMSTUDIO_CONTEXT_TOKENS) doesn't get silently truncated by generation.py —
    extraction runs per chunk instead, and results are merged in extract_doc.
    Returns [] (never raises) for a missing or unreadable PDF so one bad source
    can't abort a corpus-wide compile.
    """
    pdf_path = config.PDF_DIR / _safe_doc_name(pdf_name)
    if not pdf_path.exists():
        logger.warning("PDF missing for %s; skipping extraction", pdf_name)
        return []
    try:
        pages = _extract_page_texts(pdf_path)
    except Exception as e:
        logger.warning("Could not read %s: %s", pdf_name, e)
        return []
    if not pages or not any((p.get("text") or "").strip() for p in pages):
        # Scanned PDF with no text layer: a markers-only prompt would invite the model
        # to invent concepts from the filename.
        return []

    budget = _extraction_budget_chars()
    # WIKI_EXTRACTION_PROMPT promises page markers and asks for physical page numbers
    # back, so chunk 2+ must carry them or the model numbers pages relative to the chunk.
    blocks = [page_block(p) for p in pages]
    chunks: list[tuple[int, int, str]] = []
    start_idx = 0
    running_len = 0
    for i, block in enumerate(blocks):
        if i > start_idx and running_len + len(block) > budget:
            group = pages[start_idx:i]
            chunks.append((group[0]["page_num"], group[-1]["page_num"],
                            "\n\n".join(blocks[start_idx:i])))
            start_idx = i
            running_len = 0
        running_len += len(block) + 2
    group = pages[start_idx:]
    if group:
        chunks.append((group[0]["page_num"], group[-1]["page_num"],
                        "\n\n".join(blocks[start_idx:])))
    return chunks


def extract_doc(pdf_name: str) -> dict | None:
    """Pass 1: extract structured knowledge for one document. Caches to disk.

    Runs one extraction call per page-range chunk from _load_doc_text_chunks
    (usually just one) and merges the results. disable_thinking=True: this is
    verbatim-snippet extraction, not synthesis — same category as tree building's
    TOC detection/structure generation, which showed no quality issue with
    thinking off (unlike tree subdivision, which did — see core/tree_index.py).
    """
    chunks = _load_doc_text_chunks(pdf_name)
    if not chunks:
        logger.warning("No text for %s; skipping extraction", pdf_name)
        return None

    # A previous run may have cached a partial result (some chunks failed to parse).
    # Then only the failed ranges are re-sent, and their output is merged into the
    # cached lists — not the whole document again.
    rules_version = load_rules_version()
    prior = load_extraction(pdf_name)
    retry_only: set[tuple[int, int]] | None = None
    attempts = 0
    if prior and prior.get("rules_version") == rules_version and prior.get("incomplete_ranges"):
        retry_only = {tuple(r) for r in prior["incomplete_ranges"]}
        attempts = int(prior.get("incomplete_attempts", 0))

    system = "You build structured knowledge bases. Return only valid JSON."
    concepts: list[dict] = list(prior.get("concepts") or []) if retry_only else []
    entities: list[dict] = list(prior.get("entities") or []) if retry_only else []
    contradictions: list[dict] = list(prior.get("contradiction_candidates") or []) if retry_only else []
    summaries: list[str] = [prior["summary"]] if retry_only and prior.get("summary") else []
    failed_ranges: list[list[int]] = []
    parsed_any = bool(retry_only)
    multi_chunk = len(chunks) > 1

    def _items(data: dict, key: str) -> list[dict]:
        # The model may return null or a non-list for any field in otherwise-valid JSON.
        items = data.get(key) or []
        return [it for it in items if isinstance(it, dict) and it.get("snippet")]

    for start_page, end_page, text in chunks:
        if retry_only is not None and (start_page, end_page) not in retry_only:
            continue
        prompt = prompts.WIKI_EXTRACTION_PROMPT.format(pdf_name=pdf_name, pages_text=text, focus=_focus_block())
        resp, _ = _generate(_get_model(config.WIKI_COMPILE_MODEL_ROLE), system,
                             [{"role": "user", "content": prompt}], max_tokens=_WIKI_EXTRACT_MAX_TOKENS,
                             disable_thinking=True)
        data = _parse_json(resp)
        if data is None:
            logger.warning("Failed to parse extraction for %s pages %d-%d — chunk skipped",
                            pdf_name, start_page, end_page)
            failed_ranges.append([start_page, end_page])
            continue
        parsed_any = True
        concepts.extend(_items(data, "concepts"))
        entities.extend(_items(data, "entities"))
        contradictions.extend(_items(data, "contradiction_candidates"))
        s = data.get("summary")
        s = s.strip() if isinstance(s, str) else ""
        if s:
            # Range label on its own line so a summary opening with a markdown
            # heading/list marker still renders (it must stay at column 0).
            summaries.append(f"(pp. {start_page}-{end_page})\n\n{s}" if multi_chunk else s)

    if not parsed_any:
        # Nothing usable at all — don't cache, so the next compile tries again.
        return None

    result = {
        "pdf_name": pdf_name,
        "rules_version": rules_version,
        "concepts": concepts,
        "entities": entities,
        # A valid-but-empty extraction (cover sheet, references-only PDF) IS cached:
        # re-spending the call on every compile would never yield more.
        "summary": "\n\n".join(summaries),
        "contradiction_candidates": contradictions,
    }
    if failed_ranges:
        attempts += 1
        if attempts >= _WIKI_EXTRACT_MAX_ATTEMPTS:
            logger.warning("Giving up on pages %s of %s after %d attempts — cached without them",
                           failed_ranges, pdf_name, attempts)
        else:
            # Cache what we got so the wiki can use it now, but mark the gap so the
            # next compile re-sends just these ranges (see retry_only above).
            result["incomplete_ranges"] = failed_ranges
            result["incomplete_attempts"] = attempts

    path = _extraction_path(pdf_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return result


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
        # Pure classification ("is this name already in the list?"). With thinking on, a
        # reasoning model spent all 128 tokens in reasoning_content and returned "" — every
        # near-duplicate then registered as NEW and fell under WIKI_MIN_SOURCES (seen live:
        # 32 of 34 concepts skipped).
        text, _ = _generate(_get_model(config.WIKI_COMPILE_MODEL_ROLE),
                            "You deduplicate names. Return only valid JSON.",
                            [{"role": "user", "content": prompt}], max_tokens=128,
                            disable_thinking=True)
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


_SOURCE_CAP = 20


def _remove_page(kind: str, slug: str, manifest: dict) -> None:
    """Unlink the page file and remove its manifest entry, if they exist."""
    page_dirs = {"concepts": config.WIKI_CONCEPTS_DIR, "entities": config.WIKI_ENTITIES_DIR}
    page_path = page_dirs[kind] / f"{slug}.md"
    if page_path.exists():
        page_path.unlink()
    manifest["pages"].pop(f"{kind}/{slug}", None)


def _write_page(path: Path, title: str, body: str, provenance: list[dict]) -> None:
    lines = [f"# {title}", "", body.strip(), "", "## Sources", ""]
    for p in provenance:
        pages = p.get("pages", [])
        rng = f"pp. {min(pages)}-{max(pages)}" if pages else ""
        lines.append(f"- [[doc:{p['source_pdf']}]] {rng}")
        if p.get("snippet"):
            # Normalize to single line so _page_provenance round-trips correctly.
            lines.append(f"  > {' '.join(p['snippet'].split())}")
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
    with _COMPILE_LOCK:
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
                    _remove_page(kind, slug, manifest)
                    continue
                name = manifest[kind].get(slug, {}).get("canonical_name") or items[0].get("name", slug)
                fmt = {"name": name, "claims": _format_claims(items), "related": related_list, "focus": _focus_block()}
                if kind == "entities":
                    fmt["etype"] = items[0].get("type", "")
                body, _ = _generate(_get_model(config.WIKI_COMPILE_MODEL_ROLE),
                                    "You write knowledge-base pages. Use only provided claims.",
                                    [{"role": "user", "content": page_prompts[kind].format(**fmt)}],
                                    max_tokens=output_budget(_WIKI_PAGE_MAX_TOKENS))
                _write_page(page_dirs[kind] / f"{slug}.md", name, body, _provenance(items))
                manifest["pages"][f"{kind}/{slug}"] = {
                    "title": name, "kind": kind,
                    "sources": sorted(distinct_docs), "rules_version": rules_version,
                }
                written += 1

        # Handle zero-contributor slugs for selective builds: slugs that were
        # requested but have NO remaining extractors are never in groups, so
        # they must be pruned explicitly.
        if only_slugs is not None:
            bare_slugs = {s for s in only_slugs if not s.startswith("doc/")}
            for slug in bare_slugs:
                for kind in ("concepts", "entities"):
                    if f"{kind}/{slug}" in manifest["pages"] and slug not in groups[kind]:
                        _remove_page(kind, slug, manifest)

        # Per-doc summary pages (always written; no min-source rule)
        for ex in extractions:
            pdf = ex["pdf_name"]
            if only_slugs is not None and f"doc/{pdf}" not in only_slugs:
                continue
            _write_page(_doc_page_path(pdf), pdf, ex.get("summary", ""), [])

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
    # Yes/no classification per pair plus a one-line summary — extraction-class, thinking off.
    text, _ = _generate(_get_model(config.WIKI_COMPILE_MODEL_ROLE),
                        "You detect genuine contradictions. Return only valid JSON.",
                        [{"role": "user", "content": prompts.WIKI_CONTRADICTION_PROMPT.format(pairs=listing)}],
                        max_tokens=1024, disable_thinking=True)
    parsed = _parse_json(text) or {}

    def _fmt(c: dict) -> str:
        return (f"- **{c.get('concept','')}**: {c.get('summary','')} "
                f"([[doc:{c.get('a_doc','')}]] vs [[doc:{c.get('b_doc','')}]])")

    # Fail-closed default: only a "high" confidence flag is asserted as fact.
    # Anything else (low, missing, malformed) goes to Needs Review instead of
    # being written into the main section as if the model were certain.
    confirmed = [c for c in parsed.get("conflicts", []) if c.get("confidence") == "high"]
    needs_review = [c for c in parsed.get("conflicts", []) if c.get("confidence") != "high"]

    lines = ["# Contradictions", ""]
    lines.extend(_fmt(c) for c in confirmed)
    lines.extend(["", "## Needs Review",
                  "", "_Flagged as a possible disagreement but not stated plainly enough to "
                  "assert as fact — check the sources before treating these as contradictions._", ""])
    lines.extend(_fmt(c) for c in needs_review)
    tmp = config.WIKI_CONTRADICTIONS_PATH.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, config.WIKI_CONTRADICTIONS_PATH)


def incremental_update(pdf_name: str) -> dict:
    with _COMPILE_LOCK:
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
    with _COMPILE_LOCK:
        path = _extraction_path(pdf_name)
        if path.exists():
            path.unlink()
        doc_page = _doc_page_path(pdf_name)
        if doc_page.exists():
            doc_page.unlink()
        manifest = wm.load_manifest()
        touched = wm.remove_doc(manifest, pdf_name)
        wm.save_manifest(manifest)
        if touched:
            build_wiki(only_slugs=touched)
        return touched


def _needs_extraction(pdf_name: str) -> bool:
    """True if a source has no extraction, one built under an older rules version,
    or a partial one (some page-range chunks failed to parse last time)."""
    ex = load_extraction(pdf_name)
    return (ex is None or ex.get("rules_version") != load_rules_version()
            or bool(ex.get("incomplete_ranges")))


def compile_all(force_extract: bool = False) -> dict:
    """Full corpus compile: run Pass 1 for every ingested source that lacks a
    current extraction, then aggregate (Pass 2).

    This is what the SPA Wiki refresh action and the CLI
    `wiki compile --full` call. build_wiki() alone only aggregates existing
    extractions, so a fresh corpus (or auto-compile disabled) would yield no
    pages without this orchestrator.
    """
    with _COMPILE_LOCK:
        from core import db  # lazy: avoid pulling LanceDB at import/collection time
        sources = db.list_sources()
        extracted = 0
        for pdf_name in sources:
            if force_extract or _needs_extraction(pdf_name):
                if extract_doc(pdf_name) is not None:
                    extracted += 1
        stats = build_wiki()
        stats["docs_extracted"] = extracted
        return stats


def estimate_wiki_calls(pdf_name: str | None) -> int:
    """Rough LLM-call estimate for the UI.

    For a single doc: ~1 extraction call + ~1 per canonical concept page.
    For a full compile: ~1 extraction call per source needing (re)extraction,
    plus ~1 aggregation call per existing/expected page.
    """
    if pdf_name:
        ex = load_extraction(pdf_name)
        pages = len({c["canonical_slug"] for c in (ex or {}).get("concepts", []) if c.get("canonical_slug")}) if ex else 5
        return 1 + pages
    from core import db  # lazy
    needing = sum(1 for s in db.list_sources() if _needs_extraction(s))
    manifest = wm.load_manifest()
    return needing + len(manifest.get("pages", {})) + len(list(config.WIKI_EXTRACTIONS_DIR.glob("*_extract.json")))
