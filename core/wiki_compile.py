"""Compiled-wiki builder: Pass 1 (extraction), canonicalization, Pass 2 (aggregation).

Trust boundary: page BODIES are LLM-generated from source PDFs and are rendered
unscanned in the Streamlit UI and /wiki show. Only the snippet chunks fed to
retrieval pass the fail-closed _safety_scan in wiki_retrieval. Do NOT add
render-time scanning here — document the boundary instead.
"""

import json
import logging
import os
import threading
from pathlib import Path

import pdfplumber

import config
from core.generation import _generate, _get_model
from core import prompts
from core import wiki_manifest as wm
from core.scanner import load_rules_version
from core.tree_retrieval import _extract_pages_text
from core.tree_index import load_tree_index

logger = logging.getLogger(__name__)

# RLock because purge_doc/incremental_update call build_wiki reentrantly.
_COMPILE_LOCK = threading.RLock()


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


def _pdf_page_count(pdf_name: str) -> int:
    """Return the page count of a PDF in PDF_DIR, or 0 if it can't be read."""
    path = config.PDF_DIR / pdf_name
    if not path.exists():
        return 0
    try:
        with pdfplumber.open(str(path)) as pdf:
            return len(pdf.pages)
    except Exception as e:
        logger.warning("Could not read page count for %s: %s", pdf_name, e)
        return 0


def _load_doc_text(pdf_name: str) -> str:
    """Build the extraction input from page text.

    Prefer the tree index's page count; without a tree index, fall back to the
    full PDF page count so extraction reads the whole document (not just page 1).
    _generate truncates to MAX_CONTEXT_TOKENS, so very long docs stay bounded.
    """
    tree = load_tree_index(pdf_name)
    total = tree.get("total_pages") if tree else None
    if not total:
        total = _pdf_page_count(pdf_name)
    if not total:
        return ""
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
        doc_page = config.WIKI_DOCS_DIR / f"{pdf_name}.md"
        if doc_page.exists():
            doc_page.unlink()
        manifest = wm.load_manifest()
        touched = wm.remove_doc(manifest, pdf_name)
        wm.save_manifest(manifest)
        if touched:
            build_wiki(only_slugs=touched)
        return touched


def _needs_extraction(pdf_name: str) -> bool:
    """True if a source has no extraction or one built under an older rules version."""
    ex = load_extraction(pdf_name)
    return ex is None or ex.get("rules_version") != load_rules_version()


def compile_all(force_extract: bool = False) -> dict:
    """Full corpus compile: run Pass 1 for every ingested source that lacks a
    current extraction, then aggregate (Pass 2).

    This is what the Streamlit "Compile / Refresh Wiki" button and the CLI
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
