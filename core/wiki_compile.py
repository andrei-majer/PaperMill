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
