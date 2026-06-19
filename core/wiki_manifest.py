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
