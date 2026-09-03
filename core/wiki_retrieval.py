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
    # Pick-from-a-list classification, 256-token budget: with thinking on, a reasoning
    # model (deepseek-v4-flash) spent the whole budget reasoning and returned "" —
    # wiki mode then answered "no reference material" for pages that existed.
    text, _ = _generate(_get_model("draft"),
                        "You select relevant wiki pages. Return only valid JSON.",
                        [{"role": "user", "content": prompt}], max_tokens=256,
                        disable_thinking=True)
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
